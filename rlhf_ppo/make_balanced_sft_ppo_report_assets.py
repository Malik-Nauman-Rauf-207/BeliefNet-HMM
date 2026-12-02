"""Create report figures and matched baseline metrics for the balanced SFT/PPO runs.

Run from this directory with:
    python3 make_balanced_sft_ppo_report_assets.py --device cpu

Outputs are isolated under balanced_sft_ppo_report_assets/.
"""
import argparse
import csv
import json
import math
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.abspath(os.path.join(HERE, "..", "NanoGPT"))
sys.path.insert(0, NANO)
from model import GPT, GPTConfig

BASES = {
    "Absolute": os.path.join(NANO, "out_binary_addition_balanced_embd128_mps", "ckpt.pt"),
    "Fixed RoPE": os.path.join(NANO, "out_binary_addition_rope_fixed_balanced_embd128_mps", "ckpt.pt"),
    "Learnable RoPE": os.path.join(NANO, "out_binary_addition_rope_learnable_balanced_embd128_mps", "ckpt.pt"),
}
RUNS = {
    "Absolute": os.path.join(HERE, "out_binary_addition_absolute_balanced_sft_ppo"),
    "Fixed RoPE": os.path.join(HERE, "out_binary_addition_rope_fixed_balanced_sft_ppo"),
    "Learnable RoPE": os.path.join(HERE, "out_binary_addition_rope_learnable_balanced_sft_ppo"),
}
SCALES = (2, 4, 8, 16)
TOKENS = ["0", "1", "+", "=", "<EOS>", "<PAD>"]
STOI = {t: i for i, t in enumerate(TOKENS)}
EOS, PAD = STOI["<EOS>"], STOI["<PAD>"]
CMAP = LinearSegmentedColormap.from_list("soft_attention", ["#f1f4f2", "#d9e8e3", "#aecfc6", "#7eaaa6", "#4c7883"])


def args_parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--output-dir", default=os.path.join(HERE, "balanced_sft_ppo_report_assets"))
    return p.parse_args()


def device_for(name):
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    state = dict(ckpt["model"])
    for k in list(state):
        if k.startswith("_orig_mod."):
            state[k[len("_orig_mod."):]] = state.pop(k)
    model.load_state_dict(state)
    return model.to(device).eval(), ckpt


def forward_logits(model, ids):
    b, t = ids.shape
    x = model.transformer.wte(ids)
    if model.config.positional_embedding == "absolute":
        x = x + model.transformer.wpe(torch.arange(t, device=ids.device))
    x = model.transformer.drop(x)
    for block in model.transformer.h:
        x = block(x)
    return model.lm_head(model.transformer.ln_f(x))


def make_prompts(scale, n, rng):
    out = []
    for _ in range(n):
        a, b = rng.randint(0, (1 << scale) - 1), rng.randint(0, (1 << scale) - 1)
        out.append([STOI[c] for c in format(a, f"0{scale}b") + "+" + format(b, f"0{scale}b") + "="])
    return torch.tensor(out, dtype=torch.long)


@torch.no_grad()
def greedy_eval(model, device):
    rng = random.Random(1234)
    result = {}
    for bits in SCALES:
        prompts = make_prompts(bits, 200, rng).to(device)
        seq = prompts
        for _ in range(18):
            logits = forward_logits(model, seq)[:, -1, :]
            seq = torch.cat((seq, logits.argmax(-1, keepdim=True)), dim=1)
        correct = 0
        for p, response in zip(prompts.cpu().tolist(), seq[:, prompts.size(1):].cpu().tolist()):
            a, b = "".join(TOKENS[i] for i in p).split("+")
            b = b.replace("=", "")
            expected = format(int(a, 2) + int(b, 2), f"0{bits + 1}b")[::-1]
            pred = []
            for tok in response:
                if tok == EOS:
                    break
                if tok == PAD:
                    continue
                pred.append(TOKENS[tok])
            correct += int("".join(pred) == expected and EOS in response)
        result[f"{bits}-bit"] = 100.0 * correct / len(prompts)
    return result


def read_csv(path):
    with open(path, newline="") as f:
        return [{k: (float(v) if v not in ("", None) else math.nan) for k, v in r.items()} for r in csv.DictReader(f)]


def create_figures(out, baseline, selected):
    colors = {"Absolute": "#386cb0", "Fixed RoPE": "#f28e2b", "Learnable RoPE": "#4c9f70"}
    # SFT validation perplexity by width; CE is the saved validation response-token CE.
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, bits in zip(axes.flat, SCALES):
        for name, rows in selected.items():
            sft = rows["sft"]
            xs = [r["step"] for r in sft if math.isfinite(r.get(f"val_ce_s{bits}", math.nan))]
            ys = [math.exp(min(20, r[f"val_ce_s{bits}"])) for r in sft if math.isfinite(r.get(f"val_ce_s{bits}", math.nan))]
            ax.plot(xs, ys, color=colors[name], label=name, linewidth=1.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{bits}-bit validation")
        ax.set_ylabel("Perplexity (exp cross-entropy)")
        ax.grid(True, alpha=.25)
    for ax in axes[-1, :]: ax.set_xlabel("SFT update (log scale)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Balanced SFT validation perplexity by operand width")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "balanced_sft_validation_perplexity.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Same seed and 200 prompts per width for baseline -> selected SFT -> selected PPO.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True)
    stages = ["Pretrained", "SFT", "PPO selected"]
    x = np.arange(len(SCALES)); width = .24
    for j, (name, vals) in enumerate(selected.items()):
        for stage_i, stage in enumerate(stages):
            if stage == "Pretrained": y = [baseline[name][f"{b}-bit"] for b in SCALES]
            else:
                # The selected PPO checkpoint is the SFT checkpoint (update 0).
                y = [vals["ppo"][0][f"eval_greedy_acc_s{b}"] for b in SCALES]
            axes[j].bar(x + (stage_i - 1) * width, y, width, label=stage,
                        color=["#b7c9d6", colors[name], "#829c8a"][stage_i])
        axes[j].set_xticks(x, [f"{b}-bit" for b in SCALES]); axes[j].set_ylim(0, 105)
        axes[j].set_title(name); axes[j].grid(axis="y", alpha=.25)
        axes[j].set_ylabel("Greedy exact match (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Matched held-out exact-match accuracy (200 prompts per width)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "balanced_pretrain_sft_ppo_accuracy.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # PPO training traces from the logs, with held-out evaluation and KL-to-reference.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for name, vals in selected.items():
        rows = [r for r in vals["ppo"] if r["step"] > 0]
        xs = [r["step"] for r in rows]
        # Rollout exact match is logged every update; held-out evaluation only every 10 updates.
        axes[0].plot(xs, [r["exact_acc"] for r in rows], label=f"{name} (rollout)", color=colors[name], linewidth=1.2)
        ev = [r for r in vals["ppo"] if math.isfinite(r.get("eval_greedy_acc_mean", math.nan))]
        axes[0].plot([r["step"] for r in ev], [r["eval_greedy_acc_mean"] for r in ev], "o--",
                     color=colors[name], markersize=3.5, linewidth=0.8, label=f"{name} (held-out mean)")
        axes[1].plot(xs, [r["reward"] for r in rows], label=name, color=colors[name])
        axes[2].plot(xs, [max(0, r["kl_ref"]) for r in rows], label=name, color=colors[name])
    axes[0].set_title("Exact match: rollouts and held-out mean"); axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_title("PPO rollout reward"); axes[1].set_ylabel("Mean reward")
    axes[2].set_title("KL from SFT reference"); axes[2].set_ylabel("Estimated KL")
    for ax in axes:
        ax.set_xlabel("PPO update"); ax.grid(True, alpha=.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("PPO training traces (evaluation is logged every 10 updates)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "balanced_ppo_training_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_attention(model, path):
    bits, a, b = 16, 0x7FFF, 1
    prompt = format(a, "016b") + "+" + format(b, "016b") + "="
    answer = format(a + b, "017b")[::-1]
    chars = list(prompt + answer)
    ids = torch.tensor([[STOI[c] for c in chars] + [EOS]], dtype=torch.long, device=next(model.parameters()).device)
    maps, hooks = {}, []
    def hook_for(layer):
        def hook(module, inputs):
            h = inputs[0]; batch, length, channels = h.shape
            q, k, _ = module.c_attn(h).split(module.n_embd, dim=-1)
            hd = channels // module.n_head
            q = q.view(batch, length, module.n_head, hd).transpose(1, 2)
            k = k.view(batch, length, module.n_head, hd).transpose(1, 2)
            if module.rotary is not None:
                pos = torch.arange(length, device=h.device)
                cos, sin = module.rotary(pos, q.dtype)
                q, k = module.apply_rotary(q, k, cos, sin)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            mask = torch.tril(torch.ones(length, length, dtype=torch.bool, device=h.device))
            maps[layer] = F.softmax(scores.masked_fill(~mask, float("-inf")), -1)[0].detach().float().cpu().numpy()
        return hook
    for i, block in enumerate(model.transformer.h): hooks.append(block.attn.register_forward_pre_hook(hook_for(i)))
    try:
        with torch.no_grad(): model(ids)
    finally:
        for h in hooks: h.remove()
    fig, axes = plt.subplots(len(maps), maps[0].shape[0], figsize=(16, 14), squeeze=False, sharex=True, sharey=True)
    image = None
    for layer, mat in maps.items():
        for head in range(mat.shape[0]):
            ax = axes[layer, head]
            image = ax.imshow(mat[head], cmap=CMAP, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            ax.set_title(f"Layer {layer+1}, Head {head+1}", fontsize=9)
            if layer == len(maps)-1: ax.set_xlabel("Key token position")
            if head == 0: ax.set_ylabel("Query token position")
    ticks = [0, 8, 16, 24, 32, 40, 48, 51]
    for ax in axes[-1, :]: ax.set_xticks(ticks); ax.tick_params(labelsize=7)
    for ax in axes[:, 0]: ax.set_yticks(ticks); ax.tick_params(labelsize=7)
    fig.suptitle("SFT-selected checkpoint: per-head causal attention\nTeacher-forced 16-bit long-carry input 32767 + 1", y=.99)
    fig.subplots_adjust(left=.07, right=.94, bottom=.08, top=.93, hspace=.22, wspace=.12)
    cax = fig.add_axes([.955, .18, .012, .65]); fig.colorbar(image, cax=cax, label="Attention probability")
    fig.savefig(path, dpi=220, bbox_inches="tight"); plt.close(fig)


def main():
    args = args_parse(); device = device_for(args.device)
    out = os.path.abspath(args.output_dir); os.makedirs(out, exist_ok=True)
    selected, baseline, summary = {}, {}, {}
    for name in RUNS:
        selected[name] = {"sft": read_csv(os.path.join(RUNS[name], "sft_metrics.csv")),
                          "ppo": read_csv(os.path.join(RUNS[name], "ppo_metrics.csv"))}
        baseline[name] = greedy_eval(load_model(BASES[name], device)[0], device)
        sft_ckpt = torch.load(os.path.join(RUNS[name], "ckpt_sft.pt"), map_location="cpu", weights_only=False)
        ppo_ckpt = torch.load(os.path.join(RUNS[name], "ckpt_sft_ppo_best.pt"), map_location="cpu", weights_only=False)
        unequal = any(not torch.equal(sft_ckpt["model"][k], ppo_ckpt["model"][k]) for k in sft_ckpt["model"])
        sft_eval = {f"eval_greedy_acc_s{b}": selected[name]["ppo"][0][f"eval_greedy_acc_s{b}"] for b in SCALES}
        ppo = selected[name]["ppo"][-1]
        summary[name] = {
            "pretrained_eval_greedy_percent": baseline[name],
            "selected_sft_eval_greedy_percent": {str(b): sft_eval[f"eval_greedy_acc_s{b}"] for b in SCALES},
            "ppo_selected_update": int(ppo_ckpt.get("ppo_step", -1)),
            "selected_ppo_matches_sft_weights": not unequal,
            "ppo_last_update": int(ppo["step"]),
            "ppo_final_eval_greedy_percent": {str(b): ppo[f"eval_greedy_acc_s{b}"] for b in SCALES},
            "ppo_final_rollout_reward": ppo["reward"], "ppo_final_kl_ref": ppo["kl_ref"],
            "sft_checkpoint_step": int(sft_ckpt.get("sft_step", -1)),
            "sft_final_row": selected[name]["sft"][-1],
        }
        model, _ = load_model(os.path.join(RUNS[name], "ckpt_sft.pt"), device)
        safe = name.lower().replace(" ", "_")
        make_attention(model, os.path.join(out, f"balanced_attention_{safe}_sft_16bit.png"))
        del model
    create_figures(out, baseline, selected)
    with open(os.path.join(out, "balanced_sft_ppo_summary.json"), "w") as f: json.dump(summary, f, indent=2)
    print(json.dumps({n: {"baseline": baseline[n], "sft_step": summary[n]["sft_checkpoint_step"],
                         "ppo_best_step": summary[n]["ppo_selected_update"],
                         "selected_ppo_matches_sft": summary[n]["selected_ppo_matches_sft_weights"],
                         "ppo_final_eval": summary[n]["ppo_final_eval_greedy_percent"]} for n in summary}, indent=2))
    print(f"Created report figures and metrics in {out}")


if __name__ == "__main__":
    main()
