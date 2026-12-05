"""Evaluate and plot the balanced absolute-position pretraining run.

Run from NanoGPT/ after training config/train_binary_addition_balanced.py:
    python analyze_balanced_absolute_run.py

Compares the best (ckpt.pt) and latest (ckpt_latest.pt) checkpoints and writes,
to balanced_absolute_run_analysis/:
  training_history.png         perplexity and 16-bit validation accuracy vs update
  seeded_evaluation.png        exact/bitwise accuracy on seeded random and long-carry prompts
  carry_run_accuracy.png       exact accuracy by longest carry run
  loss_by_token_type.png       train/validation perplexity split into prompt and answer tokens
  attention_best_16bit.png     per-head attention on 32767 + 1, best checkpoint
  attention_latest_16bit.png   the same for the latest checkpoint
  summary.json and *_metrics.csv with every number used in the figures
"""

import argparse
import json
import os
import sys
from itertools import product

import h5py
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from visualize_balanced_pretraining import load_checkpoint
from visualize_pretrain import (
    SCALES,
    STOI,
    attention_maps,
    evaluate_model,
    find_loss_file,
    format_prompt,
    generate_batch,
    moving_average,
    plot_carry_accuracy_comparison,
    plot_evaluation_comparison,
    save_csv,
    score_response,
)

PAD, EQ = STOI["<PAD>"], STOI["="]
COLORS = {"best": "#557f80", "latest": "#c39a70"}


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(SCRIPT_DIR, path)


def plot_history(trajectory_path, best_iter, output_path):
    with h5py.File(trajectory_path, "r") as f:
        h = {k: np.asarray(f[k][:]) for k in f}
    fig, (ax_ppl, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))

    tx, tce = h["training_iters"], h["training_loss"]
    ax_ppl.plot(tx, np.exp(tce), color="#9ecae1", alpha=0.4, lw=0.7, label="Training (raw)")
    ma = moving_average(tce, 50)
    ax_ppl.plot(tx[len(tx) - len(ma):], np.exp(ma), color="#2171b5", lw=2,
                label="Training (50-update CE moving average)")
    vx, vce = h["validation_iters"], h["validation_loss"]
    keep = vx > 0
    ax_ppl.plot(vx[keep], np.exp(vce[keep]), marker="o", ms=4, color="#b2443a", lw=1.8,
                label="Validation (50 batches)")
    ax_ppl.axvline(best_iter, color="#557f80", ls="--", lw=1.2, label=f"Selected checkpoint ({best_iter})")
    ax_ppl.set_xscale("log")
    ax_ppl.set_xlabel("Training update")
    ax_ppl.set_ylabel("Perplexity, exp(token cross-entropy)")
    ax_ppl.set_title("Training and validation perplexity (all non-PAD tokens)")
    ax_ppl.grid(True, which="both", ls=":", alpha=0.45)
    ax_ppl.legend(fontsize=8)

    ax_acc.plot(h["validation16_iters"], h["validation16_exact_accuracy"], marker="o", ms=4,
                color="#557f80", lw=1.8)
    ax_acc.axvline(best_iter, color="#557f80", ls="--", lw=1.2)
    ax_acc.set_ylim(0, 105)
    ax_acc.set_xlabel("Training update")
    ax_acc.set_ylabel("Greedy exact accuracy (%)")
    ax_acc.set_title("16-bit validation accuracy (fixed 512 examples)")
    ax_acc.grid(True, ls=":", alpha=0.45)
    inset = ax_acc.inset_axes([0.42, 0.12, 0.54, 0.45])
    sel = h["validation16_iters"] >= 1000
    inset.plot(h["validation16_iters"][sel], h["validation16_exact_accuracy"][sel],
               marker="o", ms=3, color="#557f80", lw=1.4)
    inset.set_ylim(99.2, 100.1)
    inset.set_title("Updates 1,000-8,000", fontsize=8)
    inset.tick_params(labelsize=7)
    inset.grid(True, ls=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return h


def exhaustive_eval(model, device, bits):
    """Greedy exact accuracy on every operand pair at a given width."""
    pairs = list(product(range(2 ** bits), repeat=2))
    prompts, expected = zip(*(format_prompt(a, b, bits) for a, b in pairs))
    responses = generate_batch(model, list(prompts), bits + 2, device)
    wrong = []
    for (a, b), exp, resp in zip(pairs, expected, responses):
        predicted, exact, _, _ = score_response(resp, exp)
        if not exact:
            wrong.append({"a": a, "b": b, "expected_lsb": exp, "predicted_lsb": predicted})
    return {"n": len(pairs), "correct": len(pairs) - len(wrong), "wrong": wrong}


@torch.no_grad()
def loss_by_token_type(model, device, rows, batch=512):
    """Mean cross-entropy (nats) per width on prompt operand bits and on answer tokens."""
    out = {}
    plus = np.argmax(rows == STOI["+"], axis=1)
    for width in SCALES:
        sel = rows[plus == width]
        sums = {"prompt": 0.0, "answer": 0.0}
        counts = {"prompt": 0, "answer": 0}
        for start in range(0, len(sel), batch):
            chunk = torch.from_numpy(sel[start:start + batch]).long().to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            logits, _ = model(x, y)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                 reduction="none").view(y.shape).cpu().numpy()
            yc = y.cpu().numpy()
            pos = np.arange(1, yc.shape[1] + 1)[None, :]  # index of each target in the row
            eq_pos = 2 * width + 1
            prompt_mask = (pos <= eq_pos - 1) & (yc != STOI["+"])  # operand bits after the first
            answer_mask = (pos > eq_pos) & (yc != PAD)              # sum bits and <EOS>
            for name, mask in (("prompt", prompt_mask), ("answer", answer_mask)):
                sums[name] += float(ce[mask].sum())
                counts[name] += int(mask.sum())
        out[width] = {k: sums[k] / counts[k] for k in sums}
    return out


def plot_token_losses(losses, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(SCALES))
    width = 0.2
    series = [("best", "train"), ("best", "validation"), ("latest", "train"), ("latest", "validation")]
    for ax, kind, title in zip(axes, ("prompt", "answer"),
                               ("Prompt operand bits", "Answer bits and <EOS>")):
        for i, (ckpt, split) in enumerate(series):
            ppl = np.exp([losses[ckpt][split][w][kind] for w in SCALES])
            # Prompt bars start at perplexity 1, the value for a perfectly predicted token;
            # answer bars show the excess over 1 directly on their log axis.
            heights, bottom = (ppl - 1, 1) if kind == "prompt" else (ppl - 1, 0)
            ax.bar(x + (i - 1.5) * width, heights, width, bottom=bottom, color=COLORS[ckpt],
                   alpha=1.0 if split == "validation" else 0.45,
                   hatch="" if split == "validation" else "//", edgecolor="white",
                   label=f"{ckpt.capitalize()} - {split}")
        if kind == "prompt":
            ax.axhline(2.0, color="#444444", ls="--", lw=1.1, label="2 (uniform random bit)")
            ax.set_yscale("log")
            ax.set_ylim(1, 25)
            ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
            ax.set_ylabel("Perplexity (log scale)")
        else:
            # Answer perplexities sit just above 1 and can differ by orders of magnitude,
            # so plot the excess over 1 on a log axis and label ticks as perplexities.
            ax.set_yscale("log")
            ax.set_ylim(2e-6, 1.5)
            ticks = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
            ax.set_yticks(ticks, ["1.00001", "1.0001", "1.001", "1.01", "1.1", "2"])
            ax.set_ylabel("Perplexity (log scale of excess over 1)")
        ax.set_xticks(x, [f"{w}-bit" for w in SCALES])
        ax.set_title(title)
        ax.grid(axis="y", ls=":", alpha=0.45, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Perplexity by token type: best vs latest checkpoint, training vs validation rows")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", default="out_binary_addition_balanced_embd128_mps")
    parser.add_argument("--data", default="../prepare_data/data_binary_addition_multiscale.h5")
    parser.add_argument("--output-dir", default="balanced_absolute_run_analysis")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--samples-per-scale", type=int, default=300)
    parser.add_argument("--hard-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device(("mps" if torch.backends.mps.is_available() else
                           "cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    ckpt_dir, out_dir = resolve(args.checkpoint_dir), resolve(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    models, ckpts = {}, {}
    for name, fname in (("best", "ckpt.pt"), ("latest", "ckpt_latest.pt")):
        models[name], ckpts[name] = load_checkpoint(os.path.join(ckpt_dir, fname), device)
    iters = {k: int(c["iter_num"]) for k, c in ckpts.items()}

    history = plot_history(find_loss_file(ckpt_dir), iters["best"],
                           os.path.join(out_dir, "training_history.png"))

    runs, summary = [], {"checkpoints": {}}
    with h5py.File(resolve(args.data), "r") as f:
        train_rows, val_rows = np.asarray(f["z_train"][:]), np.asarray(f["z_validation"][:])
    token_losses = {}
    for name, model in models.items():
        label = f"{name.capitalize()} checkpoint (update {iters[name]:,})"
        print(f"Evaluating {label}")
        metrics, examples = evaluate_model(model, device, args.samples_per_scale, args.hard_samples, args.seed)
        save_csv(os.path.join(out_dir, f"{name}_metrics.csv"), metrics)
        save_csv(os.path.join(out_dir, f"{name}_examples.csv"), examples)
        runs.append({"label": label, "metrics": metrics})
        failures = [e for e in examples if not e["exact"]]
        exhaustive = {bits: exhaustive_eval(model, device, bits) for bits in (2, 4)}
        token_losses[name] = {"train": loss_by_token_type(model, device, train_rows),
                              "validation": loss_by_token_type(model, device, val_rows)}
        summary["checkpoints"][name] = {
            "iter_num": iters[name],
            "val16_exact_at_save": float(ckpts[name]["current_val_exact16"]),
            "seeded_eval": [m for m in metrics if m["split"] != "carry_run"],
            "seeded_failures": failures,
            "exhaustive": {str(k): v for k, v in exhaustive.items()},
            "token_losses": {s: {str(w): v for w, v in d.items()} for s, d in token_losses[name].items()},
        }
        attention_maps(model, device, os.path.join(out_dir, f"attention_{name}_16bit.png"),
                       scale=16, a=0x7FFF, b=1)

    plot_evaluation_comparison(runs, os.path.join(out_dir, "seeded_evaluation.png"))
    plot_carry_accuracy_comparison(runs, os.path.join(out_dir, "carry_run_accuracy.png"))
    plot_token_losses(token_losses, os.path.join(out_dir, "loss_by_token_type.png"))

    vi, vl = history["validation_iters"], history["validation_loss"]
    summary["history"] = {
        "validation16": dict(zip(map(int, history["validation16_iters"]),
                                 map(float, history["validation16_exact_accuracy"]))),
        "validation_loss": dict(zip(map(int, vi), map(float, vl))),
        "final_train_loss_ma50": float(np.mean(history["training_loss"][-50:])),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved figures and summary to {out_dir}")


if __name__ == "__main__":
    main()
