"""Compare absolute and fixed-RoPE balanced binary-addition checkpoints."""

import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from model import GPT, GPTConfig
from visualize_pretrain import (
    attention_maps,
    evaluate_model,
    plot_carry_accuracy_comparison,
    plot_evaluation_comparison,
    find_loss_file,
    load_loss_history,
    plot_loss,
    save_csv,
)
from visualize_balanced_pretraining import plot_sampling


RUNS = (
    ("Absolute positions", "out_binary_addition_balanced_embd128_mps", "#557f80"),
    ("Fixed-frequency RoPE", "out_binary_addition_rope_fixed_balanced_embd128_mps", "#c39a70"),
    ("Learnable-frequency RoPE", "out_binary_addition_rope_learnable_balanced_embd128_mps", "#8195b0"),
)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**checkpoint["model_args"]))
    state = dict(checkpoint["model"])
    for key in list(state):
        if key.startswith("_orig_mod."):
            state[key[len("_orig_mod."):]] = state.pop(key)
    model.load_state_dict(state)
    return model.to(device).eval(), checkpoint


def plot_checkpoint_comparison(items, output_path):
    labels = ["Best checkpoint", "Latest checkpoint"]
    x = np.arange(len(labels))
    width = 0.32
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for run_index, (run_label, checkpoints, color) in enumerate(items):
        scores, annotations = [], []
        for checkpoint in checkpoints:
            score = checkpoint.get("current_val_exact16")
            scores.append(float(score) if score is not None else np.nan)
            annotations.append(f"{float(score):.2f}%\n(step {checkpoint['iter_num']})" if score is not None else "")
        bars = ax.bar(x + (run_index - 0.5) * width, scores, width, label=run_label, color=color)
        for bar, annotation in zip(bars, annotations):
            if annotation:
                ax.annotate(annotation, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Greedy exact accuracy (%)")
    ax.set_title("Balanced runs: scores on the same 512-example 16-bit validation set")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_learnable_frequencies(model, output_path):
    n_layers = len(model.transformer.h)
    n_heads = model.config.n_head
    head_dim = model.config.n_embd // n_heads
    pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)
    reference = (1.0 / (10000.0 ** (pair_index / head_dim))).numpy()
    colors = ("#557f80", "#c39a70", "#8195b0", "#9d826f")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    for layer_index, ax in enumerate(axes.flat):
        frequencies = model.transformer.h[layer_index].attn.rotary.log_inv_freq.exp().detach().cpu().numpy()
        for head_index in range(n_heads):
            relative_change = 100.0 * (frequencies[head_index] / reference - 1.0)
            ax.plot(np.arange(len(reference)), relative_change, marker="o", ms=2.5,
                    lw=1.4, color=colors[head_index], label=f"Head {head_index + 1}")
        ax.axhline(0.0, color="#555555", ls="--", lw=1.2, label="Initialization")
        ax.set_title(f"Layer {layer_index + 1}")
        ax.grid(True, which="both", ls=":", alpha=.4)
    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency pair index")
    for ax in axes[:, 0]:
        ax.set_ylabel("Change from initialization (%)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Learned RoPE inverse-frequency change from initialization")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="balanced_pretraining_comparison")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--samples-per-scale", type=int, default=300)
    parser.add_argument("--hard-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else
                              "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(SCRIPT_DIR, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    comparison_runs = []
    checkpoint_comparison = []
    for run_label, run_dir_name, color in RUNS:
        run_dir = os.path.join(SCRIPT_DIR, run_dir_name)
        best_model, best_checkpoint = load_checkpoint(os.path.join(run_dir, "ckpt.pt"), device)
        _, latest_checkpoint = load_checkpoint(os.path.join(run_dir, "ckpt_latest.pt"), torch.device("cpu"))
        checkpoint_comparison.append((run_label, [best_checkpoint, latest_checkpoint], color))
        print(f"Evaluating {run_label}: best checkpoint step {best_checkpoint['iter_num']} on {device}")
        metrics, examples = evaluate_model(best_model, device, args.samples_per_scale,
                                           args.hard_samples, args.seed)
        save_csv(os.path.join(output_dir, f"{run_dir_name}_metrics.csv"), metrics)
        save_csv(os.path.join(output_dir, f"{run_dir_name}_examples.csv"), examples)
        run = {"label": run_label, "metrics": metrics}
        comparison_runs.append(run)
        if "Absolute" in run_label:
            attention_filename = "balanced_attention_absolute_16bit.png"
        elif "Fixed" in run_label:
            attention_filename = "balanced_attention_fixed_rope_16bit.png"
        else:
            attention_filename = "balanced_attention_learnable_rope_16bit.png"
        attention_maps(best_model, device, os.path.join(output_dir, attention_filename),
                       scale=16, a=0x7FFF, b=1)
        if "Learnable" in run_label:
            plot_learnable_frequencies(best_model,
                                       os.path.join(output_dir, "balanced_learnable_rope_frequencies.png"))
            trajectory_path = find_loss_file(run_dir)
            history = load_loss_history(trajectory_path)
            plot_loss(history, "Learnable-frequency RoPE",
                      os.path.join(output_dir, "balanced_learnable_rope_perplexity.png"))
        print(f"  wrote {len(metrics)} metric rows and {len(examples)} generated examples")
        del best_model

    plot_checkpoint_comparison(checkpoint_comparison,
                               os.path.join(output_dir, "balanced_checkpoint_comparison.png"))
    plot_evaluation_comparison(comparison_runs,
                               os.path.join(output_dir, "balanced_random_and_carry_comparison.png"))
    plot_carry_accuracy_comparison(comparison_runs,
                                   os.path.join(output_dir, "balanced_carry_run_comparison.png"))
    plot_sampling(checkpoint_comparison[0][1][0]["config"],
                  os.path.join(output_dir, "balanced_sampling_mix.png"))
    print(f"Saved comparison figures and metrics to {output_dir}")


if __name__ == "__main__":
    main()
