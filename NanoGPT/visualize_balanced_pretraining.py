"""Create figures from the balanced absolute-position pretraining checkpoints."""

import argparse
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
from visualize_pretrain import attention_maps


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**checkpoint["model_args"]))
    state = dict(checkpoint["model"])
    for key in list(state):
        if key.startswith("_orig_mod."):
            state[key[len("_orig_mod."):]] = state.pop(key)
    model.load_state_dict(state)
    return model.to(device).eval(), checkpoint


def plot_sampling(config, output_path):
    widths = (2, 4, 8, 16)
    probabilities = [config[f"train_prob_{width}bit"] * 100 for width in widths]
    colors = ("#9bb9c5", "#8eaaa1", "#c7ab83", "#6f8f93")
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    bars = ax.bar([f"{width}-bit" for width in widths], probabilities, color=colors, width=0.62)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Share of sampled training rows (%)")
    ax.set_title("Balanced pretraining: configured sampling mix")
    ax.grid(axis="y", ls=":", alpha=0.4)
    for bar, value in zip(bars, probabilities):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.0f}%", ha="center")
    ax.text(0.02, 0.95,
            f"16-bit rows: {config['train_prob_16bit'] * 100:.0f}% sampled; "
            f"{config['hard_carry_fraction_16'] * 100:.0f}% of those are long-carry",
            transform=ax.transAxes, va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_checkpoint_accuracy(checkpoints, output_path):
    # Plot only accuracy values explicitly stored in these checkpoint files.
    rows = []
    for label, checkpoint in checkpoints:
        score = checkpoint.get("current_val_exact16")
        if score is not None:
            rows.append((int(checkpoint["iter_num"]), float(score), label))
    rows.sort()
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    if rows:
        ax.scatter([row[0] for row in rows], [row[1] for row in rows],
                   s=85, color="#557f80", edgecolor="white", linewidth=0.8, zorder=3)
        for step, score, label in rows:
            ax.annotate(f"{score:.0f}% ({label})", (step, score), xytext=(0, -20),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xlim(0, max(row[0] for row in rows) * 1.12)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Training update")
    ax.set_ylabel("Greedy exact accuracy (%)")
    ax.set_title("Recorded 16-bit validation scores (512 fixed examples)")
    ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default="out_binary_addition_balanced_embd128_mps")
    parser.add_argument("--output-dir", default="balanced_pretraining_visualizations")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir
    if not os.path.isabs(checkpoint_dir):
        checkpoint_dir = os.path.join(SCRIPT_DIR, checkpoint_dir)
    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(SCRIPT_DIR, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else
                              "cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    best_model, best_checkpoint = load_checkpoint(os.path.join(checkpoint_dir, "ckpt.pt"), device)
    latest_path = os.path.join(checkpoint_dir, "ckpt_latest.pt")
    checkpoints = [("best", best_checkpoint)]
    if os.path.exists(latest_path):
        _, latest_checkpoint = load_checkpoint(latest_path, torch.device("cpu"))
        checkpoints.append(("latest", latest_checkpoint))

    plot_sampling(best_checkpoint["config"], os.path.join(output_dir, "balanced_sampling_mix.png"))
    plot_checkpoint_accuracy(checkpoints, os.path.join(output_dir, "balanced_validation_accuracy.png"))
    attention_maps(best_model, device, os.path.join(output_dir, "balanced_attention_16bit.png"),
                   scale=16, a=0x7FFF, b=1)
    print(f"Saved balanced-run figures to {output_dir}")


if __name__ == "__main__":
    main()
