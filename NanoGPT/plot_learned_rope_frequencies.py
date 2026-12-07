"""Plot learned RoPE inverse frequencies against their fixed initialization.

Usage:
    python plot_learned_rope_frequencies.py \
        --checkpoint-dir out_binary_addition_rope_learnable_balanced_embd128_mps \
        --output-dir balanced_rope_learnable_run_analysis
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def load_freqs(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = ckpt["model_args"]
    sd = ckpt["model"]
    layers = []
    for layer in range(args["n_layer"]):
        key = f"transformer.h.{layer}.attn.rotary.log_inv_freq"
        layers.append(sd[key].exp().numpy())  # (n_head, head_dim // 2)
    return np.stack(layers), args, ckpt.get("iter_num")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    opts = parser.parse_args()

    ckpt_dir = Path(opts.checkpoint_dir)
    out_dir = Path(opts.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best, args, best_iter = load_freqs(ckpt_dir / "ckpt.pt")
    latest, _, latest_iter = load_freqs(ckpt_dir / "ckpt_latest.pt")
    head_dim = args["n_embd"] // args["n_head"]
    theta = args.get("rope_theta", 10000.0)
    init = 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)
    pairs = np.arange(len(init))

    n_layer, n_head = best.shape[:2]
    colors = ["#1f5f8b", "#c0392b", "#2e8b57", "#8e6c8a"]
    fig, axes = plt.subplots(2, n_layer, figsize=(4.2 * n_layer, 7.2), sharey=True)
    for row, (freqs, it, name) in enumerate(
        [(best, best_iter, "Best"), (latest, latest_iter, "Latest")]
    ):
        for layer in range(n_layer):
            ax = axes[row, layer]
            ax.plot(pairs, init, "k--", lw=1.2, label="Initial (fixed RoPE)")
            for h in range(n_head):
                ax.plot(pairs, freqs[layer, h], "o-", ms=3, lw=1.2,
                        color=colors[h % len(colors)], label=f"Head {h + 1}")
            ax.set_yscale("log")
            ax.set_title(f"{name} ({it:,}), layer {layer + 1}")
            ax.grid(True, which="both", ls=":", alpha=0.5)
            if row == 1:
                ax.set_xlabel("Rotation pair index i")
            if layer == 0:
                ax.set_ylabel(r"Inverse frequency $\omega_i$ (rad / position)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Learned RoPE frequencies per head vs. fixed initialization")
    fig.tight_layout()
    fig.savefig(out_dir / "learned_rope_frequencies.png", dpi=200)
    plt.close(fig)

    def stats(freqs):
        ratio = np.log10(freqs / init)  # (layer, head, pair)
        return {
            "max_abs_log10_change": float(np.abs(ratio).max()),
            "mean_abs_log10_change": float(np.abs(ratio).mean()),
            "per_layer_mean_abs_log10_change": np.abs(ratio).mean(axis=(1, 2)).tolist(),
            "fastest_omega": float(freqs.max()),
            "slowest_omega": float(freqs.min()),
            # pairs whose period (2*pi/omega) is shorter than the 52-token 16-bit sequence
            "pairs_with_period_below_52_tokens": int((2 * math.pi / freqs < 52).sum()),
        }

    summary = {
        "initial_pairs_with_period_below_52_tokens_per_head": int((2 * math.pi / init < 52).sum()),
        "best": {"iter_num": best_iter, **stats(best)},
        "latest": {"iter_num": latest_iter, **stats(latest)},
    }
    (out_dir / "learned_rope_frequencies.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
