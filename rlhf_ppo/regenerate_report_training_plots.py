"""Regenerate the report's training-curve figures with log iteration axes and PPL."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
PPO_DIR = ROOT  # script now lives in rlhf_ppo/
IMAGES = ROOT / "report_training_plots"
IMAGES.mkdir(parents=True, exist_ok=True)
SCALES = (2, 4, 8, 16)


def read_rows(path):
    with path.open(newline="") as f:
        def parse(value):
            if not value:
                return float("nan")
            if value in ("True", "False"):
                return float(value == "True")
            return float(value)
        return [{k: parse(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def positive_rows(rows):
    return [r for r in rows if r.get("step", 0) > 0]


def style_steps(axes, label):
    for ax in np.asarray(axes).flat:
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.grid(True, which="both", ls=":", alpha=.55)


def sft_plot(folder, outfile, composite=False):
    rows = positive_rows(read_rows(folder / "sft_metrics.csv"))
    x = [r["step"] for r in rows]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    if composite:
        ax[0, 0].plot(x, [r["train_ce"] for r in rows], color="#2ca02c", lw=2)
        ax[0, 0].set_title("SFT objective (response CE + carry loss)")
        ax[0, 0].set_ylabel("Combined objective")
    else:
        ax[0, 0].plot(x, [math.exp(r["train_ce"]) for r in rows], color="#2ca02c", lw=2)
        ax[0, 0].set_title("SFT training perplexity")
        ax[0, 0].set_ylabel("Perplexity")
    for s in SCALES:
        ce_key = f"val_ce_s{s}"
        if ce_key in rows[0]:
            ax[0, 1].plot(x, [math.exp(r[ce_key]) for r in rows], marker="o", ms=3, label=f"{s}-bit")
        acc_key = f"eval_greedy_acc_s{s}"
        if acc_key in rows[0]:
            ax[0, 2].plot(x, [r[acc_key] for r in rows], marker="o", ms=3, label=f"{s}-bit")
        tok_key = f"val_tokacc_s{s}"
        if tok_key in rows[0]:
            ax[1, 2].plot(x, [r[tok_key] for r in rows], marker="o", ms=3, label=f"{s}-bit")
    ax[0, 1].set_title("Validation perplexity by scale")
    ax[0, 1].set_ylabel("Perplexity")
    ax[0, 1].legend()
    ax[0, 2].set_title("Greedy exact match on fixed evaluation set (%)")
    ax[0, 2].legend(fontsize=7)
    if "kl_base" in rows[0]:
        ax[1, 0].plot(x, [r["kl_base"] for r in rows], color="#d62728", lw=2)
    ax[1, 0].set_title("KL to pretrained model per response token")
    if "entropy" in rows[0]:
        ax[1, 1].plot(x, [r["entropy"] for r in rows], color="#1f77b4", lw=2)
    ax[1, 1].set_title("Policy entropy per response token")
    ax[1, 2].set_title("Teacher-forced validation token accuracy (%)")
    ax[1, 2].legend()
    style_steps(ax, "SFT step")
    fig.tight_layout()
    fig.savefig(IMAGES / outfile, dpi=200)
    plt.close(fig)


def ppo_plot(folder, outfile):
    rows = positive_rows(read_rows(folder / "ppo_metrics.csv"))
    x = [r["step"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(x, [r["reward"] for r in rows], color="#2ca02c", lw=2)
    ax[0, 0].axhline(2, color="gray", ls=":", label="maximum verifier score")
    ax[0, 0].set_title("Mean verifier score (rollouts)")
    ax[0, 0].legend()
    for s in SCALES:
        k = f"eval_greedy_acc_s{s}"
        selected = [r for r in rows if not math.isnan(r.get(k, float("nan")))]
        ax[0, 1].plot([r["step"] for r in selected], [r[k] for r in selected], marker="o", ms=3, label=f"{s}-bit")
    ax[0, 1].set_title("Greedy exact-match on fixed evaluation set (%)")
    ax[0, 1].legend(fontsize=7)
    ax[1, 0].plot(x, [r["kl_ref"] for r in rows], color="#d62728", lw=2)
    ax[1, 0].set_title("KL to frozen PPO reference per response token")
    ax[1, 1].plot(x, [r["entropy"] for r in rows], color="#1f77b4", lw=2)
    ax[1, 1].set_title("Policy entropy per response token")
    style_steps(ax, "PPO step")
    fig.tight_layout()
    fig.savefig(IMAGES / outfile, dpi=200)
    plt.close(fig)


def pipeline_plot(folder, outfile):
    sft = positive_rows(read_rows(folder / "sft_metrics.csv"))
    ppo = positive_rows(read_rows(folder / "ppo_metrics.csv"))
    if not sft:
        return
    boundary = max(r["step"] for r in sft)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, mode in zip(axes, ("greedy", "sample")):
        for scale in SCALES:
            key = f"eval_{mode}_acc_s{scale}"
            base = next((r[key] for r in sft if not math.isnan(r.get(key, float("nan")))), None)
            xs = [r["step"] for r in sft if not math.isnan(r.get(key, float("nan")))]
            ys = [r[key] for r in sft if not math.isnan(r.get(key, float("nan")))]
            p_rows = [r for r in ppo if not math.isnan(r.get(key, float("nan")))]
            xs += [boundary + r["step"] for r in p_rows]
            ys += [r[key] for r in p_rows]
            ax.plot(xs, ys, marker="o", ms=3, label=f"{scale}-bit")
            if base is not None:
                ax.scatter([.1], [base], marker="x", s=40, color=ax.lines[-1].get_color())
        ax.axvline(boundary, color="gray", ls=":")
        ax.set_title(f"{mode.capitalize()} exact match (%) across SFT and PPO")
        ax.set_xlabel("Training step (log scale; pretrained base shown left of step 1)")
        ax.set_xscale("log")
        ax.grid(True, which="both", ls=":", alpha=.55)
        ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / outfile, dpi=200)
    plt.close(fig)


def grpo_plot(folder):
    rows = positive_rows(read_rows(folder / "grpo_metrics.csv"))
    x = [r["step"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(x, [r["rollout_reward"] for r in rows])
    ax[0, 0].set_title("Mean verifier reward (GRPO rollouts)")
    eval_rows = [r for r in rows if not math.isnan(r.get("eval_greedy_acc_s16", float("nan")))]
    ax[0, 1].plot([r["step"] for r in eval_rows], [r["eval_greedy_acc_s16"] for r in eval_rows], marker="o")
    ax[0, 1].set_title("16-bit greedy exact accuracy (%)")
    ax[1, 0].plot(x, [r["kl_ref"] for r in rows], color="tab:red")
    ax[1, 0].axhline(.05, color="black", ls="--", label="actor freeze cap")
    ax[1, 0].set_title("Full-distribution KL to SFT reference")
    ax[1, 0].legend()
    ax[1, 1].plot(x, [r["group_reward_std"] for r in rows], color="tab:green")
    ax[1, 1].set_title("Within-prompt group reward spread")
    style_steps(ax, "GRPO update")
    fig.tight_layout()
    fig.savefig(IMAGES / "grpo-training-trajectory.png", dpi=200)
    plt.close(fig)


def main():
    sft_plot(PPO_DIR / "out_binary_addition_sft", "sft-d64.png")
    sft_plot(PPO_DIR / "out_binary_addition_sft_ppo", "sft-d64-combined.png", composite=True)
    sft_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps", "sft-d128.png", composite=True)
    sft_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps_klguard", "sft-klguard.png", composite=True)
    ppo_plot(PPO_DIR / "out_binary_addition_ppo", "ppo-d64.png")
    ppo_plot(PPO_DIR / "out_binary_addition_sft_ppo", "ppo-d64-combined.png")
    ppo_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps", "ppo-d128.png")
    ppo_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps_klguard", "ppo-klguard.png")
    pipeline_plot(PPO_DIR / "out_binary_addition_sft_ppo", "pipeline-d64.png")
    pipeline_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps", "pipeline-d128.png")
    pipeline_plot(PPO_DIR / "out_binary_addition_sft_ppo_embd128_mps_klguard", "pipeline-klguard.png")
    grpo_plot(PPO_DIR / "out_binary_addition_grpo_klguard")


if __name__ == "__main__":
    main()
