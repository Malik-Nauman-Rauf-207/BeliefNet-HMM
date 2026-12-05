"""Compare the balanced re-runs after analyze_balanced_absolute_run.py has been run on each.

Run from NanoGPT/:
    python compare_balanced_reruns.py

Reads each run's loss trajectory and the analysis folders, and writes to
balanced_rerun_comparison/:
  history_comparison.png     validation perplexity and 16-bit validation accuracy per run
  width_accuracy.png         greedy exact accuracy by width and prompt set, best and latest checkpoints
  answer_bit_accuracy_8bit.png  per-answer-bit accuracy on the seeded 8-bit prompts
"""

import csv
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS = (
    ("Absolute positions", "out_binary_addition_balanced_embd128_mps",
     "balanced_absolute_run_analysis", "#557f80"),
    ("Fixed-frequency RoPE", "out_binary_addition_rope_fixed_balanced_embd128_mps",
     "balanced_rope_fixed_run_analysis", "#c39a70"),
    ("Learnable-frequency RoPE", "out_binary_addition_rope_learnable_balanced_embd128_mps",
     "balanced_rope_learnable_run_analysis", "#8195b0"),
)
SETS = [(2, "random"), (4, "random"), (8, "random"), (8, "long_carry"), (16, "random"), (16, "long_carry")]


def available_runs():
    out = []
    for label, run_dir, analysis_dir, color in RUNS:
        run_path, analysis_path = os.path.join(SCRIPT_DIR, run_dir), os.path.join(SCRIPT_DIR, analysis_dir)
        if os.path.isdir(run_path) and os.path.isdir(analysis_path):
            out.append((label, run_path, analysis_path, color))
    return out


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plot_history(runs, output_path):
    fig, (ax_ppl, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, run_path, _, color in runs:
        with h5py.File(os.path.join(run_path, "loss_trajectory_d128_lamda_1.0.h5"), "r") as f:
            vx, vl = f["validation_iters"][:], f["validation_loss"][:]
            ax_, aa = f["validation16_iters"][:], f["validation16_exact_accuracy"][:]
        keep = vx > 0
        ax_ppl.plot(vx[keep], np.exp(vl[keep]), marker="o", ms=4, lw=1.8, color=color, label=label)
        ax_acc.plot(ax_, aa, marker="o", ms=4, lw=1.8, color=color, label=label)
    ax_ppl.set_xlabel("Training update")
    ax_ppl.set_ylabel("Validation perplexity (all non-PAD tokens)")
    ax_ppl.set_title("Validation perplexity")
    ax_acc.set_xlabel("Training update")
    ax_acc.set_ylabel("Greedy exact accuracy (%)")
    ax_acc.set_ylim(0, 105)
    ax_acc.set_title("16-bit validation accuracy (fixed 512 examples)")
    for ax in (ax_ppl, ax_acc):
        ax.grid(True, ls=":", alpha=0.45)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_width_accuracy(runs, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    x = np.arange(len(SETS))
    width = 0.78 / len(runs)
    for ax, ckpt in zip(axes, ("best", "latest")):
        for i, (label, _, analysis_path, color) in enumerate(runs):
            rows = read_csv(os.path.join(analysis_path, f"{ckpt}_metrics.csv"))
            vals = []
            for scale, split in SETS:
                row = next(r for r in rows if int(r["scale"]) == scale and r["split"] == split)
                vals.append(float(row["exact_accuracy_pct"]))
            bars = ax.bar(x + (i - (len(runs) - 1) / 2) * width, vals, width, color=color, label=label)
            for bar, v in zip(bars, vals):
                if v < 99.5:
                    ax.annotate(f"{v:.1f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3),
                                textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x, [f"{s}-bit\n{'random' if sp == 'random' else 'long carry'}" for s, sp in SETS], fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_title(f"{ckpt.capitalize()} checkpoint")
        ax.grid(axis="y", ls=":", alpha=0.45)
    axes[0].set_ylabel("Greedy exact accuracy (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Seeded evaluation (seed 42): exact accuracy by width and prompt set")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_answer_bits(runs, output_path):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    positions = np.arange(9)
    series = [(label, analysis_path, color, ckpt)
              for label, _, analysis_path, color in runs for ckpt in ("best", "latest")]
    width = 0.8 / len(series)
    for i, (label, analysis_path, color, ckpt) in enumerate(series):
        rows = [r for r in read_csv(os.path.join(analysis_path, f"{ckpt}_examples.csv")) if r["scale"] == "8"]
        acc = [100 * np.mean([len(r["predicted_lsb"]) > j and r["predicted_lsb"][j] == r["expected_lsb"][j]
                              for r in rows]) for j in positions]
        ax.bar(positions + (i - (len(series) - 1) / 2) * width, acc, width, color=color,
               alpha=1.0 if ckpt == "latest" else 0.5, hatch="//" if ckpt == "best" else "",
               edgecolor="white", label=f"{label} - {ckpt}")
    ax.axhline(50, color="#444444", ls="--", lw=1.1, label="50% (chance for a bit)")
    ax.set_xticks(positions, [f"bit {j}" for j in positions])
    ax.set_xlabel("Answer position (least significant bit first; bit 8 is the final carry)")
    ax.set_ylabel("Accuracy on 400 seeded 8-bit prompts (%)")
    ax.set_ylim(0, 105)
    ax.set_title("8-bit answers: accuracy at each output bit")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main():
    runs = available_runs()
    out_dir = os.path.join(SCRIPT_DIR, "balanced_rerun_comparison")
    os.makedirs(out_dir, exist_ok=True)
    plot_history(runs, os.path.join(out_dir, "history_comparison.png"))
    plot_width_accuracy(runs, os.path.join(out_dir, "width_accuracy.png"))
    plot_answer_bits(runs, os.path.join(out_dir, "answer_bit_accuracy_8bit.png"))
    print(f"Compared {[r[0] for r in runs]}; figures in {out_dir}")


if __name__ == "__main__":
    main()
