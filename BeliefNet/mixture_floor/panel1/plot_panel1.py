"""Draw panel 1: best validation perplexity vs candidate state dimension.

Reads results/runs.jsonl (from train_panel1.py) and results/floor/floor.json
(from ../mixture_floor.py). For each (model, d_hat) the best run is shown.

Run from BeliefNet/mixture_floor/panel1:  python plot_panel1.py
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
res = HERE / "results"
floor = json.loads((res / "floor" / "floor.json").read_text())

best = defaultdict(dict)
runs_file = res / "runs.jsonl"
if runs_file.exists():
    for line in runs_file.read_text().splitlines():
        r = json.loads(line)
        cur = best[r["label"]].get(r["d"])
        if cur is None or r["best_val_ppl"] < cur:
            best[r["label"]][r["d"]] = r["best_val_ppl"]

uni, orc, m, d_true = floor["unigram_ppl"], floor["oracle_ppl"], floor["m"], floor["true_d"]
dims = [r["d"] for r in floor["floors"] if r["d"] >= 8]
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axvspan(d_true, max(dims) * 1.25, color="0.92", zorder=0)
ax.axhline(m, color="0.5", ls=":", lw=1)
ax.text(dims[0] / 1.2, m * 1.04, f"uniform random guess {m:.2f}", fontsize=8, color="0.4")
ax.axhline(uni, color="k", ls="--", lw=1.2)
ax.text(dims[0] / 1.2, uni * 1.05, f"unigram marginal {uni:.2f}", fontsize=8)
ax.axhline(orc, color="k", ls="--", lw=1.2)
ax.text(dims[0] / 1.2, orc * 1.04, f"HMM forward filter (oracle) {orc:.2f}", fontsize=8)

# one-step bound, drawn only where it is above the oracle (where it binds)
d_bind = uni / orc
xs = [x for x in [2 ** (k / 8) for k in range(8, 72)] if x <= d_bind and x >= dims[0]] + [d_bind]
ax.plot(xs, [uni / x for x in xs], "k-.", lw=1.4,
        label=f"mixture-head floor: unigram / d (binds below d = {d_bind:.0f})")
fl = [r for r in floor["floors"] if r["d"] >= 8]
ax.plot([r["d"] for r in fl], [r["floor_ppl"] for r in fl], ":", color="#1f5f8b", lw=2,
        marker="D", ms=4, label="achievable d-mixture floor (KL-NMF on oracle)")

for label in sorted(best):
    pts = sorted(best[label].items())
    ax.plot(*zip(*pts), "o-", ms=5, lw=1.6, label=label)

ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlim(dims[0] / 1.25, max(dims) * 1.25)
ax.set_xlabel("candidate state dimension")
ax.set_ylabel("best validation perplexity (effective symbols)")
ax.set_title("Best validation perplexity vs. candidate state dimension")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(res / "panel1.png", dpi=200)
print(f"saved {res / 'panel1.png'}")
for label in sorted(best):
    print(label, {d: round(p, 3) for d, p in sorted(best[label].items())})
