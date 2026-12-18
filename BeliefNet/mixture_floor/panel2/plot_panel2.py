"""Draw panel 2: best validation perplexity vs candidate state dimension on
the hidden order-2 MTD process.

Reads results/runs.jsonl (train runs) and results/floor/floor.json
(../mixture_floor.py). For each (model, d_hat) the best run is shown.

Run from BeliefNet/mixture_floor/panel2:  python plot_panel2.py
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
res = HERE / "results"
floor = json.loads((res / "floor" / "floor.json").read_text())
p = floor["params"]
d_true, tau = p["d"], p["tau"]

best = defaultdict(dict)
runs_file = res / "runs.jsonl"
if runs_file.exists():
    for line in runs_file.read_text().splitlines():
        r = json.loads(line)
        cur = best[r["label"]].get(r["d"])
        if cur is None or r["best_val_ppl"] < cur:
            best[r["label"]][r["d"]] = r["best_val_ppl"]

uni, orc, m = floor["unigram_ppl"], floor["oracle_ppl"], floor["m"]
dims = [r["d"] for r in floor["floors"]]
lo, hi = min(dims) / 1.3, max(dims) * 1.3
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axvspan(d_true, hi, color="0.92", zorder=0)
ax.axhline(m, color="0.5", ls=":", lw=1)
ax.text(lo * 1.05, m * 1.04, f"uniform random guess {m:.2f}", fontsize=8, color="0.4")
ax.axhline(uni, color="k", ls="--", lw=1.2)
ax.text(lo * 1.05, uni * 1.04, f"unigram marginal {uni:.2f}", fontsize=8)
ax.axhline(orc, color="k", ls="--", lw=1.2)
ax.text(lo * 1.05, orc * 1.03, f"exact order-{tau} MTD filter (oracle) {orc:.2f}", fontsize=8)
ax.axvline(d_true ** tau, color="0.55", ls="--", lw=1,
           label=f"equivalent Markovian dimension $d^\\tau$ = {d_true ** tau}")

d_bind = uni / orc
xs = [x for x in [2 ** (k / 8) for k in range(0, 72)] if min(dims) <= x <= d_bind] + [d_bind]
ax.plot(xs, [uni / x for x in xs], "k-.", lw=1.4,
        label=f"mixture-head floor: unigram / d (binds below d = {d_bind:.0f})")
fl = [r for r in floor["floors"] if r["d"] < d_true]
ax.plot([r["d"] for r in fl] + [d_true], [r["floor_ppl"] for r in fl] + [orc], ":",
        color="#1f5f8b", lw=2, marker="D", ms=4, label="achievable d-mixture floor (KL-NMF on oracle)")

order = sorted(best, key=lambda s: (not s.startswith("Belief"), s))
for label in order:
    pts = sorted(best[label].items())
    ax.plot(*zip(*pts), "o-", ms=5, lw=1.6, label=label)

ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_xlabel("candidate state dimension")
ax.set_ylabel("best validation perplexity (effective symbols)")
ax.set_title("Best validation perplexity vs. candidate state dimension")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(res / "panel2.png", dpi=200)
print(f"saved {res / 'panel2.png'}")
for label in order:
    print(label, {d: round(v, 3) for d, v in sorted(best[label].items())})
