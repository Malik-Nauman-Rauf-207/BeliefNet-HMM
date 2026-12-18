"""Best perplexity a d-mixture output head can reach on an HMM dataset.

A belief net predicts the next symbol as  q_t = b_t @ C : a mixture of
d_hat emission rows (C is d_hat x m, row-stochastic) weighted by a belief
b_t in the simplex. Any such model obeys the one-step bound

    perplexity >= unigram perplexity / d_hat            (the dash-dot line)

but the bound is only reachable when the process has a very special block
structure. This script estimates where the *achievable* floor actually is.

Method
------
1. Run the exact HMM forward filter (as in prepare_data/HM_Optimal_Loss.py)
   over the evaluation split and keep its next-symbol distributions p_t.
2. For each d_hat, fit  p_t ~= b_t @ C  by minimising the average
   KL(p_t || b_t C) over a shared C and a free b_t per position. This is
   rank-d_hat KL-NMF with simplex constraints (the PLSA EM algorithm).
   Because b_t is free, this is the best any d_hat-mixture head could do
   whatever computes its beliefs (Markov filter, MTD filter, transformer).
3. Report the resulting cross-entropy on the actual next tokens.

The fit is non-convex, so EM gives an estimate from *above* of the true
floor:  unigram/d_hat  <=  true floor  <=  reported floor.
Several restarts are run and the best kept.

Usage (from BeliefNet/mixture_floor):
    python mixture_floor.py --data ../../prepare_data/data_d64_m128_lamda0.9_example.h5
"""
import argparse
import ast
import csv
import json
import math
import time
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

TINY = 1e-300


# ---------------------------------------------------------------- oracle
def oracle_predictions(A, C, pi, z):
    """Exact forward filter. Returns p_t (N x m) and targets (N,) for
    predicting z[:, t+1] from z[:, :t+1], t = 0..T-2 (matches HM_Optimal_Loss.py)."""
    B, T = z.shape
    prior = pi.unsqueeze(0).expand(B, -1).clone()
    preds, targets = [], []
    for t in range(T - 1):
        post = C.t()[z[:, t]] * prior + 1e-15
        post = post / post.sum(-1, keepdim=True)
        prior = post @ A
        preds.append(prior @ C)
        targets.append(z[:, t + 1])
    P = torch.stack(preds, 1).reshape(-1, C.shape[1])
    y = torch.stack(targets, 1).reshape(-1)
    return P / P.sum(-1, keepdim=True), y


# ---------------------------------------------------------------- KL-NMF
def kl_rows(P, Cs):
    """KL(P_t || c_k) for every row t and component k  ->  (N, K)."""
    logP = torch.log(P.clamp_min(TINY))
    negent = (P * logP).sum(-1, keepdim=True)
    return negent - P @ torch.log(Cs.clamp_min(TINY)).t()


def kmeanspp_init(P, k, gen, smooth=0.05):
    m = P.shape[1]
    idx = [int(torch.randint(len(P), (1,), generator=gen))]
    cents = [(1 - smooth) * P[idx[0]] + smooth / m]
    dist = kl_rows(P, cents[0][None])[:, 0]
    for _ in range(1, k):
        w = dist.clamp_min(0)
        j = int(torch.multinomial(w / w.sum(), 1, generator=gen)) if w.sum() > 0 \
            else int(torch.randint(len(P), (1,), generator=gen))
        c = (1 - smooth) * P[j] + smooth / m
        cents.append(c)
        dist = torch.minimum(dist, kl_rows(P, c[None])[:, 0])
    return torch.stack(cents)


def cross_term(P, Bw, Cm):
    """mean_t  -sum_z p_t(z) log (b_t C)(z)   (KL up to the constant H(p_t))."""
    return float(-(P * torch.log((Bw @ Cm).clamp_min(TINY))).sum(-1).mean())


def em(P, Bw, Cm, iters, tol, fit_C=True, check_every=25):
    prev = math.inf
    for it in range(iters):
        R = P / (Bw @ Cm).clamp_min(TINY)
        newB = Bw * (R @ Cm.t())
        if fit_C:
            Cm = Cm * (Bw.t() @ R)
            Cm = Cm / Cm.sum(-1, keepdim=True).clamp_min(TINY)
        Bw = newB / newB.sum(-1, keepdim=True).clamp_min(TINY)
        if (it + 1) % check_every == 0:
            obj = cross_term(P, Bw, Cm)
            if prev - obj < tol * max(1.0, abs(obj)):
                break
            prev = obj
    return Bw, Cm, it + 1


def fit_floor(P_fit, k, restarts, iters, tol, gen, extra_inits=()):
    best = None
    inits = [("kmeans++", kmeanspp_init(P_fit, k, gen)) for _ in range(restarts)]
    inits += list(extra_inits)
    for name, C0 in inits:
        B0 = torch.full((len(P_fit), k), 1.0 / k, dtype=P_fit.dtype)
        Bw, Cm, n = em(P_fit, B0, C0.clone(), iters, tol)
        obj = cross_term(P_fit, Bw, Cm)
        if best is None or obj < best[0]:
            best = (obj, Cm, name, n)
    return best


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="HDF5 file with A, C, pi, z_<split>")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--dims", default="2,4,8,16,32,64,128,256")
    ap.add_argument("--fit-rows", type=int, default=20000,
                    help="oracle rows used to fit C (all rows are used for evaluation)")
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--eval-iters", type=int, default=500,
                    help="EM iterations refitting beliefs on all rows with C fixed")
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", default=None,
                    help="optional CSV with columns model,d,ppl to overlay trained models")
    ap.add_argument("--out", default=None, help="output folder (default results/<data stem>)")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(args.seed)
    data = Path(args.data)
    out = Path(args.out) if args.out else Path(__file__).parent / "results" / data.stem
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(data, "r") as f:
        A = torch.tensor(f["A"][:]); C = torch.tensor(f["C"][:]); pi = torch.tensor(f["pi"][:])
        z = torch.tensor(f[f"z_{args.split}"][:], dtype=torch.long)
        z_train = f["z_train"][:]
        params = f["params"][()] if "params" in f else b"{}"
    try:
        params = ast.literal_eval(params.decode() if isinstance(params, bytes) else str(params))
    except Exception:
        params = {}
    m = C.shape[1]
    # true number of distinct emission rows; for a lifted MTD file C has d^tau rows
    # but only params['d'] distinct ones, and the oracle is a d-mixture of them
    d_true = int(params.get("d", C.shape[0])) if isinstance(params, dict) else C.shape[0]

    # unigram marginal (training split, as a model would see it)
    p_uni = np.bincount(z_train.ravel(), minlength=m) / z_train.size
    H_uni = float(-(p_uni[p_uni > 0] * np.log(p_uni[p_uni > 0])).sum())
    uni_ppl = math.exp(H_uni)

    t0 = time.time()
    P, y = oracle_predictions(A, C, pi, z)
    oracle_ce = float(-torch.log(P[torch.arange(len(y)), y].clamp_min(TINY)).mean())
    oracle_ent = float(-(P * torch.log(P.clamp_min(TINY))).sum(-1).mean())
    print(f"{data.name}: true d={d_true}, m={m}, {len(y):,} predictions ({args.split})")
    print(f"unigram ppl {uni_ppl:.3f} | oracle ppl {math.exp(oracle_ce):.3f} "
          f"(expected {math.exp(oracle_ent):.3f}) | line binds below d = {uni_ppl / math.exp(oracle_ce):.1f}"
          f"  [{time.time() - t0:.1f}s]")

    fit_idx = torch.randperm(len(P), generator=gen)[: args.fit_rows]
    P_fit = P[fit_idx]
    rows = []
    for k in [int(s) for s in args.dims.split(",")]:
        t0 = time.time()
        line = uni_ppl / k
        if k >= d_true:
            # b_t = filter prior (summed over duplicate rows), C = true C reproduces the oracle exactly
            rows.append(dict(d=k, line_ppl=line, floor_ppl=math.exp(oracle_ce),
                             floor_expected_ppl=math.exp(oracle_ent), init="true C (exact)",
                             fit_iters=0, seconds=0.0))
            print(f"d_hat={k:4d}: line {line:8.3f} | floor {math.exp(oracle_ce):8.3f} (= oracle, d_hat >= true d)")
            continue
        _, Cm, init, n = fit_floor(P_fit, k, args.restarts, args.iters, args.tol, gen)
        # refit beliefs on every row with C fixed, then score real next tokens
        Bw = torch.full((len(P), k), 1.0 / k)
        Bw, _, _ = em(P, Bw, Cm, args.eval_iters, args.tol, fit_C=False)
        Q = Bw @ Cm
        ce = float(-torch.log(Q[torch.arange(len(y)), y].clamp_min(TINY)).mean())
        ce_exp = cross_term(P, Bw, Cm)  # = E[H(p_t)] + E[KL(p_t || q_t)]
        rows.append(dict(d=k, line_ppl=line, floor_ppl=math.exp(ce),
                         floor_expected_ppl=math.exp(ce_exp), init=init,
                         fit_iters=n, seconds=time.time() - t0))
        flag = "" if math.exp(ce_exp) >= line * (1 - 1e-6) else "  !! below the line: check"
        print(f"d_hat={k:4d}: line {line:8.3f} | floor {math.exp(ce):8.3f} "
              f"(expected {math.exp(ce_exp):.3f}) | gap x{math.exp(ce) / max(line, math.exp(oracle_ce)):.2f}"
              f" | {init}, {n} its, {time.time() - t0:.0f}s{flag}")

    summary = dict(data=str(data), params=params, split=args.split, true_d=d_true, m=m,
                   unigram_ppl=uni_ppl, oracle_ppl=math.exp(oracle_ce),
                   oracle_expected_ppl=math.exp(oracle_ent),
                   line_binds_below_d=uni_ppl / math.exp(oracle_ce),
                   settings=dict(fit_rows=args.fit_rows, restarts=args.restarts,
                                 iters=args.iters, eval_iters=args.eval_iters,
                                 tol=args.tol, seed=args.seed),
                   floors=rows)
    (out / "floor.json").write_text(json.dumps(summary, indent=2))
    with open(out / "floor.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # ------------------------------------------------------------ plot
    ds = [r["d"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(ds, [r["floor_ppl"] for r in rows], "o-", color="#1f5f8b", lw=2,
            label="achievable d-mixture floor (KL-NMF on oracle)")
    ax.plot(ds, [r["line_ppl"] for r in rows], "k-.", lw=1.4,
            label=f"one-step bound: unigram / d")
    ax.axhline(math.exp(oracle_ce), color="k", ls="--", lw=1,
               label=f"HMM forward filter (oracle) {math.exp(oracle_ce):.2f}")
    ax.axhline(uni_ppl, color="0.4", ls="--", lw=1, label=f"unigram marginal {uni_ppl:.2f}")
    ax.axhline(m, color="0.6", ls=":", lw=1, label=f"uniform guess {m}")
    ax.axvspan(d_true, max(ds) * 1.3, color="0.92", zorder=0)
    if args.points:
        with open(args.points) as fh:
            pts = {}
            for r in csv.DictReader(fh):
                pts.setdefault(r["model"], []).append((float(r["d"]), float(r["ppl"])))
        for name, xy in pts.items():
            xy.sort()
            ax.plot(*zip(*xy), "s-", ms=4, lw=1, label=name)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlim(min(ds) / 1.3, max(ds) * 1.3)
    ax.set_xlabel("candidate state dimension $\\hat d$")
    ax.set_ylabel(f"validation perplexity ({args.split})")
    ax.set_title(f"Best perplexity of a $\\hat d$-mixture head\n{data.name}")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "floor.png", dpi=200)
    print(f"saved {out / 'floor.json'}, floor.csv, floor.png")


if __name__ == "__main__":
    main()
