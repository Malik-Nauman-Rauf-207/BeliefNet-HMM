"""Train one model at one d_hat on the panel-1 HMM and record its best
validation perplexity (scored on all 400 x 255 validation predictions, the
same positions the oracle is scored on).

Examples (run from BeliefNet/mixture_floor/panel1):
    python train_panel1.py --model beliefnet --d 16
    python train_panel1.py --model nanogpt --d 16 --layers 1 --heads 1

Each run appends one line to results/runs.jsonl.
"""
import argparse
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from models import BeliefNet, BeliefNetMTD, baum_welch, make_nanogpt

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["beliefnet", "nanogpt"], required=True)
    ap.add_argument("--d", type=int, required=True, help="d_hat: belief states, or n_embd")
    ap.add_argument("--data", default=str(HERE / "data" / "data_panel1_d64_m128.h5"))
    ap.add_argument("--order", type=int, default=1, help="BeliefNet order tau (MTD lags)")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--init", choices=["random", "baumwelch"], default="random",
                    help="BeliefNet init: random logits, or a Baum-Welch (EM) fit")
    ap.add_argument("--bw-iters", type=int, default=60)
    ap.add_argument("--bw-seqs", type=int, default=1000, help="training sequences used by Baum-Welch")
    ap.add_argument("--init-std", type=float, default=1.0, help="BeliefNet logit init scale")
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--label", default=None, help="legend name (default from model)")
    ap.add_argument("--results", default=str(HERE / "results" / "runs.jsonl"))
    args = ap.parse_args()

    bn = args.model == "beliefnet"
    iters = args.iters or (3000 if bn else 4000)
    lr = args.lr or (0.05 if bn else 1e-3)
    batch = args.batch or (32 if bn else 16)
    label = args.label or (f"Belief net (order {args.order}{', Baum-Welch init' if args.init == 'baumwelch' else ''})" if bn else
                           f"nanoGPT RoPE ({args.layers} layer{'s' * (args.layers > 1)}, "
                           f"{args.heads} head{'s' * (args.heads > 1)})")

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    with h5py.File(args.data, "r") as f:
        z_train = torch.tensor(f["z_train"][:], dtype=torch.long)
        z_val = torch.tensor(f["z_validation"][:], dtype=torch.long)
        m = f["C"].shape[1]
    dev = torch.device(args.device)
    z_val = z_val.to(dev)

    if bn:
        model = (BeliefNet(args.d, m, init_std=args.init_std) if args.order == 1 else
                 BeliefNetMTD(args.d, m, args.order, init_std=args.init_std)).to(dev)
        if args.init == "baumwelch":
            t_bw = time.time()
            A0, C0, pi0 = baum_welch(z_train[:args.bw_seqs], args.d, m, iters=args.bw_iters, seed=args.seed)
            print(f"  Baum-Welch done in {time.time() - t_bw:.0f}s")
            with torch.no_grad():
                logA = torch.log(A0.clamp_min(1e-12)).to(dev)
                model.A_logit.copy_(logA if args.order == 1 else logA.expand(args.order, -1, -1))
                model.C_logit.copy_(torch.log(C0.clamp_min(1e-12)).to(dev))
                model.pi_logit.copy_(torch.log(pi0.clamp_min(1e-12)).to(dev))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        step_loss = model.loss

        @torch.no_grad()
        def val_ce():
            return float(model.loss(z_val))
    else:
        model = make_nanogpt(args.d, m, args.layers, args.heads, block_size=z_train.shape[1]).to(dev)
        opt = model.configure_optimizers(0.1, lr, (0.9, 0.99), args.device)

        def step_loss(zb):
            _, loss = model(zb[:, :-1], zb[:, 1:])
            return loss

        @torch.no_grad()
        def val_ce():
            model.eval()
            tot = 0.0
            for i in range(0, len(z_val), 100):
                zb = z_val[i:i + 100]
                logits, _ = model(zb[:, :-1], zb[:, 1:])
                tot += float(F.cross_entropy(logits.reshape(-1, m), zb[:, 1:].reshape(-1),
                                             reduction="sum"))
            model.train()
            return tot / (z_val.shape[0] * (z_val.shape[1] - 1))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{label} d_hat={args.d}: {n_params:,} params, {iters} iters, lr {lr}, batch {batch}")
    min_lr = lr / 10
    history, best = [], (math.inf, 0)
    t0 = time.time()
    for it in range(iters + 1):
        if it % args.eval_interval == 0 or it == iters:
            ce = val_ce()
            history.append((it, ce))
            if ce < best[0]:
                best = (ce, it)
            print(f"  it {it:5d}  val ppl {math.exp(ce):8.3f}  (best {math.exp(best[0]):.3f})"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
        if it == iters:
            break
        cur = min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * it / iters))  # cosine
        for g in opt.param_groups:
            g["lr"] = cur
        zb = z_train[torch.randint(len(z_train), (batch,))].to(dev)
        loss = step_loss(zb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    rec = dict(label=label, model=args.model, d=args.d, order=args.order, layers=args.layers, heads=args.heads,
               best_val_ppl=math.exp(best[0]), best_iter=best[1],
               final_val_ppl=math.exp(history[-1][1]), iters=iters, lr=lr, batch=batch,
               init=args.init, init_std=args.init_std, seed=args.seed, params=n_params,
               seconds=round(time.time() - t0, 1), data=Path(args.data).name,
               history=[(i, math.exp(c)) for i, c in history])
    out = Path(args.results); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"best val ppl {rec['best_val_ppl']:.3f} at iter {best[1]}  -> {out}")


if __name__ == "__main__":
    main()
