"""Generate the panel-2 dataset: a hidden order-2 MTD process.

d = 8 hidden states, tau = 2 lags, m = 128 symbols (8 used).
    P(x_{t+1} | past) = 0.5 * A_1[x_t] + 0.5 * A_2[x_{t-1}]
with A_1, A_2 random permutations, and state i emitting its own symbol
w.p. 0.99 and the next state's symbol w.p. 0.01. The equal lag weights make
x_{t-1} genuinely uncertain given x_t, so a Markov (tau = 1) model needs the
full d^tau = 64 pair-states. (A first version with weights 0.8 / 0.2 matched
the summary numbers but let tau = 1 reach the oracle at d = 8.)

These settings reproduce the professor's panel 2: unigram perplexity 8.00
and exact order-2 MTD filter (oracle) perplexity 1.80.

The file stores the lifted 64-state HMM as A, C, pi, so the exact forward
filter on it is the oracle and every panel-1 tool works unchanged. The MTD
parameters themselves are stored as mtd_A (tau, d, d), mtd_lam, mtd_C.

Run from BeliefNet/mixture_floor/panel2:
    python generate_panel2_data.py
"""
from pathlib import Path

import h5py as h5
import numpy as np

from mtd import lift, make_mtd_structured, oracle_ppl, sample, unigram_ppl

params = dict(d=8, tau=2, m=128, lam1=0.5, eps=0.01, eta=0.0, matrix_seed=2,
              data_seed=4234, n_train=4000, n_validation=400, n_test=400, L=256)

A, lam, C = make_mtd_structured(params["d"], params["m"], params["lam1"], params["eps"],
                                params["eta"], params["matrix_seed"], tau=params["tau"])
A_L, C_L, pi_L = lift(A, lam, C)
n = params["n_train"] + params["n_validation"] + params["n_test"]
s, z = sample(A_L, C_L, pi_L, n, params["L"], np.random.default_rng(params["data_seed"]))
x = s % params["d"]

a, b = params["n_train"], params["n_train"] + params["n_validation"]
out = Path(__file__).parent / "data" / "data_panel2_mtd_d8_tau2_m128.h5"
out.parent.mkdir(exist_ok=True)
with h5.File(out, "w") as hf:
    for name, arr in [("x", x), ("s", s), ("z", z)]:
        hf.create_dataset(f"{name}_full", data=arr)
        hf.create_dataset(f"{name}_train", data=arr[:a])
        hf.create_dataset(f"{name}_validation", data=arr[a:b])
        hf.create_dataset(f"{name}_test", data=arr[b:])
    hf.create_dataset("A", data=A_L)
    hf.create_dataset("C", data=C_L)
    hf.create_dataset("pi", data=pi_L)
    hf.create_dataset("mtd_A", data=A)
    hf.create_dataset("mtd_lam", data=lam)
    hf.create_dataset("mtd_C", data=C)
    hf.create_dataset("params", data=str(params))
print(f"wrote {out}")
print(f"unigram ppl {unigram_ppl(z[:a], params['m']):.3f} | "
      f"oracle ppl (validation) {oracle_ppl(A_L, C_L, pi_L, z[a:b]):.3f}")
