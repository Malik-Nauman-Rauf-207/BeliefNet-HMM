"""Generate the HMM dataset for panel 1 (d = 64 hidden states, m = 128 symbols).

Settings were chosen by grid search so the summary statistics match the
professor's panel 1: unigram perplexity 67.5 and forward-filter (oracle)
perplexity 2.24. Uses the repo's own generator in prepare_data/.

Run from BeliefNet/mixture_floor/panel1:
    python generate_panel1_data.py
"""
import sys
from pathlib import Path

import h5py as h5

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "prepare_data"))
from generate_data_utils import generate_base_matricies, data_from_matricies  # noqa: E402

params = dict(d=64, m=128, lamda=0.97, matrix_seed=34534, Atemp=0.01, Ctemp=0.0075,
              min_sparsity_factor=32, data_seed=4234,
              n_train=4000, n_validation=400, n_test=400, L=256)

out = Path(__file__).parent / "data" / "data_panel1_d64_m128.h5"
out.parent.mkdir(exist_ok=True)

A, C, pi = generate_base_matricies(d=params["d"], m=params["m"], lamda=params["lamda"],
                                   seed=params["matrix_seed"], Atemp=params["Atemp"],
                                   Ctemp=params["Ctemp"],
                                   min_sparsity_factor=params["min_sparsity_factor"])
x, z = data_from_matricies(A, C, pi, n_train=params["n_train"],
                           n_validation=params["n_validation"], n_test=params["n_test"],
                           L=params["L"], data_seed=params["data_seed"])
a, b = params["n_train"], params["n_train"] + params["n_validation"]
with h5.File(out, "w") as hf:
    for name, arr in [("x", x), ("z", z)]:
        hf.create_dataset(f"{name}_full", data=arr)
        hf.create_dataset(f"{name}_train", data=arr[:a])
        hf.create_dataset(f"{name}_validation", data=arr[a:b])
        hf.create_dataset(f"{name}_test", data=arr[b:])
    hf.create_dataset("A", data=A)
    hf.create_dataset("C", data=C)
    hf.create_dataset("pi", data=pi)
    hf.create_dataset("params", data=str(params))
print(f"wrote {out}")
