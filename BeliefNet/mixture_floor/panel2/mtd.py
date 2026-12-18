"""Hidden MTD (Raftery mixture-transition) processes.

Hidden states x_t in {0..d-1} evolve with order tau:
    P(x_{t+1} = j | past) = sum_{k=1..tau} lam_k * A_k[x_{t+1-k}, j]
and each state emits a symbol z_t ~ C[x_t, :] (m symbols).

`lift` rewrites this as an ordinary HMM on d^tau states s_t = (x_t, x_{t-1},
..., x_{t-tau+1}); the forward filter on the lifted HMM is the exact
order-tau MTD filter (the oracle). The lifted state index is
    s = x_t + d * x_{t-1} + d^2 * x_{t-2} + ...
so the emitting state x_t is s % d.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "prepare_data"))
from generate_data_utils import get_probability_matrix  # noqa: E402


def make_mtd(d, m, lams, seed, Atemp, Ctemp, min_sparsity_factor=16):
    """Random lag matrices A_k (tau, d, d), mixing weights lam (tau,), emission C (d, m)."""
    np.random.seed(seed)
    tau = len(lams)
    A = np.stack([get_probability_matrix(d, d, temperature=Atemp,
                                         min_sparsity_factor=min_sparsity_factor)
                  for _ in range(tau)])
    C = get_probability_matrix(d, m, temperature=Ctemp, min_sparsity_factor=min_sparsity_factor)
    lam = np.asarray(lams, float) / np.sum(lams)
    return A, lam, C


def lift(A, lam, C):
    """Lifted HMM (A_L, C_L, pi_L) on d^tau states, pi_L = stationary distribution."""
    tau, d, _ = A.shape
    n = d ** tau
    A_L = np.zeros((n, n))
    for s, hist in enumerate(itertools.product(range(d), repeat=tau)):
        hist = hist[::-1]                     # hist[0] = x_t, hist[1] = x_{t-1}, ...
        assert s == sum(h * d ** k for k, h in enumerate(hist))
        nxt = sum(lam[k] * A[k, hist[k]] for k in range(tau))   # P(x_{t+1} = .)
        shifted = sum(h * d ** (k + 1) for k, h in enumerate(hist[:-1]))
        A_L[s, np.arange(d) + shifted] = nxt
    C_L = C[np.arange(n) % d]
    w, v = np.linalg.eig(A_L.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi = np.abs(pi) / np.abs(pi).sum()
    return A_L, C_L, pi


def sample(A_L, C_L, pi, n, L, rng):
    """Sample n sequences of length L from the lifted HMM (start in stationarity)."""
    d_L, m = C_L.shape
    cA, cC = A_L.cumsum(1), C_L.cumsum(1)
    s = np.zeros((n, L), int); z = np.zeros((n, L), int)
    s[:, 0] = rng.choice(d_L, n, p=pi)
    for t in range(L):
        if t:
            s[:, t] = (rng.random(n)[:, None] > cA[s[:, t - 1]]).sum(1)
        z[:, t] = (rng.random(n)[:, None] > cC[s[:, t]]).sum(1)
    return np.minimum(s, d_L - 1), np.minimum(z, m - 1)


def oracle_ppl(A_L, C_L, pi, z):
    """Exact filter perplexity for predicting z[:, 1:] (same positions as panel 1)."""
    B, T = z.shape
    prior = np.tile(pi, (B, 1)); nll = 0.0
    for t in range(T - 1):
        post = C_L.T[z[:, t]] * prior + 1e-15
        post /= post.sum(1, keepdims=True)
        prior = post @ A_L
        nll += -np.log((prior @ C_L)[np.arange(B), z[:, t + 1]] + 1e-300).mean()
    return float(np.exp(nll / (T - 1)))


def unigram_ppl(z, m):
    p = np.bincount(z.ravel(), minlength=m) / z.size
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def make_mtd_structured(d, m, lam1, eps, eta, seed, tau=2):
    """Structured hidden MTD process.

    A_k = (1 - eta) * P_k + eta / d   with P_k a random permutation (doubly
    stochastic, so the stationary state distribution is uniform).
    State i emits its own symbol sigma(i) w.p. 1 - eps and the next state's
    symbol sigma(i+1 mod d) w.p. eps, with sigma: d states -> d distinct
    symbols out of m. The symbol marginal is uniform on d symbols, so the
    unigram perplexity is exactly d, and eps > 0 makes the state hidden.
    lam = (lam1, 1 - lam1) for tau = 2; for tau > 2 the remaining weight
    1 - lam1 is split evenly over lags 2..tau.
    """
    rng = np.random.default_rng(seed)
    A = np.stack([(1 - eta) * np.eye(d)[rng.permutation(d)] + eta / d for _ in range(tau)])
    lam = np.array([lam1] + [(1 - lam1) / (tau - 1)] * (tau - 1))
    sigma = rng.choice(m, d, replace=False)
    C = np.zeros((d, m))
    for i in range(d):
        C[i, sigma[i]] += 1 - eps
        C[i, sigma[(i + 1) % d]] += eps
    return A, lam, C
