"""Models for panel 1.

BeliefNet: a learnable HMM forward filter (the same recursion as the oracle
in prepare_data/HM_Optimal_Loss.py, with A, C, pi learned). Its next-symbol
prediction is  b_t @ C : a mixture of d_hat emission rows, so it is subject
to the one-step bound  perplexity >= unigram / d_hat.

nanoGPT: the repo's GPT class (NanoGPT/model.py) with RoPE; here d_hat is
the embedding width n_embd.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]


class BeliefNet(nn.Module):
    """Order-1 (Markov) belief net: learnable HMM forward filter."""

    def __init__(self, d, m, init_std=1.0):
        super().__init__()
        self.d, self.m = d, m
        self.A_logit = nn.Parameter(init_std * torch.randn(d, d))
        self.C_logit = nn.Parameter(init_std * torch.randn(d, m))
        self.pi_logit = nn.Parameter(torch.zeros(d))

    def matrices(self):
        return (F.softmax(self.A_logit, -1), F.softmax(self.C_logit, -1),
                F.softmax(self.pi_logit, -1))

    def forward(self, z):
        """z: (B, T) symbols. Returns log p(z_{t+1} | z_{1:t}) for t = 1..T-1,
        shape (B, T-1, m), and the beliefs used, shape (B, T-1, d)."""
        A, C, pi = self.matrices()
        B, T = z.shape
        prior = pi.expand(B, -1)
        Ct = C.t()
        logps, beliefs = [], []
        for t in range(T - 1):
            post = Ct[z[:, t]] * prior
            post = post / post.sum(-1, keepdim=True).clamp_min(1e-30)
            prior = post @ A
            beliefs.append(prior)
            logps.append(torch.log((prior @ C).clamp_min(1e-30)))
        return torch.stack(logps, 1), torch.stack(beliefs, 1)

    def loss(self, z):
        logp, _ = self(z)
        return F.nll_loss(logp.reshape(-1, self.m), z[:, 1:].reshape(-1))


@torch.no_grad()
def baum_welch(z, d, m, iters=50, seed=0, smooth=1e-3, log=print):
    """Fit a d-state HMM to sequences z (N, T) by EM (scaled forward-backward).
    Returns A (d, d), C (d, m), pi (d,). Used to initialise BeliefNet, whose
    filter has exactly the same parametrisation."""
    g = torch.Generator().manual_seed(seed)
    A = torch.rand(d, d, generator=g) + 0.5; A /= A.sum(1, keepdim=True)
    C = torch.rand(d, m, generator=g) + 0.5; C /= C.sum(1, keepdim=True)
    pi = torch.full((d,), 1.0 / d)
    N, T = z.shape
    for it in range(iters):
        E = C.t()[z]                                     # (N, T, d) emission likelihoods
        alpha = torch.empty(N, T, d); scale = torch.empty(N, T)
        a = pi * E[:, 0]
        for t in range(T):
            if t:
                a = (a @ A) * E[:, t]
            s = a.sum(1, keepdim=True).clamp_min(1e-300)
            a = a / s; alpha[:, t] = a; scale[:, t] = s[:, 0]
        loglik = torch.log(scale).sum(1).mean()
        b = torch.ones(N, d)
        M = torch.zeros(d, d)
        gamma = torch.empty(N, T, d)
        gamma[:, T - 1] = alpha[:, T - 1]
        for t in range(T - 2, -1, -1):
            w = E[:, t + 1] * b / scale[:, t + 1:t + 2]  # (N, d)
            M += alpha[:, t].t() @ w
            b = w @ A.t()
            gm = alpha[:, t] * b
            gamma[:, t] = gm / gm.sum(1, keepdim=True).clamp_min(1e-300)
        A = A * M + smooth / d; A /= A.sum(1, keepdim=True)
        C = torch.zeros(m, d).index_add_(0, z.reshape(-1), gamma.reshape(-1, d)).t() + smooth / m
        C /= C.sum(1, keepdim=True)
        pi = gamma[:, 0].mean(0) + smooth / d; pi /= pi.sum()
        if log and (it % 10 == 0 or it == iters - 1):
            log(f"  Baum-Welch it {it:3d}: train ppl per symbol {math.exp(-loglik / T):.3f}")
    return A, C, pi


class BeliefNetMTD(nn.Module):
    """Order-tau belief net in the Raftery (MTD) form.

    The prior for step t+1 mixes the last tau filtered beliefs, each pushed
    through its own transition matrix:
        prior_{t+1} = sum_{k=1..tau} lambda_k * post_{t+1-k} @ A_k
    (lambdas renormalised over the lags that exist near the sequence start).
    Each lag's belief is kept separately ("independent" marginals), so this is
    a d_hat-state filter that is not Markov in its own state. Prediction is
    prior @ C, a d_hat-mixture, so the one-step bound applies.
    tau = 1 is exactly BeliefNet.
    """

    def __init__(self, d, m, order, init_std=1.0):
        super().__init__()
        self.d, self.m, self.order = d, m, order
        self.A_logit = nn.Parameter(init_std * torch.randn(order, d, d))
        self.C_logit = nn.Parameter(init_std * torch.randn(d, m))
        self.pi_logit = nn.Parameter(torch.zeros(d))
        self.lam_logit = nn.Parameter(torch.zeros(order))

    def forward(self, z):
        A = F.softmax(self.A_logit, -1)
        C = F.softmax(self.C_logit, -1)
        pi = F.softmax(self.pi_logit, -1)
        lam = F.softmax(self.lam_logit, -1)
        B, T = z.shape
        prior = pi.expand(B, -1)
        Ct = C.t()
        posts, logps, beliefs = [], [], []
        for t in range(T - 1):
            post = Ct[z[:, t]] * prior
            post = post / post.sum(-1, keepdim=True).clamp_min(1e-30)
            posts.append(post)
            n = min(self.order, len(posts))
            w = lam[:n] / lam[:n].sum()
            prior = sum(w[k] * (posts[-1 - k] @ A[k]) for k in range(n))
            beliefs.append(prior)
            logps.append(torch.log((prior @ C).clamp_min(1e-30)))
            if len(posts) > self.order:
                posts.pop(0)
        return torch.stack(logps, 1), torch.stack(beliefs, 1)

    def loss(self, z):
        logp, _ = self(z)
        return F.nll_loss(logp.reshape(-1, self.m), z[:, 1:].reshape(-1))


def make_nanogpt(d, m, n_layer, n_head, block_size=256):
    sys.path.insert(0, str(REPO / "NanoGPT"))
    from model import GPT, GPTConfig  # noqa: E402

    cfg = GPTConfig(block_size=block_size, vocab_size=m, n_layer=n_layer, n_head=n_head,
                    n_embd=d, dropout=0.0, bias=False, positional_embedding="rope")
    return GPT(cfg)
