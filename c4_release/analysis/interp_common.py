# interp_common.py — the ONE copy of the shared interpretability helpers.
#
# Before this module (2026-10-28) the interp waves had drifted into 4 copies
# of corr_cols, 2 of align, and 3 forked tiny-SAE classes (interp_sae/
# dictionaries.py, already_clean/sae_width.py, superposition_pressure/
# sae_probe.py).  The 0/0 probe-R2 bug surviving one wave unnoticed in one
# copy is what that drift costs; consolidation is the fix.
#
# What is deliberately NOT here:
#   * probe_r2 — interp_sae/probe.py (closed-form, const->NaN) and
#     interp_transcoder/transcoders.py (bias column + scaling) are genuinely
#     different estimators with different committed results; forcing one
#     would silently change numerics.
#   * c1_checker.excess — kept local so the checker stays standalone-copyable.
#
# TinySAE flags preserve each fork's exact training semantics:
#   l1_always=True  -> interp_sae flavor: the L1 term stays in the loss even
#                      for topk runs (their committed sweeps did this).
#   l1_always=False -> superposition flavor: L1 dropped under topk.
#   tf32=True       -> superposition flavor: TF32 matmuls during fit only
#                      (their committed models were trained with it).
# With the flags set per original site the training loop is op-for-op the
# same sequence, so CPU fits are bit-identical to the old classes
# (verified by analysis/interp_common_test.py).
from __future__ import annotations

import torch

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def corr_cols(A, B):
    """|Pearson corr| matrix between all column pairs of A (n,dA) and B (n,dB).

    Constant (zero-norm after centering) columns get corr 0 — their
    correlation is undefined; this is the wave-3/4 convention (explicitly
    masked) and numerically identical to the older clamp-based copies
    (epsilon 1e-30 vs 1e-300 only matters for norms < 1e-30, i.e. dead)."""
    A = A - A.mean(0, keepdim=True)
    B = B - B.mean(0, keepdim=True)
    na = A.norm(dim=0, keepdim=True)
    nb = B.norm(dim=0, keepdim=True)
    C = (A / na.clamp(min=1e-300)).T @ (B / nb.clamp(min=1e-300))
    C = C.abs()
    C[:, (nb[0] == 0)] = 0.0
    C[(na[0] == 0), :] = 0.0
    return C


def align(z, U):
    """per-unit best atom by corr_cols: (best_idx, best_corr, second_corr)."""
    C = corr_cols(z.double(), U.double())
    best = C.max(dim=0)
    second = torch.topk(C, 2, dim=0).values[1] if C.shape[0] > 1 \
        else torch.zeros(U.shape[1])
    return best.indices, best.values, second


class TinySAE:
    """Plain ReLU sparse autoencoder, unit-norm decoder columns.

    One class covering the three historical flavors via flags (see module
    docstring); attribute aliases (We/Wd/be/bd) keep old callers working.
    fit() trains on DEV and leaves parameters on the CPU; encode()/recon()
    run on the input's device."""

    def __init__(self, d, K, l1=3e-3, topk=None, steps=4000, lr=1e-3,
                 bs=2048, seed=0, l1_always=True, tf32=False):
        g = torch.Generator().manual_seed(seed)
        self.d, self.K = d, K
        self.l1, self.topk = l1, topk
        self.steps, self.lr, self.bs = steps, lr, bs
        self.l1_always, self.tf32 = l1_always, tf32
        self.W_enc = torch.randn(K, d, generator=g) / (d ** 0.5)
        self.b_enc = torch.zeros(K)
        self.W_dec = torch.randn(d, K, generator=g) / (K ** 0.5)
        self.b_dec = torch.zeros(d)

    # legacy attribute names (sae_width / sae_probe callers)
    @property
    def We(self):
        return self.W_enc

    @property
    def Wd(self):
        return self.W_dec

    @property
    def be(self):
        return self.b_enc

    @property
    def bd(self):
        return self.b_dec

    def _z(self, x):
        z = torch.relu(x @ self.W_enc.T + self.b_enc)
        if self.topk:
            v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
            zt = torch.zeros_like(z)
            zt.scatter_(-1, ki, v)
            z = zt
        return z

    def fit(self, X, verbose=False):
        X = X.to(DEV).float()
        self.b_dec = X.mean(0).cpu()
        ps = [p.to(DEV).requires_grad_(True) for p in
              [self.W_enc, self.b_enc, self.W_dec, self.b_dec]]
        We, be, Wd, bd = ps
        opt = torch.optim.Adam(ps, lr=self.lr)
        n = X.shape[0]
        g = torch.Generator().manual_seed(0)
        if self.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        try:
            for _ in range(self.steps):
                idx = torch.randint(0, n, (min(self.bs, n),),
                                    generator=g).to(X.device)
                x = X[idx]
                z = torch.relu(x @ We.T + be)
                if self.topk:
                    v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
                    zt = torch.zeros_like(z)
                    zt.scatter_(-1, ki, v)
                    z = zt
                rec = z @ Wd.T + bd
                l1_term = self.l1 * z.mean() if (self.l1_always or not self.topk) \
                    else 0.0
                loss = ((rec - x) ** 2).mean() + l1_term
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():          # unit-norm decoder cols
                    Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
        finally:
            if self.tf32:
                torch.backends.cuda.matmul.allow_tf32 = False
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = (p.detach().cpu()
                                                          for p in ps)
        return self

    def encode(self, X):
        z = torch.relu(X @ self.W_enc.to(X.device).T + self.b_enc.to(X.device))
        if self.topk:
            v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
            zt = torch.zeros_like(z)
            zt.scatter_(-1, ki, v)
            z = zt
        return z

    def recon(self, X):
        return self.encode(X) @ self.W_dec.to(X.device).T + self.b_dec.to(X.device)
