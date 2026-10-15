# dictionaries.py — the dictionary learners for the bake-off (matched compute).
#
# All learners expose:  fit(X) -> dict with encoder e(X) (N,K activations),
# decoder directions W_dec (K,d), recon(X), and metadata.  fp32 on cuda:0.
#   SAE-L1    : ReLU SAE, unit-norm decoder cols, dec bias, L1 sparsity
#   SAE-TopK  : same, keep top-k activations (k in {4, 8, 16})
#   NMF       : sklearn NMF (data shifted to >=0 per-dim; shift stored)
#   AA        : archetypal analysis (convex dictionary = data points),
#               alternating least squares w/ simplex projection
from __future__ import annotations

import numpy as np
import torch

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


class SAE:
    """Plain ReLU sparse autoencoder with unit-norm decoder columns."""

    def __init__(self, d, k_dict, l1=3e-3, topk=None, seed=0, steps=4000,
                 lr=1e-3, bs=2048, aux_norm=False):
        g = torch.Generator().manual_seed(seed)
        self.d, self.K = d, k_dict
        self.l1, self.topk, self.steps, self.lr, self.bs = l1, topk, steps, lr, bs
        self.W_enc = torch.randn(k_dict, d, generator=g) / (d ** 0.5)
        self.b_enc = torch.zeros(k_dict)
        self.W_dec = torch.randn(d, k_dict, generator=g) / (k_dict ** 0.5)
        self.b_dec = torch.zeros(d)

    def fit(self, X, verbose=False):
        X = X.to(DEV)
        xt = X.clone()
        mu = xt.mean(0)
        self.b_dec = mu.cpu()
        params = [self.W_enc, self.b_enc, self.W_dec, self.b_dec]
        ps = [p.to(DEV).requires_grad_(True) for p in params]
        We, be, Wd, bd = ps
        opt = torch.optim.Adam(ps, lr=self.lr)
        n = X.shape[0]
        g = torch.Generator().manual_seed(0)
        for step in range(self.steps):
            idx = torch.randint(0, n, (min(self.bs, n),), generator=g)
            x = X[idx]
            z = torch.relu(x @ We.T + be)
            if self.topk:
                v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
                zt = torch.zeros_like(z)
                zt.scatter_(-1, ki, v)
                z = zt
            rec = z @ Wd.T + bd
            loss = ((rec - x) ** 2).mean() + self.l1 * z.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():          # unit-norm decoder cols
                Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = (p.detach().cpu()
                                                          for p in ps)
        return self

    def encode(self, X):
        z = torch.relu(X @ self.W_enc.T + self.b_enc)
        if self.topk:
            v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
            zt = torch.zeros_like(z)
            zt.scatter_(-1, ki, v)
            z = zt
        return z

    def recon(self, X):
        return self.encode(X) @ self.W_dec.T + self.b_dec


class NMFDict:
    def __init__(self, k_dict, seed=0, max_iter=2000):
        from sklearn.decomposition import NMF
        self.K = k_dict
        self.model = NMF(n_components=k_dict, init="nndsvda", max_iter=max_iter,
                         random_state=seed, tol=1e-6)

    def fit(self, X):
        self.shift = X.min(dim=0).values.clamp(max=0)
        Xs = (X - self.shift).numpy()
        self.model.fit(Xs)
        self.W_dec = torch.from_numpy(self.model.components_.T)   # (d,K)
        return self

    def encode(self, X):
        Xs = (X - self.shift).clamp(min=0).numpy()
        H = self.model.transform(Xs)
        return torch.from_numpy(H)

    def recon(self, X):
        return self.encode(X) @ self.W_dec.T + self.shift


def _proj_simplex(v):
    """project rows of v onto the probability simplex (Duchi et al.)."""
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = torch.cumsum(u, -1) - 1
    ind = torch.arange(1, v.shape[-1] + 1, device=v.device)
    cond = u - css / ind > 0
    rho = cond.sum(-1, keepdim=True).clamp(min=1)
    tau = css.gather(-1, rho - 1) / rho.float()
    return (v - tau).clamp(min=0)


class ArchetypalDict:
    """Archetypal analysis: dictionary atoms are convex combos of data points.
    Z (n_arch x n) simplex columns, A (n x n_arch) simplex (X ~ A Z X)."""

    def __init__(self, k_dict, seed=0, iters=200, inner=20):
        self.K, self.iters, self.inner = k_dict, iters, inner
        g = torch.Generator().manual_seed(seed)
        self.seed = seed

    def fit(self, X):
        self.X = X.to(DEV)
        n = self.X.shape[0]
        g = torch.Generator().manual_seed(self.seed)
        idx = torch.randperm(n, generator=g)[:self.K]
        XC = self.X[idx]                       # initial archetypes = data points
        for it in range(self.iters):
            # A: min ||X - A (Z X)||, rows simplex — closed form via projection
            ZXC = XC
            A = torch.linalg.lstsq(ZXC.T, self.X.T).solution.T   # (n,K)
            A = _proj_simplex(torch.nan_to_num(A))
            # Z: min ||XC - Z X||, cols simplex
            Zt = torch.linalg.lstsq(self.X.T, XC.T).solution     # (K,n)
            Z = _proj_simplex(torch.nan_to_num(Zt.T))
            XC = Z @ self.X
        self.A, self.Z, self.arch = A, Z, XC.cpu()
        self.W_dec = XC.cpu().T                # (d,K) decoder = archetypes
        return self

    def encode(self, X):
        # solve convex weights onto archetypes, project to simplex
        arch = self.arch.to(DEV)
        W = torch.linalg.lstsq(arch.T, X.to(DEV).T).solution.T
        return _proj_simplex(torch.nan_to_num(W)).cpu()

    def recon(self, X):
        return self.encode(X) @ self.W_dec.T


def fvu(X, rec):
    x = X.double(); r = rec.double()
    return float(((r - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum())


def l0(z, tol=1e-6):
    return float((z > tol).float().sum(-1).mean())
