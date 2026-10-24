# transcoders2.py — corpus + transcoder / skip-transcoder learner + metrics,
# ported from wave 3 (analysis/interp_transcoder/transcoders.py) to the
# two-MLP substrate, CPU-only.
#
# Transcoder (Dunefsky et al. 2024): sparse latent z = act(W_e x + b_e)
# trained to predict an MLP's OUTPUT y from its INPUT x.  Skip-transcoder
# (Paulo et al. 2025): + linear skip W_s x.  act = ReLU+L1 (unit-norm decoder
# cols) or TopK.  Normalization protocols (wave-1 lesson, both always run):
#   raw : one global scalar per side (the machine's own relative geometry)
#   std : per-dim standardization; constant dims zeroed on input,
#         reconstructed as their exact constant on output
# Training fp32 on CPU; evaluation and splicing always fp64 via raw_weights().
#
# Three splice types on the two-layer machine:
#   TC1  : xa -> m1              (replaces MLP1)
#   TC2  : x1 -> m2              (replaces MLP2)
#   CLT  : xa -> m1 + m2         (cross-layer transcoder: residual input ->
#          MLP2 output, spanning BOTH layers; replaces both MLPs at once)
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_2mlp.machine2 import TwoMLPMachine, build_specs  # noqa: E402

DT = torch.float64


# ---------------------------------------------------------------------- #
# corpus: EXHAUSTIVE input domain, seeded 70/30 split
# ---------------------------------------------------------------------- #
def build_corpus(M, seed=0, frac_eval=0.3):
    a, b, c = M.exhaustive()
    n = a.shape[0]
    f = M.forward(a, b, c)
    rng = np.random.default_rng(seed)
    perm = torch.from_numpy(rng.permutation(n))
    ne = int(n * frac_eval)
    ev_idx, tr_idx = perm[:ne], perm[ne:]

    def spl(t):
        return t[tr_idx].contiguous(), t[ev_idx].contiguous()

    out = {"machine": M.key, "n": n, "n_train": int(n - ne), "n_eval": ne}
    for split, idx in (("train", tr_idx), ("eval", ev_idx)):
        out[split] = dict(
            a=a[idx], b=b[idx], c=c[idx],
            xa=f["xa"][idx], h1=f["h1"][idx], m1=f["m1"][idx],
            x1=f["x1"][idx], h2=f["h2"][idx], m2=f["m2"][idx],
            x2=f["x2"][idx], out=f["out"][idx],
            yclt=(f["m1"] + f["m2"])[idx])
    return out


def ground_truth(M, c):
    """unit series (both layers, the true atoms), live mask, per-written-dim
    function groups (the identifiable targets, wave-3 convention), and the
    stage-merged alternative atoms (functions of the raw operands that a
    stage-merged representation would use)."""
    ev = c["eval"]
    H = torch.cat([ev["h1"], ev["h2"]], 1)
    live = H.abs().max(0).values > 0
    # function groups: total contribution per written residual dim
    gnames, gcols = [], []
    for dim in M.spec.l1_dims + M.spec.l2_dims:
        col = ev["m1"][:, M.D[dim]] + ev["m2"][:, M.D[dim]]
        if float(col.abs().max()) > 0:
            gnames.append(f"G:{dim}")
            gcols.append(col)
    G = torch.stack(gcols, 1)
    ma = M.merged_atoms(ev["a"], ev["b"], ev["c"])
    A = torch.stack(list(ma.values()), 1)
    return dict(H=H, live=live, G=G, gnames=gnames,
                anames=list(ma.keys()), A=A,
                unames=M.unit_names)


# ---------------------------------------------------------------------- #
class _Norm:
    def __init__(self, X, mode):
        X = X.double()
        self.mode = mode
        sd = X.std(0)
        self.const = sd <= 1e-12 * float(sd.max())
        if mode == "std":
            self.mu = X.mean(0)
            self.sd = torch.where(self.const, torch.ones_like(sd), sd)
        else:
            self.mu = torch.zeros(X.shape[1], dtype=torch.float64)
            gs = float(X.std())
            self.sd = torch.full_like(sd, max(gs, 1e-12))
            self.const = torch.zeros_like(self.const)

    def fwd(self, X):
        Z = (X.double() - self.mu) / self.sd
        if self.mode == "std":
            Z[:, self.const] = 0.0
        return Z


class Transcoder:
    """wave-3 Transcoder, CPU.  fit(X, Y) trains on the (input, output) map."""

    def __init__(self, d_in, d_out, K, l1=None, topk=None, skip=False, seed=0,
                 steps=3000, lr=1e-3, bs=1024, norm="std",
                 dtype=torch.float32):
        self.d_in, self.d_out, self.K = d_in, d_out, K
        self.l1c, self.topk, self.skip = l1, topk, skip
        self.seed, self.steps, self.lr, self.bs = seed, steps, lr, bs
        self.norm, self.dtype = norm, dtype

    def _act(self, pre):
        z = torch.relu(pre)
        if self.topk:
            v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
            z = torch.zeros_like(z).scatter_(-1, ki, v)
        return z

    def fit(self, X, Y):
        self.nx, self.ny = _Norm(X, self.norm), _Norm(Y, self.norm)
        Xn = self.nx.fwd(X).to(self.dtype)
        Yn = self.ny.fwd(Y).to(self.dtype)
        g = torch.Generator().manual_seed(self.seed)
        K, di, do = self.K, self.d_in, self.d_out
        We = (torch.randn(K, di, generator=g) / di ** 0.5).to(self.dtype)
        Wd = (torch.randn(do, K, generator=g) / K ** 0.5).to(self.dtype)
        Wd = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-8)
        be = torch.zeros(K, dtype=self.dtype)
        bd = Yn.mean(0).clone()
        ps = [We, be, Wd, bd]
        if self.skip:
            Ws = torch.zeros(do, di, dtype=self.dtype)
            ps.append(Ws)
        for p in ps:
            p.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, self.steps, eta_min=self.lr * 1e-3)
        lam = (self.l1c or 0.0) * float(Yn.std())
        n = Xn.shape[0]
        gi = torch.Generator().manual_seed(self.seed + 1)
        self.loss_trace = []
        for step in range(self.steps):
            idx = torch.randint(0, n, (min(self.bs, n),), generator=gi)
            x, y = Xn[idx], Yn[idx]
            z = self._act(x @ We.T + be)
            yh = z @ Wd.T + bd
            if self.skip:
                yh = yh + x @ Ws.T
            loss = ((yh - y) ** 2).mean() + lam * z.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
            if step % 500 == 0 or step == self.steps - 1:
                self.loss_trace.append(float(loss.detach()))
        self.We, self.be, self.Wd, self.bd = (p.detach().double() for p in ps[:4])
        self.Ws = ps[4].detach().double() if self.skip else None
        self._raw()
        return self

    def _raw(self):
        nx, ny = self.nx, self.ny
        We = self.We / nx.sd
        if nx.mode == "std":
            We[:, nx.const] = 0.0
        self.We_raw = We
        self.be_raw = self.be - We @ nx.mu
        Wd = self.Wd * ny.sd.unsqueeze(1)
        bd = self.bd * ny.sd + ny.mu
        if self.skip:
            Ws = self.Ws * ny.sd.unsqueeze(1) / nx.sd.unsqueeze(0)
            if nx.mode == "std":
                Ws[:, nx.const] = 0.0
            bd = bd - Ws @ nx.mu
        else:
            Ws = None
        if ny.mode == "std":
            Wd[ny.const] = 0.0
            bd[ny.const] = ny.mu[ny.const]
            if Ws is not None:
                Ws[ny.const] = 0.0
        self.Wd_raw, self.bd_raw, self.Ws_raw = Wd, bd, Ws

    def encode(self, X):
        return self._act(X.double() @ self.We_raw.T + self.be_raw)

    def predict(self, X, z=None):
        z = self.encode(X) if z is None else z
        y = z @ self.Wd_raw.T + self.bd_raw
        if self.Ws_raw is not None:
            y = y + X.double() @ self.Ws_raw.T
        return y

    def refit_decoder_fp64(self, X, Y, ridge=0.0):
        X = X.double(); Y = Y.double()
        Z = self.encode(X)
        cols = [Z, torch.ones(X.shape[0], 1, dtype=torch.float64)]
        if self.skip:
            cols.append(X)
        A = torch.cat(cols, 1)
        sc = A.abs().max(0).values.clamp(min=1e-300)
        sol = torch.linalg.lstsq(A / sc, Y, driver="gelsd").solution / sc.unsqueeze(1)
        K = Z.shape[1]
        self.Wd_raw = sol[:K].T.contiguous()
        self.bd_raw = sol[K]
        if self.skip:
            self.Ws_raw = sol[K + 1:].T.contiguous()
        return self


# ---------------------------------------------------------------------- #
# metrics (wave-3 conventions)
# ---------------------------------------------------------------------- #
def corr_cols(A, B):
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
    C = corr_cols(z.double(), U.double())
    best = C.max(dim=0)
    second = torch.topk(C, 2, dim=0).values[1] if C.shape[0] > 1 \
        else torch.zeros(U.shape[1])
    return best.indices, best.values, second


def classify_features(z, gt):
    """per-feature 3-way classification against ground truth:
    best |corr| over units / function-groups / merged atoms; returns
    per-feature best target class+name+corr (the stage-merging measure)."""
    U, G, A = gt["H"], gt["G"], gt["A"]
    C = corr_cols(z.double(), torch.cat([U, G, A], 1))     # (K, H+Gn+An)
    best = C.max(dim=1)
    out = []
    nu, ng = U.shape[1], G.shape[1]
    names = gt["unames"] + gt["gnames"] + gt["anames"]
    for f in range(z.shape[1]):
        j = int(best.indices[f])
        cls = "unit" if j < nu else ("group" if j < nu + ng else "merged")
        lay = names[j].split(":")[0] if cls == "unit" else None
        out.append(dict(cls=cls, target=names[j], corr=round(float(best.values[f]), 4),
                        layer=lay))
    return out


def io_for(mtype, split):
    """(input, output) pair a transcoder of the given type sees."""
    if mtype == "TC1":
        return split["xa"], split["m1"]
    if mtype == "TC2":
        return split["x1"], split["m2"]
    return split["xa"], split["yclt"]
