# transcoders.py — corpus + transcoder / skip-transcoder learners + metrics.
#
# Transcoder (Dunefsky et al. 2024): sparse latent z = act(W_e x + b_e) trained
# to predict the MLP OUTPUT y = W_down h from the MLP INPUT x = xa (not to
# reconstruct activations).  Skip-transcoder (Paulo et al. 2025): + a linear
# skip W_s x.  act = ReLU+L1 (unit-norm decoder cols, the INTERP_SAE
# convention, lambda = c * std(target)) or TopK.
#
# Normalization protocols (the arc's wave-1 lesson: verdicts can be
# normalization artifacts -> both are always run):
#   raw : x / s_x, y / s_y with ONE global scalar each (the machine's own
#         relative geometry); every output dim is learned (incl. the 59 dims
#         where the true MLP output is identically 0).
#   std : per-dim standardization; constant dims are zeroed on input and are
#         reconstructed as their exact constant on output (sigma=0 is
#         undefined) -> the decoder is implicitly restricted to the MLP's
#         5-dim output support.
# Training: fp32 on cuda:0 by default (dtype arg allows fp64); evaluation and
# splicing always in fp64 with the raw-space weights (raw_weights()).
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.substrate import R1Machine, P32  # noqa: E402
from analysis.interp_sae.minflop_machine import D  # noqa: E402

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
SCR = "/dev/shm/wave3_transcoder"
CORPUS = os.path.join(SCR, "corpus.pt")
SAE_CORPUS = "/dev/shm/sae_corpus.pt"
SUB_NAMES = ["ADD", "SUB", "MUL", "DIV", "MOD", "AND4", "OR4", "XOR4", "SHL",
             "SHR", "EQ", "LT"]          # substrate op index -> R1 op name


# ---------------------------------------------------------------------- #
# corpus: the SAME (op,a,b,imm) tokens as INTERP_SAE (60k train / 15k eval)
# recomputed in fp64 through R1 (embed/attn/MLP verbatim)
# ---------------------------------------------------------------------- #
def build_corpus():
    os.makedirs(SCR, exist_ok=True)
    if os.path.exists(CORPUS):
        return torch.load(CORPUS, weights_only=False)
    sae = torch.load(SAE_CORPUS, weights_only=False)
    M = R1Machine()
    out = {"unit_names": M.unit_names}
    for split in ("train", "eval"):
        s = sae[split]
        ops = [SUB_NAMES[int(o)] for o in s["op"]]
        f = M.forward(ops, s["a"], s["b"], s["imm"])
        # consistency with the SAE corpus (same tokens, same machine)
        hdiff = float((f["h"].float() - s["h"]).abs().max() / s["h"].abs().max())
        rec = dict(xa=f["xa"], h=f["h"], y=f["mlp_out"], ops=ops,
                   a=s["a"], b=s["b"], imm=s["imm"], h_reldiff_vs_sae=hdiff)
        if split == "eval":
            from analysis.interp_sae.sweep_align import unit_matrix
            U, names, fams = unit_matrix(s)
            rec.update(U63=U.double(), U63_names=names, U63_fams=fams)
        out[split] = rec
    torch.save(out, CORPUS)
    return out


# function-level ("identifiable") ground truth: the transcoder sees only the
# input->output MAP, so units writing the SAME output dim in the same regime
# are not separable; these are the per-output-dim designed functions.
def function_groups(xa, h, unit_names, W_down):
    idx = {n: i for i, n in enumerate(unit_names)}
    contrib = h * W_down.sum(0)  # each unit writes exactly one dim
    g = {}
    g["G_add_bus"] = sum(contrib[:, idx[f"add_b{k}"]] for k in range(4))
    g["G_sub_bus"] = sum(contrib[:, idx[f"sub_b{k}"]] for k in range(4))
    for p in ("ll", "lh", "hl"):
        g[f"G_mul_{p}"] = contrib[:, idx[f"mul_{p}_pos"]] + contrib[:, idx[f"mul_{p}_neg"]]
    g["G_eq_spike"] = sum(contrib[:, idx[f"zd{k}"]] for k in (1, 2, 3))
    for i in range(4):
        g[f"G_and_bit{i}"] = h[:, idx[f"bitp{i}_pos"]] + h[:, idx[f"bitp{i}_neg"]]
    return g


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
            self.sd = torch.full_like(sd, gs)
            self.const = torch.zeros_like(self.const)

    def fwd(self, X):
        Z = (X.double() - self.mu) / self.sd
        if self.mode == "std":
            Z[:, self.const] = 0.0
        return Z


class Transcoder:
    def __init__(self, d_in, d_out, K, l1=None, topk=None, skip=False, seed=0,
                 steps=3000, lr=1e-3, bs=4096, norm="std", dtype=torch.float32):
        self.d_in, self.d_out, self.K = d_in, d_out, K
        self.l1c, self.topk, self.skip = l1, topk, skip
        self.seed, self.steps, self.lr, self.bs = seed, steps, lr, bs
        self.norm, self.dtype = norm, dtype

    # -------------------------------------------------------------- #
    def _act(self, pre):
        z = torch.relu(pre)
        if self.topk:
            v, ki = torch.topk(z, min(self.topk, z.shape[-1]), dim=-1)
            z = torch.zeros_like(z).scatter_(-1, ki, v)
        return z

    def fit(self, X, Y, loss_fn=None):
        """loss_fn(yhat_norm, y_norm, x_raw_batch) optional (e2e variants);
        default = MSE in normalized output space (+L1)."""
        self.nx, self.ny = _Norm(X, self.norm), _Norm(Y, self.norm)
        Xn = self.nx.fwd(X).to(DEV, self.dtype)
        Yn = self.ny.fwd(Y).to(DEV, self.dtype)
        Xraw = X.to(DEV, torch.float64) if loss_fn is not None else None
        g = torch.Generator().manual_seed(self.seed)
        K, di, do = self.K, self.d_in, self.d_out
        We = (torch.randn(K, di, generator=g) / di ** 0.5).to(DEV, self.dtype)
        Wd = (torch.randn(do, K, generator=g) / K ** 0.5).to(DEV, self.dtype)
        Wd = Wd / Wd.norm(dim=0, keepdim=True).clamp(min=1e-8)
        be = torch.zeros(K, device=DEV, dtype=self.dtype)
        bd = Yn.mean(0).clone()
        ps = [We, be, Wd, bd]
        if self.skip:
            Ws = torch.zeros(do, di, device=DEV, dtype=self.dtype)
            ps.append(Ws)
        for p in ps:
            p.requires_grad_(True)
        opt = torch.optim.Adam(ps, lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, self.steps, eta_min=self.lr * getattr(self, "eta_min_frac", 1e-3))
        lam = (self.l1c or 0.0) * float(Yn.std())
        n = Xn.shape[0]
        gi = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        self.loss_trace = []
        for step in range(self.steps):
            idx = torch.randint(0, n, (min(self.bs, n),), generator=gi).to(DEV)
            x, y = Xn[idx], Yn[idx]
            z = self._act(x @ We.T + be)
            yh = z @ Wd.T + bd
            if self.skip:
                yh = yh + x @ Ws.T
            if loss_fn is None:
                loss = ((yh - y) ** 2).mean()
            else:
                loss = loss_fn(self, yh, y, Xraw[idx])
            if lam:
                loss = loss + lam * z.mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            with torch.no_grad():
                Wd.data = Wd.data / Wd.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
            if step % 500 == 0 or step == self.steps - 1:
                self.loss_trace.append(float(loss.detach()))
        self.We, self.be, self.Wd, self.bd = (p.detach().cpu().double() for p in ps[:4])
        self.Ws = ps[4].detach().cpu().double() if self.skip else None
        self._raw()
        return self

    # -------------------------------------------------------------- #
    def _raw(self):
        """raw-space fp64 weights: pre = x @ We_raw.T + be_raw ;
        y = z @ Wd_raw.T + bd_raw (+ x @ Ws_raw.T)."""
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
        if ny.mode == "std":           # constant output dims = exact constant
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
        """closed-form fp64 least-squares refit of decoder (+skip) given the
        frozen encoder's codes (rank-revealing SVD solve)."""
        X = X.double(); Y = Y.double()
        Z = self.encode(X)
        cols = [Z, torch.ones(X.shape[0], 1, dtype=torch.float64)]
        if self.skip:
            cols.append(X)
        A = torch.cat(cols, 1)
        sc = A.abs().max(0).values.clamp(min=1e-300)
        sol = torch.linalg.lstsq((A / sc).cpu(), Y.cpu(), driver="gelsd").solution / sc.unsqueeze(1)
        K = Z.shape[1]
        self.Wd_raw = sol[:K].T.contiguous()
        self.bd_raw = sol[K]
        if self.skip:
            self.Ws_raw = sol[K + 1:].T.contiguous()
        return self


# ---------------------------------------------------------------------- #
# metrics (INTERP_SAE conventions: aligned corr>=0.95; dedicated 2nd<=0.8)
# ---------------------------------------------------------------------- #
def corr_cols(A, B):
    A = A - A.mean(0, keepdim=True)
    B = B - B.mean(0, keepdim=True)
    na = A.norm(dim=0, keepdim=True)
    nb = B.norm(dim=0, keepdim=True)
    C = (A / na.clamp(min=1e-300)).T @ (B / nb.clamp(min=1e-300))
    C = C.abs()
    C[:, (nb[0] == 0)] = 0.0          # constant unit series: corr undefined -> 0
    C[(na[0] == 0), :] = 0.0
    return C


def align(z, U):
    C = corr_cols(z.double(), U.double())
    best = C.max(dim=0)
    second = torch.topk(C, 2, dim=0).values[1] if C.shape[0] > 1 else torch.zeros(U.shape[1])
    return best.indices, best.values, second


def probe_r2(Z, U, lam_rel=1e-6):
    """ridge probe R^2 per unit (80/20); constant targets -> NaN (undefined),
    NOT 1.0 (the INTERP_SAE probe returned 1.0 there via a clamped 0/0)."""
    n = Z.shape[0]; cut = int(n * 0.8)
    Z = torch.cat([Z.double(), torch.ones(n, 1, dtype=torch.float64)], 1)
    sc = Z.abs().max(0).values.clamp(min=1e-300)
    Z = Z / sc
    Ztr, Utr, Zev, Uev = Z[:cut], U[:cut].double(), Z[cut:], U[cut:].double()
    us = Utr.abs().max(0).values.clamp(min=1e-300)
    lam = lam_rel * float(Ztr.pow(2).mean())
    A = torch.linalg.solve(Ztr.T @ Ztr + lam * torch.eye(Ztr.shape[1], dtype=torch.float64),
                           Ztr.T @ (Utr / us))
    pred = (Zev @ A) * us
    ss_res = ((pred - Uev) ** 2).sum(0)
    ss_tot = ((Uev - Uev.mean(0)) ** 2).sum(0)
    r2 = 1 - ss_res / ss_tot
    r2[ss_tot == 0] = float("nan")
    return r2
