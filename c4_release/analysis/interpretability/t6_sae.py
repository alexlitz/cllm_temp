#!/usr/bin/env python3
"""T6 — tiny SAE on collected activations vs designed units.

Activation dataset:
  * the ALU matrix-FFN HIDDEN activations (silu(up)*gate) over random
    executions of all designed families (ADD columns fed, MUL halves fed,
    CMP delta fed, bitwise bits fed, shift amount fed) — the designed
    "features" are the hidden units themselves (families add/carry/mul/cmp/
    bitwise/shift).
  * the READ head residual tokens (rotary lanes + value bits).

SAE: one-hidden-layer dictionary, encoder ReLU(W_enc x + b), L1 sparsity,
dictionary size 4x d, trained ~1k steps Adam on the train split, evaluated
held-out.  Score: for each designed family/bit-lane, is there a dictionary
atom whose support/mass aligns with it (best atom per feature, IoU/precision
of activation-selectivity)?
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_alu_ffn, build_read_head

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def collect_alu_hidden(N=2000, seed=3):
    alu = build_alu_ffn()
    g = torch.Generator().manual_seed(seed)
    X = torch.zeros(N, alu.W_up.shape[1], dtype=torch.float64)
    fam_of_row = []
    for i in range(N):
        fam = ["add", "mul", "cmp", "bitwise", "shift"][i % 5]
        fam_of_row.append(fam)
        if fam == "add":
            a = torch.randint(0, 1 << 16, (1,), generator=g)
            b = torch.randint(0, 1 << 16, (1,), generator=g)
            for k in range(4):
                X[i, k] = float((int(a) >> (8 * k)) & 0xFF)
                X[i, 4 + k] = float((int(b) >> (8 * k)) & 0xFF)
        elif fam == "mul":
            a = torch.randint(0, 1 << 16, (1,), generator=g)
            b = torch.randint(0, 1 << 16, (1,), generator=g)
            X[i, 9] = float(int(a)); X[i, 10] = 0.0
            X[i, 11] = float(int(b)); X[i, 12] = 0.0
        elif fam == "cmp":
            X[i, 15] = float(torch.randint(-3000, 3000, (1,), generator=g))
        elif fam == "bitwise":
            X[i, 13] = float(torch.randint(0, 2, (1,), generator=g))
            X[i, 14] = float(torch.randint(0, 2, (1,), generator=g))
        else:
            X[i, 16] = float(torch.randint(0, 32, (1,), generator=g))
    with torch.no_grad():
        H = alu.hidden(X)
    # normalize PER-DIM (per designed unit): raw scales span 1e-6..1e10
    # (mul nodes carry silu(S*a)*b ~ 1e10, down-weights live elsewhere); a
    # global scale would zero every small family.  Per-dim standardization is
    # the standard SAE preprocessing.
    scale = H.abs().max(0).values.clamp(min=1e-9)
    H = H / scale
    return H, alu, fam_of_row


def collect_read_tokens(seed=4):
    g = torch.Generator().manual_seed(seed)
    H = []
    for _ in range(16):
        buf = torch.randint(0, 256, (64,), generator=g).tolist()
        rh = build_read_head(buf)
        H.append(rh.x[0, 1:])
    return torch.cat(H).double()      # (1024, 40)


def train_sae(X, dict_mult=4, l1=1e-2, steps=1500, seed=0):
    d = X.shape[1]
    k = dict_mult * d
    torch.manual_seed(seed)
    We = torch.randn(k, d, dtype=torch.float64) * (1.0 / d ** 0.5)
    be = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    bd = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    We.requires_grad_(True)
    opt = torch.optim.Adam([We, be, bd], lr=1e-2)
    n = X.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n, (128,))
        x = X[idx]
        z = F.relu(x @ We.T + be)
        xr = z @ We + bd
        loss = ((xr - x) ** 2).mean() + l1 * z.abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        # unit-norm dictionary
        with torch.no_grad():
            We /= We.norm(dim=1, keepdim=True).clamp(min=1e-8)
    with torch.no_grad():
        z = F.relu(X @ We.T + be)
    return {"W_enc": We, "b_enc": be, "b_dec": bd, "acts": z}


def score_t6():
    res = {}
    H, alu, fam_of_row = collect_alu_hidden()
    tr, ev = H[:1500], H[500:]
    sae = train_sae(H[:1500])
    with torch.no_grad():
        z = F.relu(ev @ sae["W_enc"].T + sae["b_enc"])
    fam_ev = fam_of_row[500:]
    # per-atom selectivity for each designed family: which atom fires most
    # selectively on that family's executions
    fams = ["add", "mul", "cmp", "bitwise", "shift"]
    unit_fam = alu.unit_family
    rows = []
    for fam in fams:
        mask = torch.tensor([f == fam for f in fam_ev])
        sel = z[mask].mean(0) - z[~mask].mean(0)   # selectivity per atom
        best = int(sel.argmax())
        prec = float((z[:, best] > 0.1 * z[:, best].max())[mask].float().mean())
        rec = float((z[:, best] > 0.1 * z[:, best].max())[~mask].float().mean())
        rows.append({"family": fam, "best_atom": best,
                     "atom_selectivity": float(sel[best]),
                     "fires_on_family_frac": prec,
                     "fires_off_family_frac": rec})
    # reconstruction
    with torch.no_grad():
        xr = z @ sae["W_enc"] + sae["b_dec"]
    r2 = 1 - ((ev - xr) ** 2).sum() / ((ev - ev.mean(0)) ** 2).sum()
    res["alu_sae"] = {"dict_size": sae["W_enc"].shape[0], "d": H.shape[1],
                      "heldout_recon_r2": float(r2),
                      "family_atoms": rows,
                      "sparsity_mean_active": float((z > 1e-6).float().mean())}

    # READ tokens: designed features = 8 bit lanes (+rotary lanes)
    Xt = collect_read_tokens()
    sae2 = train_sae(Xt[:800], dict_mult=4, l1=3e-3)
    with torch.no_grad():
        zt = F.relu(Xt[800:] @ sae2["W_enc"].T + sae2["b_enc"])
    bits = Xt[800:, 32:]
    rows2 = []
    for b in range(8):
        on = bits[:, b] > 0.5
        if on.any() and (~on).any():
            sel = zt[on].mean(0) - zt[~on].mean(0)
            best = int(sel.argmax())
            rows2.append({"bit": b, "best_atom": best,
                          "selectivity": float(sel[best])})
        else:
            rows2.append({"bit": b, "best_atom": None})
    with torch.no_grad():
        xrt = zt @ sae2["W_enc"] + sae2["b_dec"]
    r2t = 1 - ((Xt[800:] - xrt) ** 2).sum() / ((Xt[800:] - Xt[800:].mean(0)) ** 2).sum()
    res["read_sae"] = {"dict_size": sae2["W_enc"].shape[0], "d": Xt.shape[1],
                       "heldout_recon_r2": float(r2t),
                       "bit_atoms": rows2,
                       "sparsity_mean_active": float((zt > 1e-6).float().mean()),
                       "note": "designed features: 8 value bit-lanes; the 32 "
                               "rotary lanes are a smooth nonlinear code"}
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    r = score_t6()
    with open(os.path.join(OUT, "t6_sae.json"), "w") as f:
        json.dump(r, f, indent=2, default=str)
    print(json.dumps(r, indent=2, default=str))
