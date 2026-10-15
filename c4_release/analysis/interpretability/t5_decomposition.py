#!/usr/bin/env python3
"""T5 — weight-space decomposition (SVD + NMF) vs the designed blocks.

Matrices:
  * the ALU matrix-FFN W_up (H x D), hidden units labeled by designed family
    (add/carry/mul/cmp/bitwise/shift)
  * the READ head W_q/W_k/W_v/W_o (identity-structured)
  * the dispatch one-hot + commit mux

Questions:
  * SVD: do singular values/gap reveal the designed block count?  Does a
    top-r truncation respect family boundaries (row-space reconstruction
    error per family)?
  * NMF (k = #designed families): do the learned factors cluster rows by
    designed family?  Score = Hungarian-matched family recovery of the
    dominant component per hidden unit, and support IoU.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_alu_ffn, build_read_head, build_dispatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def svd_analysis(alu):
    W = alu.W_up.numpy()
    fams = np.array(alu.unit_family)
    s = np.linalg.svd(W, compute_uv=False)
    # effective rank + gaps
    tol = s.max() * 1e-10
    rank = int((s > tol).sum())
    # per-family reconstruction at increasing r (row space)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    rows_by_fam = {}
    for fam in sorted(set(fams)):
        idx = np.where(fams == fam)[0]
        rows_by_fam[fam] = idx
    rec_err = {}
    for r in (2, 4, 6, 8, 12, rank):
        Wr = (U[:, :r] * S[:r]) @ Vt[:r]
        rec_err[r] = {f: float(np.abs(Wr[idx] - W[idx]).max())
                      for f, idx in rows_by_fam.items()}
    return {"singular_values": s[:16].tolist(), "effective_rank": rank,
            "n_units": W.shape[0], "per_family_recon_err@r": rec_err,
            "n_families": len(rows_by_fam)}


def nmf_analysis(alu, k=None, seed=0, iters=400):
    W = torch.abs(alu.W_up)  # all designed weights: mix of + and -
    # NMF needs nonneg: decompose signed W as pos/neg parts stacked?  Use |W|
    # but ALSO record sign structure separately.  Standard trick: NMF on
    # [W_pos; W_neg].
    Wp = torch.clamp(alu.W_up, min=0)
    Wn = torch.clamp(-alu.W_up, min=0)
    X = torch.cat([Wp, Wn], dim=1).T.numpy()          # (D*2, H)
    k = k or len(set(alu.unit_family))
    rng = np.random.default_rng(seed)
    Hf = rng.random((X.shape[0], k)).astype(np.float64) + 0.1
    # entries live at wildly different scales (1e6 vs 1e-6): normalize rows
    scale = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    Xn = X / scale
    for _ in range(iters):
        # multiplicative updates (Frobenius)
        Wf = np.linalg.lstsq(Hf, Xn, rcond=None)[0]
        Wf = np.clip(Wf, 1e-12, None)
        Hf = Hf * (Xn @ Wf.T) / (Hf @ (Wf @ Wf.T) + 1e-12)
    comp = Wf.T                    # (k, H) per-unit component weights
    fams = np.array(alu.unit_family)
    # dominant component per unit
    dom = comp.argmax(1)
    # Hungarian match components -> families (majority)
    from scipy.optimize import linear_sum_assignment
    # cost: for each (component, family) mismatch count
    cost = np.zeros((k, k))
    fam_list = sorted(set(fams))
    for ci in range(k):
        for fi, f in enumerate(fam_list):
            cost[ci, fi] = -np.mean((fams[dom == ci] == f) if (dom == ci).any() else [False])
    try:
        ri, ci2 = linear_sum_assignment(cost)
        matched = -cost[ri, ci2].sum()
    except Exception:
        matched = float("nan")
    purity = 0.0
    for ci in range(k):
        if (dom == ci).any():
            vals, counts = np.unique(fams[dom == ci], return_counts=True)
            purity += counts.max()
    purity /= len(fams)
    return {"k": k, "families": fam_list,
            "unit_dominant_component": dom.tolist(),
            "family_purity": float(purity),
            "hungarian_matched_mean_majority": float(matched / k),
            "unit_names": alu.unit_names, "unit_family": alu.unit_family}


def read_head_decomp():
    rh = build_read_head(list(range(64)))
    out = {}
    for n, t in (("W_q", rh.attn.W_q), ("W_k", rh.attn.W_k),
                 ("W_v", rh.attn.W_v), ("W_o", rh.attn.W_o)):
        s = torch.linalg.svdvals(t.double())
        out[n] = {"shape": list(t.shape), "nnz": int((t != 0).sum()),
                  "singular_values": s[:6].tolist(),
                  "designed_structure": "identity on rotary/value lanes"}
    return out


def dispatch_decomp():
    onehot, mux = build_dispatch()
    s = torch.linalg.svdvals(onehot.double())
    sm = torch.linalg.svdvals(mux.double())
    return {"onehot_svals": s[:6].tolist(),
            "onehot_rank": int((s > 1e-9).sum()),
            "mux_svals": sm.tolist(),
            "mux_rank": int((sm > 1e-9).sum()),
            "designed": "one-hot identity (rank = n_ops), mux rank = 7 "
                        "channels"}


def score_t5():
    alu = build_alu_ffn()
    return {"svd_aluWup": svd_analysis(alu),
            "nmf_aluWup": nmf_analysis(alu),
            "read_head": read_head_decomp(),
            "dispatch": dispatch_decomp()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    r = score_t5()
    with open(os.path.join(OUT, "t5_decomposition.json"), "w") as f:
        json.dump(r, f, indent=2, default=str)
    print("SVD:", {k: r["svd_aluWup"][k] for k in ("effective_rank", "n_units",
                                                   "n_families")})
    print("NMF purity:", r["nmf_aluWup"]["family_purity"])
    print("read head:", {k: v["nnz"] for k, v in r["read_head"].items()})
    print("dispatch:", r["dispatch"]["onehot_rank"], r["dispatch"]["mux_rank"])
