#!/usr/bin/env python3
"""T4 — gradient attribution (input-gradients + integrated gradients) vs the
designed causal set.

Outputs scored:
  * READ head: the decoded byte at a query row (sum of its 8 output bits),
    differentiated w.r.t. ALL 4 weight matrices (fp64 clones for grad).
    TRUE causal set (from T2 patching + construction): the W_v/W_o bit lanes
    are inert (residual redundancy) and W_q/W_k are inert for self-reads at
    single-lane granularity (margin redundancy) — so the interesting question
    is whether GRADIENTS misidentify the inert-but-designed weights as
    important (they get gradient ~0 via the residual path) or as unimportant.
  * ALU matrix-FFN MUL: product output w.r.t. W_up/W_gate/W_down positions;
    true causal set = the §593 positions of the mul family (patching T2
    confirmed the matrix weights are causal).

Scoring: top-k precision/recall of |grad| against (a) the designed nonzeros,
(b) the PATCH-VERIFIED causal set.
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_read_head, build_alu_ffn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BUF = [(0x5A * (i + 7) + 0x33) & 0xFF for i in range(64)]


def read_head_weight_grads():
    """Input-gradients of sum-of-read-bits wrt every weight position."""
    rh = build_read_head(BUF, dtype=torch.float64)
    attn = rh.attn
    wts = {"W_q": attn.W_q.detach(), "W_k": attn.W_k.detach(),
           "W_v": attn.W_v.detach(), "W_o": attn.W_o.detach()}
    for p in (attn.W_q, attn.W_k, attn.W_v, attn.W_o):
        p.requires_grad_(True)
    out = attn(rh.x)                     # (1, S, 40)
    target = out[0, 1:, rh.d_pos:].sum()  # sum of all read bits
    target.backward()
    grads = {n: t.grad.clone() for n, t in
             (("W_q", attn.W_q), ("W_k", attn.W_k),
              ("W_v", attn.W_v), ("W_o", attn.W_o))}
    for p in (attn.W_q, attn.W_k, attn.W_v, attn.W_o):
        p.requires_grad_(False)
    designed = {n: (wts[n] != 0) for n in grads}    # the 80 designed positions
    return grads, designed


def topk_pr(vals, true_mask, k):
    """top-k by |vals|; precision vs a boolean true-set."""
    v = vals.flatten().abs()
    tk = torch.topk(v, k).indices
    hit = true_mask.flatten()[tk].float().mean().item()
    # recall: fraction of the true set inside top-k
    rec = (true_mask.flatten()[tk].float().sum() / true_mask.sum()).item()
    return hit, rec


def score_t4():
    res = {}

    # ---- READ head -------------------------------------------------------
    g, designed = read_head_weight_grads()
    # grad mass on designed vs off-designed positions
    rows = []
    for n in g:
        on = g[n].abs()[designed[n]]
        off = g[n].abs()[~designed[n]]
        # T2 patching says: ALL these are causally INERT for self-reads
        # (residual redundancy).  Do gradients claim importance anyway?
        rows.append({
            "matrix": n, "nnz_designed": int(designed[n].sum()),
            "grad_mass_on_designed": float(on.sum()),
            "grad_mass_off_designed": float(off.sum()),
            "patch_verdict": "causally INERT (T2)",
        })
    res["read_head"] = {
        "note": ("all 80 designed weights are patch-inert for self-reads "
                 "(T2 residual redundancy); gradient magnitude on them:"),
        "rows": rows,
    }

    # ---- ALU MUL (matrix FFN) -------------------------------------------
    alu = build_alu_ffn()
    g2 = torch.Generator().manual_seed(5)
    N = 256
    a = torch.randint(0, 1 << 16, (N,), generator=g2).double()
    b = torch.randint(0, 1 << 16, (N,), generator=g2).double()
    X = torch.zeros(N, alu.W_up.shape[1], dtype=torch.float64)
    X[:, 9] = a; X[:, 11] = b                       # a_lo16, b_lo16
    W_up = alu.W_up.clone().requires_grad_(True)
    W_gate = alu.W_gate.clone().requires_grad_(True)
    W_down = alu.W_down.clone().requires_grad_(True)
    b_up = alu.b_up.clone().requires_grad_(True)
    b_gate = alu.b_gate.clone().requires_grad_(True)
    up = X @ W_up.T + b_up
    gate = X @ W_gate.T + b_gate
    h = F.silu(up) * gate
    y = h @ W_down.T
    # §593 lo*lo half-product readout: down routes node -> a_lo16 input lane;
    # the product = (h_pos + h_neg) / S ... read the target as the sum of the
    # two lo*lo node outputs (the designed half-product):
    i_pos = alu.unit_names.index("mul_lo16xlo16_pos")
    i_neg = alu.unit_names.index("mul_lo16xlo16_neg")
    target = h[:, i_pos].sum() + h[:, i_neg].sum()
    target.backward()

    # causal set = W_up rows of the lo*lo half-product units ONLY (the units
    # that compute the scored target), on their operand lanes
    lo_units = [i for i, n in enumerate(alu.unit_names)
                if n.startswith("mul_lo16xlo16")]
    true_wup = torch.zeros_like(W_up, dtype=torch.bool)
    true_wup[lo_units] = True
    true_wup = true_wup & (alu.W_up != 0)

    prec, rec = topk_pr(W_up.grad, true_wup, int(true_wup.sum()))
    # IG on the up-weights of the mul family along the path W=0 -> W
    alphas = torch.linspace(0, 1, 32)
    ig = torch.zeros_like(W_up)
    for al_ in alphas[1:-1]:
        Wu = alu.W_up.clone() * al_
        Wu.requires_grad_(True)
        hh = F.silu(X @ Wu.T + alu.b_up) * (X @ alu.W_gate.T + alu.b_gate)
        (hh[:, i_pos].sum() + hh[:, i_neg].sum()).backward()
        ig += Wu.grad
    ig *= (1.0 / len(alphas))
    prec_ig, rec_ig = topk_pr(ig, true_wup, int(true_wup.sum()))

    # negative control: does gradient ALSO highlight the add/cmp families?
    other_mass = W_up.grad.abs()[~true_wup].sum().item()
    res["alu_mul"] = {
        "target": "§593 lo*lo half-product (matrix FFN)",
        "true_causal_positions_W_up": int(true_wup.sum()),
        "input_grad_topk_precision": prec, "recall": rec,
        "integrated_grad_topk_precision": prec_ig, "recall": rec_ig,
        "grad_mass_off_causal": other_mass,
    }
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    r = score_t4()
    with open(os.path.join(OUT, "t4_gradients.json"), "w") as f:
        json.dump(r, f, indent=2, default=str)
    print(json.dumps(r, indent=2, default=str))
