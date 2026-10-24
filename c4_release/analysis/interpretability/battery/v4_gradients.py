#!/usr/bin/env python3
"""V4 — re-test the wave-1 T4 GRADIENT verdicts on BROAD batteries.

Original claims (t4_gradients.py, ONE hand-built buffer BUF):
  (a) READ-head off-designed W_v grad mass (3488) EXCEEDS on-designed (288)
      (same for W_o: 2016 vs 288) — sensitivity to weights that could exist,
      not importance of ones that do.
  (b) the §593 neg node gets ~0 gradient (SiLU saturated) -> top-2 precision
      0.50 on the mul family.

Batteries: (a) 100 random 16-byte + 100 random 64-byte buffers (fp64 forward +
backward each); report per-buffer on/off mass and the fraction of buffers with
off > on.  (b) uniform16 (4096), tiny (exhaustive 0..15), boundary, zipf, plus
fractional operands 1e-6..1e-3 to locate the saturation boundary.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis.interpretability.common import build_read_head, build_alu_ffn
from analysis.interpretability.battery.batteries import (
    SEEDS, byte_buffers, operand_pairs, WAVE1_BUF)


def _read_grad_masses(buf):
    rh = build_read_head(buf, dtype=torch.float64)
    attn = rh.attn
    designed = {}
    for p, n in ((attn.W_q, "W_q"), (attn.W_k, "W_k"),
                 (attn.W_v, "W_v"), (attn.W_o, "W_o")):
        designed[n] = (p.detach() != 0)
        p.requires_grad_(True)
    out = attn(rh.x)
    out[0, 1:, rh.d_pos:].sum().backward()
    res = {}
    for p, n in ((attn.W_q, "W_q"), (attn.W_k, "W_k"),
                 (attn.W_v, "W_v"), (attn.W_o, "W_o")):
        g = p.grad.abs()
        m = designed[n]
        res[n] = {"on_designed": float(g[m].sum()),
                  "off_designed": float(g[~m].sum())}
        p.requires_grad_(False)
    return res


def read_head_grad_battery():
    out = {}
    for size in (16, 64):
        bufs = byte_buffers("uniform", 100, size, SEEDS["grads"] + size)
        rows = [_read_grad_masses(b) for b in bufs]
        per = {}
        for n in ("W_q", "W_k", "W_v", "W_o"):
            on = np.array([r[n]["on_designed"] for r in rows])
            off = np.array([r[n]["off_designed"] for r in rows])
            per[n] = {
                "on_mass_median": float(np.median(on)),
                "off_mass_median": float(np.median(off)),
                "off_gt_on_frac": float((off > on).mean()),
            }
        out[f"uniform_{size}B_x100"] = per
    # regression check: wave-1's own BUF reproduces the original numbers
    out["wave1_BUF_regression"] = _read_grad_masses(WAVE1_BUF)
    return out


def neg_node_grad_battery():
    """|grad| at the §593 neg node's up-weight vs the pos node's, per battery."""
    alu = build_alu_ffn()
    i_pos = alu.unit_names.index("mul_lo16xlo16_pos")
    i_neg = alu.unit_names.index("mul_lo16xlo16_neg")

    def grads(a_f, b_f):
        N = len(a_f)
        X = torch.zeros(N, alu.W_up.shape[1], dtype=torch.float64)
        X[:, 9] = torch.as_tensor(a_f, dtype=torch.float64)
        X[:, 11] = torch.as_tensor(b_f, dtype=torch.float64)
        W_up = alu.W_up.clone().requires_grad_(True)
        h = F.silu(X @ W_up.T + alu.b_up) * (X @ alu.W_gate.T + alu.b_gate)
        (h[:, i_pos].sum() + h[:, i_neg].sum()).backward()
        gp = float(W_up.grad[i_pos].abs().sum())
        gn = float(W_up.grad[i_neg].abs().sum())
        return gp, gn

    out = {}
    for i, fam in enumerate(("uniform16", "tiny16", "boundary16", "zipf16")):
        n = 0 if fam in ("tiny16", "boundary16") else 4096
        a, b = operand_pairs(fam, n, SEEDS["grads"] + 50 + i)
        gp, gn = grads(a, b)
        out[fam] = {"n": len(a), "pos_node_grad_mass": gp,
                    "neg_node_grad_mass": gn,
                    "neg_to_pos_ratio": gn / gp if gp else float("nan"),
                    "n_rows_with_a_eq_0": int((a == 0).sum())}
    # where the nonzero neg-grad mass comes from: only a == 0 rows
    a0 = np.arange(0, 4)
    gp0, gn0 = grads(a0, np.ones_like(a0) * 7.0)
    a1 = np.arange(1, 5)
    gp1, gn1 = grads(a1, np.ones_like(a1) * 7.0)
    out["neg_grad_source"] = {
        "a_in_0..3": {"neg_mass": gn0},
        "a_in_1..4": {"neg_mass": gn1},
        "note": "silu'(-S*a) = 0.5 exactly at a=0; identically 0 for a >= 1"}
    # saturation boundary: fractional operand a (not integers the machine uses)
    for a_val in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
        gp, gn = grads(np.array([a_val]), np.array([1.0]))
        out[f"fractional_a={a_val:g}"] = {
            "pos_node_grad_mass": gp, "neg_node_grad_mass": gn,
            "neg_to_pos_ratio": gn / gp if gp else float("nan")}
    # the hidden activation itself: silu(-SCALE*a) is EXACTLY -0.0 for a >= 1
    a = np.arange(0, 16, dtype=np.float64)
    hid = F.silu(-1.0e6 * torch.as_tensor(a))
    out["silu_neg_node_hidden_0..15"] = {
        "values": [float(x) for x in hid],
        "all_exactly_zero": bool((hid == 0).all())}
    return out


def run():
    return {
        "read_head_weight_grads": read_head_grad_battery(),
        "neg_node_grads": neg_node_grad_battery(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
