#!/usr/bin/env python3
"""V5 — re-test "§593's SCALE is causally inert at 16-bit operand width".

Original claim (t2_patching.py, 512 uniform 16-bit pairs, patch SCALE 1e6->1):
"changes NO product ... NO-EFFECT for 16-bit operands — the SCALE constant is
causally inert at this operand width (matters only for tiny operands)".

Mechanism: (silu(Sa)+silu(-Sa))·b/S = a·tanh(Sa/2)·b / ... -> at S=1 the
product is a·tanh(a/2)·b; the tanh deficit rounds away only once BOTH operands
are large enough.  Batteries (deployed MulCell, C4_OPT_MUL_LEAN=0 so the
6-weight motif is live, SCALE patched in-process like t2):
  uniform16 (5000), 32-bit (2000), exhaustive 0..63 x 0..63, boundary16 grid,
  tiny 0..15 grid; SCALE in {1e6 (ref), 1e4, 1e2, 1}.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_BAT = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import examples.clever_fp64_blogspec_alu as ALU
from examples.clever_fp64_blogspec_alu import MulCell
from analysis.interpretability.battery.batteries import SEEDS, operand_pairs


def _products(cell, a, b):
    """MulCell on numpy int64 operands -> exact python ints (64-bit product)."""
    at = torch.as_tensor(a.tolist(), dtype=torch.float64)
    bt = torch.as_tensor(b.tolist(), dtype=torch.float64)
    prod = cell(at, bt)
    return [int(x) for x in prod.tolist()]


def _measure(a, b, scale):
    old_scale, old_lean = ALU.SCALE, os.environ.get("C4_OPT_MUL_LEAN")
    os.environ["C4_OPT_MUL_LEAN"] = "0"          # the ORIGINAL 6-weight motif
    ALU.SCALE = scale
    try:
        got = _products(MulCell(), a, b)
    finally:
        ALU.SCALE = old_scale
        if old_lean is None:
            os.environ.pop("C4_OPT_MUL_LEAN", None)
        else:
            os.environ["C4_OPT_MUL_LEAN"] = old_lean
    want = [int(x) * int(y) for x, y in zip(a.tolist(), b.tolist())]
    wrong = sum(1 for g, w in zip(got, want) if g != w)
    dev = [abs(g - w) for g, w in zip(got, want)]
    return {"n": len(want), "wrong_products": wrong,
            "frac_wrong": wrong / len(want),
            "max_abs_dev": max(dev) if dev else 0,
            "median_abs_dev_nonzero": float(np.median([d for d in dev if d])
                                            if any(dev) else 0.0)}


def run():
    out = {}
    batteries = [
        ("uniform16", 5000, SEEDS["scale"]),
        ("uniform32", 2000, SEEDS["scale"] + 1),
        ("small64_exhaustive", 0, SEEDS["scale"] + 2),   # 0..63 x 0..63
        ("tiny16_exhaustive", 0, SEEDS["scale"] + 3),    # 0..15 x 0..15
        ("boundary16_grid", 0, SEEDS["scale"] + 4),
    ]
    # reference correctness at SCALE=1e6 (must be 0 wrong everywhere)
    for name, n, seed in batteries:
        fam = {"small64_exhaustive": "small64",
               "tiny16_exhaustive": "tiny16",
               "boundary16_grid": "boundary16"}.get(name, name)
        a, b = operand_pairs(fam, n, seed)
        out[f"{name}/SCALE=1e6_ref"] = _measure(a, b, 1.0e6)
    # patched scales
    for name, n, seed in batteries:
        fam = {"small64_exhaustive": "small64",
               "tiny16_exhaustive": "tiny16",
               "boundary16_grid": "boundary16"}.get(name, name)
        a, b = operand_pairs(fam, n, seed)
        for scale in (1.0, 1.0e2, 1.0e4):
            out[f"{name}/SCALE={scale:g}"] = _measure(a, b, scale)
    # the failure region at SCALE=1: exhaustive over 0..63
    a, b = operand_pairs("small64", 0, SEEDS["scale"] + 5)
    m = _measure(a, b, 1.0)
    bad = np.array([g != w for g, w in
                    zip(_products_with_scale1(a, b), [int(x) * int(y) for x, y
                                                      in zip(a, b)])])
    grid = bad.reshape(64, 64)
    # largest operand pair that still fails (per axis)
    fa = np.where(grid.any(axis=1))[0]
    fb = np.where(grid.any(axis=0))[0]
    out["scale1_failure_region"] = {
        **{k: v for k, v in m.items() if k != "n"},
        "max_a_with_failure": int(fa.max()) if len(fa) else None,
        "max_b_with_failure": int(fb.max()) if len(fb) else None,
        "all_pairs_with_a_ge_8_and_b_ge_8_exact":
            bool(not grid[8:, 8:].any()),
        "a_in_0..7_b_any_failure_frac": float(grid[:8].mean()),
    }
    return out


def _products_with_scale1(a, b):
    old_scale, old_lean = ALU.SCALE, os.environ.get("C4_OPT_MUL_LEAN")
    os.environ["C4_OPT_MUL_LEAN"] = "0"
    ALU.SCALE = 1.0
    try:
        return _products(MulCell(), a, b)
    finally:
        ALU.SCALE = old_scale
        if old_lean is None:
            os.environ.pop("C4_OPT_MUL_LEAN", None)
        else:
            os.environ["C4_OPT_MUL_LEAN"] = old_lean


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
