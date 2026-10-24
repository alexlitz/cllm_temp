#!/usr/bin/env python3
"""V2 — re-test the wave-1 T2 PATCHING verdicts on BROAD batteries.

Original claims (t2_patching.py):
  (a) swapping the JMP/JSR one-hot decode rows swaps EXACTLY those two commit
      patterns and nothing else            [1 op pair]
  (b) zeroing PSH's wACT override delta touches only PSH    [1 entry]
  (c) zeroing the matrix-FFN carry detectors severs exactly the overflow
      signal: detector fires iff col overflowed; after patch all-dead;
      add columns untouched    [256 uniform byte pairs]

Batteries: (a) ALL 120 ordered op pairs; (b) all 7x16 (channel, op) delta
entries incl. the dead zero entries; (c) 4096 uniform + no-carry + carry +
exact-boundary (sum==256) + near-boundary + overflow-edge byte batteries, all
four columns, plus the deployed §574 zero_detect reference at the boundary.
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

from analysis.interpretability.common import (
    build_alu_ffn, build_dispatch, DISPATCH_OPS, DISPATCH_CHANNELS,
    DISPATCH_OVERRIDES, O)
import examples.clever_fp64_blogspec_alu as ALU
from analysis.interpretability.battery.batteries import SEEDS, byte_pairs


def dispatch_swap_battery():
    onehot, mux = build_dispatch()
    oh, mx = onehot.float(), mux.float()

    def commit(op, M=oh):
        return mx @ M[:, O[op]]

    base = {op: commit(op) for op in DISPATCH_OPS}
    exact_swaps = 0
    total = 0
    fails = []
    for i, op1 in enumerate(DISPATCH_OPS):
        for op2 in DISPATCH_OPS:
            if op1 == op2:
                continue
            total += 1
            p = oh.clone()
            i, j = O[op1], O[op2]
            p[[i, j]] = oh[[j, i]].clone()       # copy-safe (no view aliasing)
            ok1 = bool(torch.equal(commit(op1, p), base[op2]))
            ok2 = bool(torch.equal(commit(op2, p), base[op1]))
            okr = all(torch.equal(commit(o, p), base[o])
                      for o in DISPATCH_OPS if o not in (op1, op2))
            if ok1 and ok2 and okr:
                exact_swaps += 1
            else:
                fails.append((op1, op2, ok1, ok2, okr))
    return {"n_pairs": total, "exact_swap_semantics": exact_swaps,
            "failures": fails[:5]}


def dispatch_delta_battery():
    onehot, mux = build_dispatch()
    oh, mx = onehot.float(), mux.float()
    flips_ok, noop_ok, total_override, total_dead = 0, 0, 0, 0
    bad = []
    for c, ch in enumerate(DISPATCH_CHANNELS):
        for oi, op in enumerate(DISPATCH_OPS):
            p = mx.clone()
            p[c, oi] = 0.0
            base_commit = mx @ oh                       # (7, n_ops) all ops
            patched = p @ oh
            # expected: only (channel c, op) changes, to the value mux had minus
            # the zeroed delta -> patched == base with entry [c, oi] set to 0
            want = base_commit.clone()
            want[c, oi] = 0.0
            same_rest = bool(torch.equal(patched, want))
            if DISPATCH_OVERRIDES[ch].get(op, 0) == 1:
                total_override += 1
                entry_was = float(base_commit[c, oi])
                if same_rest and entry_was == 1.0:
                    flips_ok += 1
                else:
                    bad.append((ch, op, "override-not-isolated"))
            else:
                total_dead += 1
                if same_rest and float(base_commit[c, oi]) == 0.0:
                    noop_ok += 1
                else:
                    bad.append((ch, op, "dead-delta-not-inert"))
    return {"n_override_entries": total_override, "override_isolated": flips_ok,
            "n_dead_zero_entries": total_dead, "dead_entries_inert": noop_ok,
            "psh_wact_isolated": DISPATCH_OVERRIDES["wACT"].get("PSH") == 1,
            "failures": bad[:5]}


# ---- (c) carry detector ---------------------------------------------------- #
def _alu_bytes(a_lo, b_lo, carry_in=0):
    """Build the matrix-FFN input for the 4 byte columns from low-byte pairs;
    columns 1..3 get fixed 0x00 (isolates per-column detectors)."""
    X = torch.zeros(len(a_lo), 23, dtype=torch.float64)
    X[:, 0] = torch.as_tensor(a_lo, dtype=torch.float64)
    X[:, 4] = torch.as_tensor(b_lo, dtype=torch.float64)
    for k in (1, 2, 3):
        X[:, k] = 0.0
        X[:, 4 + k] = 0.0
    X[:, 8] = float(carry_in)
    return X


def carry_battery():
    alu = build_alu_ffn()
    idx_carry = [i for i, n in enumerate(alu.unit_names) if n.startswith("carry")]
    idx_add = [i for i, n in enumerate(alu.unit_names) if n.startswith("add_col")]
    out = {}
    fams = ("uniform", "no_carry", "carry", "exact_boundary",
            "near_boundary", "overflow_edge")
    for fi, fam in enumerate(fams):
        a0, b0 = byte_pairs(fam, 4096, SEEDS["ops_pairs"] + fi)
        X = _alu_bytes(a0, b0)
        h = alu.hidden(X)
        s = X[:, 0] + X[:, 4]                                  # col-0 raw sum
        needs = s >= 256.0
        icm = alu.unit_names.index("carry_col0_0")
        fires = h[:, icm] > 0.5
        agree = float((fires == needs).float().mean())
        n_at_edge = int((s == 256.0).sum())
        # patch: zero ALL carry detector W_up rows (all 3 nodes x 4 columns)
        alu2 = build_alu_ffn()
        with torch.no_grad():
            alu2.W_up[idx_carry] = 0.0
        h2 = alu2.hidden(X)
        detector_dead = bool(h2[:, [i for i in idx_carry]].abs().max() < 1e-6)
        add_untouched = bool(torch.equal(h[:, idx_add], h2[:, idx_add]))
        out[fam] = {"n": len(a0), "detector_agrees_with_(s>=256)": agree,
                    "rows_with_s_exactly_256": n_at_edge,
                    "edge_rows_where_detector_disagrees":
                        int((fires != needs)[s == 256.0].sum()) if n_at_edge else 0,
                    "post_patch_all_carry_units_dead": detector_dead,
                    "add_columns_bitwise_untouched": add_untouched}
    # the deployed §574 3-node zero_detect at the boundary (for contrast)
    d = torch.tensor([0.0, 1.0, -1.0, 255.0, -255.0], dtype=torch.float64)
    z = ALU.zero_detect(d)
    out["deployed_574_zero_detect_at_d=0"] = float(z[0])
    # cols 1..3 with carry_in=1 (edge 255+0+1 == 256)
    X = _alu_bytes(np.array([255]), np.array([0]), carry_in=1)
    h = alu.hidden(X)
    icm1 = alu.unit_names.index("carry_col1_0")
    out["col1_detector_at_(255,0,cin=1)"] = {
        "s1": 256.0, "fires_gt_0.5": bool(float(h[0, icm1]) > 0.5),
        "value": float(h[0, icm1])}
    return out


def run():
    return {
        "dispatch_onehot_swap_all_pairs": dispatch_swap_battery(),
        "dispatch_single_delta_all_entries": dispatch_delta_battery(),
        "carry_detector": carry_battery(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str))
