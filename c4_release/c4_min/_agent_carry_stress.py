#!/usr/bin/env python3
r"""_agent_carry_stress — pin down the EXACT fp32 byte-exactness of the HIER carry chain
(compile_hier_carry_a/a2/b/c/c2 + byte_split_hier + nibble_split) on the genuine vanilla
VanillaLayout, for HIGH-SP stress values (V near 0x10000).

We build the ACTUAL compiled FFN specs (C4_HIER_BYTESPLIT=1), run each spec through the
REAL additive sparse-FFN forward in fp32 (silu-gate * up, residual add — the same math the
model.forward uses), and check the resulting OUT_NIB nibbles vs the exact
``(V >> (4*j)) & 0xF``.  This is the honest carry-floor byte-exactness gate: the task's
"99.94% (fp32) vs 100% (fp64)" residual lives HERE.

Run modes:
  --dtype float32   (the fast path — must be 100% byte-exact for the fix to close)
  --dtype float64   (the reference — always exact)
"""
from __future__ import annotations
import argparse
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ["C4_HIER_BYTESPLIT"] = "1"   # MUST be set before importing the layout

import torch
import torch.nn.functional as Fn

import c4_min.qwen_vanilla_vm as VV
from c4_min.nibble_vm import S, SILU_S, RELU_S

CAM_REGS = VV.CAM_REGS   # ["PC","AX","SP","BP","STACK0"]


def _ffn_forward(x, spec, dtype):
    """One additive sparse-FFN block forward in `dtype`:  x += (silu(x@Wg + bg) is the
    SILU identity? NO — the model uses silu(gate)*up form.  Match nibble_alu32/_bake:
    the ffn does  h = silu(x@W_up^T + b_up) * (x@W_gate^T + b_gate) ; x += h @ W_down^T.
    (In these specs W_up is the SILU/relu 'up' path and W_gate carries the value.)"""
    W_up = spec["W_up"].to(dtype)
    b_up = spec["b_up"].to(dtype)
    W_gate = spec["W_gate"].to(dtype)
    b_gate = spec["b_gate"].to(dtype)
    W_down = spec["W_down"].to(dtype)
    up = x @ W_up.t() + b_up
    gate = x @ W_gate.t() + b_gate
    h = Fn.silu(up) * gate
    return x + h @ W_down.t()


def run(dtype_name="float32", verbose=False):
    dtype = {"float32": torch.float32, "float64": torch.float64}[dtype_name]
    subset, cs = VV.SUBSET_FULL, 24
    VL = VV.VanillaLayout(cs, subset)
    L = VL.L
    dim = VL.D_used + 1
    W = VL.REG_WIDTH
    val_lanes = VV._reg_val_lanes(L)

    # The full carry->byte->nibble chain, in order (matches _lean_ffn_specs HIER path).
    chain = [
        ("hier-carry-a",   VV.compile_hier_carry_a(VL, dim)),
        ("hier-carry-a2",  VV.compile_hier_carry_a2(VL, dim)),
        ("hier-carry-b",   VV.compile_hier_carry_b(VL, dim)),
        ("hier-carry-c",   VV.compile_hier_carry_c(VL, dim)),
        ("hier-carry-c2",  VV.compile_hier_carry_c2(VL, dim)),
        ("byte-split-hier", VV.compile_byte_split_hier(VL, dim)),
        ("nibble-split",   VV.compile_nibble_split(VL, dim)),
    ]

    # HIGH-SP stress battery (the values that currently break fp32): SP/BP reach 0x10000.
    stress = [0x10000, 0xFFFF, 0xFFFE, 0xFF00, 0xFEFF, 0x8000, 0x7FFF, 0x0100,
              0x00FF, 0xABCD, 43981, 65280, 65535, 65534, 61680, 0xFFF0, 0xFF01,
              0xFEFE, 0xC0DE, 0xDEAD, 0xBEEF, 0xF0F0, 0x0F0F, 0x1234, 0x4321,
              0xE000, 0xE001, 0xEFFF, 0xF000, 0xF001]
    # also a dense sweep near the byte boundaries that trip the -256*floor cancellation
    for base in (0x10000, 0xFF00, 0xFE00, 0xE000):
        for d in range(-4, 5):
            v = base + d
            if 0 <= v <= 0x10000:
                stress.append(v)
    stress = sorted(set(v for v in stress if 0 <= v <= 0x10000))

    print(f"=== HIER carry byte-exactness stress ({dtype_name}) — {len(stress)} values, "
          f"W={W} nibbles/reg ===")
    total = 0
    fails = 0
    worst_linf = 0.0
    fail_examples = []
    for V in stress:
        # build the initial residual band: set every reg's value lane to V (worst-case:
        # all 5 regs carry the high-SP value simultaneously so the packed reduction is
        # maximally loaded).
        x = torch.zeros(1, dim, dtype=dtype)
        x[0, L.ONE] = 1.0
        for reg in CAM_REGS:
            x[0, val_lanes[reg]] = float(V)
        for _name, spec in chain:
            x = _ffn_forward(x, spec, dtype)
        # check OUT_NIB nibbles for each register.
        exp_nibs = [(V >> (4 * j)) & 0xF for j in range(W)]
        for ri, reg in enumerate(CAM_REGS):
            got = [float(x[0, VL.out_nib(ri, j)]) for j in range(W)]
            got_round = [int(round(g)) for g in got]
            linf = max(abs(g - e) for g, e in zip(got, exp_nibs))
            worst_linf = max(worst_linf, linf)
            total += 1
            if got_round != exp_nibs:
                fails += 1
                if len(fail_examples) < 12:
                    fail_examples.append((V, reg, exp_nibs, got_round,
                                          [round(g, 3) for g in got]))
    print(f"  cases: {total}  fails(round): {fails}  worst nibble L-inf: {worst_linf:.4f}  "
          f"({'100% BYTE-EXACT' if fails == 0 else f'{100*(1-fails/total):.2f}% (FAILS)'})")
    for V, reg, exp, got, raw in fail_examples:
        print(f"    FAIL V=0x{V:05X} {reg}: exp={exp} got={got} raw={raw}")
    return dict(total=total, fails=fails, worst_linf=worst_linf,
                byte_exact=(fails == 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    run(args.dtype, args.verbose)
