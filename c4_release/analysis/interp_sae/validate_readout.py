# validate_readout.py — byte-exactness battery for the STREAM-CONSUMING
# readout (fixed 2026-10-24; before that, readout recomputed results from
# the raw operands and the MLP was output-inert).
#
# Per op: (a) 20k uniform-random (op, a, b>=1, imm<32) tokens, (b) targeted
# edge sets (boundary values, carry/borrow edges, equal operands, pow-2
# divisors, imm 0/31, signed shr).  L-inf vs the 32-bit integer reference
# must be 0 everywhere.  Writes results/validate_readout.json.
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from analysis.interp_sae.minflop_machine import OPS, MinFlopLayerMachine

DT = torch.float64
M32 = 0xFFFFFFFF


def reference(a, b, imm):
    sa = torch.where(a >= 2 ** 31, a - 2 ** 32, a)
    sb = torch.where(b >= 2 ** 31, b - 2 ** 32, b)
    return {
        "ADD": (a + b) & M32, "SUB": (a - b) & M32, "MUL": (a * b) & M32,
        "DIV": a // b, "MOD": a % b, "AND": a & b, "OR": a | b, "XOR": a ^ b,
        "SHL": (a << imm.clamp(0, 31)) & M32,
        "SHR": torch.where(sa < 0, (sa >> imm.clamp(0, 31)) + 2 ** 32,
                           a >> imm.clamp(0, 31)),
        "EQ": (a == b).long(), "LT": (sa < sb).long(),
    }


def edge_operands(g):
    vals = torch.tensor([0, 1, 2, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF,
                         0x80000000, 0xFFFFFFFE, 0xFFFFFFFF,
                         0xFFFFFFFF - 0xFF, 0x7FFFFFFF - 0xFF], dtype=torch.int64)
    # dense a x edge-b and edge-a x dense-b over the same value set
    a = vals.repeat(len(vals))
    b = vals.repeat_interleave(len(vals))
    imm = torch.arange(len(a), dtype=torch.int64) % 32
    return a, b, imm


def main():
    m = MinFlopLayerMachine()
    g = torch.Generator().manual_seed(20261024)
    out = {}
    all_ok = True
    for oi, nm in enumerate(OPS):
        # random battery
        N = 20000
        a = torch.randint(0, 2 ** 32, (N,), generator=g)
        b = torch.randint(1, 2 ** 32, (N,), generator=g)
        imm = torch.randint(0, 32, (N,), generator=g)
        op = torch.full((N,), oi, dtype=torch.int64)
        # targeted batteries per op
        ea, eb, eimm = edge_operands(g)
        if nm in ("ADD", "SUB", "MUL"):
            # carry/borrow/overflow edges: a + b spanning 2^32 k boundaries
            t = torch.randint(0, 2 ** 32, (4096,), generator=g)
            off = torch.randint(-3, 4, (4096,), generator=g)
            base = (torch.randint(0, 4, (4096,), generator=g) * 2 ** 32)
            eb2 = (base + t + off)
            ea = torch.cat([ea, t]); eb = torch.cat([eb, eb2])
            eimm = torch.cat([eimm, torch.zeros(len(t), dtype=torch.int64)])
        if nm in ("DIV", "MOD"):
            # pow-2 divisors, exact divisions, large divisors (tiny recip)
            t = torch.randint(0, 2 ** 32, (2048,), generator=g)
            d = 1 << torch.randint(0, 32, (2048,), generator=g)
            ea = torch.cat([ea, t]); eb = torch.cat([eb, d])
            eimm = torch.cat([eimm, torch.zeros(len(t), dtype=torch.int64)])
            t2 = torch.randint(1, 2 ** 16, (2048,), generator=g)
            q = torch.randint(0, 2 ** 16, (2048,), generator=g)
            ea = torch.cat([ea, q * t2]); eb = torch.cat([eb, t2])
            eimm = torch.cat([eimm, torch.zeros(len(t2), dtype=torch.int64)])
            t3 = torch.randint(2 ** 30, 2 ** 32, (1024,), generator=g)
            ea = torch.cat([ea, torch.randint(0, 2 ** 32, (1024,), generator=g)])
            eb = torch.cat([eb, t3])
            eimm = torch.cat([eimm, torch.zeros(1024, dtype=torch.int64)])
        if nm in ("EQ", "LT", "SUB", "XOR"):
            eqa = torch.randint(0, 2 ** 32, (2048,), generator=g)
            ea = torch.cat([ea, eqa, eqa, (eqa + 1) & M32, (eqa - 1) & M32])
            eb = torch.cat([eb, eqa, (eqa + 1) & M32, eqa, eqa])
            eimm = torch.cat([eimm, torch.zeros(4 * 2048, dtype=torch.int64)])
        if nm in ("SHL", "SHR"):
            for iv in (0, 1, 15, 16, 31):
                ea = torch.cat([ea, torch.randint(0, 2 ** 32, (1024,), generator=g)])
                eb = torch.cat([eb, torch.ones(1024, dtype=torch.int64)])
                eimm = torch.cat([eimm, torch.full((1024,), iv, dtype=torch.int64)])
        if nm == "SHR":     # negative (>= 0x80000000) shift-outs
            hi = torch.randint(2 ** 31, 2 ** 32, (2048,), generator=g)
            ea = torch.cat([ea, hi]); eb = torch.cat([eb, torch.ones(2048, dtype=torch.int64)])
            eimm = torch.cat([eimm, torch.randint(0, 32, (2048,), generator=g)])
        eb = eb.clamp(min=1)
        op = torch.cat([op, torch.full((len(ea),), oi, dtype=torch.int64)])
        a = torch.cat([a, ea]); b = torch.cat([b, eb]); imm = torch.cat([imm, eimm])

        f = m(op, a, b, imm)
        got = f["out"].round().to(torch.int64)
        ref = reference(a, b, imm)[nm]
        li_r = int((got[:N] - ref[:N]).abs().max())
        li_e = int((got[N:] - ref[N:]).abs().max())
        ok = li_r == 0 and li_e == 0
        all_ok &= ok
        out[nm] = dict(n_random=N, n_edge=len(a) - N,
                       linf_random=li_r, linf_edge=li_e, ok=ok)
        print(f"{nm:4s} random {li_r}  edge {li_e}  "
              f"(n={N}+{len(a) - N}){'  OK' if ok else '  *** FAIL'}", flush=True)
    # full mixed dispatch check (mux from the op one-hot)
    N = 20000
    a = torch.randint(0, 2 ** 32, (N,), generator=g)
    b = torch.randint(1, 2 ** 32, (N,), generator=g)
    imm = torch.randint(0, 32, (N,), generator=g)
    op = torch.randint(0, len(OPS), (N,), generator=g)
    f = m(op, a, b, imm)
    got = f["out"].round().to(torch.int64)
    ref = reference(a, b, imm)
    worst = 0
    for oi, nm in enumerate(OPS):
        sel = op == oi
        worst = max(worst, int((got[sel] - ref[nm][sel]).abs().max()))
    out["MIXED_DISPATCH"] = dict(n=N, linf=worst, ok=worst == 0)
    all_ok &= worst == 0
    print(f"MIX  random dispatch {worst}  (n={N}){'  OK' if worst == 0 else '  *** FAIL'}")
    out["ALL_OK"] = bool(all_ok)
    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, "validate_readout.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("saved -> analysis/interp_sae/results/validate_readout.json")
    print("VERDICT:", "byte-exact everywhere" if all_ok else "FAILURES PRESENT")


if __name__ == "__main__":
    main()
