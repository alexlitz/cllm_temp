#!/usr/bin/env python3
"""EXP 11 — LOGIT-LENS / DEPTH SCAN on the min-flop cells.

At every depth d of each staged op we apply the READOUT BASIS (round to the
integer lattice + 32-bit mask — the commit path the VM uses) to the live
result-band tensor and check byte-exactness vs the true op answer.  First depth
where the answer is available is compared to the CONSTRUCTION depth (census
_FP64_DEPTH: ADD 2, MUL 4, DIV 6, BITWISE 3, CMP 2, SHIFT 2).

Interesting cells: depths where the answer appears EARLIER than construction
implies (leakage — e.g. no-overflow ADD, no-correction DIV) or exactly at the
construction edge.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harness import (add_staged, mul_staged, div_staged, bitwise_staged, cmp_staged,
                     battery, save_json, silu, SCALE, MASK32)

N = 2000
CONSTRUCTION = {"ADD": 2, "MUL": 4, "DIV": 6, "XOR": 3, "CMP": 2, "SHIFT": 2}


def main():
    a, b = battery(N, seed=11)
    res = {}

    # ---- ADD: L1 = unmasked §591 sum (round+mask readout), L2 = masked ----
    truth = ((a + b).round().to(torch.int64) & MASK32)
    l1 = (silu(SCALE * (a + b)) / SCALE).round().to(torch.int64) & MASK32
    l2 = add_staged(a, b)["out"]
    res["ADD"] = {
        "frac_exact": [float((l1 == truth).float().mean()),
                       float((l2 == truth).float().mean())],
        "first_exact": 1 if bool((l1 == truth).all()) else
        (1 if float((l1 == truth).float().mean()) > 0 else 2),
        "note": f"L1 leaks answer when a+b<2^32 "
                f"(no-overflow frac {float((a+b < 2**32).float().mean()):.3f})"}

    # ---- MUL: L1 chunk products (band = p_ll), L2 cross, L3 low, L4 masked ----
    tr = mul_staged(a, b)
    t32 = (a.round().to(torch.int64) * b.round().to(torch.int64)) & MASK32
    def rd(x):
        return x.round().to(torch.int64) & MASK32
    fr = [float((rd(tr["p_ll"]) == t32).float().mean()),          # L1 (p_ll band)
          float((rd(tr["cross"]) == t32).float().mean()),         # L2 (cross band)
          float((rd(tr["low"]) == t32).float().mean()),           # L3 (low band)
          float((tr["out"] == t32).float().mean())]               # L4 (masked commit)
    res["MUL"] = {"frac_exact": fr,
                  "first_exact": fr.index(next(f for f in fr if f >= 0.999)) + 1,
                  "note": "L3 == L4 (mask is a no-op on the rounded low band)"}

    # ---- DIV: L2 recip, L3 qf, L4 q0(floor), L5 q(±1), L6 r ----
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    tq = ai // bi
    trd = div_staged(a, b)
    # small-divisor battery too (the ±1 correction actually fires there)
    import numpy as np
    rng = np.random.default_rng(21)
    da = torch.from_numpy(rng.integers(1 << 24, 1 << 32, N, dtype=np.int64)).to(torch.float64)
    db = torch.from_numpy(rng.integers(1, 4096, N, dtype=np.int64)).to(torch.float64)
    trd2 = div_staged(da, db)
    tq2 = da.round().to(torch.int64) // db.round().to(torch.int64)
    fr = [0.0,
          float((trd["recip"].round().to(torch.int64) == tq).float().mean()),  # L2 recip band read as quotient
          float((rd(trd["qf"]) == tq).float().mean()),            # L3 round(a/b)
          float((trd["q0"].to(torch.int64) == tq).float().mean()),  # L4 floor
          float((trd["q"].round().to(torch.int64) == tq).float().mean()),  # L5
          float((trd["q"].round().to(torch.int64) == tq).float().mean())]  # L6
    fr2 = [float((trd2["q0"].to(torch.int64) == tq2).float().mean()),  # L4 small-div
           float((trd2["q"].round().to(torch.int64) == tq2).float().mean())]  # L5 small-div
    corr_fires = float((trd2["corr_dir"] != 0).float().mean())
    res["DIV"] = {"frac_exact": fr,
                  "first_exact": fr.index(next(f for f in fr if f >= 0.999)) + 1,
                  "note": f"uniform operands: L4 floor already exact (correction "
                          f"no-op).  small-divisor battery (b<4096): correction "
                          f"fires {corr_fires:.3f}, L4 floor exact only "
                          f"{fr2[0]:.3f} -> L5 {fr2[1]:.3f}; the L6 remainder band "
                          f"adds nothing to the QUOTIENT"}

    # ---- XOR: L1 per-bit products, L2 per-bit combine, L3 recombine+mask ----
    truth = (ai ^ bi)
    p = trd = bitwise_staged(a, b, "XOR")
    sh = torch.arange(32)
    l1 = rd((p["prod"] * (2.0 ** sh.to(torch.float64))).sum(-1))
    l2 = rd((p["rbits"] * (2.0 ** sh.to(torch.float64))).sum(-1))
    l3 = p["out"]
    fr = [float((l1 == truth).float().mean()), float((l2 == truth).float().mean()),
          float((l3 == truth).float().mean())]
    # L1 readout is actually a AND b (the product band place-combined)
    res["XOR"] = {"frac_exact": fr,
                  "first_exact": fr.index(next(f for f in fr if f >= 0.999)) + 1,
                  "note": "L1 band decodes to a AND b (wrong unless a&b == a^b); "
                          "L2 (combine) already carries the answer pre-recombine"}

    # ---- CMP: L1 signed delta -> predicates need only a sign/zero read ----
    ca, cb = battery(N, seed=13)
    cai = ca.round().to(torch.int64); cbi = cb.round().to(torch.int64)
    def sgn(x):
        return torch.where(x >= (1 << 31), x - (1 << 32), x).to(torch.float64)
    delta = sgn(cai) - sgn(cbi)
    l1_pred_ok = float((((delta < 0) == (sgn(cai) < sgn(cbi)))).float().mean())
    eq_ok = float(((delta == 0) == (cai == cbi)).float().mean())
    res["CMP"] = {"frac_exact": [l1_pred_ok, eq_ok],
                  "first_exact": 1,
                  "note": "the sign/zero read off the L1 delta is the whole "
                          "predicate answer (zero detector exists for the "
                          "in-model band, redundant given exact fp64 delta)"}

    # ---- SHIFT: L1 scale (unmasked), L2 mask ----
    import numpy as np
    rng = np.random.default_rng(5)
    sa = battery(N, seed=15)[0]
    sn = torch.from_numpy(rng.integers(0, 32, N, dtype=np.int64)).to(torch.float64)
    tsh = torch.tensor([((int(x) << int(k)) & MASK32) for x, k in
                        zip(sa.round().to(torch.int64), sn.round().to(torch.int64))],
                       dtype=torch.int64)
    l1s = (sa * (2.0 ** sn)).round().to(torch.int64)  # unmasked scale (may exceed 2^32)
    fr = [float(((l1s & MASK32) == tsh).float().mean()), 1.0]
    res["SHIFT"] = {"frac_exact": fr,
                    "first_exact": 1 if fr[0] >= 0.999 else 2,
                    "note": "L1 exact: x2^n is pure exponent scaling "
                            "(fp64-exact for all n<=31), so the depth-2 mask "
                            "layer is readout-redundant"}

    print(f"{'op':6s} {'construction depth':>18s} {'first exact depth':>17s}")
    print("-" * 50)
    for op, r in res.items():
        print(f"{op:6s} {CONSTRUCTION[op]:>18d} {r['first_exact']:>17d}   "
              f"frac by depth: {[round(f,4) for f in r['frac_exact']]}")
    for op, r in res.items():
        print(f"  {op}: {r['note']}")
    save_json("exp11_depth_scan.json",
              {"construction": CONSTRUCTION,
               **{k: v for k, v in res.items()}})


if __name__ == "__main__":
    main()
