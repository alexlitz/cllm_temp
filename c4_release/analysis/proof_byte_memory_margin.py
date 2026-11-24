"""proof_byte_memory_margin.py — the latest-wins CAM margin with write-ordinal keys
(docs/PROOF_BYTE_MEMORY.md, section M).

The BUILT cell (``MemoryCAMCell.read``) selects by hard argmax-last-occurrence; its
softmax (temp T = match_temp, read from the built cell) is computed and unused,
and on a duplicate address it averages (E6 note: soft read of "1 then 2" = 1.5).
This file answers: if the select is realised as a SOFTMAX with a write-ordinal
key, over which row-count range is it latest-wins exact?

Design (NOT built):  row j (1-based append ordinal, j = 1..N) has logit
    l_j = T * score_j + lam * j          (score_j = # matching nibbles, 0..8)
plus one sink row (value 0) with logit  l_s = 7*T + lam*(N+1).
Read = sum_j softmax(l)_j * v_j, rounded to the nearest integer, v_j in [0,255].

M1 (Z3, integers, N symbolic, unbounded): if T >= lam*(N+1) and lam >= 1, the
    intended winner (the LAST row with score 8, else the sink) beats every other
    row by >= lam.
M2 (exact rationals): every non-winner weight <= e^{-lam} * w_winner, so the
    read error <= 255 * (N+1) * e^{-lam} / (1 + 0) + fp64 evaluation error; with
    e^{-lam} <= 2^{-floor(lam*1.4426)} (1/ln2 > 1.4426) the error is < 1/2 for
    lam = lam_min(N) below; the fp64 evaluation error is bounded by
    gamma_{N+8} * 2 * 255 assuming exp is correct to 1 ulp (stated assumption).
M3 (exact): every logit is an integer < 2^53 (fp64-exact) / < 2^24 (fp32-exact)
    for N <= the stated maxima.
M4 (built constant): with the built T = match_temp, the largest N satisfying
    the design conditions.

    python analysis/proof_byte_memory_margin.py
"""
from __future__ import annotations

import math
import os
import sys
from fractions import Fraction as Fr

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, C4R)
sys.path.insert(0, os.path.join(C4R, "c4_min", "bytecell"))

# step ranges the doc quotes (rows = byte rows appended)
RANGES = {
    "gate-3 Doom window (measured rows)": 293_199,
    "gate-2 corpus (measured rows, whole corpus)": 119_076,
    "2^20 rows": 1 << 20,
    "Doom title run upper bound (97.55M steps x 4 rows)": 4 * 97_550_000,
}


def exp_neg_upper(lam: int) -> Fr:
    """rigorous upper bound on e^{-lam}: e^{-lam} = 2^{-lam/ln2} <= 2^{-floor(1.4426*lam)}."""
    return Fr(1, 2 ** math.floor(Fr(14426, 10000) * lam))


def lam_min(N: int) -> int:
    """smallest integer lam with 255*(N+1)*e^{-lam} + fp_err < 1/2 (rigorous upper bounds)."""
    u = Fr(1, 2 ** 53)
    n = N + 8
    gamma = n * u / (1 - n * u)
    fp_err = gamma * 2 * 255
    if fp_err >= Fr(1, 4):
        return None                      # fp64 evaluation error alone too large
    lam = 1
    while 255 * (N + 1) * exp_neg_upper(lam) + fp_err >= Fr(1, 2):
        lam += 1
    return lam


def m1_margin():
    T, lam, N, j, jw, sc = z3.Ints("T lam N j jw sc")
    hyp = z3.And(lam >= 1, T >= lam * (N + 1), N >= 1)
    logit = lambda s, i: T * s + lam * i  # noqa: E731
    sink = 7 * T + lam * (N + 1)
    res = {}
    s = z3.Solver()
    # case A: winner = row jw with score 8 (the last such row); competitor row j != jw
    #   j > jw has score <= 7 (jw is the LAST score-8 row); j < jw any score 0..8
    s.add(hyp, 1 <= jw, jw <= N, 1 <= j, j <= N, j != jw, 0 <= sc, sc <= 8,
          z3.Implies(j > jw, sc <= 7),
          logit(8, jw) - logit(sc, j) < lam)
    res["A row-vs-row"] = str(s.check())
    s = z3.Solver()
    s.add(hyp, 1 <= jw, jw <= N, logit(8, jw) - sink < lam)
    res["A row-vs-sink"] = str(s.check())
    # case B: no score-8 row: winner = sink; competitor any row with score <= 7
    s = z3.Solver()
    s.add(hyp, 1 <= j, j <= N, 0 <= sc, sc <= 7, sink - logit(sc, j) < lam)
    res["B sink-vs-row"] = str(s.check())
    return res


def main():
    import bytecell
    T_built = float(bytecell.ByteMemoryCAMCell().match_temp)
    ok = True
    m1 = m1_margin()
    print("M1 (Z3, unsat = margin >= lam for every N, every row pattern):", m1, flush=True)
    ok &= all(v == "unsat" for v in m1.values())
    print("M2/M3 per step range:")
    for name, N in RANGES.items():
        lam = lam_min(N)
        T = lam * (N + 1)
        top = 8 * T + lam * (N + 1)
        err = 255 * (N + 1) * exp_neg_upper(lam)
        print(f"  {name}: N={N}  lam={lam}  T={T}  max|logit|={top}  "
              f"leak_bound={float(err):.3e}  fp64-exact={top < 2**53}  fp32-exact={top < 2**24}")
        ok &= top < 2 ** 53
    # largest N exact-logit in fp32 / fp64
    def fits(N, limit):
        lm = lam_min(N)
        return lm is not None and 9 * lm * (N + 1) < limit

    def nmax(limit):
        lo, hi = 1, 2
        while fits(hi, limit):
            hi *= 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if fits(mid, limit):
                lo = mid
            else:
                hi = mid
        return lo, lam_min(lo)
    n32 = nmax(2 ** 24)
    n64 = nmax(2 ** 53)
    print(f"  largest N with every logit an fp32-exact integer: N={n32[0]} (lam={n32[1]})")
    print(f"  largest N with every logit an fp64-exact integer: N={n64[0]} (lam={n64[1]})")
    # M4 with the built temperature
    nb = 0
    while lam_min(nb + 1) * (nb + 2) <= T_built:
        nb += 1
    print(f"M4 built match_temp T={T_built}: design conditions hold for N <= {nb} rows "
          f"(lam={lam_min(max(nb, 1))}); the built softmax WITHOUT an ordinal key averages "
          "duplicates (soft read of 1-then-2 = 1.5, see E6 note)")
    if ok:
        print(f"PROOF_RESULT: PROVEN design lemma (ordinal-key softmax, NOT the built select): "
              f"Z3 margin>=lam for all N when T>=lam(N+1); leak<1/2 with lam=lam_min(N) for the "
              f"stated ranges (fp64 logits exact up to N={n64[0]}, fp32 up to N={n32[0]}); "
              f"built T={T_built} supports N<={nb}. Assumes exp correct to 1 ulp.")
        return 0
    print("PROOF_RESULT: INCONCLUSIVE a margin item failed")
    return 2


if __name__ == "__main__":
    sys.exit(main())
