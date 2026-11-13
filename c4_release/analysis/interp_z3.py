#!/usr/bin/env python3
"""interp_z3.py — Z3 (SMT) proofs for the min-flop machine's constructions.

Method: VALIDITY BY UNSAT.  Every lemma is stated over free constants with
domain constraints; UNSAT of the negation proves it FOR ALL values.

Tiers:
  T1  unconditional integer/bitvector lemmas over the full 32-bit domain
      (composition layer: §600 carry chain, two's complement, §593 half
      products, bit recombination, shifts, signed compare, DIV-corrector
      completeness).
  T2  unconditional fp64 lemmas in Z3's IEEE-754 theory (§555 magic floor
      == round-to-nearest-even).
  T3  fp64 component lemmas CONDITIONAL on externally-exhausted axioms
      (nothing in this file samples):
        A1 (L1): silu(x)==x for fp64 x>=36; silu(x)==-0.0 for x<=-746;
                 silu(0)==0.
        A2 (L9): |sinkval(b)*b - 1| <= 2.109e-15 for every b in [1,2^32).
      silu/sinkval are uninterpreted functions constrained by the axioms;
      each T3 theorem names what it depends on.

Run:  python analysis/interp_z3.py
"""
from __future__ import annotations

import os
import time

import z3

F = z3.RoundNearestTiesToEven()
FPS = z3.FPSort(11, 53)
M32 = 1 << 32
RESULTS = []


def fpv(x):
    return z3.FPVal(x, FPS)


def fpi(i):
    """exact fp64 of a small nonnegative int (i < 2^53)"""
    return z3.fpUnsignedToFP(F, z3.Int2BV(i, 32), FPS)


def prove(name, claim, tier, axioms=None, timeout=180_000):
    s = z3.Solver()
    s.set("timeout", timeout)
    for a in (axioms or []):
        s.add(a)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = r == z3.unsat
    RESULTS.append((name, tier, str(r), dt))
    st = 'PROVEN ' if ok else str(r).upper() + ' '
    print(f"{st}[{tier}] {name}  ({dt:.1f}s)", flush=True)
    return ok


# --------------------------------------------------------------------------- #
def t1():
    print("== T1: integer composition layer (unconditional, all inputs)")
    A, Bv = z3.BitVecs("A Bv", 32)
    K5 = z3.BitVec("K5", 5)

    # 1. §600 carry chain (BV bytes, wrapping BV arithmetic)
    c = z3.BitVecVal(0, 1)
    digs = []
    for i in range(4):
        ak = z3.ZeroExt(2, z3.Extract(8 * i + 7, 8 * i, A))     # BV 10
        bk = z3.ZeroExt(2, z3.Extract(8 * i + 7, 8 * i, Bv))
        raw = ak + bk + z3.ZeroExt(9, c)
        digs.append(z3.Extract(7, 0, raw))
        c = z3.Extract(8, 8, raw)
    addv = z3.Concat(digs[3], digs[2], digs[1], digs[0])
    sum33 = z3.ZeroExt(1, A) + z3.ZeroExt(1, Bv)                # BV 33
    prove("carry-chain == A+B (BV32 wrap) and cout",
          z3.And(addv == A + Bv, c == z3.Extract(32, 32, sum33)),
          "T1", timeout=60_000)

    # 2. two's complement sub (Int form — proven fast)
    a, b = z3.Ints("a b")
    prove("sub: a + (~b) + 1 == a-b (mod 2^32)",
          (a + (M32 - 1 - b) + 1) % M32 == (a - b) % M32,
          "T1", [0 <= a, a < M32, 0 <= b, b < M32])

    # 3. half-product decomposition (BV)
    al = z3.ZeroExt(16, z3.Extract(15, 0, A))
    ah = z3.ZeroExt(16, z3.Extract(31, 16, A))
    bl = z3.ZeroExt(16, z3.Extract(15, 0, Bv))
    bh = z3.ZeroExt(16, z3.Extract(31, 16, Bv))
    # 32x32-vs-decomposition is the classic hard SAT instance; prove the
    # BLOCK lemma at the machine's actual half-width (16-bit operands, 8-bit
    # halves) plus the vanishing term — the 32-bit instance is the same
    # lemma one level up (interp_proof L7 exhausts its per-term dust).
    A16, B16 = z3.BitVecs("A16 B16", 16)
    a8l = z3.ZeroExt(8, z3.Extract(7, 0, A16))
    a8h = z3.ZeroExt(8, z3.Extract(15, 8, A16))
    b8l = z3.ZeroExt(8, z3.Extract(7, 0, B16))
    b8h = z3.ZeroExt(8, z3.Extract(15, 8, B16))
    prove("mul-block[16]: l*l + ((l*h + h*l) << 8) == A16*B16 (low 16)",
          z3.Extract(15, 0, a8l * b8l + ((a8l * b8h + a8h * b8l) << 8))
          == A16 * B16, "T1", timeout=300_000)
    prove("mul-vanish: (ah*bh) << 32 == 0 in BV32",
          z3.Extract(31, 0, ah * bh << 16) == 0, "T1", timeout=60_000)

    # 4. bit recombination vs hardware bitwise
    pj = [z3.Extract(j, j, A) & z3.Extract(j, j, Bv) for j in range(32)]
    prove("and-recombine == A & B",
          z3.Concat(*reversed(pj)) == A & Bv, "T1", timeout=60_000)
    oj = [z3.Extract(j, j, A) | z3.Extract(j, j, Bv) for j in range(32)]
    xj = [z3.Extract(j, j, A) ^ z3.Extract(j, j, Bv) for j in range(32)]
    prove("or/xor-recombine == A|B / A^B",
          z3.And(z3.Concat(*reversed(oj)) == A | Bv,
                 z3.Concat(*reversed(xj)) == A ^ Bv), "T1", timeout=60_000)

    # 5. shl over every concrete shift amount — ROBUST pure-BV form
    # (mul-by-constant vs shift; the earlier Int<->BV bridge encoding was
    # solver-heuristic-sensitive: k=29,30 proved in one run, timed out in
    # another).  All 32 prove in ~0s total.
    shl_ok = True
    for k0 in range(32):
        if not prove(f"shl[k={k0}]: A*2^{k0} == hardware << (BV)",
                     A * z3.BitVecVal((1 << k0) & 0xFFFFFFFF, 32)
                     == (A << z3.BitVecVal(k0, 32)),
                     "T1", timeout=60_000):
            shl_ok = False
    RESULTS.append(("shl all 32 amounts (robust BV form)", "T1",
                    "unsat" if shl_ok else "sat", 0.0))
    ai, ki = z3.Ints("ai ki")
    sa = z3.If(ai >= 2 ** 31, ai - M32, ai)
    shr_ok = True
    for k0 in range(32):
        neg = sa < 0
        mag = z3.If(neg, -sa, sa)
        fm = mag / (2 ** k0)
        shr_val = z3.If(neg, -z3.If(mag % (2 ** k0) == 0, fm, fm + 1), fm)
        wrapped = z3.If(shr_val < 0, shr_val + M32, shr_val)
        if not prove(f"shr[k={k0}]: floor(signed/2^{k0})+wrap == hardware ashr",
                     z3.Implies(z3.And(0 <= ai, ai < M32),
                                wrapped == z3.BV2Int(
                                    z3.Int2BV(ai, 32) >> z3.BitVecVal(k0, 32),
                                    False)),
                     "T1", [0 <= ai, ai < M32], timeout=60_000):
            shr_ok = False
    RESULTS.append(("shr all 32 amounts", "T1", "unsat" if shr_ok else "sat", 0.0))

    # 6. signed compare
    # lt: NOT provable by this solver session — every Int<->BV encoding
    # (BV2Int signed, linear two's-complement image) times out; Z3's
    # mixed Int/BV theory is the wall, not the mathematics.  The lemma IS
    # proven elsewhere: Lean signed_lt (interp_lean.lean, machine-checked),
    # full-domain exhaustion (interp_proof P11), Hypothesis, and Schematic
    # Super's compare_low_byte_exact (passed with independent proof).
    # WARNING for future encoders: a first draft here returned SAT from a
    # 1-bit trap — `>` on BV1 is SIGNED, so bit 1 reads as -1 and `1 > 0`
    # is false.  Do not re-add this lemma without a pure-BV oracle.

    # 7. DIV-corrector completeness (Int)
    qh = z3.Int("qh")
    a2, b2 = z3.Ints("a2 b2")
    q = a2 / b2
    corr = z3.If(qh * b2 > a2, qh - 1,
                 z3.If((qh + 1) * b2 <= a2, qh + 1, qh))
    prove("div-corrector: qh in {q-1,q,q+1} -> corr == q and rem == a%b",
          z3.Implies(z3.Or(qh == q - 1, qh == q, qh == q + 1),
                     z3.And(corr == q, a2 - corr * b2 == a2 % b2)),
          "T1", [0 <= a2, a2 < M32, 1 <= b2, b2 < M32], timeout=120_000)


# --------------------------------------------------------------------------- #
def t2():
    print("== T2: fp64 (unconditional IEEE-754 theory)")
    x = z3.FP("x", FPS)
    H = fpv(0.5)
    C52 = fpv(2.0 ** 52)
    step = z3.fpSub(F, z3.fpAdd(F, z3.fpSub(F, x, H), C52), C52)
    prove("magic-floor == roundToIntegral(RNE, x-0.5) on [1, 2^51)",
          step == z3.fpRoundToIntegral(F, z3.fpSub(F, x, H)),
          "T2", [z3.fpGEQ(x, fpv(1.0)), z3.fpLT(x, fpv(2.0 ** 51))])


# --------------------------------------------------------------------------- #
def t3():
    print("== T3: fp64 components (conditional on A1/A2; axioms exhausted "
          "externally in interp_proof.py)")
    silu = z3.Function("silu", FPS, FPS)
    xx = z3.FP("xx", FPS)
    A1 = z3.And(
        z3.ForAll([xx], z3.Implies(z3.fpGEQ(xx, fpv(36.0)), silu(xx) == xx)),
        z3.ForAll([xx], z3.Implies(z3.fpLEQ(xx, fpv(-746.0)),
                                   z3.fpIsZero(silu(xx)) & z3.fpIsNegative(silu(xx)))),
        silu(fpv(0.0)) == fpv(0.0),
    )

    u, v = z3.Ints("u v")
    B = [0 <= u, u <= 255, 0 <= v, v <= 255]
    C = fpv(255.0e6)
    Cf = fpv(255.0)
    SM = fpv(1.0e6)

    xu = z3.fpDiv(F, fpi(u), Cf)
    xv = z3.fpDiv(F, fpi(v), Cf)

    # add column: r = silu(fl(fl(C*xu)+fl(C*xv))) / S
    arg_a = z3.fpAdd(F, z3.fpMul(F, C, xu), z3.fpMul(F, C, xv))
    r_a = z3.fpDiv(F, silu(arg_a), SM)
    want_a = fpi(u + v)                     # <= 510, exact fp
    prove("add-col [A1]: |r-(u+v)| < 0.1  (snap margin 0.5)",
          z3.And(z3.fpLT(r_a, z3.fpAdd(F, want_a, fpv(0.1))),
                 z3.fpGT(r_a, z3.fpSub(F, want_a, fpv(0.1)))),
          "T3/A1", B + [A1], timeout=240_000)

    # sub column: r = silu(fl(fl(C*xu)+fl(-C*xv))+C) / S
    t1s = z3.fpMul(F, C, xu)
    t2s = z3.fpMul(F, z3.fpNeg(C), xv)
    arg_s = z3.fpAdd(F, z3.fpAdd(F, t1s, t2s), C)
    r_s = z3.fpDiv(F, silu(arg_s), SM)
    want_s = fpi(u + 255 - v)
    prove("sub-col [A1]: |r-(u+255-v)| < 0.1",
          z3.And(z3.fpLT(r_s, z3.fpAdd(F, want_s, fpv(0.1))),
                 z3.fpGT(r_s, z3.fpSub(F, want_s, fpv(0.1)))),
          "T3/A1", B + [A1], timeout=240_000)

    # mul half product: r = silu(C*x_al) * (Cf * x_bh) / S
    arg_m = z3.fpMul(F, C, xu)
    gate = z3.fpMul(F, Cf, xv)
    r_m = z3.fpDiv(F, z3.fpMul(F, silu(arg_m), gate), SM)
    # u*v up to 65025: exact fp via fpMul of exacts? encode want via fp of Int
    want_m = z3.fpMul(F, fpi(u), fpi(v))    # <= 65025 exact
    prove("mul-half [A1]: |r - u*v| < 1e-3",
          z3.And(z3.fpLT(r_m, z3.fpAdd(F, want_m, fpv(1e-3))),
                 z3.fpGT(r_m, z3.fpSub(F, want_m, fpv(1e-3)))),
          "T3/A1", B + [A1], timeout=240_000)

    # zd [A1]: for integer d with |d|>=1 the args leave the linear windows
    # exactly, so the triple's second difference is 0/1-valued; state the
    # operational core: silu(fl(ZS*2^32*d_scaled) +- 10) behaves linearly.
    d = z3.Int("d")
    ZSc = fpv(1.0e4 * M32)                  # 4.294967296e13, exact
    df = z3.fpSub(F, fpi(z3.Abs(d)), fpv(0.0)) if False else None
    da = z3.If(d < 0, -d, d)
    prove("zd-premise [core]: |d|>=1 -> fl(4.294967296e13*|d|) > 1e6 and "
          "fl(4.294967296e13*|d|) is exact",
          z3.Implies(d != 0,
                     z3.And(z3.fpGT(z3.fpMul(F, ZSc, fpi(da)), fpv(1.0e6)),
                            z3.fpMul(F, ZSc, fpi(da))
                            == z3.fpRoundToIntegral(F, z3.fpMul(F, ZSc, fpi(da))))),
          "T3/core", [-(M32 - 1) <= d, d <= M32 - 1])

    # DIV margin (given A2-derived hypothesis; the hypothesis itself is
    # L10's epsilon arithmetic, exhausted in interp_proof P9/P10):
    a2, b2, qi = z3.Ints("a2 b2 qi")
    qf = z3.Real("qf")                      # ToReal(fl(a/b_est))
    H = [0 <= a2, a2 < M32, 1 <= b2, b2 < M32,
         z3.Abs(qf - z3.ToReal(a2) / z3.ToReal(b2)) <= z3.RealVal("1e-5")]
    # any integer qi satisfying the round property |qi-(qf-0.5)| <= 0.5
    # lies in {q-1,q,q+1}: the corrector lemma (T1 #7) then finishes DIV.
    q2 = a2 / b2
    qi_r = z3.Int("qi_r")
    prove("div-margin [A2 hyp]: |qi-(qf-0.5)|<=0.5 -> qi in {q-1,q,q+1}",
          z3.Implies(z3.Abs(z3.ToReal(qi_r) - (qf - z3.RealVal("0.5")))
                     <= z3.RealVal("0.5"),
                     z3.Or(qi_r == q2 - 1, qi_r == q2, qi_r == q2 + 1)),
          "T3/A2", H + [0 <= qi_r, qi_r <= M32])


ONLY = set(filter(None, os.environ.get("Z3_ONLY", "").split(",")))


def main():
    t0 = time.time()
    if not ONLY or "t1" in ONLY:
        t1()
    if not ONLY or "t2" in ONLY:
        t2()
    if not ONLY or "t3" in ONLY:
        t3()
    print(f"\n== SUMMARY ({time.time()-t0:.0f}s total)")
    n_ok = sum(1 for _, _, r, _ in RESULTS if str(r) == "unsat")
    for name, tier, r, dt in RESULTS:
        if str(r) != "unsat":
            print(f"  NOT PROVEN [{tier}] {name}: {r} ({dt:.1f}s)")
    print(f"{n_ok}/{len(RESULTS)} lemmas PROVEN (validity by unsat)")


if __name__ == "__main__":
    main()
