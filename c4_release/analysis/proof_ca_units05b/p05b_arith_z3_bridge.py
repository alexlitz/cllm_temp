"""Z3 bridges for the 0.5B MUL / SHL / SHR datapaths (weight-independent; the
per-piece weight lemmas are in p05b_arith_lemma.py).

  M1 (column recurrence, LIA)  for all integers S_0..S_7 >= 0: with T_0 = S_0,
     T_c = S_c + K_{c-1}, d_c = T_c mod 16, K_c = T_c div 16:
         sum_c 16^c d_c + 16^8 K_7 = sum_c 16^c S_c,  so  sum_c 16^c d_c == sum_c 16^c S_c (mod 2^32).
  M2 (column sums = low product word)  integer polynomial identities, for all a_l, b_r:
     A*B = low + 2^32 R  and  sum_c 16^c S_c = low,  low = sum_{l+r<32} a_l b_r 2^(l+r),
     S_c = sum_{4c <= l+r < 4c+4} a_l b_r 2^(l+r-4c)   (the 528 bit-products the model
     forms, grouped into its eight 4-bit columns with weights 2^(degree mod 4)).
     (A bit-vector shift-add == bvmul query does not finish; the polynomial form does.)
  M3 (the column digits are the product, LIA)  M1 + M2 + 0 <= D < 2^32 + R >= 0:
     the digit word D == A*B mod 2^32.
  SH1 (shift selection)  for all 32-bit X and every count C (full unsigned 32-bit word):
     SHL: bit b of the result = [C < 32] * x_{b-C} (0 if b < C);  SHR (arithmetic, the
     model sign-fills and does NOT mask the count): bit b = x_{min(b+C, 31)} if C < 32,
     x_31 if C >= 32.  Equals (X << C) / (X >>a C) with the c4 runtime convention
     count >= 32 -> 0 / sign fill, which is p05b_spec's (asserted against
     p05b_spec.step on the boundary counts).

Prints PROOF_RESULT.
"""
import sys
from pathlib import Path
import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof_05b_step"))


def prove(name, claim, timeout_ms=600_000):
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(z3.Not(claim))
    r = s.check()
    print(name, r, flush=True)
    return r == z3.unsat


def m1():
    S = z3.Ints(" ".join(f"S{c}" for c in range(8)))
    pre = z3.And(*[s >= 0 for s in S])
    T, K, d = [], [], []
    for c in range(8):
        t = S[c] + (K[-1] if K else 0)
        T.append(t)
        d.append(t % 16)
        K.append(t / 16)
    lhs = sum((16 ** c) * d[c] for c in range(8)) + (16 ** 8) * K[7]
    rhs = sum((16 ** c) * S[c] for c in range(8))
    return prove("M1 column recurrence", z3.Implies(pre, lhs == rhs))


def m2_m3():
    """M2 as integer polynomial identities (Z3 normalises the polynomials; unsat of the
    negation), valid for ALL integers a_l, b_r (in particular bits):
      M2i   A*B = low + 2^32 * R,   low = sum_{l+r<32} a_l b_r 2^(l+r),
            R = sum_{l+r>=32} a_l b_r 2^(l+r-32)
      M2ii  sum_c 16^c S_c = low   (the model's 8 columns, weights 2^(degree mod 4))
    M3 (LIA): with D = sum_c 16^c d_c (digits of the M1 recurrence, 0 <= d_c <= 15),
      D + 16^8 K_7 = sum_c 16^c S_c, R >= 0 (bits)  =>  D == A*B mod 2^32."""
    a = z3.Ints(" ".join(f"a{l}" for l in range(32)))
    b = z3.Ints(" ".join(f"b{r}" for r in range(32)))
    A = sum(a[l] * 2 ** l for l in range(32))
    B = sum(b[r] * 2 ** r for r in range(32))
    low = sum(a[l] * b[r] * 2 ** (l + r) for l in range(32) for r in range(32 - l))
    R = sum(a[l] * b[r] * 2 ** (l + r - 32) for l in range(32) for r in range(32) if l + r >= 32)
    ok = prove("M2i A*B == low + 2^32 R (polynomial identity)", A * B == low + 2 ** 32 * R)
    S = [sum(a[l] * b[r] * 2 ** (l + r - 4 * c) for l in range(32) for r in range(32 - l)
             if 4 * c <= l + r < 4 * c + 4) for c in range(8)]
    ok &= prove("M2ii sum_c 16^c S_c == low (polynomial identity)",
                sum(16 ** c * S[c] for c in range(8)) == low)
    X, L, Rv, D, K7 = z3.Ints("X L R D K7")
    hyp = z3.And(X == L + 2 ** 32 * Rv, Rv >= 0, D + 16 ** 8 * K7 == L, D >= 0, D < 2 ** 32,
                 X >= 0)
    ok &= prove("M3 digits word == A*B mod 2^32 (LIA)", z3.Implies(hyp, D == X % (2 ** 32)))
    return ok


def sh1():
    X, C = z3.BitVecs("X C", 32)
    x = [z3.Extract(i, i, X) for i in range(32)]
    small = z3.ULT(C, 32)
    shl_bits, shr_bits = [], []
    for bit in range(32):
        sel_l, sel_r = z3.BitVecVal(0, 1), z3.BitVecVal(0, 1)
        for cnt in range(32):
            hit = C == cnt
            src_l = bit - cnt
            if src_l >= 0:
                sel_l = z3.If(hit, x[src_l], sel_l)
            sel_r = z3.If(hit, x[min(bit + cnt, 31)], sel_r)
        shl_bits.append(z3.If(small, sel_l, z3.BitVecVal(0, 1)))
        shr_bits.append(z3.If(small, sel_r, x[31]))
    shl = z3.Concat(*reversed(shl_bits))
    shr = z3.Concat(*reversed(shr_bits))
    ref_l = z3.If(small, X << C, z3.BitVecVal(0, 32))
    ref_r = z3.If(small, X >> C, X >> 31)          # >> on BitVec is arithmetic in z3
    ok = prove("SH1 SHL per-count selection == X << C (C >= 32 -> 0)", shl == ref_l)
    ok &= prove("SH1 SHR per-count selection == X >>a C (C >= 32 -> sign fill)", shr == ref_r)
    return ok


def spec_check():
    """the c4 convention used above is p05b_spec's (boundary counts)"""
    import p05b_spec as S
    from c4_min import isa
    bad = []
    for x in (0x80000001, 0x7FFFFFFF, 0xDEADBEEF, 1):
        for c in (0, 1, 5, 31, 32, 33, 255, 0x80000000, 0xFFFFFFFF):
            st = dict(pc=0, ax=c, sp=0x1000, bp=0x1000, stk=x)
            for op, f in ((isa.SHL, lambda: (x << c) & 0xFFFFFFFF if c < 32 else 0),
                          (isa.SHR, lambda: ((x - (1 << 32) if x >> 31 else x) >> min(c, 31)) & 0xFFFFFFFF)):
                got = S.step(op, 0, dict(st), {})["ax"]
                if got != f():
                    bad.append((op, x, c, got, f()))
            got = S.step(isa.MUL, 0, dict(st), {})["ax"]
            if got != (x * c) & 0xFFFFFFFF:
                bad.append(("mul", x, c, got))
    print("spec convention check", "ok" if not bad else bad[:4])
    return not bad


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    ok = spec_check()
    ok &= m1()
    ok &= sh1()
    ok &= m2_m3()
    if ok:
        print("PROOF_RESULT: PROVEN M1 (column recurrence, LIA), M2i/M2ii (integer polynomial identities), M3 (528 "
              "bit-products in 8 four-bit columns + digit/carry recurrence == A*B mod 2^32, all 32-bit A, B), "
              "SH1 (per-count selection == SHL / arithmetic SHR with the unmasked-count c4 "
              "convention, all X, C); spec convention matches p05b_spec.step")
        sys.exit(0)
    print("PROOF_RESULT: INCONCLUSIVE a Z3 query did not return unsat (see above)")
    sys.exit(1)
