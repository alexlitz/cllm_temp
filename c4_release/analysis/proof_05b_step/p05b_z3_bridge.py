"""Z3 bridge lemmas: per-byte unit specs (as checked by p05b_units.py) compose to the
32-bit c4 semantics of p05b_spec.step.  Bit-vector, all inputs (unsat of the negation).

  B1 ripple:   for all 32-bit A, B and carry-in c0: the byte-serial adder
               s_j = (a_j + b_j + c_j) & 255,  c_{j+1} = [a_j + b_j + c_j >= 256]
               gives the bytes of A + B + c0 mod 2^32.  ADD: c0 = 0;  SUB: b = ~AX, c0 = 1
               gives STK - AX;  register updates (+1, +-4, +imm<<2, -(imm+1)<<2 via
               complement with the model's constant carry) are instances.
  B2 carry:    the model's carry rule from the row's own inputs,
               c_out = [a'+b' >= 256]  OR  ( t == 255  AND  r' != t ),  t = (a'+b') & 255,
               r' = (a'+b'+c') & 255  (the emitted previous byte), equals [a'+b'+c' >= 256]
               (this is the construction's formula; unit ``carry`` checks the weights
               realise c_out exhaustively).
  B3 compare:  for all 32-bit X (STK), Y (AX): the lexicographic per-byte outcome
               (byte 3 signed, bytes 2..0 unsigned, most significant deciding byte wins)
               gives signed <, ==, > exactly as p05b_spec (sgn(X) vs sgn(Y)); hence the
               six relations of cmpcomb are the c4 EQ..GE.
  B4 bitwise:  OR/XOR/AND act byte-parallel (trivial; included for completeness).
"""
import sys
import z3


def bytes_of(x):
    return [z3.Extract(8 * j + 7, 8 * j, x) for j in range(4)]


def prove(name, claim):
    s = z3.Solver()
    s.add(z3.Not(claim))
    r = s.check()
    print(name, r)
    return r == z3.unsat


def main():
    ok = True
    A, Bv, X, Y = z3.BitVecs("A B X Y", 32)
    c0 = z3.BitVec("c0", 1)
    # B1 ripple
    a, b = bytes_of(A), bytes_of(Bv)
    c = z3.ZeroExt(8, c0)
    outs = []
    for j in range(4):
        s9 = z3.ZeroExt(1, a[j]) + z3.ZeroExt(1, b[j]) + c     # 9-bit sum
        outs.append(z3.Extract(7, 0, s9))
        c = z3.ZeroExt(8, z3.Extract(8, 8, s9))
    total = A + Bv + z3.ZeroExt(31, c0)
    ok &= prove("B1 ripple", z3.And(*[outs[j] == bytes_of(total)[j] for j in range(4)]))
    ok &= prove("B1 sub-as-add", z3.Extract(31, 0, X + ~Y + 1) == X - Y)
    # B2 carry rule
    ap, bp = z3.BitVecs("ap bp", 8)
    cp = z3.BitVec("cp", 1)
    s9 = z3.ZeroExt(1, ap) + z3.ZeroExt(1, bp) + z3.ZeroExt(8, cp)
    t9 = z3.ZeroExt(1, ap) + z3.ZeroExt(1, bp)
    t = z3.Extract(7, 0, t9)
    rp = z3.Extract(7, 0, s9)
    rule = z3.Or(z3.Extract(8, 8, t9) == 1, z3.And(t == 255, rp != t))
    ok &= prove("B2 carry rule", rule == (z3.Extract(8, 8, s9) == 1))
    # B3 compare
    x, y = bytes_of(X), bytes_of(Y)
    LT = [z3.ULT(x[j], y[j]) for j in range(3)] + [x[3] < y[3]]
    GT = [z3.UGT(x[j], y[j]) for j in range(3)] + [x[3] > y[3]]
    # decided by the most significant differing byte
    lex_lt = z3.Or(LT[3], z3.And(x[3] == y[3], z3.Or(LT[2], z3.And(x[2] == y[2], z3.Or(
        LT[1], z3.And(x[1] == y[1], LT[0]))))))
    lex_gt = z3.Or(GT[3], z3.And(x[3] == y[3], z3.Or(GT[2], z3.And(x[2] == y[2], z3.Or(
        GT[1], z3.And(x[1] == y[1], GT[0]))))))
    lex_eq = z3.And(*[x[j] == y[j] for j in range(4)])
    ok &= prove("B3 lt", lex_lt == (X < Y))
    ok &= prove("B3 gt", lex_gt == (X > Y))
    ok &= prove("B3 eq", lex_eq == (X == Y))
    # B4 bitwise
    for nm, f in (("or", lambda p, q: p | q), ("xor", lambda p, q: p ^ q), ("and", lambda p, q: p & q)):
        ok &= prove("B4 " + nm, z3.And(*[bytes_of(f(X, Y))[j] == f(x[j], y[j]) for j in range(4)]))
    if ok:
        print("PROOF_RESULT: PROVEN bridge lemmas B1 (byte ripple = 32-bit add/sub), B2 (model "
              "carry rule = true carry), B3 (lexicographic per-byte compare = signed 32-bit "
              "compare), B4 (bitwise byte-parallel); all 32-bit inputs, z3 unsat")
        sys.exit(0)
    print("PROOF_RESULT: REFUTED a bridge lemma failed (see above)")
    sys.exit(1)


if __name__ == "__main__":
    main()
