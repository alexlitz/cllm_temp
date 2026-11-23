#!/usr/bin/env python3
"""Z3 lemmas for frame-selection compaction, for unbounded history length.

Abstract objects (all uninterpreted, so the lemmas hold for ANY program and
ANY execution prefix):
  L            number of frames emitted so far (emission indices 1..L; 0 = seed)
  st(i)        frame i is a true store frame (its opcode is in STORE_OPS)
  wr(i, a)     true store frame i writes byte address a
  lw(a)        emission index of the latest writer of a (0 = never written)
  inC(i)       frame i is in the current context;  inK(i) after a selection
  pred_X(i)    stream predecessor of i in context X (0 = seed)

The model reads an opcode for a context frame through the stream predecessor's
PC, i.e. it sees the class of frame pred(i)+1.  eff_st_X(i) := st(pred_X(i)+1).

Invariant Inv(X, L):
  J0  inX(i) -> 1 <= i <= L;  L >= 1 -> inX(L)
  J1  L >= 2 -> inX(L-1)                        (last frame faithful)
  J2  inX(i) & st(i) & i > 1 -> inX(i-1)        (kept stores faithful)
  J3  (p = 0 | inX(p)) & 0 <= p < L & ~inX(p+1) -> ~st(p+1)
  J4  lw(a) >= 1 -> inX(lw(a))                  (latest writers present)

Each lemma is checked by asserting hypotheses + negated goal and expecting
`unsat`.  Exit code 0 iff every lemma is unsat and every sanity model is sat.
"""
from __future__ import annotations
import sys
from z3 import (Int, Ints, Function, IntSort, BoolSort, DeclareSort, Const, ForAll, Implies,
                And, Or, Not, Solver, If, unsat, sat)

Addr = DeclareSort("Addr")
st = Function("st", IntSort(), BoolSort())
halt = Function("halt", IntSort(), BoolSort())
wr = Function("wr", IntSort(), Addr, BoolSort())
lw = Function("lw", Addr, IntSort())
inC = Function("inC", IntSort(), BoolSort())
inK = Function("inK", IntSort(), BoolSort())
predC = Function("predC", IntSort(), IntSort())
predK = Function("predK", IntSort(), IntSort())
L = Int("L")
i, j, p = Ints("i j p")
a = Const("a", Addr)


def history(L):
    """Facts about the true execution history 1..L."""
    return [
        L >= 0,
        # lw(a) is the maximal true writer of a, or 0
        ForAll([a], And(lw(a) >= 0, lw(a) <= L)),
        ForAll([a], Implies(lw(a) >= 1, And(st(lw(a)), wr(lw(a), a)))),
        ForAll([i, a], Implies(And(1 <= i, i <= L, st(i), wr(i, a)), i <= lw(a))),
        # HALT is terminal and is not a store: only frame L can be a HALT frame
        ForAll([i], Implies(And(1 <= i, i < L), Not(halt(i)))),
        ForAll([i], Implies(halt(i), Not(st(i)))),
    ]


def pred_axioms(inX, predX):
    """predX(i) = largest context index below i, or 0 (the seed frame)."""
    return [
        ForAll([i], Implies(i >= 1, And(predX(i) >= 0, predX(i) < i,
                                        Or(predX(i) == 0, inX(predX(i)))))),
        ForAll([i, j], Implies(And(i >= 1, predX(i) < j, j < i), Not(inX(j)))),
    ]


def inv(inX, L):
    return [
        ForAll([i], Implies(inX(i), And(1 <= i, i <= L))),
        Implies(L >= 1, inX(L)),
        Implies(L >= 2, inX(L - 1)),
        ForAll([i], Implies(And(inX(i), st(i), i > 1), inX(i - 1))),
        ForAll([p], Implies(And(Or(p == 0, inX(p)), 0 <= p, p < L, Not(inX(p + 1))),
                            Not(st(p + 1)))),
        ForAll([a], Implies(lw(a) >= 1, inX(lw(a)))),
    ]


def closure(L, tail2=True, r2=True, r3=True, r4=True, seed=True):
    """What select_frames guarantees about K given context C (rules R1-R4)."""
    c = [ForAll([i], Implies(inK(i), inC(i))), Implies(L >= 1, inK(L))]
    if tail2:
        c.append(Implies(And(L >= 2, inC(L - 1)), inK(L - 1)))            # R1, tail >= 2
    if r2:
        c.append(ForAll([a], Implies(And(lw(a) >= 1, inC(lw(a))), inK(lw(a)))))   # R2
    if r3:
        c.append(ForAll([i], Implies(And(inK(i), st(i), i > 1, inC(i - 1)), inK(i - 1))))  # R3
    if r4:
        c.append(ForAll([i], Implies(And(inK(i), inC(i + 1), st(i + 1)), inK(i + 1))))     # R4
    if seed:
        c.append(Implies(And(inC(1), st(1)), inK(1)))                                    # R4, k = seed
    return c


def eff_st(predX, k):
    return st(predX(k) + 1)


def check(name, hyps, goal, expect=unsat):
    s = Solver()
    s.set("timeout", 120000)
    s.add(*hyps)
    s.add(Not(goal))
    r = s.check()
    ok = r == expect
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {r} (expected {expect})", flush=True)
    return ok


def main():
    ok = True
    k = Int("k")
    b = Const("b", Addr)
    H = history(L)

    # sanity: the hypothesis sets are satisfiable (no vacuous proofs)
    s = Solver(); s.add(*H, *inv(inC, L), *pred_axioms(inC, predC), *closure(L), *pred_axioms(inK, predK))
    s.add(L == 8, st(2), Not(st(3)), inC(3), Not(inK(3)), inK(2), lw(b) == 2)
    r = s.check(); print(f"{'OK  ' if r == sat else 'FAIL'} sanity: hypotheses satisfiable with a real gap: {r}")
    ok &= r == sat

    # G0 base: the empty history satisfies Inv
    ok &= check("G0 base (L=0, empty context)", H + [L == 0, ForAll([i], Not(inC(i)))],
                And(*inv(inC, L)))

    # G1 soundness of opcode classes: in an Inv context every frame's effective
    # store-ness equals its true store-ness, and the last frame is fully faithful.
    base = H + inv(inC, L) + pred_axioms(inC, predC)
    ok &= check("G1a eff store == true store for every context frame", base + [inC(k)],
                eff_st(predC, k) == st(k))
    ok &= check("G1b a context store frame is faithful (pred = k-1)", base + [inC(k), st(k)],
                predC(k) == k - 1)
    ok &= check("G1c the last frame is faithful", base + [L >= 1], predC(L) == L - 1)
    ok &= check("G1d no non-last context frame is read as HALT", base + [inC(k), k < L],
                Not(halt(predC(k) + 1)))

    # G2 read equivalence: for every byte address, the latest effective key in
    # the context is the true latest writer; never-written addresses have no key.
    ok &= check("G2a latest writer is a context key", base + [lw(b) >= 1],
                And(inC(lw(b)), eff_st(predC, lw(b)), wr(lw(b), b)))
    ok &= check("G2b no later effective key for the address",
                base + [inC(k), eff_st(predC, k), wr(k, b)], And(lw(b) >= 1, k <= lw(b)))
    ok &= check("G2c unwritten address has no effective key",
                base + [lw(b) == 0, inC(k), eff_st(predC, k)], Not(wr(k, b)))

    # G3 preservation by selection
    sel = H + inv(inC, L) + closure(L)
    for n, g in enumerate(inv(inK, L)):
        ok &= check(f"G3.J{n} Inv(C) & Closure(C,K) -> Inv(K)", sel, g)
    # G5 the driver's R3 assertion cannot fire: a kept store's predecessor is in C
    ok &= check("G5 R3 predecessor present in context", sel + [inK(k), st(k), k > 1], inC(k - 1))

    # G4 preservation by append: frame L+1 emitted, latest-writer map updated
    inC2 = Function("inC2", IntSort(), BoolSort())
    lw2 = Function("lw2", Addr, IntSort())
    app = H + inv(inC, L) + [
        ForAll([i], inC2(i) == Or(inC(i), i == L + 1)),
        ForAll([a], lw2(a) == If(And(st(L + 1), wr(L + 1, a)), L + 1, lw(a))),
    ]
    L2 = L + 1
    goals = [
        ForAll([i], Implies(inC2(i), And(1 <= i, i <= L2))),
        inC2(L2),
        Implies(L2 >= 2, inC2(L2 - 1)),
        ForAll([i], Implies(And(inC2(i), st(i), i > 1), inC2(i - 1))),
        ForAll([p], Implies(And(Or(p == 0, inC2(p)), 0 <= p, p < L2, Not(inC2(p + 1))),
                            Not(st(p + 1)))),
        ForAll([a], Implies(lw2(a) >= 1, inC2(lw2(a)))),
        # and lw2 is again the maximal true writer over 1..L+1
        ForAll([a], Implies(lw2(a) >= 1, And(st(lw2(a)), wr(lw2(a), a)))),
        ForAll([i, a], Implies(And(1 <= i, i <= L2, st(i), wr(i, a)), i <= lw2(a))),
    ]
    for n, g in enumerate(goals):
        ok &= check(f"G4.{n} Inv preserved by appending frame L+1", app, g)

    # Necessity (the lemma FAILS without each rule): expect sat = counter-model
    for label, kw in (("tail>=2", dict(tail2=False)), ("R2", dict(r2=False)),
                      ("R3", dict(r3=False)), ("R4", dict(r4=False))):
        s = Solver(); s.set("timeout", 120000)
        s.add(*H, *inv(inC, L), *closure(L, **kw))
        s.add(Not(And(*inv(inK, L))))
        r = s.check()
        print(f"{'OK  ' if r == sat else 'FAIL'} necessity: without {label} Inv(K) can fail: {r}")
        ok &= r == sat
    # the seed rule is implied by nothing else:
    s = Solver(); s.add(*H, *inv(inC, L), *closure(L, seed=False)); s.add(Not(And(*inv(inK, L))))
    r = s.check(); print(f"{'OK  ' if r == sat else 'FAIL'} necessity: without the seed rule Inv(K) can fail: {r}")
    ok &= r == sat
    print("ALL LEMMAS HOLD" if ok else "SOME LEMMA FAILED")
    print("PROOF_RESULT: PROVEN G0-G5 compaction invariant lemmas unsat for unbounded history "
          "(uninterpreted st/wr/lw/inC/inK), sanity sat, necessity of tail>=2,R2,R3,R4,seed sat"
          if ok else "PROOF_RESULT: REFUTED some compaction lemma did not return the expected result (see log)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
