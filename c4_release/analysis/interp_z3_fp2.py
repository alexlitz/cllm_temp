#!/usr/bin/env python3
"""interp_z3_fp2.py — the three fp64 COLUMN lemmas of the min-flop machine
(§591 add / §591 sub / §593 mul-half), second attempt (W-Z3FP).

analysis/interp_z3.py t3() states these three lemmas in Z3's IEEE-754 theory
and TIMES OUT on all of them (240 s, default solver, Int-sorted u,v +
uninterpreted silu + quantified axiom A1).  The bridge lemma (u>=1 ->
arg >= 1e6) proves there in 33 s, so the mathematics is fine; the wall is the
solver reasoning about the rounding-error CHAIN (div, mul, add, div) in one
query.  This file does NOT modify interp_z3.py; it closes the three lemmas
by DECOMPOSITION:

  Every rounding step becomes its own Z3 lemma over a FRESH fp64 constant
  that stands for the previous step's result, constrained by EXACTLY the
  previous lemma's conclusion (the same Python function builds the
  conclusion formula and the next lemma's hypothesis, so the chaining is
  syntactic, not re-typed).  Each lemma then bit-blasts ONE fp operation
  with interval-pinned operands, which Z3's qffp tactic (fpa2bv -> SAT)
  discharges in seconds to minutes.  The CHAIN lemma per column finally
  asserts the ground instances of every step on the ACTUAL chain terms and
  the negation of the ORIGINAL interp_z3 claim — UNSAT there is the
  modus-ponens check, done by the solver on the real terms (no abstraction).

  Method, every lemma: VALIDITY BY UNSAT (free constants + domain
  constraints; Not(claim) unsat).  Tiers:
    QF  pure QF_FP+BV, tactic qffp, unconditional.
    A1  conditional on AXIOM A1 (silu(x)==x for fp64 x>=36; silu(0)==0;
        exhausted externally, interp_proof.py L1) — the silu-elimination
        lemma is the ONLY place A1 is used, via quantifier instantiation
        (Z3 default solver, E-matching).

  Statement changes vs interp_z3.t3 (and nothing else): u,v are BitVec(8)
  instead of Int with 0<=u<=255 (the identical domain, as a sort rather
  than a constraint), and exact integer constants are built by
  fpUnsignedToFP of BV products instead of Int2BV — Z3's fpa2bv path
  handles BV->FP conversions, the Int<->BV bridge forces the SMT core.
  The interval bounds use eps values that are EXACTLY representable at
  every centre in their domain (checked statically in main()), so
  `within(x, c, eps)` means literally c-eps <= x <= c+eps.

  Modeling caveat carried over from interp_z3: the /S step is fpDiv by
  SCALE, which is what the machine's ADD snap does
  (`h[:, add_idx].div(SCALE).round()`); the MUL path's /S is a W_down
  multiply by fl((1/S)*pv/2^32) in the real machine — the mul-half lemma
  is interp_z3's statement, proven as stated.

  --portfolio  runs the UNDECOMPOSED original lemmas under a set of solver
  configurations with a long budget (default 1200 s each) and records
  which tactic/timeout closes what (results/interp_z3_fp2_portfolio_*.json,
  append-only observations tagged with host load — Z3's timeout is
  wall-clock); main() / --merge-portfolio embed them into the main JSON.
  Finding (docs/INTERP_PROOF.md, W-Z3FP): only the bare
  simplify->propagate-values->fpa2bv->simplify->bit-blast->sat pipeline
  closes the three undecomposed linear-form lemmas (400-570 s, idle host);
  the default solver, qffp, the SMT core and the original Int encoding do
  not within 20 min.

Run:  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_z3_fp2.py
      PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_z3_fp2.py \
          --portfolio --configs orig-int-default,bv8-linear-qffp --budget 1200
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
import time

import z3

F = z3.RoundNearestTiesToEven()
FPS = z3.FPSort(11, 53)
RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "interp_sae", "results")
RESULTS = []          # decomposition lemma records
DEFAULT_TIMEOUT = 1_200_000


def fpv(x):
    return z3.FPVal(x, FPS)


def tofp(bv):
    """exact fp64 of an unsigned bitvector value (all values here < 2^53)"""
    return z3.fpUnsignedToFP(F, bv, FPS)


def tofps(bv):
    """exact fp64 of a signed bitvector value"""
    return z3.fpSignedToFP(F, bv, FPS)


def within(x, center, eps):
    """center-eps <= x <= center+eps (fp comparisons; the bounds are exact
    because every deployed (center, eps) has center+-eps representable —
    main() checks this statically).  NaN/inf x fail the comparisons."""
    return z3.And(z3.fpGEQ(x, z3.fpSub(F, center, eps)),
                  z3.fpLEQ(x, z3.fpAdd(F, center, eps)))


def bnd(q, want, margin):
    """the interp_z3 claim shape: want-margin < q < want+margin"""
    return z3.And(z3.fpLT(q, z3.fpAdd(F, want, margin)),
                  z3.fpGT(q, z3.fpSub(F, want, margin)))


# ---- the machine's constants (interp_z3.t3 / minflop_machine) -------------
C = fpv(255.0e6)          # S*255: the §591 up-row weight on a /255 byte lane
Cf = fpv(255.0)           # the /255 lane divisor and the §593 gate weight
SM = fpv(1.0e6)           # SCALE
ZERO = fpv(0.0)
E25, E23, E22, E16 = (fpv(2.0 ** -25), fpv(2.0 ** -23), fpv(2.0 ** -22),
                      fpv(2.0 ** -16))
MIL32 = z3.BitVecVal(1000000, 32)
MIL64 = z3.BitVecVal(1000000, 64)


def z32(b):
    return z3.ZeroExt(32 - b.size(), b)


def z64(b):
    return z3.ZeroExt(64 - b.size(), b)


# exact fp64 integer targets (all < 2^53)
def U_(u):            # u*1e6            <= 255e6 < 2^28
    return tofp(z32(u) * MIL32)


def W_(u, v):         # (u+v)*1e6        <= 510e6 < 2^29
    return tofp((z32(u) + z32(v)) * MIL32)


def D_(u, v):         # (u-v)*1e6 signed, |.| <= 255e6
    return tofps((z32(u) - z32(v)) * MIL32)


def WS_(u, v):        # (u+255-v)*1e6    <= 510e6
    return tofp((z32(u) + z3.BitVecVal(255, 32) - z32(v)) * MIL32)


def P_(u, v):         # u*v*1e6          <= 65025e6 < 2^36
    return tofp(z64(u) * z64(v) * MIL64)


# ---- the step conclusions (each is ALSO the next step's hypothesis) --------
def lane_up_concl(t, u):
    """ADD.1: t stands for fl(C * fl(u/255))"""
    return z3.And(within(t, U_(u), E25), z3.Implies(u == 0, t == ZERO))


def lane_neg_concl(tn, v):
    """SUB.1: tn stands for fl(-C * fl(v/255))"""
    return z3.And(within(tn, z3.fpNeg(U_(v)), E25),
                  z3.Implies(v == 255, tn == z3.fpNeg(C)),
                  z3.Implies(v == 0, z3.And(z3.fpIsZero(tn),
                                            z3.fpIsNegative(tn))))


def sum_concl(s, u, v):
    """ADD.2: s stands for fl(tu + tv)"""
    return z3.And(within(s, W_(u, v), E23),
                  z3.Implies(z3.And(u == 0, v == 0), s == ZERO))


def sub1_concl(s1, u, v):
    """SUB.2: s1 stands for fl(tu + tn)"""
    return z3.And(within(s1, D_(u, v), E23),
                  z3.Implies(z3.And(u == 0, v == 255), s1 == z3.fpNeg(C)))


def sub2_concl(s, u, v):
    """SUB.3: s stands for fl(s1 + C)"""
    return z3.And(within(s, WS_(u, v), E22),
                  z3.Implies(z3.And(u == 0, v == 255), s == ZERO))


def prod_concl(p, u, v):
    """MUL.3: p stands for fl(tu * v)"""
    return within(p, P_(u, v), E16)


def linear_region(s):
    """the A1 premise: s is exactly +0 or >= 36"""
    return z3.Or(s == ZERO, z3.fpGEQ(s, fpv(36.0)))


# ---- solver harness ---------------------------------------------------------
def make_solver(tac):
    if tac == "qffp":
        return z3.Tactic("qffp").solver()
    if tac == "default":
        return z3.Solver()
    if tac == "smt":
        return z3.Tactic("smt").solver()
    if tac == "fpa2bv-sat":
        return z3.Then("simplify", "propagate-values", "fpa2bv", "simplify",
                       "bit-blast", "sat").solver()
    if tac == "qffpbv":
        return z3.Tactic("qffpbv").solver()
    raise ValueError(tac)


def prove(name, column, claim, hyps=(), tier="QF", tac="qffp",
          timeout=None, hyp_names=(), note=""):
    timeout = DEFAULT_TIMEOUT if timeout is None else timeout
    s = make_solver(tac)
    s.set("timeout", timeout)
    for h in hyps:
        s.add(h)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = r == z3.unsat
    rec = {"name": name, "column": column, "tier": tier, "tactic": tac,
           "hypotheses": list(hyp_names), "status": str(r),
           "seconds": round(dt, 1), "proven": bool(ok),
           "timeout_s": timeout // 1000}
    if note:
        rec["note"] = note
    if r == z3.sat:
        try:
            rec["counterexample"] = str(s.model())
        except z3.Z3Exception:
            pass
    RESULTS.append(rec)
    print(f"{'PROVEN ' if ok else str(r).upper() + ' '}[{tier}/{tac}] "
          f"{name}  ({dt:.1f}s)", flush=True)
    return ok


# ---- shared A1 / silu glue --------------------------------------------------
def silu_axioms(silu):
    xx = z3.FP("xx", FPS)
    return [z3.ForAll([xx], z3.Implies(z3.fpGEQ(xx, fpv(36.0)),
                                       silu(xx) == xx)),
            z3.ForAll([xx], z3.Implies(z3.fpLEQ(xx, fpv(-746.0)),
                                       z3.And(z3.fpIsZero(silu(xx)),
                                              z3.fpIsNegative(silu(xx))))),
            silu(ZERO) == ZERO]


# =========================================================================== #
def column_add(silu):
    print("== ADD column: r = fl(silu(fl(fl(C*xu) + fl(C*xv))) / S), "
          "claim |r - (u+v)| < 0.1", flush=True)
    u, v = z3.BitVecs("u v", 8)
    xu = z3.fpDiv(F, tofp(u), Cf)
    xv = z3.fpDiv(F, tofp(v), Cf)
    tu_act = z3.fpMul(F, C, xu)                 # the ACTUAL chain terms
    tv_act = z3.fpMul(F, C, xv)
    s_act = z3.fpAdd(F, tu_act, tv_act)
    r_act = z3.fpDiv(F, silu(s_act), SM)
    want = tofp(z32(u) + z32(v))
    M = fpv(0.1)

    # ADD.1 lane (unconditional): the /255 lane times the S*255 up weight
    prove("ADD.1 lane-up: |fl(C*fl(u/255)) - u*1e6| <= 2^-25 and "
          "u==0 -> +0, all u", "add", lane_up_concl(tu_act, u))
    # ADD.2 sum over FREE tu,tv constrained by ADD.1's conclusion
    tu, tv, s = z3.FPs("tu tv s", FPS)
    prove("ADD.2 sum: |fl(tu+tv) - (u+v)*1e6| <= 2^-23 and u==v==0 -> +0",
          "add", sum_concl(z3.fpAdd(F, tu, tv), u, v),
          [lane_up_concl(tu, u), lane_up_concl(tv, v)],
          hyp_names=["ADD.1(tu,u)", "ADD.1(tv,v)"])
    # ADD.3 bridge: the sum is in A1's linear region
    prove("ADD.3 bridge: ADD.2(s) -> s == +0 or s >= 36", "add",
          linear_region(s), [sum_concl(s, u, v)], hyp_names=["ADD.2(s,u,v)"])
    # ADD.4 division over the FREE s
    prove("ADD.4 div: ADD.2(s) -> |fl(s/S) - (u+v)| < 0.1", "add",
          bnd(z3.fpDiv(F, s, SM), want, M), [sum_concl(s, u, v)],
          hyp_names=["ADD.2(s,u,v)"])
    # ADD.5 silu elimination — the ONLY use of A1
    prove("ADD.5 silu-elim [A1]: (s == +0 or s >= 36) -> silu(s) == s",
          "add", z3.Implies(linear_region(s), silu(s) == s),
          silu_axioms(silu), tier="A1", tac="default",
          hyp_names=["A1 (quantified; exhausted in interp_proof L1)"])
    # ADD.6 composition on the real fpDiv terms (congruence)
    wnt = z3.FP("want", FPS)
    prove("ADD.6 compose: silu(s)==s and bnd(fl(s/S)) -> bnd(fl(silu(s)/S))",
          "add", z3.Implies(z3.And(silu(s) == s,
                                   bnd(z3.fpDiv(F, s, SM), wnt, M)),
                            bnd(z3.fpDiv(F, silu(s), SM), wnt, M)),
          tac="default")
    # ADD.CHAIN: ground instances of ADD.1..6 on the ACTUAL terms imply the
    # ORIGINAL interp_z3 claim (modus ponens checked by the solver)
    inst = [lane_up_concl(tu_act, u), lane_up_concl(tv_act, v),
            z3.Implies(z3.And(lane_up_concl(tu_act, u),
                              lane_up_concl(tv_act, v)),
                       sum_concl(s_act, u, v)),
            z3.Implies(sum_concl(s_act, u, v), linear_region(s_act)),
            z3.Implies(sum_concl(s_act, u, v),
                       bnd(z3.fpDiv(F, s_act, SM), want, M)),
            z3.Implies(linear_region(s_act), silu(s_act) == s_act),
            z3.Implies(z3.And(silu(s_act) == s_act,
                              bnd(z3.fpDiv(F, s_act, SM), want, M)),
                       bnd(r_act, want, M))]
    prove("ADD.CHAIN: instances of ADD.1-6 on the actual terms -> "
          "|r-(u+v)| < 0.1 (the interp_z3 add-col statement)", "add",
          bnd(r_act, want, M), inst, tier="A1", tac="default",
          hyp_names=["ADD.1..ADD.6 ground instances"],
          note="the conclusion is interp_z3.t3 add-col with u,v:BV8")


def column_sub(silu):
    print("== SUB column: r = fl(silu(fl(fl(fl(C*xu) + fl(-C*xv)) + C)) / S),"
          " claim |r - (u+255-v)| < 0.1", flush=True)
    u, v = z3.BitVecs("u v", 8)
    xu = z3.fpDiv(F, tofp(u), Cf)
    xv = z3.fpDiv(F, tofp(v), Cf)
    tu_act = z3.fpMul(F, C, xu)
    tn_act = z3.fpMul(F, z3.fpNeg(C), xv)
    s1_act = z3.fpAdd(F, tu_act, tn_act)
    s_act = z3.fpAdd(F, s1_act, C)
    r_act = z3.fpDiv(F, silu(s_act), SM)
    want = tofp(z32(u) + z3.BitVecVal(255, 32) - z32(v))
    M = fpv(0.1)

    prove("SUB.1 lane-neg: |fl(-C*fl(v/255)) + v*1e6| <= 2^-25, "
          "v==255 -> -C, v==0 -> -0, all v", "sub", lane_neg_concl(tn_act, v))
    tu, tn, s1, s = z3.FPs("tu tn s1 s", FPS)
    prove("SUB.2 sum1: |fl(tu+tn) - (u-v)*1e6| <= 2^-23 and "
          "u==0&v==255 -> -C", "sub", sub1_concl(z3.fpAdd(F, tu, tn), u, v),
          [lane_up_concl(tu, u), lane_neg_concl(tn, v)],
          hyp_names=["ADD.1(tu,u)", "SUB.1(tn,v)"])
    prove("SUB.3 sum2: |fl(s1+C) - (u+255-v)*1e6| <= 2^-22 and "
          "u==0&v==255 -> +0", "sub", sub2_concl(z3.fpAdd(F, s1, C), u, v),
          [sub1_concl(s1, u, v)], hyp_names=["SUB.2(s1,u,v)"])
    prove("SUB.4 bridge: SUB.3(s) -> s == +0 or s >= 36", "sub",
          linear_region(s), [sub2_concl(s, u, v)], hyp_names=["SUB.3(s,u,v)"])
    prove("SUB.5 div: SUB.3(s) -> |fl(s/S) - (u+255-v)| < 0.1", "sub",
          bnd(z3.fpDiv(F, s, SM), want, M), [sub2_concl(s, u, v)],
          hyp_names=["SUB.3(s,u,v)"])
    prove("SUB.6 silu-elim [A1]: (s == +0 or s >= 36) -> silu(s) == s",
          "sub", z3.Implies(linear_region(s), silu(s) == s),
          silu_axioms(silu), tier="A1", tac="default",
          hyp_names=["A1 (quantified; exhausted in interp_proof L1)"])
    wnt = z3.FP("want", FPS)
    prove("SUB.7 compose: silu(s)==s and bnd(fl(s/S)) -> bnd(fl(silu(s)/S))",
          "sub", z3.Implies(z3.And(silu(s) == s,
                                   bnd(z3.fpDiv(F, s, SM), wnt, M)),
                            bnd(z3.fpDiv(F, silu(s), SM), wnt, M)),
          tac="default")
    inst = [lane_up_concl(tu_act, u), lane_neg_concl(tn_act, v),
            z3.Implies(z3.And(lane_up_concl(tu_act, u),
                              lane_neg_concl(tn_act, v)),
                       sub1_concl(s1_act, u, v)),
            z3.Implies(sub1_concl(s1_act, u, v), sub2_concl(s_act, u, v)),
            z3.Implies(sub2_concl(s_act, u, v), linear_region(s_act)),
            z3.Implies(sub2_concl(s_act, u, v),
                       bnd(z3.fpDiv(F, s_act, SM), want, M)),
            z3.Implies(linear_region(s_act), silu(s_act) == s_act),
            z3.Implies(z3.And(silu(s_act) == s_act,
                              bnd(z3.fpDiv(F, s_act, SM), want, M)),
                       bnd(r_act, want, M))]
    prove("SUB.CHAIN: instances of ADD.1, SUB.1-7 on the actual terms -> "
          "|r-(u+255-v)| < 0.1 (the interp_z3 sub-col statement)", "sub",
          bnd(r_act, want, M), inst, tier="A1", tac="default",
          hyp_names=["ADD.1, SUB.1..SUB.7 ground instances"],
          note="the conclusion is interp_z3.t3 sub-col with u,v:BV8")


def column_mul(silu):
    print("== MUL half: r = fl(fl(silu(fl(C*xu)) * fl(255*xv)) / S), "
          "claim |r - u*v| < 1e-3", flush=True)
    u, v = z3.BitVecs("u v", 8)
    xu = z3.fpDiv(F, tofp(u), Cf)
    xv = z3.fpDiv(F, tofp(v), Cf)
    tu_act = z3.fpMul(F, C, xu)
    g_act = z3.fpMul(F, Cf, xv)
    p_act = z3.fpMul(F, silu(tu_act), g_act)
    r_act = z3.fpDiv(F, p_act, SM)
    want = tofp(z32(u) * z32(v))
    M = fpv(1e-3)
    vf = tofp(z32(v))

    prove("MUL.1 gate-rt: fl(255*fl(v/255)) == v EXACTLY, all v", "mul",
          g_act == vf)
    tu, p = z3.FPs("tu p", FPS)
    prove("MUL.2 bridge: ADD.1(tu) -> tu == +0 or tu >= 36", "mul",
          linear_region(tu), [lane_up_concl(tu, u)], hyp_names=["ADD.1(tu,u)"])
    prove("MUL.3 prod: ADD.1(tu) -> |fl(tu*v) - u*v*1e6| <= 2^-16", "mul",
          prod_concl(z3.fpMul(F, tu, vf), u, v), [lane_up_concl(tu, u)],
          hyp_names=["ADD.1(tu,u)"])
    prove("MUL.4 div: MUL.3(p) -> |fl(p/S) - u*v| < 1e-3", "mul",
          bnd(z3.fpDiv(F, p, SM), want, M), [prod_concl(p, u, v)],
          hyp_names=["MUL.3(p,u,v)"])
    prove("MUL.5 silu-elim [A1]: (tu == +0 or tu >= 36) -> silu(tu) == tu",
          "mul", z3.Implies(linear_region(tu), silu(tu) == tu),
          silu_axioms(silu), tier="A1", tac="default",
          hyp_names=["A1 (quantified; exhausted in interp_proof L1)"])
    g = z3.FP("g", FPS)
    wnt = z3.FP("want", FPS)
    prove("MUL.6 compose: silu(tu)==tu and g==v and bnd(fl(fl(tu*v)/S)) -> "
          "bnd(fl(fl(silu(tu)*g)/S))", "mul",
          z3.Implies(z3.And(silu(tu) == tu, g == vf,
                            bnd(z3.fpDiv(F, z3.fpMul(F, tu, vf), SM), wnt, M)),
                     bnd(z3.fpDiv(F, z3.fpMul(F, silu(tu), g), SM), wnt, M)),
          tac="default")
    inst = [lane_up_concl(tu_act, u), g_act == vf,
            z3.Implies(lane_up_concl(tu_act, u), linear_region(tu_act)),
            z3.Implies(lane_up_concl(tu_act, u),
                       prod_concl(z3.fpMul(F, tu_act, vf), u, v)),
            z3.Implies(prod_concl(z3.fpMul(F, tu_act, vf), u, v),
                       bnd(z3.fpDiv(F, z3.fpMul(F, tu_act, vf), SM), want, M)),
            z3.Implies(linear_region(tu_act), silu(tu_act) == tu_act),
            z3.Implies(z3.And(silu(tu_act) == tu_act, g_act == vf,
                              bnd(z3.fpDiv(F, z3.fpMul(F, tu_act, vf), SM),
                                  want, M)),
                       bnd(r_act, want, M))]
    prove("MUL.CHAIN: instances of ADD.1, MUL.1-6 on the actual terms -> "
          "|r-u*v| < 1e-3 (the interp_z3 mul-half statement)", "mul",
          bnd(r_act, want, M), inst, tier="A1", tac="default",
          hyp_names=["ADD.1, MUL.1..MUL.6 ground instances"],
          note="the conclusion is interp_z3.t3 mul-half with u,v:BV8")


# =========================================================================== #
# static sanity: every within(x, c, eps) bound is exactly representable, so
# the lemma statements read literally as |x - c| <= eps.  (Python fp64 is
# IEEE-754 RNE, the same arithmetic Z3 models; this is a 2^16 check of a
# representability CLAIM about the statements, not part of any proof.)
def representable_bounds():
    def repr_ok(c, e):
        return (c + e) - c == e and c - (c - e) == e
    ok = True
    for u in range(256):
        ok &= repr_ok(u * 1e6, 2.0 ** -25)
        ok &= repr_ok(-u * 1e6, 2.0 ** -25)
        for v in range(256):
            ok &= repr_ok((u + v) * 1e6, 2.0 ** -23)
            ok &= repr_ok((u - v) * 1e6, 2.0 ** -23)
            ok &= repr_ok((u + 255 - v) * 1e6, 2.0 ** -22)
            ok &= repr_ok(u * v * 1e6, 2.0 ** -16)
    return bool(ok)


# =========================================================================== #
# --sanity: the harness is not vacuous.  (a) every step lemma's hypothesis
# set is SATISFIABLE (a lemma over an unsatisfiable hypothesis would be
# "proven" for free); (b) a deliberately FALSE variant — the lane bound
# tightened to 2^-27, below the measured 1-ulp dust at 7 bytes — must come
# back SAT with a counterexample at one of those bytes.
def run_sanity():
    u, v = z3.BitVecs("u v", 8)
    tu, tv, tn, s, s1, p = z3.FPs("tu tv tn s s1 p", FPS)
    hypsets = {
        "ADD.2 hyps": [lane_up_concl(tu, u), lane_up_concl(tv, v)],
        "ADD.3/4 hyps": [sum_concl(s, u, v)],
        "SUB.2 hyps": [lane_up_concl(tu, u), lane_neg_concl(tn, v)],
        "SUB.3 hyps": [sub1_concl(s1, u, v)],
        "SUB.4/5 hyps": [sub2_concl(s, u, v)],
        "MUL.2/3 hyps": [lane_up_concl(tu, u)],
        "MUL.4 hyps": [prod_concl(p, u, v)],
    }
    out = []
    for nm, hs in hypsets.items():
        sv = make_solver("qffp")
        sv.set("timeout", 120_000)
        for h in hs:
            sv.add(h)
        t0 = time.time()
        r = sv.check()
        out.append({"check": f"{nm} satisfiable (non-vacuous)", "status": str(r),
                    "ok": r == z3.sat, "seconds": round(time.time() - t0, 1)})
        print(f"sanity {nm}: {r} ({out[-1]['seconds']}s)", flush=True)
    t_act = z3.fpMul(F, C, z3.fpDiv(F, tofp(u), Cf))
    sv = make_solver("qffp")
    sv.set("timeout", 300_000)
    sv.add(z3.Not(within(t_act, U_(u), fpv(2.0 ** -27))))
    t0 = time.time()
    r = sv.check()
    ce = None
    if r == z3.sat:
        ce = sv.model().eval(u).as_long()
    out.append({"check": "FALSE variant: lane bound 2^-27 must be SAT "
                         "(counterexample at an inexact byte)",
                "status": str(r), "ok": r == z3.sat, "counterexample_u": ce,
                "seconds": round(time.time() - t0, 1)})
    print(f"sanity false-variant (lane 2^-27): {r}, u={ce} "
          f"({out[-1]['seconds']}s)", flush=True)
    if ce is not None:
        err = 255.0e6 * (ce / 255.0) - ce * 1e6
        print(f"   python fp64 check: fl(C*fl({ce}/255)) - {ce}e6 = {err!r}")
        out[-1]["python_fp64_dust_at_u"] = err
    return out


# =========================================================================== #
# --portfolio: the UNDECOMPOSED original lemmas under tactic configurations
def portfolio_lemmas(encoding):
    """Return [(lemma_name, claim, axioms)] for the three original lemmas.
    encoding: 'orig-int'  — interp_z3.t3 verbatim (Int u,v; silu UF + A1)
              'bv8-uf'    — u,v:BV8, silu UF + A1 (SMT core, quantifiers)
              'bv8-linear'— u,v:BV8, silu replaced by identity (the
                            linear-region form; valid under A1 + bridge),
                            pure QF_FP+BV"""
    silu = z3.Function("silu", FPS, FPS)
    if encoding == "orig-int":
        u, v = z3.Ints("u v")
        B = [0 <= u, u <= 255, 0 <= v, v <= 255]

        def fpi(i):
            return z3.fpUnsignedToFP(F, z3.Int2BV(i, 32), FPS)
        xu = z3.fpDiv(F, fpi(u), Cf)
        xv = z3.fpDiv(F, fpi(v), Cf)
        want_a, want_s, want_m = (fpi(u + v), fpi(u + 255 - v),
                                  z3.fpMul(F, fpi(u), fpi(v)))
        ax = B + [z3.And(*silu_axioms(silu))]
        sl = silu
    else:
        u, v = z3.BitVecs("u v", 8)
        xu = z3.fpDiv(F, tofp(u), Cf)
        xv = z3.fpDiv(F, tofp(v), Cf)
        want_a = tofp(z32(u) + z32(v))
        want_s = tofp(z32(u) + z3.BitVecVal(255, 32) - z32(v))
        want_m = tofp(z32(u) * z32(v))
        if encoding == "bv8-uf":
            ax = silu_axioms(silu)
            sl = silu
        else:
            ax = []
            sl = (lambda x: x)
    arg_a = z3.fpAdd(F, z3.fpMul(F, C, xu), z3.fpMul(F, C, xv))
    r_a = z3.fpDiv(F, sl(arg_a), SM)
    arg_s = z3.fpAdd(F, z3.fpAdd(F, z3.fpMul(F, C, xu),
                                 z3.fpMul(F, z3.fpNeg(C), xv)), C)
    r_s = z3.fpDiv(F, sl(arg_s), SM)
    r_m = z3.fpDiv(F, z3.fpMul(F, sl(z3.fpMul(F, C, xu)),
                               z3.fpMul(F, Cf, xv)), SM)
    return [("add-col", bnd(r_a, want_a, fpv(0.1)), ax),
            ("sub-col", bnd(r_s, want_s, fpv(0.1)), ax),
            ("mul-half", bnd(r_m, want_m, fpv(1e-3)), ax)]


PORTFOLIO_CONFIGS = {
    # name: (encoding, tactic)
    "orig-int-default": ("orig-int", "default"),
    "bv8-uf-default": ("bv8-uf", "default"),
    "bv8-linear-qffp": ("bv8-linear", "qffp"),
    "bv8-linear-smt": ("bv8-linear", "smt"),
    "bv8-linear-fpa2bv-sat": ("bv8-linear", "fpa2bv-sat"),
    "bv8-linear-default": ("bv8-linear", "default"),
}


def run_portfolio(configs, budget_s, only_lemmas=None, note=""):
    os.makedirs(RES_DIR, exist_ok=True)
    for cfg in configs:
        enc, tac = PORTFOLIO_CONFIGS[cfg]
        path = os.path.join(RES_DIR, f"interp_z3_fp2_portfolio_{cfg}.json")
        recs = []
        if os.path.exists(path):
            with open(path) as fh:
                recs = json.load(fh).get("attempts", [])
        for name, claim, ax in portfolio_lemmas(enc):
            if only_lemmas and name not in only_lemmas:
                continue
            try:
                s = make_solver(tac)
            except z3.Z3Exception as e:
                recs.append({"lemma": name, "config": cfg, "encoding": enc,
                             "tactic": tac, "status": f"tactic-error: {e}"})
                continue
            s.set("timeout", budget_s * 1000)
            for a in ax:
                s.add(a)
            s.add(z3.Not(claim))
            t0 = time.time()
            try:
                r = s.check()
                status = str(r)
            except z3.Z3Exception as e:
                status = f"error: {e}"
            dt = time.time() - t0
            rec = {"lemma": name, "config": cfg, "encoding": enc,
                   "tactic": tac, "budget_s": budget_s, "status": status,
                   "seconds": round(dt, 1), "proven": status == "unsat"}
            if status == "unknown":
                try:
                    rec["reason"] = s.reason_unknown()
                except z3.Z3Exception:
                    pass
            if note:
                rec["note"] = note
            print(f"[portfolio {cfg}] {name}: {status} ({dt:.1f}s)", flush=True)
            # re-read at write time so parallel streams of the same config
            # merge instead of clobber; records are OBSERVATIONS and are
            # append-only (a timeout under host load and a proof on an idle
            # host are both kept — see the doc's portfolio table)
            if os.path.exists(path):
                with open(path) as fh:
                    recs = json.load(fh).get("attempts", [])
            recs.append(rec)
            with open(path, "w") as fh:
                json.dump({"config": cfg, "encoding": enc, "tactic": tac,
                           "attempts": recs}, fh, indent=1)


def load_portfolio():
    out = []
    for p in sorted(glob.glob(os.path.join(RES_DIR,
                                           "interp_z3_fp2_portfolio_*.json"))):
        with open(p) as fh:
            out.extend(json.load(fh).get("attempts", []))
    return out


# =========================================================================== #
def main(argv=None):
    global DEFAULT_TIMEOUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--portfolio", action="store_true")
    ap.add_argument("--configs", default=",".join(PORTFOLIO_CONFIGS))
    ap.add_argument("--budget", type=int, default=1200,
                    help="portfolio seconds per attempt")
    ap.add_argument("--lemmas", default="",
                    help="portfolio: comma subset of add-col,sub-col,mul-half")
    ap.add_argument("--only", default="",
                    help="decomposition: comma subset of add,sub,mul")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT // 1000,
                    help="decomposition seconds per lemma")
    ap.add_argument("--merge-portfolio", action="store_true",
                    help="re-embed the portfolio_*.json records into the "
                         "existing results JSON without re-proving")
    ap.add_argument("--sanity", action="store_true",
                    help="non-vacuity + false-variant checks; recorded into "
                         "the existing results JSON")
    ap.add_argument("--note", default="",
                    help="portfolio: free-text tag stored on each record "
                         "(e.g. host load — timeouts are wall-clock)")
    a = ap.parse_args(argv)
    DEFAULT_TIMEOUT = a.timeout * 1000

    if a.portfolio:
        run_portfolio([c for c in a.configs.split(",") if c], a.budget,
                      set(filter(None, a.lemmas.split(","))) or None, a.note)
        return 0
    if a.merge_portfolio or a.sanity:
        path = os.path.join(RES_DIR, "interp_z3_fp2.json")
        with open(path) as fh:
            out = json.load(fh)
        if a.sanity:
            out["sanity"] = run_sanity()
            ok = all(r["ok"] for r in out["sanity"])
            print(f"[sanity] {'ALL OK' if ok else 'FAILED'}")
        if a.merge_portfolio:
            out["portfolio"] = load_portfolio()
            print(f"[merged] {len(out['portfolio'])} portfolio attempts")
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"-> {path}")
        return 0 if (not a.sanity or ok) else 1

    t0 = time.time()
    only = set(filter(None, a.only.split(",")))
    silu = z3.Function("silu", FPS, FPS)
    rb = representable_bounds()
    print(f"static: all within() bounds exactly representable: {rb}",
          flush=True)
    if not only or "add" in only:
        column_add(silu)
    if not only or "sub" in only:
        column_sub(silu)
    if not only or "mul" in only:
        column_mul(silu)

    wall = time.time() - t0
    n_ok = sum(1 for r in RESULTS if r["proven"])
    chains = {r["column"]: r["proven"] for r in RESULTS if "CHAIN" in r["name"]}
    print(f"\n== SUMMARY ({wall:.0f}s)")
    for r in RESULTS:
        if not r["proven"]:
            print(f"  NOT PROVEN [{r['tier']}/{r['tactic']}] {r['name']}: "
                  f"{r['status']} ({r['seconds']}s)")
    print(f"{n_ok}/{len(RESULTS)} lemmas PROVEN (validity by unsat); "
          f"column theorems: {chains}")
    port = load_portfolio()
    os.makedirs(RES_DIR, exist_ok=True)
    out = {"meta": {"script": os.path.relpath(__file__), "z3": z3.get_version_string(),
                    "python": sys.version.split()[0], "wall_s": round(wall, 1),
                    "method": "validity by unsat; decomposition — each "
                              "rounding step a lemma over a fresh fp64 "
                              "constant pinned by the previous lemma's "
                              "conclusion; CHAIN lemma = ground modus ponens "
                              "on the actual terms",
                    "axioms": ["A1: silu(x)==x for fp64 x>=36; silu(0)==0; "
                               "silu(x)==-0.0 for x<=-746 (interp_proof L1, "
                               "exhausted externally)"],
                    "within_bounds_exactly_representable": rb,
                    "env": {k: os.environ.get(k) for k in
                            ("PYTHONHASHSEED", "OMP_NUM_THREADS")}},
           "lemmas": RESULTS,
           "column_theorems": {c: ("PROVEN" if ok else "NOT PROVEN")
                               for c, ok in chains.items()},
           "tally": {"proven": n_ok, "total": len(RESULTS)},
           "portfolio": port}
    path = os.path.join(RES_DIR, "interp_z3_fp2.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[done] -> {path}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
