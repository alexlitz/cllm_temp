#!/usr/bin/env python3
"""interp_z3_r2.py — the three SOLVER-LIMITED entries of interp_z3.py,
second attempt (wave W-Z3R).  interp_z3.py is untouched; this file re-encodes
each entry per the W-Z3FP lesson (fp columns in Z3, second attempt,
docs/INTERP_PROOF.md: the bare simplify->propagate-values->(fpa2bv)->simplify
->bit-blast->sat pipeline and decomposition close what default/qffp/SMT-core
cannot; Int<->BV bridges force the SMT core and are the wall).

Entries (from interp_z3.py t1()):

  1. shr[k=0..16]  "floor(signed/2^k)+wrap == hardware ashr" — proven there
     only for k=17..31; k<=16 unknown (60 s, default solver).  The encoding
     mixes Int floor-div/mod with BV2Int/Int2BV bridges.  HERE: a pure-BV
     statement of the same fact —

         Extract(31,0, SignExt(32,A) >>a k) == A >>a k        (shr-wrap[k])

     SMT-LIB defines bvashr as floor-division by 2^shift on the two's
     complement value, so SignExt(32,A) >>a k IS floor(signed(A)/2^k) and
     Extract(31,0,.) IS the "+wrap" (mod 2^32 truncation) — the equivalence
     of the two statements is by construction, documented lemma by lemma:
       (a) shr-floor-char[k]  proves the floor characterization of bvashr
           itself in pure BV64:  2^k*q <=s s <s 2^k*(q+1)  with q = s >>a k,
           s = SignExt(32,A);
       (b) int-ceil[k] + int-neg-floor[k] prove the machine's magnitude /
           correction formula equals floor on the negative side in pure Int
           (no BV):  If(mag%2^k==0, mag/2^k, mag/2^k+1) == (mag+2^k-1)/2^k
           and  -ceil(mag/2^k) == (-mag)/2^k  (z3 Int div is floor for
           positive divisors).
     CONTROL (--only shr-control): the ORIGINAL Int-bridge encoding verbatim
     at a longer budget, k=0..16 (+ spots 17/24/31), to record the wall.

  2. mul-32x32  the ZW3b class (also W-A2 proof_2mlp, W-A4): the monolithic
         Extract(31,0, al*bl + ((al*bh + ah*bl) << 16)) == A*B
     half-split congruence.  interp_z3.py proved the 16-bit block lemma +
     a vanishing term instead.  HERE:
       - blk8 / blk16 (block lemmas one and two levels down);
       - compose-int-16 / compose-int-byte: the SPLIT ALGEBRA in pure Int
         with the block products as abstract pinned constants (proof_deployed
         T1c has the 16-split with inline products; the byte split with 16
         pins and the abstract-pin formulation are here);
       - vanish-orig-verbatim: interp_z3.py's mul-vanish BODY verbatim —
         which comes back SAT: the encoded shift is 16 where the NAME (and
         the mathematics) says 32 (erratum, counterexample recorded);
         vanish-fix-overshoot / vanish-fix-64 are the true statements;
       - bridge8: the BV block multiplier == Int block product pin (the one
         mixed-theory meeting point, 8-bit wide);
       - the width LADDER mono{8,12,16,20,24,28} under default + the bare
         bit-blast pipeline, and mono32 at 20-30 min budgets — the precise
         solver frontier of the hard-SAT multiplier class.

  3. lt  the sign-decomposition equivalence in PURE BV (no Int bridge):
         Or(And(sa==sb, bvult(A,B)), And(sa!=sb, sa==1)) == bvslt(A,B)
     against THREE independent signed-compare oracles: z3's own bvslt
     (parsed from SMT-LIB), the flip-MSB construction (unsigned compare
     after inverting the sign bit), and the 33-bit subtract-sign test.
     NOTE (z3py semantics used throughout): on BitVec args `A < B` is
     bvSlt and `A <= B` is bvSle (SIGNED) — the 1-bit trap interp_z3 warns
     about — while z3.ULT/z3.ULE are the unsigned ones.  All comparisons
     here are built with the explicit helpers.

Method: VALIDITY BY UNSAT (free constants + domain constraints; Not(claim)
unsat).  Every attempt is recorded append-only into
analysis/interp_sae/results/interp_z3_r2.json (verdict, seconds, host load —
z3's timeout is wall-clock, see the W-Z3FP portfolio note) and every family
has a deliberate FALSE variant that must come back SAT (non-vacuity).

Run (CPU, one solver thread):
  PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python analysis/interp_z3_r2.py
  ... --only shr,lt,mul,mul-ladder,mul-mono32,shr-control,sanity
  ... --budget-scale 2        # multiply every per-lemma timeout
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import z3

M32 = 1 << 32
RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "interp_sae", "results")
RES_PATH = os.environ.get("Z3R2_RESULTS",
                          os.path.join(RES_DIR, "interp_z3_r2.json"))
ATTEMPTS: list[dict] = []
BUDGET_SCALE = 1.0


# --------------------------------------------------------------------------- #
def make_solver(tac):
    if tac == "default":
        return z3.Solver()
    if tac == "smt":
        return z3.Tactic("smt").solver()
    if tac == "qffpbv":
        return z3.Tactic("qffpbv").solver()
    if tac == "qfbv":
        return z3.Tactic("qfbv").solver()
    if tac == "bare":
        # the W-Z3FP pipeline, minus the fp-specific fpa2bv step
        return z3.Then("simplify", "propagate-values",
                       "bit-blast", "sat").solver()
    raise ValueError(tac)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_attempts():
    if os.path.exists(RES_PATH):
        with open(RES_PATH) as fh:
            return json.load(fh).get("attempts", [])
    return []


def merge_streams():
    """concatenate every interp_z3_r2*.json stream into the main file,
    deduping byte-identical attempt records (streams append to their own
    file; this is the fp2 portfolio merge pattern)."""
    import glob
    seen, merged = set(), []
    for p in sorted(glob.glob(os.path.join(RES_DIR, "interp_z3_r2*.json"))):
        if p == RES_PATH:
            continue
        with open(p) as fh:
            for r in json.load(fh).get("attempts", []):
                key = json.dumps(r, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    merged.append(r)
    for r in ATTEMPTS:
        key = json.dumps(r, sort_keys=True)
        if key not in seen:
            seen.add(key)
            merged.append(r)
    merged.sort(key=lambda r: (r["entry"], r["lemma"], r["pipeline"],
                               r["seconds"]))
    return merged


def persist():
    os.makedirs(RES_DIR, exist_ok=True)
    with open(RES_PATH, "w") as fh:
        json.dump({"meta": {"script": "analysis/interp_z3_r2.py",
                            "z3": z3.get_version_string(),
                            "python": sys.version.split()[0],
                            "method": "validity by unsat; re-encoded "
                                      "pure-BV / decomposed statements of "
                                      "interp_z3.py's three solver-limited "
                                      "entries (wave W-Z3R)",
                            "env": {k: os.environ.get(k) for k in
                                    ("PYTHONHASHSEED", "OMP_NUM_THREADS")},
                            "budget_scale": BUDGET_SCALE},
                   "attempts": ATTEMPTS}, fh, indent=1)


def prove(entry, name, claim, encoding, pipeline="default", hyps=(),
          timeout=60_000, expect="unsat", note=""):
    """One solver attempt; records and persists after EVERY lemma so long
    background runs stream their results.  expect: 'unsat' (a proof) or
    'sat' (a non-vacuity / false-variant check)."""
    s = make_solver(pipeline)
    s.set("timeout", int(timeout * BUDGET_SCALE))
    for h in hyps:
        s.add(h)
    s.add(z3.Not(claim))
    t0 = time.time()
    try:
        r = s.check()
        status = str(r)
    except z3.Z3Exception as e:
        status = f"error: {e}"
    dt = time.time() - t0
    ok = status == expect
    rec = {"entry": entry, "lemma": name, "encoding": encoding,
           "pipeline": pipeline, "status": status, "seconds": round(dt, 1),
           "timeout_s": int(timeout * BUDGET_SCALE // 1000),
           "expect": expect, "ok": bool(ok),
           "load1": round(os.getloadavg()[0], 1), "rss_mb": round(rss_mb(), 1)}
    if note:
        rec["note"] = note
    if status == "sat":
        try:
            rec["counterexample"] = str(s.model())
        except z3.Z3Exception:
            pass
    ATTEMPTS.append(rec)
    persist()
    tag = {("unsat", "unsat"): "PROVEN ", ("sat", "sat"): "REFUTED-AS-EXPECTED "}
    print(f"{tag.get((status, expect), status.upper() + ' ')}"
          f"[{entry}/{pipeline}] {name}  ({dt:.1f}s, load {rec['load1']})",
          flush=True)
    return ok


# =========================================================================== #
# entry 1: shr — pure-BV wrap formula over ashr
# =========================================================================== #
def shr_main():
    A = z3.BitVec("A", 32)
    for k in range(32):
        sext = z3.SignExt(32, A)                          # BV64 signed value
        lhs = z3.Extract(31, 0, sext >> z3.BitVecVal(k, 64))
        rhs = A >> z3.BitVecVal(k, 32)                    # hardware ashr
        prove("shr", f"shr-wrap[k={k}]: Extract(31,0, SignExt32(A) >>a {k})"
              f" == A >>a {k}  (floor(signed/2^{k}) + wrap == hardware ashr)",
              lhs == rhs, "pure BV (BV64 ashr + truncate vs BV32 ashr)")


def shr_floor_char():
    """bvashr IS floor-division by 2^k: the unique q with
    2^k*q <= s < 2^k*(q+1), in pure BV64 (signed compares <= / < are bvSle /
    bvSlt in z3py — deliberately used signed here)."""
    A = z3.BitVec("A", 32)
    s_ = z3.SignExt(32, A)
    for k in range(32):
        q = s_ >> z3.BitVecVal(k, 64)
        pk = z3.BitVecVal(1 << k, 64)
        prove("shr", f"shr-floor-char[k={k}]: q = s >>a {k} satisfies "
              f"2^{k}*q <=s s <s 2^{k}*(q+1)  (q = floor(s/2^{k}))",
              z3.And(pk * q <= s_, s_ < pk * (q + 1)),
              "pure BV64 (bvashr floor characterization)")


def shr_floor_unique():
    """uniqueness of the floor characterization: at most one q satisfies
    2^k*q <= s < 2^k*(q+1) (with the products NOT wrapping — without the
    guard the BV64 products wrap and admit spurious sandwiches, which the
    harness caught as SAT) — so shr-floor-char pins q = floor(s/2^k)
    EXACTLY, making bvashr == wrapped floor a full equivalence."""
    s_ = z3.BitVec("su", 64)
    q = z3.BitVec("qu", 64)
    q2 = z3.BitVec("qu2", 64)
    for k in range(32):
        pk = z3.BitVecVal(1 << k, 64)

        def sand(t):
            return z3.And(
                z3.BVMulNoOverflow(pk, t, signed=True),
                z3.BVMulNoUnderflow(pk, t),
                z3.BVMulNoOverflow(pk, t + 1, signed=True),
                z3.BVMulNoUnderflow(pk, t + 1),
                pk * t <= s_, s_ < pk * (t + 1))
        prove("shr", f"shr-floor-unique[k={k}]: two non-wrapping sandwiches"
              f" -> q == q2", q == q2, "pure BV64",
              hyps=[sand(q), sand(q2)], timeout=60_000)


def shr_int_side():
    """the machine's magnitude/correction formula == floor, pure Int side."""
    mag = z3.Int("mag")
    for k in range(1, 32):
        d = 1 << k
        ceil_form = z3.If(mag % d == 0, mag / d, mag / d + 1)
        prove("shr", f"int-ceil[k={k}]: If(mag%2^{k}==0, mag/2^{k}, "
              f"mag/2^{k}+1) == (mag+2^{k}-1)/2^{k}  (ceil identity)",
              ceil_form == (mag + d - 1) / d,
              "pure Int", hyps=[mag >= 0, mag < M32])
        prove("shr", f"int-neg-floor[k={k}]: -ceil(mag/2^{k}) == (-mag)/2^{k}"
              f"  (z3 Int div is floor; the machine's negative-side value)",
              -((mag + d - 1) / d) == (-mag) / d,
              "pure Int", hyps=[mag >= 0, mag < M32])


def shr_control(timeout_ms=90_000):
    """the ORIGINAL interp_z3.t1 shr encoding VERBATIM (lines 132-148),
    re-run at a longer budget: the Int floor-div/mod machinery compared to
    BV2Int(Int2BV(ai,32) >> k) — the mixed Int<->BV-bridge statement."""
    ai = z3.Int("ai")
    sa = z3.If(ai >= 2 ** 31, ai - M32, ai)
    for k0 in list(range(17)) + [17, 24, 31]:
        neg = sa < 0
        mag = z3.If(neg, -sa, sa)
        fm = mag / (2 ** k0)
        shr_val = z3.If(neg, -z3.If(mag % (2 ** k0) == 0, fm, fm + 1), fm)
        wrapped = z3.If(shr_val < 0, shr_val + M32, shr_val)
        prove("shr", f"shr-orig[k={k0}] (interp_z3 verbatim): "
              f"floor(signed/2^{k0})+wrap == hardware ashr",
              z3.Implies(z3.And(0 <= ai, ai < M32),
                         wrapped == z3.BV2Int(
                             z3.Int2BV(ai, 32) >> z3.BitVecVal(k0, 32), False)),
              "Int floor-div/mod + BV2Int bridge (interp_z3 original)",
              hyps=[0 <= ai, ai < M32], timeout=timeout_ms,
              note="control: the original mixed-theory encoding")


# =========================================================================== #
# entry 3 (cheap, run first): lt — pure-BV sign decomposition
# =========================================================================== #
def lt_main():
    A, B = z3.BitVecs("A B", 32)
    sa = z3.Extract(31, 31, A)                # BV1 sign bits
    sb = z3.Extract(31, 31, B)
    one1 = z3.BitVecVal(1, 1)
    # the Lean signed_lt decomposition, in BV (equality on BV1 is fine; the
    # documented trap is ORDER on BV1, which is signed — not used here)
    decomp = z3.Or(z3.And(sa == sb, z3.ULT(A, B)),
                   z3.And(sa != sb, sa == one1))
    # oracle 1: z3's own bvslt, parsed from SMT-LIB (independent of z3py's
    # operator construction)
    native = z3.parse_smt2_string("(assert (bvslt A B))",
                                  decls={"A": A, "B": B})[0]
    # oracle 2: flip the MSB, then unsigned compare
    flipA = z3.Concat(~sa, z3.Extract(30, 0, A))
    flipB = z3.Concat(~sb, z3.Extract(30, 0, B))
    o_flip = z3.ULT(flipA, flipB)
    # oracle 3: 33-bit subtract — the true difference's sign bit
    o_sub = z3.Extract(32, 32, z3.SignExt(1, A) - z3.SignExt(1, B)) == one1

    prove("lt", "lt-native: decomp == bvslt(A,B)  (the Lean signed_lt "
          "statement, pure BV, no Int bridge)", decomp == native,
          "pure BV (decomposition vs z3 bvslt)")
    prove("lt", "lt-flip-msb: decomp == bvult(flip(A), flip(B))",
          decomp == o_flip, "pure BV (flip-MSB oracle)")
    prove("lt", "lt-wide-sub: decomp == [bit 32 of sext1(A)-sext1(B)]",
          decomp == o_sub, "pure BV (33-bit subtract-sign oracle)")
    prove("lt", "lt-cross: flip-msb oracle == bvslt",
          o_flip == native, "pure BV (oracle cross-check)")
    prove("lt", "lt-cross: wide-sub oracle == bvslt",
          o_sub == native, "pure BV (oracle cross-check)")


def lt_sanity():
    """the WRONG oracle this wave's first draft used — sign-extend both
    operands and compare UNSIGNED — must be SAT (it maps negatives ABOVE
    positives, i.e. it is bvslt of the REVERSED order)."""
    A, B = z3.BitVecs("A B", 32)
    sa = z3.Extract(31, 31, A)
    sb = z3.Extract(31, 31, B)
    one1 = z3.BitVecVal(1, 1)
    decomp = z3.Or(z3.And(sa == sb, z3.ULT(A, B)),
                   z3.And(sa != sb, sa == one1))
    wrong = z3.ULT(z3.SignExt(1, A), z3.SignExt(1, B))
    prove("lt", "sanity: the WRONG oracle bvult(sext(A), sext(B)) differs "
          "from decomp (expected sat)", decomp == wrong,
          "pure BV", expect="sat",
          note="non-vacuity: a sign-extension + UNSIGNED compare is NOT a "
               "signed compare")


# =========================================================================== #
# entry 2: mul-32x32 (ZW3b class)
# =========================================================================== #
def mul_blocks():
    # blk8: one level below interp_z3's blk16 — 8-bit operands, 4-bit halves
    X8, Y8 = z3.BitVecs("X8 Y8", 8)
    xl = z3.ZeroExt(4, z3.Extract(3, 0, X8))
    xh = z3.ZeroExt(4, z3.Extract(7, 4, X8))
    yl = z3.ZeroExt(4, z3.Extract(3, 0, Y8))
    yh = z3.ZeroExt(4, z3.Extract(7, 4, Y8))
    prove("mul", "blk8: l*l + ((l*h + h*l) << 4) == X8*Y8 (low 8)",
          z3.Extract(7, 0, xl * yl + ((xl * yh + xh * yl) << 4)) == X8 * Y8,
          "pure BV (8-bit block lemma)", timeout=120_000)
    # blk16: interp_z3's mul-block[16] verbatim (restated here so this file
    # is self-contained)
    A16, B16 = z3.BitVecs("A16 B16", 16)
    a8l = z3.ZeroExt(8, z3.Extract(7, 0, A16))
    a8h = z3.ZeroExt(8, z3.Extract(15, 8, A16))
    b8l = z3.ZeroExt(8, z3.Extract(7, 0, B16))
    b8h = z3.ZeroExt(8, z3.Extract(15, 8, B16))
    prove("mul", "blk16: l*l + ((l*h + h*l) << 8) == A16*B16 (low 16) "
          "(interp_z3 mul-block[16] restated)",
          z3.Extract(15, 0, a8l * b8l + ((a8l * b8h + a8h * b8l) << 8))
          == A16 * B16,
          "pure BV (16-bit block lemma)", timeout=300_000)


def mul_vanish():
    A, B = z3.BitVecs("A B", 32)
    ah = z3.ZeroExt(16, z3.Extract(31, 16, A))
    bh = z3.ZeroExt(16, z3.Extract(31, 16, B))
    prove("mul", "vanish-orig-verbatim: Extract(31,0, (ah*bh) << 16) == 0 "
          "(interp_z3 mul-vanish BODY verbatim)",
          z3.Extract(31, 0, ah * bh << 16) == 0,
          "pure BV", expect="sat",
          note="ERRATUM in interp_z3.py: the NAME says << 32, the BODY "
               "shifts 16; the encoded statement is FALSE (the high half of "
               "the shifted product is the low 16 bits of ah*bh)")
    prove("mul", "vanish-fix-overshoot: (ah*bh) <<u 32 == 0 in BV32 "
          "(SMT-LIB bvshl: shift >= width -> 0; proof_deployed T1c form)",
          (ah * bh) << z3.BitVecVal(32, 32) == 0,
          "pure BV")
    prove("mul", "vanish-fix-64: Extract(31,0, ZeroExt32(ah*bh) << 32) == 0 "
          "(the hh term carries weight 2^32: contributes 0 to the low 32)",
          z3.Extract(31, 0, z3.ZeroExt(32, ah * bh) << 32) == 0,
          "pure BV64")


def mul_compose_int():
    """the split algebra in pure Int, block products as ABSTRACT pinned
    constants (linear once normalized; the pins are the only products)."""
    # 16-bit split: A = al + 2^16*ah, B = bl + 2^16*bh
    al, ah, bl, bh, Pll, Plh, Phl = z3.Ints("al ah bl bh Pll Plh Phl")
    H16 = [0 <= al, al < 65536, 0 <= ah, ah < 65536,
           0 <= bl, bl < 65536, 0 <= bh, bh < 65536,
           Pll == al * bl, Plh == al * bh, Phl == ah * bl]
    prove("mul", "compose-int-16: (al+2^16*ah)*(bl+2^16*bh) mod 2^32 == "
          "(Pll + 2^16*(Plh+Phl)) mod 2^32, pins Pij:=ai*bj",
          ((al + 65536 * ah) * (bl + 65536 * bh)) % M32
          == (Pll + 65536 * (Plh + Phl)) % M32,
          "pure Int (abstract block products)", hyps=H16, timeout=300_000)
    # byte split: A = sum ai*256^i, B = sum bj*256^j; only i+j <= 3 survives
    av = z3.Ints(" ".join(f"a{i}" for i in range(4)))
    bv = z3.Ints(" ".join(f"b{j}" for j in range(4)))
    a0, a1, a2, a3 = av
    b0, b1, b2, b3 = bv
    pins = []
    P = {}
    for i in range(4):
        for j in range(4):
            P[(i, j)] = z3.Int(f"P{i}{j}")
            pins.append(P[(i, j)] == av[i] * bv[j])
    bounds = [z3.And(0 <= x, x < 256) for x in list(av) + list(bv)]
    lhs = ((a0 + 256 * a1 + 65536 * a2 + 16777216 * a3)
           * (b0 + 256 * b1 + 65536 * b2 + 16777216 * b3)) % M32
    rhs = (P[(0, 0)] + 256 * (P[(0, 1)] + P[(1, 0)])
           + 65536 * (P[(0, 2)] + P[(1, 1)] + P[(2, 0)])
           + 16777216 * (P[(0, 3)] + P[(1, 2)] + P[(2, 1)] + P[(3, 0)])) % M32
    prove("mul", "compose-int-byte: byte-split product mod 2^32 == the 10 "
          "surviving block terms mod 2^32, pins Pij:=ai*bj (i+j<=3)",
          lhs == rhs, "pure Int (abstract byte products)",
          hyps=bounds + pins, timeout=300_000)


def mul_bridge(timeout_ms=300_000):
    """the meeting point of the BV and Int towers: an 8-bit block multiplier
    equals the Int product of the block values (mixed theory, deliberately
    small)."""
    x8, y8 = z3.BitVecs("x8 y8", 8)
    xi, yi, Pi = z3.Ints("xi yi Pi")
    prove("mul", "bridge8: BV2Int(ZeroExt24(x8)*ZeroExt24(y8)) == xi*yi "
          "with xi=BV2Int(x8), yi=BV2Int(y8)",
          z3.BV2Int(z3.ZeroExt(24, x8) * z3.ZeroExt(24, y8)) == xi * yi,
          "BV + Int bridge (8-bit block)",
          hyps=[xi == z3.BV2Int(x8), yi == z3.BV2Int(y8)],
          timeout=timeout_ms,
          note="the one mixed-theory meeting point, 8-bit wide")


def _mono_claim(w):
    Aw, Bw = z3.BitVecs(f"A{w} B{w}", w)
    h = w // 2
    alv = z3.ZeroExt(h, z3.Extract(h - 1, 0, Aw))
    ahv = z3.ZeroExt(h, z3.Extract(w - 1, h, Aw))
    blv = z3.ZeroExt(h, z3.Extract(h - 1, 0, Bw))
    bhv = z3.ZeroExt(h, z3.Extract(w - 1, h, Bw))
    claim = z3.Extract(w - 1, 0,
                       alv * blv + ((alv * bhv + ahv * blv) << h)) == Aw * Bw
    return claim


def mul_ladder():
    """the monolithic half-split-vs-product equivalence at increasing
    widths — the precise solver frontier of the ZW3b class."""
    plan = [(8, 120_000), (12, 120_000), (16, 600_000),
            (20, 600_000), (24, 600_000), (28, 900_000)]
    for w, t in plan:
        for tac in ("default", "bare"):
            prove("mul", f"mono{w}: Extract({w-1},0, al*bl + ((al*bh+ah*bl)"
                  f" << {w//2})) == A{w}*B{w}",
                  _mono_claim(w), f"pure BV ({w}-bit monolithic)", tac,
                  timeout=t)


def mul_mono16_seeded(timeout_ms=900_000, seeds=(7, 42)):
    """one more mono16 attempt per SAT random seed: multiplier-equivalence
    instances are notoriously seed/variance-sensitive, and the committed
    interp_z3 run closed mul-block[16] at <= 300 s where today's unseeded
    attempts do not — these runs pin down 'borderline'."""
    for seed in seeds:
        s = make_solver("bare")
        s.set("timeout", int(timeout_ms * BUDGET_SCALE))
        try:
            s.set("sat.random_seed", seed)
            s.set("random_seed", seed)
        except z3.Z3Exception:
            pass
        s.add(z3.Not(_mono_claim(16)))
        t0 = time.time()
        try:
            r = s.check()
            status = str(r)
        except z3.Z3Exception as e:
            status = f"error: {e}"
        dt = time.time() - t0
        rec = {"entry": "mul", "lemma": f"mono16-seed{seed}: bare pipeline "
                f"with sat.random_seed={seed}",
               "encoding": "pure BV (16-bit monolithic)", "pipeline": "bare",
               "status": status, "seconds": round(dt, 1),
               "timeout_s": int(timeout_ms * BUDGET_SCALE // 1000),
               "expect": "unsat", "ok": status == "unsat",
               "load1": round(os.getloadavg()[0], 1),
               "rss_mb": round(rss_mb(), 1),
               "note": "seed-sensitivity probe: the committed interp_z3 run "
                       "closed mul-block[16] (<= 300 s budget); today's "
                       "unseeded attempts time out under load"}
        ATTEMPTS.append(rec)
        persist()
        print(f"[mul/bare seed={seed}] mono16: {status} ({dt:.1f}s, "
              f"load {rec['load1']})", flush=True)


def mul_mono32(timeout_ms=1_500_000):
    for tac, t in (("bare", timeout_ms), ("default", timeout_ms),
                   ("qffpbv", timeout_ms * 3 // 5),
                   ("qfbv", timeout_ms * 2 // 5)):
        prove("mul", "mono32: Extract(31,0, al*bl + ((al*bh+ah*bl) << 16))"
              " == A*B  (the ZW3b class, monolithic)",
              _mono_claim(32), "pure BV (32-bit monolithic)", tac,
              timeout=t,
              note="the hard-SAT multiplier-equivalence instance; "
                   "cross-covered by Lean mul_decompose + W3's 2^32 "
                   "outer-product exhaustion (see docs)")


# =========================================================================== #
def mul_sanity():
    X8, Y8 = z3.BitVecs("X8 Y8", 8)
    xl = z3.ZeroExt(4, z3.Extract(3, 0, X8))
    xh = z3.ZeroExt(4, z3.Extract(7, 4, X8))
    yl = z3.ZeroExt(4, z3.Extract(3, 0, Y8))
    yh = z3.ZeroExt(4, z3.Extract(7, 4, Y8))
    prove("mul", "sanity: blk8 with the WRONG shift 3 must be sat",
          z3.Extract(7, 0, xl * yl + ((xl * yh + xh * yl) << 3)) == X8 * Y8,
          "pure BV", expect="sat")
    al, ah, bl, bh, Pll, Plh, Phl = z3.Ints("al ah bl bh Pll Plh Phl")
    prove("mul", "sanity: compose-int-16 with the WRONG pin (Phl:=al*bl) "
          "must be sat",
          ((al + 65536 * ah) * (bl + 65536 * bh)) % M32
          == (Pll + 65536 * (Plh + Phl)) % M32,
          "pure Int", expect="sat",
          hyps=[0 <= al, al < 65536, 0 <= ah, ah < 65536,
                0 <= bl, bl < 65536, 0 <= bh, bh < 65536,
                Pll == al * bl, Plh == al * bh, Phl == al * bl])


def shr_sanity():
    A = z3.BitVec("A", 32)
    k = 16
    lhs = z3.Extract(31, 0, z3.SignExt(32, A) >> z3.BitVecVal(k, 64))
    prove("shr", f"sanity: shr-wrap[k={k}] against LOGICAL shift must be sat",
          lhs == z3.LShR(A, z3.BitVecVal(k, 32)),
          "pure BV", expect="sat")


# =========================================================================== #
def collect_of(attempts):
    """best verdict per (entry, lemma-prefix) for the doc table."""
    best = {}
    for r in attempts:
        key = (r["entry"], r["lemma"].split("[")[0].split(":")[0].strip())
        cur = best.get(key)
        better = (cur is None
                  or (r["ok"] and not cur["ok"])
                  or (r["ok"] == cur["ok"]
                      and r["status"] == cur["status"]
                      and r["seconds"] < cur["seconds"]))
        if better:
            best[key] = r
    return {f"{e} :: {n}": {"status": r["status"], "ok": r["ok"],
                            "pipeline": r["pipeline"],
                            "seconds": r["seconds"]}
            for (e, n), r in sorted(best.items())}


def main(argv=None):
    global BUDGET_SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="",
                    help="comma subset of: shr,shr-control,shr-floor,shr-int,"
                         "lt,mul,mul-ladder,mul-mono32,mul16-seed,sanity")
    ap.add_argument("--budget-scale", type=float, default=1.0)
    ap.add_argument("--control-budget", type=int, default=90,
                    help="seconds per original-encoding control lemma")
    ap.add_argument("--mono32-budget", type=int, default=1500,
                    help="seconds for the primary mono32 attempts")
    a = ap.parse_args(argv)
    BUDGET_SCALE = a.budget_scale
    ATTEMPTS.extend(load_attempts())
    only = set(filter(None, a.only.split(","))) or None

    t0 = time.time()
    if not only or "lt" in only:
        lt_main()
    if not only or "shr" in only:
        shr_main()
    if not only or "shr-floor" in only:
        shr_floor_char(); shr_floor_unique()
    if not only or "shr-int" in only:
        shr_int_side()
    if not only or "shr-control" in only:
        shr_control(a.control_budget * 1000)
    if not only or "mul" in only:
        mul_blocks(); mul_vanish(); mul_compose_int(); mul_bridge()
    if not only or "mul-ladder" in only:
        mul_ladder()
    if not only or "mul-mono32" in only:
        mul_mono32(a.mono32_budget * 1000)
    if not only or "mul16-seed" in only:
        mul_mono16_seeded()
    if not only or "sanity" in only:
        lt_sanity(); shr_sanity(); mul_sanity()

    # merge every stream's file (idempotent, dedup by full record content)
    merged = merge_streams()
    n_ok = sum(1 for r in merged if r["ok"])
    print(f"\n== {n_ok}/{len(merged)} attempts met expectation "
          f"({time.time()-t0:.0f}s this invocation, "
          f"peak RSS {rss_mb():.0f} MB)")
    for r in merged:
        if not r["ok"]:
            print(f"  NOT AS EXPECTED [{r['entry']}/{r['pipeline']}] "
                  f"{r['lemma']}: {r['status']} ({r['seconds']}s)")
    out = {"meta": {"script": "analysis/interp_z3_r2.py",
                    "z3": z3.get_version_string(),
                    "python": sys.version.split()[0],
                    "method": "validity by unsat; re-encoded pure-BV / "
                              "decomposed statements of interp_z3.py's "
                              "three solver-limited entries (wave W-Z3R)",
                    "env": {k: os.environ.get(k) for k in
                            ("PYTHONHASHSEED", "OMP_NUM_THREADS")},
                    "budget_scale": BUDGET_SCALE},
           "attempts": merged, "summary": collect_of(merged)}
    with open(RES_PATH, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {RES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
