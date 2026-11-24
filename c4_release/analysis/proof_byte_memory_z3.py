"""proof_byte_memory_z3.py — Z3 lemmas for byte-addressed memory on the min-param
machines (docs/PROOF_BYTE_MEMORY.md).  Every lemma is the UNSAT of a negated
specification unless it is marked EXPECT-SAT (a counterexample we report).

Constants are read from the built ``ByteMemoryCAMCell`` (not retyped here).

  ZA  address match      sum of 8 nibble-equalities == 8  <=>  a == q        (BV32)
  ZD  decompose round    IEEE binary64, every x in [0, 2^32): each product /
                         sum is exact (RTP result == RTN result) and the byte
                         and the carry-down equal the integer ones
  ZC  compose            IEEE binary64, all byte 4-tuples: exact, both orders
  ZO  address offset     IEEE binary64, all a, k in 0..3: exact, == (a+k) mod 2^32
  ZG  width gate         rows 1..3 active <=> wact and not SC
  ZS  bounded sequences  cell (row log, last-match read, 4-read compose) vs flat
                         byte array: all sequences of N symbolic ops, N <= bound
  ZI  inductive step     one op preserves  forall x. cellread(x) == flat[x]
  ZH  shim step          ByteCells: one store preserves
                         forall c. view(c) == LE word of bytes c..c+3
                         - in the no-wrap domain (UNSAT)
                         - on the full domain as written (EXPECT-SAT: the wrap defect)
                         - with a modular refresh range (UNSAT, full domain)
  ZF  fp32               the same decompose round in binary32 (EXPECT-SAT)

    python analysis/proof_byte_memory_z3.py [--bound 8] [--timeout 600]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, C4R)
sys.path.insert(0, os.path.join(C4R, "c4_min", "bytecell"))

RES = {}
TIMEOUT_MS = 600_000
ONLY = None          # --only SUBSTR: run only lemmas whose name contains SUBSTR


def check(name, constraints, expect="unsat", tactic=None):
    if ONLY is not None and ONLY not in name:
        return True
    s = z3.Solver() if tactic is None else z3.Then(*tactic).solver()
    s.set("timeout", TIMEOUT_MS)
    s.add(*constraints)
    t0 = time.time()
    r = str(s.check())
    dt = round(time.time() - t0, 2)
    ok = (r == expect)
    info = dict(result=r, expect=expect, ok=ok, seconds=dt)
    if r == "sat":
        m = s.model()
        info["model"] = {str(d): str(m[d]) for d in m.decls() if d.arity() == 0}
    RES[name] = info
    tag = "PROVEN" if (ok and expect == "unsat") else ("COUNTEREXAMPLE" if (ok and expect == "sat")
                                                       else "NOT-CLOSED")
    extra = f" model={info['model']}" if r == "sat" else ""
    print(f"[{tag}] {name}: {r} ({dt}s){extra}", flush=True)
    return ok


def cell_constants():
    import torch
    import bytecell
    c = bytecell.ByteMemoryCAMCell()
    k = dict(place=c.place.tolist(), offset=c.offset.tolist(), inv256=float(c.inv256),
             neg256=float(c.neg256), gate=c.gate.tolist(),
             lanes=c.match_lanes.tolist(), temp=float(c.match_temp))
    assert c.dtype == torch.float64
    return k


# --------------------------------------------------------------------------- #
def za_match(K):
    a, q = z3.BitVecs("a q", 32)
    assert K["lanes"] == [1.0] * 8
    score = z3.Sum([z3.If(z3.Extract(4 * k + 3, 4 * k, a) == z3.Extract(4 * k + 3, 4 * k, q), 1, 0)
                    for k in range(8)])
    check("ZA score == 8 <=> address equal (all a, q in 2^32)", [(score == 8) != (a == q)])
    check("ZA score <= 8", [score > 8])


def fp_lemmas(K, sort, tag, expect):
    """One decompose round, the compose and the offset in the given FP sort.

    Exactness of an operation is stated as: the round-toward-+inf result and the
    round-toward--inf result are IEEE-equal (fpEQ, so +0 == -0), i.e. no rounding
    happened.  Results are compared to the integer specification after an exact
    widening to binary64 (so an fp32 result is compared with the true integer,
    not with a rounded one)."""
    RNE, RTP, RTN = z3.RNE(), z3.RTP(), z3.RTN()
    F64 = z3.Float64()
    C = lambda v: z3.FPVal(v, sort)  # noqa: E731
    ne = lambda p, q: z3.Not(z3.fpEQ(p, q))  # noqa: E731
    wide = lambda f: z3.fpFPToFP(RNE, f, F64)  # noqa: E731   (exact widening)
    I = lambda bv: z3.fpUnsignedToFP(RNE, bv, F64)  # noqa: E731  (exact: <= 32 bits)
    x = z3.BitVec("x", 32)
    xf = z3.fpUnsignedToFP(RNE, x, sort)
    inv, neg = C(K["inv256"]), C(K["neg256"])
    sc = z3.fpMul(RNE, xf, inv)
    nx = z3.fpRoundToIntegral(RTN, sc)                 # torch.floor
    by = z3.fpAdd(RNE, xf, z3.fpMul(RNE, neg, nx))
    if expect == "unsat":
        check(f"ZD[{tag}] load x exact",
              [ne(z3.fpUnsignedToFP(RTP, x, sort), z3.fpUnsignedToFP(RTN, x, sort))])
        check(f"ZD[{tag}] x*inv256 exact", [ne(z3.fpMul(RTP, xf, inv), z3.fpMul(RTN, xf, inv))])
        check(f"ZD[{tag}] floor(x*inv256) == x>>8", [ne(wide(nx), I(z3.LShR(x, 8)))])
        # stage the rest on the proven fact nx == fp(x >> 8)
        nx2 = z3.fpUnsignedToFP(RNE, z3.LShR(x, 8), sort)
        pr2 = z3.fpMul(RNE, neg, nx2)
        check(f"ZD[{tag}] -256*nx exact", [ne(z3.fpMul(RTP, neg, nx2), z3.fpMul(RTN, neg, nx2))])
        check(f"ZD[{tag}] x + (-256*nx) exact", [ne(z3.fpAdd(RTP, xf, pr2), z3.fpAdd(RTN, xf, pr2))])
        check(f"ZD[{tag}] x - 256*floor(x/256) == x & 255",
              [ne(wide(z3.fpAdd(RNE, xf, pr2)), I(x & 0xFF))])
        check(f"ZD[{tag}] one decompose round, unstaged: byte == x & 255 and carry-down == x >> 8",
              [z3.Or(ne(wide(by), I(x & 0xFF)), ne(wide(nx), I(z3.LShR(x, 8))))])
    else:
        check(f"ZF[{tag}] decompose byte 0 == v & 255 (EXPECT-SAT: precision counterexample)",
              [ne(wide(by), I(x & 0xFF))], expect="sat")

    # compose
    b = [z3.BitVec(f"b{i}", 8) for i in range(4)]
    bf = [z3.fpUnsignedToFP(RNE, bi, sort) for bi in b]
    pl = [C(p) for p in K["place"]]
    t = [z3.fpMul(RNE, pl[i], bf[i]) for i in range(4)]
    word = I(z3.Concat(b[3], b[2], b[1], b[0]))
    lr = z3.fpAdd(RNE, z3.fpAdd(RNE, z3.fpAdd(RNE, t[0], t[1]), t[2]), t[3])
    rl = z3.fpAdd(RNE, z3.fpAdd(RNE, z3.fpAdd(RNE, t[3], t[2]), t[1]), t[0])
    pw = z3.fpAdd(RNE, z3.fpAdd(RNE, t[0], t[1]), z3.fpAdd(RNE, t[2], t[3]))
    if expect == "unsat":
        s01 = z3.fpAdd(RNE, t[0], t[1])
        s012 = z3.fpAdd(RNE, s01, t[2])
        inexact = z3.Or(
            *[ne(z3.fpMul(RTP, pl[i], bf[i]), z3.fpMul(RTN, pl[i], bf[i])) for i in range(4)],
            ne(z3.fpAdd(RTP, t[0], t[1]), z3.fpAdd(RTN, t[0], t[1])),
            ne(z3.fpAdd(RTP, s01, t[2]), z3.fpAdd(RTN, s01, t[2])),
            ne(z3.fpAdd(RTP, s012, t[3]), z3.fpAdd(RTN, s012, t[3])))
        check(f"ZC[{tag}] compose: every product and left-to-right partial sum exact", [inexact])
        for oname, expr in (("left-to-right", lr), ("right-to-left", rl), ("pairwise", pw)):
            check(f"ZC[{tag}] compose == LE word ({oname})", [ne(wide(expr), word)])
    else:
        check(f"ZF[{tag}] compose == LE word (EXPECT-SAT: precision counterexample)",
              [ne(wide(lr), word)], expect="sat")

    # offsets
    a = z3.BitVec("a", 32)
    af = z3.fpUnsignedToFP(RNE, a, sort)
    two32 = C(4294967296.0)
    conds = []
    inex = []
    for k in range(4):
        off = C(K["offset"][k])
        qs = z3.fpAdd(RNE, af, off)
        dv = z3.fpDiv(RNE, qs, two32)
        fl = z3.fpRoundToIntegral(RTN, dv)
        mu = z3.fpMul(RNE, two32, fl)
        out = z3.fpSub(RNE, qs, mu)
        conds.append(ne(wide(out), I(a + k)))
        inex += [ne(z3.fpAdd(RTP, af, off), z3.fpAdd(RTN, af, off)),
                 ne(z3.fpDiv(RTP, qs, two32), z3.fpDiv(RTN, qs, two32)),
                 ne(z3.fpMul(RTP, two32, fl), z3.fpMul(RTN, two32, fl)),
                 ne(z3.fpSub(RTP, qs, mu), z3.fpSub(RTN, qs, mu))]
    if expect == "unsat":
        check(f"ZO[{tag}] (a+k) mod 2^32: every intermediate exact, k=0..3", [z3.Or(*inex)])
        check(f"ZO[{tag}] (a+k) mod 2^32 == BV add, k=0..3", [z3.Or(*conds)])
    else:
        check(f"ZF[{tag}] row address a+k (EXPECT-SAT: precision counterexample)",
              [z3.Or(*conds)], expect="sat")


def zg_gate(K):
    w, s = z3.Reals("wact sc")
    g0, g1 = K["gate"]
    hi = g0 * w + g1 * s
    dom = z3.And(z3.Or(w == 0, w == 1), z3.Or(s == 0, s == 1))
    check("ZG rows 1..3 active (hi > 0.5) <=> wact=1 and SC=0", [dom, (hi > 0.5) != z3.And(w == 1, s == 0)])


# --------------------------------------------------------------------------- #
# the abstract cell (justified by ZA/ZD/ZC/ZO/ZG + E6): rows (addr, val, active),
# byte read = value of the LAST active row with addr == q, else 0;
# word read = LE compose of the byte reads at q..q+3 (mod 2^32).
# --------------------------------------------------------------------------- #
def cell_rows_for_op(i):
    is_word = z3.Bool(f"w{i}")
    a = z3.BitVec(f"a{i}", 32)
    v = z3.BitVec(f"v{i}", 32)
    rows = [(a + k, z3.Extract(8 * k + 7, 8 * k, v), z3.BoolVal(True) if k == 0 else is_word)
            for k in range(4)]
    return is_word, a, v, rows


def cell_byte_read(rows, q, base=None):
    acc = z3.BitVecVal(0, 8) if base is None else base
    for addr, val, act in rows:                 # later rows override: last match wins
        acc = z3.If(z3.And(act, addr == q), val, acc)
    return acc


def flat_apply(M, is_word, a, v):
    M1 = z3.Store(M, a, z3.Extract(7, 0, v))
    Mw = M1
    for k in range(1, 4):
        Mw = z3.Store(Mw, a + k, z3.Extract(8 * k + 7, 8 * k, v))
    return z3.If(is_word, Mw, M1)


def zs_bounded(bound):
    for N in range(1, bound + 1):
        M = z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8))
        rows = []
        for i in range(N):
            w, a, v, r = cell_rows_for_op(i)
            rows += r
            M = flat_apply(M, w, a, v)
        q = z3.BitVec("q", 32)
        cell_word = z3.Concat(*[cell_byte_read(rows, q + k) for k in (3, 2, 1, 0)])
        flat_word = z3.Concat(*[z3.Select(M, q + k) for k in (3, 2, 1, 0)])
        ok = check(f"ZS all sequences of {N} symbolic stores (word/byte, any 32-bit address and value, "
                   f"wrap included): word read at any q == flat", [cell_word != flat_word])
        if not ok:
            break


def zi_inductive():
    R = z3.Function("R", z3.BitVecSort(32), z3.BitVecSort(8))      # cell read before the op
    M = z3.Array("M", z3.BitVecSort(32), z3.BitVecSort(8))
    w, a, v, rows = cell_rows_for_op(0)
    x = z3.BitVec("x", 32)
    post_cell = cell_byte_read(rows, x, base=R(x))                 # appended rows override
    post_flat = z3.Select(flat_apply(M, w, a, v), x)
    check("ZI inductive step: (cellread(x) == flat[x]) is preserved by any store, any x",
          [R(x) == z3.Select(M, x), post_cell != post_flat])
    check("ZI base: empty row log reads 0 == zero-filled flat memory",
          [cell_byte_read([], x) != z3.Select(z3.K(z3.BitVecSort(32), z3.BitVecVal(0, 8)), x)])


# --------------------------------------------------------------------------- #
# the shim (bytecam.ByteCells): bytes M, cells (present P, value C);
#   view(c) = C[c] if P[c] else 0;   invariant  forall c. view(c) == LE(M, c)
#   a store of n bytes at a rewrites bytes (a+i) mod 2^32, i < n, then for every
#   integer c in [max(0, a-3), a+n-1]:   C[c] := LE(M', c)   (created iff nonzero)
# --------------------------------------------------------------------------- #
def LE(M, c):
    return z3.Concat(*[z3.Select(M, c + k) for k in (3, 2, 1, 0)])


def zh_shim(include_wrap=False, only_wrap=False):
    """All range arithmetic in 64-bit bitvectors (a, c zero-extended), so the
    as-written integer loop bounds (which do NOT wrap) are modelled faithfully."""
    BV8, BV32 = z3.BitVecSort(8), z3.BitVecSort(32)
    M = z3.Array("M", BV32, BV8)
    Mn = z3.Array("Mn", BV32, BV8)       # memory after the store
    Cv = z3.Array("Cv", BV32, BV32)
    P = z3.Array("P", BV32, z3.BoolSort())
    a, c = z3.BitVecs("a c", 32)
    n = z3.BitVec("n", 64)               # bytes written: 4 (word), 1 (byte), any (bulk)
    Z = lambda v: z3.ZeroExt(32, v)  # noqa: E731
    A, Cc = Z(a), Z(c)
    TWO32 = z3.BitVecVal(1 << 32, 64)
    # written-byte semantics of write_word / write_byte / write_bytes: positions
    # (a+i) mod 2^32, i < n; everything else unchanged.  Only c..c+3 matter.
    frame = []
    for k in range(4):
        pos = c + k
        d = Z(pos - a)                   # (pos - a) mod 2^32
        frame.append(z3.Implies(z3.UGE(d, n), z3.Select(Mn, pos) == z3.Select(M, pos)))
    view = z3.If(z3.Select(P, c), z3.Select(Cv, c), z3.BitVecVal(0, 32))
    inv_pre = view == LE(M, c)

    def post_view(refreshed):
        # refreshed: C[c] := LE(Mn, c); present iff it was present or the value is nonzero;
        # either way the view is LE(Mn, c).  Not refreshed: untouched.
        return z3.If(refreshed, LE(Mn, c), view)

    lo = z3.If(z3.ULT(A, 3), z3.BitVecVal(0, 64), A - 3)        # max(0, a-3)
    refreshed_asis = z3.And(z3.UGE(Cc, lo), z3.ULE(Cc, A + n - 1))
    refreshed_mod = z3.ULE(Z(c - (a - 3)), n + 2)               # (c-(a-3)) mod 2^32 in [0, n+2]
    sizes = z3.And(z3.UGE(n, 1), z3.ULE(n, TWO32 - 6))
    base = [sizes, inv_pre] + frame

    dom = z3.And(z3.ULE(A + n, TWO32), z3.ULE(Cc, TWO32 - 4))
    if only_wrap:
        check("ZH shim step, AS WRITTEN, full domain, word store (EXPECT-SAT: wrap defect)",
              base + [n == 4, post_view(refreshed_asis) != LE(Mn, c)], expect="sat")
        check("ZH shim step, AS WRITTEN, full domain, byte store (EXPECT-SAT: wrap defect)",
              base + [n == 1, post_view(refreshed_asis) != LE(Mn, c)], expect="sat")
        return
    check("ZH shim step, AS WRITTEN, no-wrap domain (store a+n <= 2^32, read c <= 2^32-4): "
          "invariant preserved", base + [dom, post_view(refreshed_asis) != LE(Mn, c)])
    check("ZH shim step with a MODULAR refresh range, full domain: invariant preserved",
          base + [post_view(refreshed_mod) != LE(Mn, c)])
    # exactly where the as-written refresh misses a cell
    miss = z3.And(z3.Not(refreshed_asis), refreshed_mod)
    check("ZH as-written refresh misses a cell only if the store wraps or the read window wraps",
          [sizes, miss, dom])
    # empty state
    check("ZH base: no cells, zero bytes",
          [z3.BitVecVal(0, 32) != LE(z3.K(BV32, z3.BitVecVal(0, 8)), c)])


GROUPS = ("logic", "seq", "shim-wrap", "fp64", "fp32")


def main():
    global TIMEOUT_MS
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=GROUPS)
    ap.add_argument("--bound", type=int, default=6, help="--group seq: sequences of 1..bound stores")
    ap.add_argument("--timeout", type=int, default=3000, help="per-lemma Z3 timeout, seconds")
    ap.add_argument("--smoke", action="store_true", help="timing only; never PROVEN")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="run only lemmas whose name contains this")
    args = ap.parse_args()
    global ONLY
    ONLY = args.only
    TIMEOUT_MS = args.timeout * 1000
    K = cell_constants()
    RES["constants"] = K
    RES["z3_version"] = z3.get_version_string()
    print("z3", z3.get_version_string(), "constants (from the built cell)", K, flush=True)
    g = args.group
    if g == "logic":
        za_match(K)
        zg_gate(K)
        zi_inductive()
        zh_shim(include_wrap=False)
        claim = ("ZA nibble score==8 <=> a==q (all a,q in 2^32); ZG width gate; ZI inductive step + base "
                 "of last-match-over-rows == flat bytes (any store, any address, any value, wrap incl.); "
                 "ZH shim step in the no-wrap domain + modular-refresh variant on the full domain")
    elif g == "seq":
        zs_bounded(args.bound)
        claim = (f"ZS every sequence of 1..{args.bound} symbolic word/byte stores at any 32-bit "
                 "addresses (overlap, unaligned, wrap) and values: 4-byte-read compose == flat LE word at any q")
    elif g == "shim-wrap":
        zh_shim(include_wrap=True, only_wrap=True)
    elif g == "fp64":
        fp_lemmas(K, z3.Float64(), "fp64", "unsat")
        claim = ("ZD/ZC/ZO binary64 (RNE, floor=RTN): decompose round, compose (3 orders, all products and "
                 "partial sums exact), (a+k) mod 2^32 offsets, every 32-bit input, built constants")
    elif g == "fp32":
        fp_lemmas(K, z3.Float32(), "fp32", "sat")
    if ONLY is not None:
        claim = f"[only lemmas named *{ONLY}*] " + claim
    out = args.out or os.path.join(HERE, "results", f"proof_byte_memory_z3_{g}"
                                   + (f"_{abs(hash(ONLY)) % 10**6}" if ONLY else "")
                                   + ("_smoke" if args.smoke else "") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(RES, f, indent=1)
    print("wrote", out)
    items = {k: v for k, v in RES.items() if isinstance(v, dict) and "ok" in v}
    bad = [k for k, v in items.items() if not v["ok"]]
    sats = {k: v.get("model") for k, v in items.items() if v.get("expect") == "sat" and v["ok"]}
    if args.smoke:
        print("PROOF_RESULT: INCONCLUSIVE smoke run")
        return 2
    if bad:
        print(f"PROOF_RESULT: INCONCLUSIVE not closed: {bad}")
        return 2
    if g in ("shim-wrap", "fp32"):
        what = ("ByteCells (as written) preserves view==LE-bytes on the full 32-bit domain"
                if g == "shim-wrap" else "the byte cell's decompose/compose/offset are exact in binary32")
        print(f"PROOF_RESULT: REFUTED claim '{what}' is false; Z3 models: {json.dumps(sats)[:900]}")
        return 1
    print(f"PROOF_RESULT: PROVEN {len(items)} lemmas unsat: {claim}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
