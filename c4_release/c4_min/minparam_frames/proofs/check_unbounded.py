"""EXH/analytic, on the REAL built weights: the unbounded frame builds are position-free
and their KV eviction is exact.

U1 position audit.  The positional lane P (= row mod POS_MOD) is read by exactly: the
   latest-marker head (value P -> PM), the dist detectors (P - PM), the input-start head
   (value P -> PIN, I/O builds) and INIDX (P - PIN).  PM / PIN are read only by those
   detectors / INIDX.  No other weight touches a position.  Every head with rho > 0 is a
   recency head (constant key) or a memory head (content key); the capped heads are
   exactly the memory heads.
U2 structural diff vs the proven bounded build: the unbounded build equals it cell for cell
   (embedding, unembedding, every unit and head incl. constants and sublayer), except
   (a) the extra dist-detector units for d - POS_MOD, (b) the memory heads' distance cap.  So every proof of the bounded build about cells
   not listed carries over unchanged.
U3 periodic decode, EVERY integer raw = P - PM in (-M, M): D_d == [raw mod M == d]
   (d = 0..8), in exact integer arithmetic with every partial sum < 2^24 (float exact in
   any order).  (I/O) INIDX = P - PIN - 1 is unchanged; it is used on input-section rows,
   which lie in the prompt, rows 0 .. < 2^19 + 2^21 + 2 < M, where P = row: the input-row
   index needs no wrap (runs start at row 0; a start offset must be a multiple of M).
U4 dominance.  For every head with rho > 0 and its eviction gap g = evict.dominance_gap:
   for every query whose newer same-key row j is at distance d_j (0 <= d_j, and
   d_j <= dcap - g for capped heads) and every older row i at d_j + G, G >= g, the
   evaluator's float logits give exp(fl(l_i - max(0, l_j))) == 0, i.e. row i's softmax
   weight is exactly 0.  Exhaustive over d_j where rounding occurs; exact-arithmetic
   argument where every logit is exactly representable.  Mismatching queries already give
   both rows weight 0 (check_heads "nonmatch").
U5 bounded-cache reads.  Every memory head: g <= 32 (two writes of one byte address are
   >= 32 rows apart in the frame stream), so after insertion a key has at most one cached
   entry; a single matching entry at ANY distance d >= 0 gets weight exactly 1
   (exp(-fl(T/2 - rho*min(d, dcap))) == 0 and the minimum is at d = dcap).
Prints PROOF_RESULT.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from c4_min.minparam_frames import frame as F  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.evict import dominance_gap, support_score, underflow  # noqa: E402

MANT = {np.float64: 53, np.float32: 24}


def reads(c):
    if isinstance(c, Head):
        return {l for d in c.q + c.k for l, _ in d[0]} | {l for d in c.v for l, _ in d}
    return {l for l, _ in c.w} | {l for l, _ in c.gw} | {l for kw, _ in c.keys for l, _ in kw}


def canon(name):
    """Auto-numbered lane names (base#n) shift when cells are added; compare without n."""
    return re.sub(r"#\d+$", "#", name)


def sig(c, i, lane_ix, strip_dcap=False):
    """Cell signature with lanes replaced by their creation index (lane order is checked
    to be identical between the two builds up to auto-numbering)."""
    d = dict(c.__dict__)
    d.pop("name", None)
    if strip_dcap:
        d.pop("dcap", None)
    s = json.dumps([i, type(c).__name__, d], sort_keys=True, default=str)
    return re.sub(r'"([^"]+)"', lambda m: f'"L{lane_ix[m.group(1)]}"' if m.group(1) in lane_ix
                  else m.group(0), s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--io", default=None, choices=[None, "neural", "tool"])
    ap.add_argument("--chunk", type=int, default=1 << 18)
    ap.add_argument("--doom", action="store_true",
                    help="the Doom variant (FRAMES_DOOM.md) vs its bounded build; the extra "
                         "in_wrap cells make INIDX = (P - PIN - 1) mod POS_MOD (checked in U3)")
    ap.add_argument("--in-wrap", action="store_true",
                    help="(with --io) the non-Doom unbounded I/O build with the opt-in in_wrap "
                         "cells (frame.build_frame_front in_wrap=True) vs its bounded build")
    args = ap.parse_args()
    wrap = args.doom or args.in_wrap
    assert not args.in_wrap or args.io, "--in-wrap needs --io"
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    elif args.kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp32 as M
    if args.doom:
        args.io = "tool"
        kw = dict(io="tool", signed_divmod=True, fetch24=True, ext_io=True)
        base = M.build(**kw)
        spec = M.build(unbounded=True, **kw)
    else:
        base = M.build(io=args.io)
        spec = M.build(io=args.io, unbounded=True, in_wrap=True if args.in_wrap else None)
    assert ("NEGX" in spec.lanes) == wrap
    dt = spec.dtype
    Mod = spec.pos_mod
    fails = []
    rep = {}
    # ------------------------------------------------------------------ U1 --
    assert Mod == F.POS_MOD and spec.pos_lane == "P"
    readers = {}
    for i, L in enumerate(spec.sub):
        for c in L:
            for l in reads(c) & {"P", "PM", "PIN"}:
                readers.setdefault(l, []).append(c)
    for c in readers.get("P", []):
        if isinstance(c, Head):
            ok = c.role in ("marker", "instart") and c.v[0] == [("P", 1.0)] and \
                 all("P" not in {l for l, _ in d} for d in c.v[1:]) and \
                 all("P" not in {l for l, _ in d[0]} for d in c.q + c.k)
        else:
            ok = (c.role.startswith("distdet") and sorted(c.w) == [("P", 1.0), ("PM", -1.0)]) or \
                 (c.role == "in_addr" and sorted(c.w) in ([("P", 1.0), ("PIN", -1.0)],
                                                          [("NEGX", float(Mod)), ("P", 1.0),
                                                           ("PIN", -1.0)])) or \
                 (c.role.startswith("in_wrap") and sorted(c.w) == [("P", -1.0), ("PIN", 1.0)])
        if not ok:
            fails.append(("U1 P reader", c.name))
    for c in readers.get("PM", []):
        if isinstance(c, Head) or not c.role.startswith("distdet"):
            fails.append(("U1 PM reader", c.name))
    for c in readers.get("PIN", []):
        if isinstance(c, Head) or not (c.role == "in_addr" or c.role.startswith("in_wrap")):
            fails.append(("U1 PIN reader", c.name))
    heads = [(i, h) for i, L in enumerate(spec.sub) for h in L if isinstance(h, Head)]
    for i, h in heads:
        if h.rho > 0 and h.support == "flag":
            if not (h.k[0][1] == 0.0 and len(h.k[0][0]) >= 1 and h.k[1] == ([], 1.0) and
                    all(not rd for rd, _ in h.q)):
                fails.append(("U1 recency head form", h.name))
        if bool(h.dcap) != (h.role == "memory"):
            fails.append(("U1 cap", h.name, h.dcap))
    rep["U1"] = dict(P_readers=len(readers.get("P", [])), PM_readers=len(readers.get("PM", [])),
                     PIN_readers=len(readers.get("PIN", [])))
    print("U1", rep["U1"], "fails", len(fails), flush=True)
    # ------------------------------------------------------------------ U2 --
    def cells(s, strip):
        ix = {l: n for n, l in enumerate(s.lanes)}
        out = Counter()
        for i, L in enumerate(s.sub):
            for c in L:
                out[sig(c, i, ix, strip and isinstance(c, Head) and c.role == "memory")] += 1
        return out
    if [canon(l) for l in base.lanes] != [canon(l) for l in spec.lanes if not
                                          (wrap and l == "NEGX")]:
        fails.append(("U2", "lane order"))
    if wrap:            # NEGX is created between existing lanes: compare by name
        def cells(s, strip):
            out = Counter()
            for i, L in enumerate(s.sub):
                for c in L:
                    d = dict(c.__dict__)
                    d.pop("name", None)
                    if strip and isinstance(c, Head) and c.role == "memory":
                        d.pop("dcap", None)
                    s_ = json.dumps([type(c).__name__, d], sort_keys=True, default=str)
                    out[re.sub(r'#\d+"', '#"', s_)] += 1
            return out
    cb, cu = cells(base, True), cells(spec, True)
    extra = cu - cb
    missing = cb - cu
    role_of = lambda k: json.loads(k)[-1]["role"]
    extra_roles = Counter(role_of(k) for k in extra.elements())
    missing_roles = Counter(role_of(k) for k in missing.elements())
    allowed = {"distdeta", "distdetb", "distdetc"} | ({"in_wrap", "in_addr"} if wrap else set())
    if (missing and (not wrap or dict(missing_roles) != {"in_addr": 1})) or \
            set(extra_roles) - allowed:
        fails.append(("U2 diff", dict(missing=dict(missing_roles), extra=dict(extra_roles))))
    for a, b in (("embed", "embed"), ("unembed", "unembed"), ("out_ids", "out_ids")):
        if getattr(base, a) != getattr(spec, b):
            fails.append(("U2", a))
    caps = sorted({h.dcap for _, h in heads if h.dcap})
    rep["U2"] = dict(extra_units=dict(extra_roles), missing=0 if not missing else len(missing),
                     memory_caps=caps, base_fingerprint=base.fingerprint()[:8],
                     unbounded_fingerprint=spec.fingerprint()[:8])
    print("U2", rep["U2"], "fails", len(fails), flush=True)
    # ------------------------------------------------------------------ U3 --
    det = [u for L in spec.sub[1::2] for u in L if u.role.startswith("distdet")]
    for u in det:
        assert u.kind == "relu" and all(float(w).is_integer() for _, w in u.w) and \
            float(u.b).is_integer() and all(float(w).is_integer() for _, w in u.out)
    bound = 0
    lo = -(Mod - 1)
    while lo <= Mod - 1:
        hi = min(lo + args.chunk, Mod)
        raw = np.arange(lo, hi, dtype=np.int64)
        D = {}
        for u in det:
            pre = raw * 1 + int(u.b)          # w = P - PM, verified above
            bound = max(bound, int(np.abs(pre).max()))
            o = np.maximum(pre, 0)
            for l, w in u.out:
                D[l] = D.get(l, 0) + int(w) * o
        for d in range(9):
            want = (np.mod(raw, Mod) == d).astype(np.int64)
            if not np.array_equal(D[f"D_{d}"], want):
                fails.append(("U3 D", d, lo))
        lo = hi
    if args.io and wrap:
        # INIDX = x + M*NEGX, NEGX = relu(-x) - relu(-x-1), x = P - PIN - 1: for EVERY integer
        # x in (-M, M) (every pair P, PIN of rows mod M), in exact integer arithmetic on the
        # real cell constants (all integers; partial sums < 2^24): INIDX == x mod M
        wr = [u for L in spec.sub[1::2] for u in L if u.role == "in_wrap"]
        iu = [u for L in spec.sub[1::2] for u in L if any(l == "INIDX" for l, _ in u.out)]
        assert len(wr) == 2 and len(iu) == 1 and iu[0].kind == "lin"
        for u in wr + iu:
            assert all(float(w).is_integer() for _, w in u.w + u.out) and float(u.b).is_integer()
        lo = -(Mod - 1)
        while lo <= Mod - 1:
            hi = min(lo + args.chunk, Mod)
            x = np.arange(lo, hi, dtype=np.int64)
            P = np.where(x >= 0, x + 1, 0)            # a pair with P - PIN - 1 == x
            PIN = P - 1 - x
            V = {"P": P, "PIN": PIN}
            negx = 0
            for u in wr:
                pre = sum(int(w) * V[l] for l, w in u.w) + int(u.b)
                bound = max(bound, int(np.abs(pre).max()))
                negx = negx + int(u.out[0][1]) * np.maximum(pre, 0)
            V["NEGX"] = negx
            u = iu[0]
            ix = sum(int(w) * V[l] for l, w in u.w) + int(u.b)
            bound = max(bound, int(np.abs(ix).max()) + Mod)
            if not np.array_equal(ix, np.mod(x, Mod)):
                fails.append(("U3 INIDX wrap", lo))
            lo = hi
    elif args.io:
        iu = [u for L in spec.sub[1::2] for u in L if any(l == "INIDX" for l, _ in u.out)]
        if len(iu) != 1 or sorted(iu[0].w) != [("P", 1.0), ("PIN", -1.0)] or iu[0].b != -1.0:
            fails.append(("U3 INIDX form",))
    if bound >= 2 ** MANT[dt]:
        fails.append(("U3 float bound", bound))
    rep["U3"] = dict(raw_values=2 * Mod - 1, max_abs_partial=bound)
    print("U3", rep["U3"], "fails", len(fails), flush=True)
    # ------------------------------------------------------------------ U4 --
    U = underflow(dt)
    rep["U4"] = {}
    seen = set()
    for i, h in heads:
        if h.rho <= 0:
            continue
        g = dominance_gap(h, dt)
        s = support_score(h)
        key = (h.role, s, h.rho, h.dcap, g)
        if key in seen:
            continue
        seen.add(key)
        rho, cap = dt(h.rho), h.dcap
        # range of the newer row's distance where l_j > -U can hold
        R = int((s + U) / float(h.rho)) + 2
        if cap:
            R = min(R, cap - g)
        p = MANT[dt]
        rho_pow2 = float(h.rho) == 2.0 ** round(np.log2(float(h.rho)))
        exact = rho_pow2 and (s / float(h.rho)).is_integer() and \
            max(abs(s), float(h.rho) * (R + g)) / float(h.rho) < 2 ** p and (R + g) < 2 ** p
        if exact:
            # every logit s - rho*d (d <= R + g) is an integer multiple of rho below 2^p rho:
            # exactly representable, so l_i - l_j = -rho*G exactly and l_i - m <= -rho*g
            ok = np.exp(-(dt(rho) * dt(g))) == 0
            how = "exact arithmetic"
        else:
            ok = True
            lo = 0
            while lo <= R:
                hi = min(lo + args.chunk, R + 1)
                dj = np.arange(lo, hi, dtype=np.int64)
                di = dj + g
                if cap:
                    dj_, di_ = np.minimum(dj, cap), np.minimum(di, cap)
                else:
                    dj_, di_ = dj, di
                lj = dt(s) - rho * dj_.astype(dt)
                li = dt(s) - rho * di_.astype(dt)
                m = np.maximum(dt(0), lj)
                if not np.all(np.exp(li - m) == 0):
                    ok = False
                    bad = int(dj[np.argmax(np.exp(li - m) != 0)])
                    fails.append(("U4", h.name, "d_j", bad))
                    break
                if not np.all(np.diff(li.astype(np.float64)) <= 0):
                    fails.append(("U4 monotone", h.name))
                lo = hi
            how = f"exhaustive over d_j in [0, {R}]"
        if not ok:
            fails.append(("U4", h.name, how))
        rep["U4"][f"{h.role} rho={h.rho:g} T/2={s:g}" + (f" cap={cap}" if cap else "")] = \
            dict(gap=g, how=how)
        print("U4", h.role, h.rho, s, cap, "gap", g, how, ok, flush=True)
    # ------------------------------------------------------------------ U5 --
    mem = [h for _, h in heads if h.role == "memory"]
    for h in mem:
        g = dominance_gap(h, dt)
        if g > 32:
            fails.append(("U5 gap", h.name, g))
        s = support_score(h)
        lmin = dt(s) - dt(h.rho) * dt(h.dcap)
        if not (np.exp(-lmin) == 0 and lmin > 0):
            fails.append(("U5 reach", h.name, float(lmin)))
    rep["U5"] = dict(memory_heads=len(mem), min_hit_logit=float(dt(support_score(mem[0])) -
                                                               dt(mem[0].rho) * dt(mem[0].dcap)),
                     U=U)
    print("U5", rep["U5"], "fails", len(fails), flush=True)
    tag = f"{args.kind}{' io-' + args.io if args.io else ''}{' Doom variant' if args.doom else ''}" \
          f"{' in_wrap (INIDX mod 2^22)' if args.in_wrap else ''}"
    if fails:
        print("PROOF_RESULT: REFUTED", tag, fails[:5])
        return 1
    print(f"PROOF_RESULT: PROVEN {tag} unbounded build {spec.fingerprint()[:8]} (bounded build "
          f"{base.fingerprint()[:8]}): U1 positions read only by marker/dist/instart/INIDX cells; "
          f"U2 cell-for-cell equal to the bounded build except {dict(extra_roles)} + memory cap "
          f"{caps}; U3 periodic dist/INIDX decode exact for all {2 * Mod - 1} raw values; "
          f"U4 dominance gaps {json.dumps(rep['U4'])}; U5 memory gap <= 32, single entry weight 1 "
          f"at every distance (min hit logit {rep['U5']['min_hit_logit']:g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
