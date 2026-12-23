"""Evaluator v14's static claims (gen14 / gen11.generate(in14=..., opt=...)), checked on the REAL built weights.
*[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.26.

A. THE INPUT-ROW KERNEL k14_in.  An input row is a tool-answer byte: token L_IS0 + b fed at a reserved position.  The
kernel evaluates, per row, the cells `inc` of gen14.in_plan over sublayers [0, hi) (hi = the memory head's sublayer),
checks every role lane exactly 0 at hi, and writes the row's memory entry (K, V of the memory cache's owner head).
v2 (the reference) evaluates on such a row every non-step cell, and a step-scoped cell only where the step lane is
non-zero (core.py `_is_step`).  Claims, each checked here from the spec:

  I1 CLOSURE (no zero claims).  For every lane read with a non-zero weight by an evaluated cell (a head inside the
     closure reads nothing on the row: I3), by the memory head's K / V maps, or by the role check, EVERY non-step cell of
     an earlier sublayer that writes the lane is evaluated.  Derived here independently of gen14.in_plan (own traversal
     over the spec), then compared with the plan: plan.inc must contain the required set and every read lane must be
     held (plan.need).
  I2 NO OTHER ENTRY.  On an input row whose role lanes are all exactly 0, the support flag of every head other than
     the memory heads is exactly 0 (so the row enters no other cache): its flag row's bias is 0 and every lane it reads
     with a non-zero weight is (a) a role lane, read after the last role writer, or (b) a lane no token L_IS0 + b embeds,
     that is not the position lane and that no non-step cell writes before the head.  The memory heads share one cache
     whose entries are the owner's (gpu_frames2: `own`); all of them have the same K / V / flag rows (checked).
  I3 HEADS.  Every head inside the closure is a non-step support-flag head with a constant query (its lookup depends
     only on its committed cache and the row's position); no content (cam) head is inside it.
  I4 STEP LANE / ROLE LANES.  No step-scoped cell writes a role lane; every role lane's writers lie at sublayers
     <= W < hi (the kernel's check at hi reads their final values, and a head at a sublayer > W reads them final);
     every step-scoped cell lies at a sublayer > W_step (the step lane is final wherever v2 tests it).  With the step
     lane exactly 0 (checked at run time) v2 evaluates no step-scoped cell on the row: the kernel evaluates none.
  I5 NO NEGATIVE ZERO.  No embedding entry of a token L_IS0 + b is -0.0 (bit pattern); a register is the embedding
     value (+ the non-negative position) plus sums, and x + y == -0 needs x == y == -0: no lane the kernel holds is ever
     -0, so adding a head output of exactly +-0 leaves every lane bit-identical.  This is what makes v2's far skip
     (gpu_frames2._far: a head whose best logit is below -Uflow - margin is not looked up) equal to the kernel's
     evaluated lookup whenever the kernel's weight is exactly 0; the kernel fails its premise on a logit < -100 with a
     non-zero weight, and Uflow(float32) > 103.9 is checked here (a logit >= -100 is never far: the float32 rounding of
     s - rho * d is below the margin 1e-6 * (|s| + rho * d + 1) -- argued in the doc, not machine-checked).

B. KERNEL OPTIONS.
  T1 "tok": tokv11's record index and field of chunk row X = 35 k + off (c0 == 0) are g = k + floor((off - 1) / 35),
     j = (off - 1) mod 35 -- checked against a model of tokv11's C arithmetic (truncating division, its negative
     branch) for off in [-140, 140], k in [0, 64); linear in k beyond.
  T2 "pm": for a step row at absolute position b >= 0 and an offset off in [-105, 35) with b + off >= 0,
     pm0 = b mod POS_MOD, pm0 + off wrapped once into [0, POS_MOD) == (b + off) % POS_MOD (C arithmetic) -- checked for
     the build's POS_MOD on every b within 140 of a multiple of POS_MOD (three periods) and every such off; any other
     b: no wrap, both sides are b mod POS_MOD + off.
  T3 "ftab": gen14.fetch_table (the real builder) + a model of the device probe ftfind14 return gfind10's index (the
     unique i with gh[i] == h, else -1) -- exhaustively for every subset of up to 4 hashes of a 14-hash universe built
     to collide in the table (equal low bits, negative values) and every query of the universe; the builder itself
     verifies every hash of the real part at run time and refuses a part containing the empty marker.
  F1 "fcarry": the fetch head is evaluated by P's step row and by M's step row of every opcode class, at the same
     sublayer F, with every lane of its query map held by both (check_v11 S5 (R)/(W), re-run on the same commit, proves
     each kernel's held lanes are v2's values: the two queries are the same bits, so P's lookup is M's).

Negative controls (--negative), each must be REFUTED: N1 an evaluated cell removed (I1), N2 a read lane dropped from the
held set (I1), N3 a head's flag row made to read INROW (I2), N4 a non-zero flag bias (I2), N5 a step-scoped head put in
the closure (I3), N6 an embedding value -0.0 (I5), N7 the field formula shifted by one (T1), N8 the fetch head missing
from one class's M closure (F1), N9 the position wrap dropped (T2), N10 the probe stopping at the first occupied slot (T3).

    python check_in14.py --kind fp32 [--negative] [--out rec.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402


def nz(pairs):
    return {l for l, w in pairs if float(w) != 0.0}


def cell_reads(x):
    """lanes a cell reads with a non-zero weight on the row itself (a head: its query map only)"""
    if isinstance(x, Head):
        return {l for rd, _ in x.q for l, w in rd if float(w) != 0.0}
    return nz(list(x.w) + list(x.gw) + [y for kw, _ in x.keys for y in kw])


def cell_writes(x):
    if isinstance(x, Head):
        return {l for od in x.o for l, w in od if float(w) != 0.0}
    return nz(x.out)


def tokv_model(X):
    """tokv11's (record index g, field j) of chunk row X (C arithmetic: / truncates toward zero)"""
    q = X - 1
    if q >= 0:
        g = q // 35
    else:
        g = -(((-q) + 34) // 35)
    return g, q - g * 35


def gfind_model(gh, h):
    """gfind10: binary search of h in the sorted group hashes"""
    L, R = 0, len(gh)
    while L < R:
        mid = L + (R - L) // 2
        if gh[mid] < h:
            L = mid + 1
        else:
            R = mid
    return L if (L < len(gh) and gh[L] == h) else -1


def ftfind_model(H, G, mask, h, first_only=False):
    """ftfind14 (gen11, opt ftab)"""
    i = h & mask
    for _ in range(mask + 1):
        v = int(H[i])
        if v == h:
            return int(G[i])
        if v == -1 or first_only:
            return -1
        i = (i + 1) & mask
    return -1


def run(spec, plan, P, neg=None):
    import numpy as np
    from c4_min.minparam_frames.evict import underflow
    from c4_min.minparam_frames.gen14 import in_plan
    bad = []
    ip = in_plan(P)
    inc, need, hi, iheads = set(ip["inc"]), set(ip["need"]), ip["hi"], list(ip["heads"])
    sub = spec.sub
    role = set(CR.role_lanes(spec))
    cells = {x.name: (s, x) for s, L in enumerate(sub) for x in L}
    mem = [x for L in sub for x in L if isinstance(x, Head) and x.role == "memory"]
    own = mem[0]
    if own.name != P.memown or cells[own.name][0] != hi:
        bad.append(f"I1 the memory owner / its sublayer differ from the plan ({own.name}, {cells[own.name][0]} vs {P.memown}, {hi})")
    flag_extra, bias_extra, embed_neg0, tok_shift = {}, {}, set(), 0
    if neg:
        k, v = neg
        if k == "N1":
            inc.discard(v)
        elif k == "N2":
            need.discard(v)
        elif k == "N3":
            flag_extra[v] = "INROW"
        elif k == "N4":
            bias_extra[v] = 1.0
        elif k == "N5":
            iheads.append(v)
            inc.add(v)
        elif k == "N6":
            embed_neg0.add(v)
        elif k == "N7":
            tok_shift = 1
    # ---- I3
    for n in iheads:
        s, h = cells[n]
        if not isinstance(h, Head) or h.step or h.support != "flag" or cell_reads(h):
            bad.append(f"I3 {n}: not a non-step constant-query flag head")
    for n in inc:
        s, x = cells[n]
        if isinstance(x, Head) and n not in iheads:
            bad.append(f"I3 head {n} evaluated but not in the plan's head list")
        if x.step:
            bad.append(f"I3/I4 step-scoped cell {n} in the closure")
        if s >= hi:
            bad.append(f"I1 {n} at sublayer {s} >= {hi}")
    # ---- I1: own traversal.  reads[lane] = the latest sublayer at which it is read (sinks: hi)
    sinks = nz([y for rd, _ in own.k for y in rd]) | nz([y for rd in own.v for y in rd]) | role
    req = set()
    readat = {l: hi for l in sinks}
    for s in range(hi - 1, -1, -1):
        for x in sub[s]:
            if x.step:
                continue
            if cell_writes(x) & {l for l, sr in readat.items() if sr > s}:
                req.add(x.name)
                for l in cell_reads(x):
                    readat[l] = max(readat.get(l, -1), s)
    for n in sorted(req - inc):
        bad.append(f"I1 {n} (sublayer {cells[n][0]}) writes a read lane and is not evaluated")
    for l in sorted(readat):
        if l not in need:
            bad.append(f"I1 lane {l} is read but not held by the kernel")
    for n in sorted(inc):
        s, x = cells[n]
        for l in cell_reads(x):
            if l not in readat:
                bad.append(f"I1 {n} reads {l}, outside the derived read set")
    # ---- I4
    W = max(s for s, L in enumerate(sub) for x in L if cell_writes(x) & role)
    for L in sub:
        for x in L:
            if x.step and (cell_writes(x) & role):
                bad.append(f"I4 step-scoped cell {x.name} writes a role lane")
    if not W < hi:
        bad.append(f"I4 a role lane is written at sublayer {W} >= {hi}")
    Wstep = max(s for s, L in enumerate(sub) for x in L if spec.step_lane in cell_writes(x))
    for s, L in enumerate(sub):
        for x in L:
            if x.step and s <= Wstep:
                bad.append(f"I4 step-scoped cell {x.name} at sublayer {s} <= the step lane's last writer {Wstep}")
    # ---- I2
    is_tok = [C.L_IS0 + b for b in range(256)]
    emb_is = set()
    for t in is_tok:
        for l, w in spec.embed.get(int(t), []):
            if float(w) != 0.0 or (t, l) in embed_neg0:
                emb_is.add(l)
    writers_ns = {}            # lane -> earliest sublayer of a non-step writer
    for s, L in enumerate(sub):
        for x in L:
            if not x.step:
                for l in cell_writes(x):
                    writers_ns.setdefault(l, s)
    memrows = (repr(own.k), repr(own.v), own.flag_dim)
    nflag = 0
    for s, L in enumerate(sub):
        for h in L:
            if not isinstance(h, Head):
                continue
            if h.role == "memory":
                if (repr(h.k), repr(h.v), h.flag_dim) != memrows:
                    bad.append(f"I2 memory head {h.name}: K / V / flag rows differ from the owner's")
                continue
            rd, b = h.k[h.flag_dim]
            rd = list(rd) + ([(flag_extra[h.name], 1.0)] if h.name in flag_extra else [])
            b = float(b) + bias_extra.get(h.name, 0.0)
            nflag += 1
            if b != 0.0:
                bad.append(f"I2 {h.name}: flag bias {b}")
            for l, w in rd:
                if float(w) == 0.0:
                    continue
                if l in role:
                    if not s > W:
                        bad.append(f"I2 {h.name} (sublayer {s}) reads role lane {l} before its last writer ({W})")
                    continue
                if l in emb_is or l == spec.pos_lane or writers_ns.get(l, 10 ** 9) < s:
                    bad.append(f"I2 {h.name} (sublayer {s}): flag reads {l}, not provably 0 on an input row")
    # ---- I5
    from c4_min.minparam_frames.gen11 import IN_FAR
    f64 = spec.dtype == np.float64
    ft, pk = (np.float64, "<d") if f64 else (np.float32, "<f")
    for t in is_tok:
        for l, w in spec.embed.get(int(t), []):
            v = ft(w)
            if (t, l) in embed_neg0:
                v = ft(-0.0)
            if struct.pack(pk, float(v)) == struct.pack(pk, -0.0):
                bad.append(f"I5 token {t}: embedding lane {l} is -0.0")
    # the kernel's far bound IN_FAR (gen11) against v2's skip threshold Uflow of the build's residual type, with the
    # margin of round 12 (float32: 100 against 103.9) or more (float64: 700 against 740)
    U = underflow(ft)
    far, need = IN_FAR["double" if f64 else "float"], (740.0 if f64 else 103.9)
    if not (U > need and need >= far + 3.9 and float(np.exp(ft(-U))) == 0.0):
        bad.append(f"I5 Uflow({ft.__name__}) = {U} (far bound {far})")
    # ---- T1
    nt = 0
    for off in range(-140, 141):
        G_, J_ = (off - 1 + tok_shift) // 35, (off - 1 + tok_shift) % 35
        for k in range(64):
            g, j = tokv_model(35 * k + off)
            nt += 1
            if (g, j) != (k + G_, J_):
                bad.append(f"T1 off {off}, k {k}: tokv11 ({g}, {j}) vs static ({k + G_}, {J_})")
                break
    # ---- T2
    M = int(getattr(spec, "pos_mod", 0) or 0)
    npm = 0
    if M:
        for m in range(3):
            for d in range(-140, 141):
                b = m * M + d
                if b < 0:
                    continue
                pm0 = ((b % M) + M) % M
                for off in range(-105, 35):
                    if b + off < 0:
                        continue
                    v = pm0 + off
                    if not (neg and neg[0] == "N9"):
                        if v < 0:
                            v += M
                        elif v >= M:
                            v -= M
                    npm += 1
                    if v != (b + off) % M:
                        bad.append(f"T2 b {b}, off {off}: {v} vs {(b + off) % M}")
                        break
    # ---- T3
    import itertools
    from c4_min.minparam_frames.gen14 import fetch_table
    uni = sorted({lo + (hi_ << 16) for lo in (0, 1, 65535) for hi_ in (0, 1, 5)} | {-2, -65536, -65537, 7, 70000})
    nft = 0
    for r in range(1, 5):
        for sub_ in itertools.combinations(uni, r):
            tb = fetch_table(np.asarray(sub_, np.int64))
            if tb is None:
                bad.append(f"T3 no table for {sub_}")
                continue
            for h in uni:
                nft += 1
                a_ = ftfind_model(tb[0], tb[1], tb[2], h, first_only=bool(neg and neg[0] == "N10"))
                if a_ != gfind_model(list(sub_), h):
                    bad.append(f"T3 hashes {sub_}, query {h}: table {a_} vs gfind {gfind_model(list(sub_), h)}")
                    break
    if fetch_table(np.asarray([-1, 5], np.int64)) is not None or fetch_table(np.asarray([5, 5], np.int64)) is not None:
        bad.append("T3 a part with the empty marker / repeated hashes was given a table")
    # ---- F1
    if P.front_mode != "reduced":
        bad.append("F1 front mode is not 'reduced'")
    fq = cell_reads(cells[P.fetch][1])
    if cells[P.fetch][0] != P.F:
        bad.append("F1 the fetch head is not at sublayer F")
    if P.fetch not in P.P_step["inc"] or not fq <= (set(P.P_step["need"]) | set(P.consts(P.end))):
        bad.append("F1 P's step row does not evaluate the fetch head with its query lanes held")
    for cid, st in P.MT_step.items():
        incM = set(st["incM"])
        if neg and neg[0] == "N8" and cid == neg[1]:
            incM.discard(P.fetch)
        if P.fetch not in incM or not fq <= (set(st["needM"]) | set(P.consts(P.end))):
            bad.append(f"F1 M step class {cid}: the fetch head is not evaluated with its query lanes held")
    info = dict(hi=hi, cells=len(inc), required=len(req), heads=iheads, lanes_read=len(readat), flag_heads=nflag, W=W,
                Wstep=Wstep, uflow=U, tok_cases=nt, pm_cases=npm, ftab_cases=nft, pos_mod=M, classes=len(P.MT_step))
    return bad, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(CR.FPS), default="fp32")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = CR.build(a.kind)
    from c4_min.minparam_frames.gen11 import Plan11
    from c4_min.minparam_frames.gpu_frames8 import role_classes
    from c4_min.minparam_frames.gpu_frames10 import step_classes10
    cl, _ = role_classes(spec, plan)
    cm, F, forced = step_classes10(spec, plan, noforce=(a.kind != "fp32"))
    assert not forced
    P = Plan11(spec_info=(spec, cl, cm, F, plan))
    bad, info = run(spec, plan, P)
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], **info, bad=bad[:30])
    neg = {}
    if a.negative:
        from c4_min.minparam_frames.gen14 import in_plan
        ip = in_plan(P)
        cellsd = {x.name: (s, x) for s, L in enumerate(spec.sub) for x in L}
        victim = next(n for n in sorted(ip["inc"]) if n.startswith("in_addr"))
        lane = "INIDX"
        fh = next(x.name for L in spec.sub for x in L if isinstance(x, Head) and x.role == "gather_byte")
        sh = next(x.name for L in spec.sub for x in L if isinstance(x, Head) and x.step and x.support == "flag")
        some_cls = sorted(P.MT_step)[0]
        controls = [("N1", victim), ("N2", lane), ("N3", fh), ("N4", fh), ("N5", sh), ("N6", (C.L_IS0 + 7, "X")),
                    ("N7", 1), ("N8", some_cls), ("N9", 1), ("N10", 1)]
        for ctl in controls:
            b, _ = run(spec, plan, P, neg=ctl)
            neg[f"{ctl[0]} {ctl[1]}"] = bool(b)
            print("negative control", ctl, "refuted" if b else "NOT REFUTED", b[:1], flush=True)
        rec["negative"] = neg
    rec["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    ok = not bad and all(neg.values())
    print(json.dumps({k: rec[k] for k in ("hi", "cells", "required", "heads", "lanes_read", "flag_heads", "W", "Wstep",
                                           "uflow", "tok_cases", "pm_cases", "ftab_cases", "pos_mod", "classes")}))
    print(("PROOF_RESULT: PROVEN" if ok else "PROOF_RESULT: REFUTED") +
          f" v14 static claims on {a.kind} {spec.fingerprint()[:8]}: I1 input-row closure ({info['cells']} cells, "
          f"{info['lanes_read']} lanes, no zero claims), I2 no other support flag ({info['flag_heads']} heads), I3 "
          f"{len(info['heads'])} constant-query heads, I4 step / role lanes final (W = {info['W']} < {info['hi']}), I5 no "
          f"-0 embedding and Uflow {info['uflow']:.2f}, T1 static record fields ({info['tok_cases']} cases), T2 position wrap "
          f"({info['pm_cases']} cases, POS_MOD {info['pos_mod']}), T3 fetch table == binary search ({info['ftab_cases']} "
          f"cases), F1 fetch carried P -> M ({info['classes']} classes)"
          + ("; negative controls refuted: " + ", ".join(k for k, v in neg.items() if v) if neg else "")
          + (f"; {bad[:3]}" if not ok else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
