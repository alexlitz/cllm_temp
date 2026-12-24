"""Evaluator v11's reduced role check: the role lanes from the marker lookup and the integer distance alone, proven on
the REAL built weights.  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.23.

Round 6's class premise is "every role lane is exactly the class's one-hot".  v8..v10 establish it at run time by
evaluating every front cell (sublayers 1-3: the dist detectors and the role cells, ~100 cells per row).  v11's reduced
check instead evaluates the marker lookup and checks, per row of expected class (t, d):
    (a) the marker head's weight w == 1 exactly (so PM = P of the winner row, LT = the winner's TY lanes),
    (b) the winner row's token is a marker token of type t (that row's own token-set check),
    (c) delta = P - PM (one float32 subtraction of two integers < 2^22: exact) equals d or d - POS_MOD,
    (d) the row's token is in the class's set.
This script proves, from the spec's weights, that (a)-(d) imply the premise -- for EVERY summation order of every cell
involved (all partial sums exact integers below 2^24), so it holds for v2's and v11's arithmetic alike:
  F1 WRITERS: every ROLE lane is written by exactly one cell, an and2 relu(LT_t + D_d - 1) (weights 1, 1, bias -1);
     every D lane only by dist-detector relu cells whose non-zero reads are exactly P (+1) and PM (-1); PM and every
     LT lane only by the marker head, through an output map that copies one value dimension with weight 1; nothing
     else in the network writes these lanes.
  F2 DETECTORS: for every d of the layout and both delta in {d, d - POS_MOD}, every D lane d' evaluates exactly to
     [d' == d] (each cell's pre-activation delta + b exact; the output sum of each D lane exact in any order).
  F3 AND: every role cell on LT, D in {0, 1} gives exactly LT AND D.
  F4 MARKER VALUES: for every marker class (t, 0) every token's embedding has TY_t = 1 and every other TY lane 0; the
     marker head's value map reads P and the TY lanes (weight 1 each), so with w = 1, LT = e_t exactly.
Hence every role lane equals the one-hot of (t, d) on such a row.  Negative controls (--negative), each refuted: a
detector bias moved by 1 (F2), a role cell's bias changed (F3), a marker token's TY value changed (F4), an extra writer
of a role lane (F1).

    python check_front11.py --kind fp32 [--negative] [--out rec.json]
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402

TYPES = ["PC", "AX", "SP", "BP", "STK", "MEM", "END", "MIN"]


def exact_any_order(terms, bias=None, lim=2 ** 24):
    """the sum of `terms` (+ bias last or anywhere) is the same exact number in every order: every term and every
    partial sum an integer of magnitude < lim (float32 exact).  Returns the value or None."""
    vals = [float(t) for t in terms] + ([float(bias)] if bias is not None else [])
    if any(v != int(v) or abs(v) >= lim for v in vals):
        return None
    # every subset sum bounded => every partial sum in every order bounded
    pos = sum(v for v in vals if v > 0)
    neg = sum(v for v in vals if v < 0)
    if pos >= lim or -neg >= lim:
        return None
    return sum(vals)


def check(spec, mutate=None):
    bad = []
    M = spec.pos_mod or 0          # (no position wrap: the kernel's two tests coincide, delta == d)
    lanes = set(spec.lanes)
    writers = {}
    for s, L in enumerate(spec.sub):
        for x in L:
            for l in CR.writes(x):
                writers.setdefault(l, []).append((s, x))
    if mutate and mutate[0] == "extra_writer":
        writers[mutate[1]] = writers[mutate[1]] + [writers[mutate[1]][0]]
    roles = sorted(l for l in lanes if l.startswith("ROLE_"))
    # ---- F1
    rolecell = {}
    for rl in roles:
        ws = writers.get(rl, [])
        if len(ws) != 1:
            bad.append(f"F1 {rl}: {len(ws)} writers")
            continue
        s, x = ws[0]
        if isinstance(x, Head) or x.kind != "relu":
            bad.append(f"F1 {rl}: writer {x.name} is not a relu cell")
            continue
        rd = {l: float(w) for l, w in x.w if float(w) != 0.0}
        b = float(x.b)
        if mutate and mutate[0] == "role_bias" and x.name == mutate[1]:
            b += 0.5
        outs = [(l, float(w)) for l, w in x.out if float(w) != 0.0]
        lt = [l for l in rd if l.startswith("LT_")]
        dd = [l for l in rd if l.startswith("D_")]
        if len(rd) != 2 or len(lt) != 1 or len(dd) != 1 or rd[lt[0]] != 1.0 or rd[dd[0]] != 1.0 or b != -1.0 \
                or outs != [(rl, 1.0)] or x.gw or x.keys:
            bad.append(f"F1 {rl}: writer {x.name} is not relu(LT + D - 1) -> {rl}")
            continue
        rolecell[rl] = (x.name, lt[0], dd[0], b)
    dlanes = sorted({v[2] for v in rolecell.values()})
    for dl in dlanes:
        for s, x in writers.get(dl, []):
            rd = {l: float(w) for l, w in x.w if float(w) != 0.0}
            if isinstance(x, Head) or x.kind != "relu" or rd != {"P": 1.0, "PM": -1.0} or x.gw or x.keys:
                bad.append(f"F1 {dl}: writer {x.name} is not a relu over P - PM")
    mk = [x for s, L in enumerate(spec.sub) for x in L if isinstance(x, Head) and x.role == "marker"]
    if len(mk) != 1:
        bad.append("F1 marker head not unique")
        return bad
    mk = mk[0]
    for l in ["PM"] + [f"LT_{t}" for t in TYPES]:
        ws = writers.get(l, [])
        if len(ws) != 1 or ws[0][1] is not mk:
            bad.append(f"F1 {l}: writers {[x.name for _, x in ws]} (want the marker head only)")
    vmap = {}
    for j, od in enumerate(mk.o):
        nz = [(l, float(w)) for l, w in od if float(w) != 0.0]
        if len(nz) != 1 or nz[0][1] != 1.0:
            bad.append(f"F1 marker output dim {j}: {nz}")
            continue
        vmap[nz[0][0]] = j
    vread = {}
    for j, rd in enumerate(mk.v):
        nz = [(l, float(w)) for l, w in rd if float(w) != 0.0]
        if len(nz) != 1 or nz[0][1] != 1.0:
            bad.append(f"F1 marker value dim {j}: {nz}")
            continue
        vread[j] = nz[0][0]
    # ---- F2
    dcells = {}
    for dl in dlanes:
        dcells[dl] = []
        for s, x in writers.get(dl, []):
            b = float(x.b)
            if mutate and mutate[0] == "det_bias" and x.name == mutate[1]:
                b += 1.0
            w_out = sum(float(w) for l, w in x.out if l == dl)
            dcells[dl].append((b, w_out))
    ds = sorted({int(dl.split("_")[1]) for dl in dlanes})
    for d in ds:
        for delta in (d, d - M):
            for dl in dlanes:
                dd = int(dl.split("_")[1])
                terms = []
                for b, w_out in dcells[dl]:
                    pre = exact_any_order([delta], b)
                    if pre is None:
                        bad.append(f"F2 {dl} at delta {delta}: pre-activation not exact")
                        continue
                    h = max(pre, 0.0)
                    terms.append(h * w_out)
                v = exact_any_order(terms)
                want = 1.0 if dd == d else 0.0
                if v != want:
                    bad.append(f"F2 {dl} at delta {delta}: {v}, want {want}")
    # ---- F3
    for rl, (nm, lt, dl, b) in rolecell.items():
        for a, c in itertools.product((0.0, 1.0), repeat=2):
            v = exact_any_order([a, c], b)
            out = max(v, 0.0) if v is not None else None
            if out != (1.0 if (a == 1.0 and c == 1.0) else 0.0):
                bad.append(f"F3 {nm}: LT {a} D {c} -> {out}")
    # ---- F4
    ts = CR.token_sets(spec)
    for t in TYPES:
        key = (t, 0)
        if key not in ts:
            continue
        for tok in ts[key]:
            emb = {l: float(w) for l, w in spec.embed.get(int(tok), [])}
            if mutate and mutate[0] == "marker_emb" and mutate[1] == (t, int(tok)):
                emb["TY_" + t] = 0.5
            for t2 in TYPES:
                v = emb.get("TY_" + t2, 0.0)
                if v != (1.0 if t2 == t else 0.0):
                    bad.append(f"F4 token {tok} of marker class {t}: TY_{t2} = {v}")
    for t in TYPES:
        j = vmap.get(f"LT_{t}")
        if j is None or vread.get(j) != f"TY_{t}":
            bad.append(f"F4 LT_{t} is not the marker's copy of TY_{t}")
    if vread.get(vmap.get("PM")) != "P":
        bad.append("F4 PM is not the marker's copy of P")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(CR.FPS), default="fp32")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    spec, _ = CR.build(a.kind)
    bad = check(spec)
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], pos_mod=spec.pos_mod, bad=bad[:30])
    neg = {}
    if a.negative:
        roles = sorted(l for l in spec.lanes if l.startswith("ROLE_"))
        w = {}
        for s, L in enumerate(spec.sub):
            for x in L:
                for l in CR.writes(x):
                    w.setdefault(l, []).append(x)
        det = next(x.name for x in w["D_3"])
        rc = w["ROLE_AX_2"][0].name
        tok = sorted(CR.token_sets(spec)[("MEM", 0)])[0]
        for ctl in (("det_bias", det), ("role_bias", rc), ("marker_emb", ("MEM", int(tok))), ("extra_writer", "ROLE_SP_1")):
            b = check(spec, mutate=ctl)
            neg[f"{ctl[0]} {ctl[1]}"] = bool(b)
            print("negative control", ctl, "refuted" if b else "NOT REFUTED", b[:1], flush=True)
        rec["negative"] = neg
    rec["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1))
    ok = not bad and all(neg.values())
    print(("PROOF_RESULT: PROVEN" if ok else "PROOF_RESULT: REFUTED") +
          f" v11 reduced role check on {a.kind} {spec.fingerprint()[:8]}: with the marker weight exactly 1, the marker "
          f"row a marker token of type t and P - PM in {{d, d - {spec.pos_mod}}}, every role lane is the one-hot of (t, d) "
          f"(F1 writers, F2 detectors at both deltas for every d, F3 and-cells on {{0,1}}^2, F4 marker values; every "
          f"summation order)" + ("; negative controls refuted: " + ", ".join(k for k, v in neg.items() if v) if neg else "")
          + (f"; {bad[:3]}" if not ok else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
