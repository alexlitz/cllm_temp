"""Which lanes and cells of the float64 builds (fp64, llmvm-mixed under its plan) are provably float32-EXACT.
*[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.17.

A lane is FLOAT32-EXACT at a point (before a sublayer, on every row) if its value is a dyadic rational
m * 2^-g with |m| < 2^24 -- then the float64 value is exactly representable in float32, so storing it as
float32 and widening it where a float64 cell reads it is the identity.  A cell is FLOAT32-EXACT if, on every
row, evaluating it in float32 (inputs converted from the residual, float32 weights, float32 magic constant)
gives the same real number as the float64 evaluation: every weight and bias is a float32 number, every read
lane is float32-exact, every product and every partial sum (in any order) lies on the read's 2^-g grid with
|value| * 2^g < 2^24, and the activation is exact (relu / lin: identity on exact values; round: the input is
exact and below 2^22 in magnitude, so (z + 1.5*2^23) - 1.5*2^23 rounds to nearest-even exactly as the float64
cell does; swiglu / sink: never claimed).

Bounds: the all-row, skip-aware (and, for mixed, plan-aware) interval analysis proofs/check_moe.check_finite
(sound for the fast and dense evaluations; lanes after every sublayer).  Grids: a separate forward pass over
the build's own weights -- every embedding value and weight's dyadic exponent, sums take the finest grid,
products add exponents, heads output one cached row's V read exactly (check_heads' one-hot property), round
cells output integers; anything non-dyadic or from swiglu / sink is unknown.  Every claim here is a sufficient
condition (sound), not a characterisation.

    python check_f32lanes.py --kind fp64|mixed-plan [--out rec.json] [--negative]
--negative: (N1) a perturbed copy where one claimed exact every-row cell gets a weight 1/3 (not dyadic) must
lose its claim; (N2) a lane bound pushed to 2^24 must lose its claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_moe as CM  # noqa: E402

FPS = {"fp64": "cc937c27", "mixed-plan": "1b63ba67"}
LIM = 2.0 ** 24


def build(kind):
    from c4_min.minparam_frames.doom_run import build_net
    from c4_min.minparam_frames import mixed as MX
    spec, _ = build_net("mixed" if kind == "mixed-plan" else kind)
    assert spec.fingerprint()[:8] == FPS[kind]
    plan = MX.cell_plan(spec) if kind == "mixed-plan" else None
    return spec, plan


def dexp(w):
    """smallest g >= 0 with w * 2^g an integer (w dyadic), else None"""
    f = Fr(float(w))
    d = f.denominator
    if d & (d - 1):
        return None
    return d.bit_length() - 1


def f32(w):
    return float(np.float32(w)) == float(w)


def analyse(spec, plan, snap):
    """grid per lane at every point; per cell the float32-exactness verdict"""
    lanes = list(spec.lanes)
    g = {l: 0 for l in lanes}                 # all-zero start: integer grid
    for tok, wr in spec.embed.items():
        for l, w in wr:
            e = dexp(w)
            g[l] = None if (e is None or g[l] is None) else max(g[l], e)
    gsnap = []
    cells = {}

    def rd_grid(rd, b, G):
        e = dexp(b) if b else 0
        for l, w in rd:
            ew = dexp(w)
            if e is None or ew is None or G[l] is None:
                return None
            e = max(e, G[l] + ew)
        return e

    def bound(rd, b, st):
        tot = abs(float(b))
        for l, w in rd:
            a, c, _ = st[l]
            tot += abs(w) * max(abs(a), abs(c))
        return tot

    for s, L in enumerate(spec.sub):
        gsnap.append(dict(g))
        st = snap[s]
        new = {}
        for c in L:
            if isinstance(c, Head):
                for j, od in enumerate(c.o):
                    ev = rd_grid(c.v[j], 0.0, g)
                    for l, w in od:
                        ew = dexp(w)
                        cg = None if (ev is None or ew is None) else ev + ew
                        new.setdefault(l, []).append(cg)
                continue
            gp = rd_grid(c.w, c.b, g)
            B = bound(c.w, c.b, st)
            ws = [w for _, w in c.w] + [c.b] + [w for _, w in c.out]
            reads_ok = all(g[l] is not None and max(abs(st[l][0]), abs(st[l][1])) * 2.0 ** g[l] < LIM for l, _ in c.w)
            ok = (gp is not None and reads_ok and all(f32(w) for w in ws) and B * 2.0 ** gp < LIM)
            if c.kind == "relu" or c.kind == "lin":
                hg = gp
            elif c.kind == "round":
                hg = 0
                ok = ok and B < 2.0 ** 22
            else:
                hg = None
                ok = False
            cells[c.name] = dict(sublayer=s, kind=c.kind, step=bool(c.step), exact=bool(ok),
                                 plan=(plan or {}).get(c.name))
            for l, w in c.out:
                ew = dexp(w)
                new.setdefault(l, []).append(None if (hg is None or ew is None) else hg + ew)
        for l, gs in new.items():
            cur = g[l]
            for x in gs:
                cur = None if (cur is None or x is None) else max(cur, x)
            g[l] = cur
    gsnap.append(dict(g))
    lane_ok = {}
    for l in lanes:
        ok = True
        for k, st in enumerate(snap):
            a, c, _ = st[l]
            gg = gsnap[k][l]
            if gg is None or max(abs(a), abs(c)) * 2.0 ** gg >= LIM:
                ok = False
                break
        lane_ok[l] = ok
    return lane_ok, cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(FPS), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--negative", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = build(a.kind)
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    skip, _ = PH.skip_fn(spec)
    fails, snap = [], []
    CM.check_finite(spec, fails, plan=plan, skip=skip, snap=snap)
    if fails:
        print("PROOF_RESULT: INCONCLUSIVE bounds:", fails[:2])
        return 1
    lane_ok, cells = analyse(spec, plan, snap)
    ns = [c for c in cells.values() if not c["step"]]
    st_ = [c for c in cells.values() if c["step"]]
    rep = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], lanes=len(lane_ok),
               lanes_f32_exact=sum(lane_ok.values()),
               cells=len(cells), cells_f32_exact=sum(c["exact"] for c in cells.values()),
               every_row_cells=len(ns), every_row_f32_exact=sum(c["exact"] for c in ns),
               step_cells=len(st_), step_f32_exact=sum(c["exact"] for c in st_))
    if plan is not None:
        ns64 = [c for c in ns if c["plan"] == "fp64"]
        rep.update(every_row_fp64_designated=len(ns64), every_row_fp64_designated_f32_exact=sum(c["exact"] for c in ns64))
        by = {}
        for c in ns64:
            k = (c["sublayer"], c["exact"])
            by[str(k)] = by.get(str(k), 0) + 1
        rep["every_row_fp64_by_sublayer"] = by
    rep["lane_list"] = sorted(l for l, v in lane_ok.items() if v)
    rep["cell_list"] = sorted(n for n, c in cells.items() if c["exact"])
    neg = {}
    if a.negative:
        sp2 = copy.deepcopy(spec)
        tgt = next(n for n, c in cells.items() if c["exact"] and not c["step"] and c["kind"] in ("relu", "lin"))
        for L in sp2.sub:
            for u in L:
                if not isinstance(u, Head) and u.name == tgt:
                    u.w = [(l, w / 3.0) for l, w in u.w]
        snap2, f2 = [], []
        CM.check_finite(sp2, f2, plan=plan, skip=skip, snap=snap2)
        _, c2 = analyse(sp2, plan, snap2)
        neg[f"N1 cell {tgt} with weights / 3: claim lost"] = not c2[tgt]["exact"]
        snap3 = [dict(s) for s in snap]
        lane = next(l for l in rep["lane_list"] if any(snap[k][l][1] > 0 for k in range(len(snap))))
        for s in snap3:
            a_, c_, i_ = s[lane]
            s[lane] = (a_, max(c_, LIM), i_)
        l3, _ = analyse(spec, plan, snap3)
        neg[f"N2 lane {lane} bound pushed to 2^24: claim lost"] = not l3[lane]
        rep["negative"] = neg
        if not all(neg.values()):
            fails.append(f"negative: {neg}")
    rep["fails"] = fails
    rep["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("lane_list", "cell_list")}))
    if fails:
        print("PROOF_RESULT: INCONCLUSIVE", fails[:2])
        return 1
    extra = ""
    if plan is not None:
        extra = (f"; of mixed's {rep['every_row_fp64_designated']} float64-designated every-row cells "
                 f"{rep['every_row_fp64_designated_f32_exact']} are float32-exact")
    print(f"PROOF_RESULT: PROVEN float32-exactness on {a.kind} {spec.fingerprint()[:8]}: {rep['lanes_f32_exact']} of "
          f"{rep['lanes']} lanes float32-representable at every point on every row; {rep['cells_f32_exact']} of "
          f"{rep['cells']} FFN cells float32-exact ({rep['every_row_f32_exact']} of {rep['every_row_cells']} every-row, "
          f"{rep['step_f32_exact']} of {rep['step_cells']} step cells){extra}"
          + ("; negative controls: " + ", ".join(k for k, v in neg.items() if v) if neg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
