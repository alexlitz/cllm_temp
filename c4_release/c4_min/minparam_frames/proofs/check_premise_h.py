"""Premise (H) of the llmvm-mixed dtype plan, discharged on the real built weights.  *[draft --
AI-written, pending review]*  docs/LLMVM_MIXED.md section 5.10.

(H): on every row, every residual lane stays below float32 max / 4, so the cast of the float64
residual to float32 (the plan casts the WHOLE residual vector for every fp32 pack) never gives
inf / NaN.  The plan-aware interval analysis (check_moe.check_finite, P2) bounds every lane except
the two downstream of the DIV/MOD island (MOD_lo, and AXN_lo which the MOD dispatch gate feeds):
plain intervals cannot relate the corrector's remainder to the quotient (C1 = Q0*B, then A - C1).

This script proves two LEMMAS about the island and re-runs the analysis with them:

  L_RV  on every row, the plan-float value of the corrected unsigned remainder lane RV is an
        integer in [0, 2^32]     (b != 0: RV == |a| mod |b|; b == 0: an integer in [0, 2^32])
  L_QV  the same for the corrected quotient lane QV (b != 0: QV == floor(|a| / |b|))

Proof of each lemma (all on the build's own cells, every 32-bit operand pair):
  (a) structure (mechanical): the backward slice of the lane (and of Q0) contains no attention
      head and reads only the 8 gathered operand byte lanes GSTK_b0..3 / GAX_b0..3, no opcode, no
      position, no flag -- so on EVERY row (step row or not, any opcode) the lane is the same
      function of 8 bytes; the analysis bounds those bytes to integers in [0, 255] on every row
      (head one-hot property, fdoom-*/mpfio-* heads records), written before the island reads them;
      the lane's writers all come before its first reader; every cell of the slice is a step cell
      whose skip key (fast evaluator: step cells skipped on non-step rows; routed MoE: non-routed
      experts skipped on step rows) is shared or the writers' own key, so under any skip pattern
      the lane is either the dense value or exactly 0;
  (b) reciprocal (check_recip --kind mixed, run here): Q0 = floor(|a|/|b|) + {-1, 0, 1}, b = 0 -> 0;
  (c) float exactness under the plan (check_alu.check_op_exactness at op MOD resp. DIV, with the
      lemma lane added to the targets): every cell of the slice evaluates exactly (fp32 cells at a
      24-bit mantissa, fp64 at 53, any summation order), no round tie, every gate 0 or 1;
  (d) Z3 over the rationals (the check_alu signed DIV/MOD lemma, per operand-sign case): the two
      goals above.  The sign-bit lanes are bit 31 of the operands (proven first).
Then (e): check_finite with the lemmas, in the skip-aware mode (sound for the dense, fast and
routed evaluations at once), bounds every lane after every sublayer and every fp32 read below
float32 max / 4.

--negative: (N1) the lemma's Z3 goal on a perturbed copy of the remainder cell (div_r reads C1P at
-1/2 instead of -1) must be refuted; (N2) the analysis with L_RV weakened to [0, 2^128] and (N3)
without the lemmas must fail to bound the fp32 reads.

    python check_premise_h.py --build doom [--lanes RV,QV] [--signs FF,FT,TF,TT] [--negative]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames import mixed as MX  # noqa: E402
from c4_min.minparam_frames import moe as MO  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_alu as CA  # noqa: E402
from c4_min.minparam_frames.proofs import check_moe as CM  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402

M = 2 ** 32
DOOM = dict(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
BUILDS = {   # name: (build kwargs, moe, expected fingerprint, check_recip args)
    "doom": (DOOM, False, "1b63ba67", ["--doom"]),
    "moe": (DOOM, True, "d9005919", ["--doom"]),
    "neural-unb": (dict(io="neural", unbounded=True, signed_divmod=False), False, "08271248",
                   ["--io", "neural", "--unbounded"]),
    "neural-unb-signed": (dict(io="neural", unbounded=True, signed_divmod=True), False, "e9fdcdd8",
                          ["--io", "neural", "--unbounded"]),
    "iw-neural": (dict(io="neural", unbounded=True, in_wrap=True, signed_divmod=False), False, "610c8e98",
                  ["--io", "neural", "--unbounded", "--in-wrap"]),
    "iw-tool": (dict(io="tool", unbounded=True, in_wrap=True, signed_divmod=False), False, "9583209d",
                ["--io", "tool", "--unbounded", "--in-wrap"]),
}
BYTES = [f"GSTK_b{j}" for j in range(4)] + [f"GAX_b{j}" for j in range(4)]
LEMMA_OP = {"RV": "MOD", "QV": "DIV"}


def build(name):
    kw, moe, fp, _ = BUILDS[name]
    base = MX.build(**kw)
    spec = MO.moe_spec(base) if moe else base
    assert spec.fingerprint()[:8] == fp, (name, spec.fingerprint()[:8], fp)
    return base, spec


def skip_fn(spec):
    moe = getattr(spec, "moe", None)
    pos = {c.name: s for s, L in enumerate(spec.sub) for c in L}
    routers = set(moe["routers"]) if moe else set()
    asg = moe["assign"] if moe else {}

    def skip(u):
        if isinstance(u, Head) or not u.step:
            return None
        return ("step", asg.get(u.name) if pos[u.name] in routers else None)
    return skip, pos


# ------------------------------------------------------------------------------------- (a) --
def structure(spec, lane, fails):
    skip, pos = skip_fn(spec)
    W = S.writers(spec)
    us, free = S.slice_units(spec, [lane], stop={"Q0"})
    uq, freeq = S.slice_units(spec, ["Q0"])
    cells = {u.name: u for u in us + uq}
    emb = {l for wr in spec.embed.values() for l, _ in wr} | ({spec.pos_lane} if spec.pos_lane else set())
    if (free - {"Q0"}) - set(BYTES) or freeq - set(BYTES):
        fails.append(f"(a) {lane}: slice reads non-operand lanes {sorted((free | freeq) - set(BYTES) - {'Q0'})}")
    written = {l for u in cells.values() for l, _ in u.out}
    if written & emb:
        fails.append(f"(a) {lane}: slice lanes in the embedding {sorted(written & emb)[:5]}")
    wr = [(s, c) for s, c in W.get(lane, [])]
    if any(isinstance(c, Head) for _, c in wr):
        fails.append(f"(a) {lane}: written by a head")
    last = max(s for s, _ in wr)
    readers = [(s, c.name) for s, L in enumerate(spec.sub) for c in L
               if (MO.head_reads(c) if isinstance(c, Head) else MO.unit_reads(c)).count(lane)]
    if any(s <= last for s, _ in readers):
        fails.append(f"(a) {lane}: read at or before its last writer (sublayer {last}): {readers[:3]}")
    keys = {skip(c) for _, c in wr}
    if len(keys) != 1 or None in keys:
        fails.append(f"(a) {lane}: writers do not share one skip key: {keys}")
    kw = keys.pop() if len(keys) == 1 else None
    if not all(u.step for u in cells.values()):
        fails.append(f"(a) {lane}: non-step cell in the slice")
    bad = [u.name for u in cells.values() if skip(u) not in (("step", None), kw)]
    if bad:
        fails.append(f"(a) {lane}: slice cell with a third skip key {bad[:3]}")
    # operand bytes: written only by heads, before the first island cell
    first = min(pos[n] for n in cells)
    for b in BYTES:
        ws = W.get(b, [])
        if not ws or not all(isinstance(c, Head) for _, c in ws) or max(s for s, _ in ws) >= first:
            fails.append(f"(a) {b}: not a head output written before sublayer {first}")
    return dict(lane=lane, cells=len(cells), last_writer=last, first_reader=min(s for s, _ in readers),
                first_island_sublayer=first, writer_key=str(kw)), last


def byte_bounds(spec, plan, skip, fails):
    tr = {}
    CM.check_finite(spec, [], plan=plan, trace=tr, skip=skip)
    out = {}
    for b in BYTES:
        lo, hi, it = tr[b][-1][1]
        out[b] = (lo, hi, it)
        if not (it and lo >= 0 and hi <= 255):
            fails.append(f"(a) {b}: interval {lo, hi, it} not integers in [0, 255]")
    return out


# ------------------------------------------------------------------------------------- (b) --
def recip(name, fails):
    _, _, fp, args = BUILDS[name]
    env = dict(os.environ, LLMVM_SIGNED_DIVMOD="1" if BUILDS[name][0].get("signed_divmod") else "0")
    p = subprocess.run([sys.executable, str(Path(__file__).with_name("check_recip.py")), "--kind", "mixed"] + args,
                       capture_output=True, text=True, env=env, cwd=str(ROOT))
    line = [x for x in p.stdout.splitlines() if x.startswith("PROOF_RESULT")]
    ok = p.returncode == 0 and line and line[0].startswith("PROOF_RESULT: PROVEN")
    base_fp = BUILDS["doom"][2] if name == "moe" else fp
    if not ok or base_fp not in line[0]:
        fails.append(f"(b) check_recip: {line[:1] or p.stderr[-300:]}")
    return line[0] if line else None


def same_cells(base, spec, lanes, fails):
    """MoE: the island slices are the base build's cells, field by field (check_moe S)."""
    for lane in lanes + ["Q0"]:
        a = {u.name: CM.cell_sig(u) for u in S.slice_units(base, [lane])[0]}
        b = {u.name: CM.cell_sig(u) for u in S.slice_units(spec, [lane])[0]}
        if a != b:
            fails.append(f"(b) MoE: {lane} slice differs from the base build's")


# ------------------------------------------------------------------------------------- (c,d) --
def configure(spec, kw):
    CA.MIXED[0] = True
    CA.SIGNED[0] = bool(kw.get("signed_divmod"))
    CA.IO_MODE[0] = kw.get("io")
    CA.EXT[0] = bool(kw.get("ext_io"))
    CA.OPLIST[0] = list(getattr(spec, "oplist", range(40)))
    UP = MX.unit_precision(spec)
    CA.MANT_OF[0] = lambda u: UP.get(u.name)


def exactness(spec, lane, timeout):
    CA.EXTRA_EXACT[0] = [lane]
    try:
        return CA.check_op_exactness(spec, True, LEMMA_OP[lane], 53, Fr(2) ** 51, timeout)
    finally:
        CA.EXTRA_EXACT[0] = []


def rational_lemma(spec, lane, signs, timeout, log=print):
    """(d): Z3 goals per operand-sign case; returns {goal: verdict}."""
    inp, W, cons, _, _, div = CA.setup(spec, True, LEMMA_OP[lane])
    q, r, b = div["q"], div["r"], div["b"]
    want = r if lane == "RV" else q
    b0 = b == 0

    def goals(L):
        return [("b!=0: %s == %s" % (lane, "|a| mod |b|" if lane == "RV" else "floor(|a|/|b|)"),
                 z3.Implies(z3.Not(b0), L == z3.ToReal(want))),
                ("b==0: %s integer in [0, 2^32]" % lane,
                 z3.Implies(b0, z3.And(L == z3.ToReal(z3.ToInt(L)), L >= 0, L <= M)))]
    res = {}
    if CA.SIGNED[0]:
        ub, _ = S.slice_units(spec, ["bita_31", "bitb_31"])
        mb = S.Z3Model(spec, ub, inp, abstract_prod=True)
        exb = list(cons) + CA.prod_defs(mb, div, cons)
        for bl, src in (("bita_31", "GSTK_b3"), ("bitb_31", "GAX_b3")):
            t = time.time()
            v, _ = CA.prove(mb.get(bl) == z3.ToReal((z3.Int(src) / 128) % 2), exb, timeout)
            res[f"{bl} == bit 31"] = v
            log(f"  {bl} == bit 31: {v} {time.time() - t:.0f}s", flush=True)
        sa, sb = W["STK"] >= 2 ** 31, W["AX"] >= 2 ** 31
        cases = [(c[0] == "T", c[1] == "T") for c in signs]
    else:
        cases = [None]
    for case in cases:
        inpc = dict(inp)
        stop = {"Q0"}
        extra = []
        if case is not None:
            va, vb = case
            inpc.update({"bita_31": z3.RealVal(int(va)), "bitb_31": z3.RealVal(int(vb))})
            stop |= {"bita_31", "bitb_31"}
            extra = [sa == va, sb == vb]
        uc, free = S.slice_units(spec, [lane], stop=stop)
        for l in free:
            assert l in inpc, l
        mc = S.Z3Model(spec, uc, inpc, abstract_prod=True)
        exc = list(cons) + CA.prod_defs(mc, div, cons) + extra
        tag = "" if case is None else f" [a<0={case[0]}, b<0={case[1]}]"
        for gname, g in goals(mc.get(lane)):
            t = time.time()
            v, m = CA.prove(g, exc, timeout)
            res[gname + tag] = v
            log(f"  {gname}{tag}: {v} {time.time() - t:.0f}s", flush=True)
    return res


def perturbed(spec):
    """N1: a copy whose remainder cell reads C1P at -1/2 (RV = |a| - C1/2)."""
    sp = copy.deepcopy(spec)
    for L in sp.sub:
        for u in L:
            if not isinstance(u, Head) and u.role == "div_r":
                u.w = [(l, (-0.5 if l == "C1P" else w)) for l, w in u.w]
                return sp
    raise AssertionError("no div_r cell")


# ------------------------------------------------------------------------------------- (e) --
def intervals(spec, plan, skip, lemmas):
    pst, f = {}, []
    CM.check_finite(spec, f, plan=plan, pstat=pst, lemmas=lemmas, skip=skip)
    lim = pst["fp32_lim"]
    ok = not f and not pst["fp32_reads_over"] and pst["fp32_bound"] <= lim and pst["lane_max"] <= lim
    return ok, dict(fails=f[:3], fp32_bound=pst["fp32_bound"], lane_max=pst["lane_max"],
                    lane_max_at=pst["lane_max_at"], reads_over=len(pst["fp32_reads_over"]),
                    read32={l: pst["read32"].get(l) for l in ("MOD_lo", "AXN_lo", "DIV_lo", "AXN_hi", "MOD_hi")},
                    lim32=lim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", choices=sorted(BUILDS), required=True)
    ap.add_argument("--lanes", default="RV,QV")
    ap.add_argument("--signs", default="FF,FT,TF,TT", help="signed builds: operand-sign cases for (d)")
    ap.add_argument("--parts", default="a,b,c,d,e")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    kw = BUILDS[a.build][0]
    base, spec = build(a.build)
    print(f"build {a.build} {spec.fingerprint()[:8]}", flush=True)
    lanes = a.lanes.split(",")
    signs = a.signs.split(",")
    parts = set(a.parts.split(","))
    plan = MX.cell_plan(spec)
    skip, _ = skip_fn(spec)
    fails, rep = [], dict(build=a.build, fingerprint=spec.fingerprint()[:16], lanes=lanes, signs=signs,
                          parts=sorted(parts))
    lem = {}
    for lane in lanes:
        info, last = structure(spec, lane, fails)
        rep[f"structure_{lane}"] = info
        lem[lane] = (0, M, True, last)
    if "a" in parts:
        rep["operand_bytes"] = {k: list(v) for k, v in byte_bounds(spec, plan, skip, fails).items()}
        print("(a) structure", "ok" if not fails else fails, f"{time.time() - t0:.0f}s", flush=True)
    if "b" in parts:
        rep["recip"] = recip(a.build, fails)
        if a.build == "moe":
            same_cells(base, spec, lanes, fails)
        print("(b) recip", rep["recip"], flush=True)
    configure(spec, kw)
    for lane in lanes:
        if "c" in parts:
            t = time.time()
            r = exactness(spec, lane, a.timeout)
            rep[f"exact_{lane}"] = {k: str(v)[:300] for k, v in r.items()}
            print(f"(c) exactness at {LEMMA_OP[lane]} (+{lane}): {r.get('verdict')} {time.time() - t:.0f}s", flush=True)
            if r["verdict"] != "proven":
                fails.append(f"(c) exactness {lane}: {r}")
        if "d" in parts:
            r = rational_lemma(spec, lane, signs, a.timeout)
            rep[f"lemma_{lane}"] = r
            bad = {k: v for k, v in r.items() if v != "proven"}
            if bad:
                fails.append(f"(d) {lane}: {bad}")
    if "e" in parts:
        ok, info = intervals(spec, plan, skip, lem)
        rep["intervals"] = info
        print("(e) intervals with", sorted(lem), ok, json.dumps(info), flush=True)
        if not ok:
            fails.append(f"(e) intervals: {info}")
    neg = {}
    if a.negative:
        if CA.SIGNED[0]:
            sg = [signs[0]]
        else:
            sg = signs
        r = rational_lemma(perturbed(spec), "RV", sg, a.timeout)
        neg["N1 perturbed div_r: lemma refuted"] = any(v == "cex" for v in r.values())
        ok2, i2 = intervals(spec, plan, skip, {"RV": (0, 2.0 ** 128, True, lem["RV"][3] if "RV" in lem else 0)})
        neg["N2 RV weakened to [0, 2^128]: bound fails"] = not ok2
        ok3, i3 = intervals(spec, plan, skip, {})
        neg["N3 no lemma: bound fails"] = not ok3
        rep["negative"] = neg
        print("negative controls", neg, flush=True)
        if not all(neg.values()):
            fails.append(f"negative controls: {neg}")
    rep["fails"] = fails
    rep["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1, default=str))
    if fails:
        cex = any("cex" in str(f) for f in fails if not f.startswith("negative"))
        print(("PROOF_RESULT: REFUTED " if cex else "PROOF_RESULT: INCONCLUSIVE ") + str(fails[:3]))
        return 1
    part = ""
    if parts != set("abcde") or (CA.SIGNED[0] and set(signs) != {"FF", "FT", "TF", "TT"}) or \
            set(lanes) != {"RV", "QV"}:
        part = f"PART (parts {','.join(sorted(parts))}, lanes {','.join(lanes)}, signs {','.join(signs)}): "
    iv = rep.get("intervals", {})
    print(f"PROOF_RESULT: PROVEN {part}premise (H) on {a.build} {spec.fingerprint()[:8]}: lemmas "
          f"{'+'.join(lanes)} (integer in [0, 2^32] on every row, every 32-bit operand pair; structure, "
          f"check_recip, plan exactness, Z3 per sign case)"
          + (f"; with them every residual lane after every sublayer is bounded by {iv['lane_max']:.3g} and every "
             f"fp32 read by {iv['fp32_bound']:.3g} < float32 max / 4 = {iv['lim32']:.3g} (MOD_lo reads <= "
             f"{iv['read32']['MOD_lo']:.6g}, AXN_lo reads <= {iv['read32']['AXN_lo']:.4g}), sound for the dense, "
             f"fast and routed evaluations" if iv else "")
          + ("; negative controls: " + ", ".join(k for k, v in neg.items() if v) if neg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
