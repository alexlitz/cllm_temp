"""Opcode-class step rows: per opcode o, which step-row cells are provably exactly +-0 and which are needed --
derived statically from the REAL built weights.  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.19.

A step row is a row of the frame class (END, 0) (check_roles: role lanes exactly the one-hot ROLE_END_0, the token
in the class's set).  Its opcode is decoded by the network itself: the fetch head (sublayer F, the only writer of the
OPC_* lanes) copies the instruction's opcode one-hot.  An OPCODE CLASS o is the step class together with

    every OPC_* lane exactly the one-hot e_o after sublayer F,

a predicate an evaluator CHECKS at run time on the network's own OPC lanes (they are final after F: no later cell
writes them) and falls back to the all-cells evaluation of that row when it does not hold.  Under that premise this
script proves, by the same abstract interpretation as check_roles (proofs/check_moe.check_finite, intervals +
integrality, sound for the float evaluation; heads bounded by the all-row analysis, the emission head's values by
the runtime-checked premise of check_roles.head_bounds), restricted to the class:

  (Z) ZERO CELLS: every step cell whose output is provably exactly +-0 on every row of class o (relu with
      pre-activation <= 0; lin / round / swiglu whose relevant read is exactly 0).  Leaving such a cell out of a
      sum changes at most the sign of a zero partial sum; no residual lane is ever -0 (lanes start at +0 and
      x + y == -0 needs x == y == -0), so every residual lane keeps v2's value bit for bit on every row of the
      class, at every point -- the evaluator may skip Z_o on those rows without any change to any lane.
  (N) NEEDED CELLS (informational, for the cost floor): the backward closure from the class's sinks (every lane
      a head reads from a step row -- its q, and the k / v of the heads it is a support row of --, the unembedding
      candidates, the OPC and role lanes) through cells that are evaluated and not zero.

The record (`--out`) holds, per opcode, Z_o (cell names), counts, and the classes = opcodes grouped by equal Z_o.
`--verify` re-checks Z_o independently: every listed cell is a step cell whose zero claim is re-derived by
check_roles.cell_zero on the class's snapshot; the negative control (`--negative`) adds one cell that is NOT zero
on the class (a cell evaluated non-zero) to Z_o and must be REFUTED, and a second control removes the OPC pin (the
class premise) and must lose zero claims.

    python check_steps.py --kind fp32 [--out rec.json] [--negative] [--ops 0,1,2]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import check_moe as CM  # noqa: E402
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402


def opc_lanes(spec):
    return sorted((l for l in spec.lanes if l.startswith("OPC_")), key=lambda l: int(l.split("_")[1]))


def fetch_sublayer(spec, ol):
    W = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            for l in CR.writes(c):
                W.setdefault(l, set()).add((s, c.name))
    ws = {w for l in ol for w in W.get(l, ())}
    assert len({s for s, _ in ws}) == 1 and len({n for _, n in ws}) == 1, ws
    F = next(iter(ws))[0]
    # nothing reads an OPC lane at or before F (the pin is applied after F)
    for s, L in enumerate(spec.sub[:F + 1]):
        for c in L:
            assert not set(CR.reads(c)) & set(ol), (s, c.name)
    return F


def analyse_op(spec, plan, o, ol, F, toks, hb, fails, pin_opc=True):
    """class (END, 0) + OPC one-hot e_o after F: snapshot, zero step cells, needed cells"""
    dt = spec.dtype
    rl = CR.role_lanes(spec)
    rname = spec.step_lane
    W = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            for l in CR.writes(c):
                W.setdefault(l, []).append(s)
    last_role = max(s for l in rl for s in W[l])
    pins = {l: ((1.0 if l == rname else 0.0), (1.0 if l == rname else 0.0), True, last_role) for l in rl}
    if pin_opc:
        for l in ol:
            v = 1.0 if l == o else 0.0
            pins[l] = (v, v, True, F)
    snap = []
    f = []
    CM.check_finite(spec, f, plan=plan, lemmas=pins, tokens=set(toks), heads_out=lambda c, j: hb[(c.name, j)], snap=snap)
    if f:
        fails.append(f"op {o}: {f[:2]}")
    is32 = lambda c: plan is not None and not isinstance(c, Head) and plan.get(c.name) == "fp32"
    zero, ev = [], []
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head) or not c.step:
                continue
            (zero if CR.cell_zero(c, snap[s], is32(c), dt) else ev).append(c.name)
    # needed (informational): sinks = q / k / v reads of every head (a step row is a query row of the step heads
    # and may be a support row of any head whose flag is not provably 0), unembedding candidates, OPC + role lanes
    zl = {l for l in spec.lanes if all(CR.is_zero_iv(st[l]) for st in snap)}
    fin = snap[-1]
    logit = {t: CR.pre_iv(spec.unembed[t][0], spec.unembed[t][1], fin, False, dt) for t in spec.out_ids}
    best_lo = max(v[0] for v in logit.values())
    cand = [t for t in spec.out_ids if logit[t][1] >= best_lo]
    sinks = set(rl) | set(ol)
    for t in cand:
        sinks.update(l for l, _ in spec.unembed[t][0])
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                # a step row is a query row of every head (step heads and the all-row heads) and the generic path
                # evaluates every head's support flag on it: q and flag reads are sinks; k / v reads too when the
                # flag can be non-zero on the class (the row enters the head's cache)
                sinks.update(CR.q_reads(c))
                sinks.update(l for l, _ in c.k[c.flag_dim][0])
                fiv = CR.pre_iv(c.k[c.flag_dim][0], c.k[c.flag_dim][1], snap[s], False, dt)
                if not (fiv[0] == 0.0 and fiv[1] == 0.0):
                    sinks.update(CR.kv_reads(c))
            elif not c.step:
                sinks.update(CR.reads(c))          # non-step cells: evaluated on every row by the generic path
    zs = set(zero)
    live = {l for l in sinks if l not in zl}
    cells = [(s, c) for s, L in enumerate(spec.sub) for c in L]
    needed = set()
    changed = True
    while changed:
        changed = False
        for s, c in reversed(cells):
            if c.name in needed or c.name in zs:
                continue
            if isinstance(c, Head) or not c.step:
                continue
            if any(l in live for l in CR.writes(c)):
                needed.add(c.name)
                new = {l for l in CR.reads(c) if l not in zl} - live
                if new:
                    live |= new
                    changed = True
    nstep = sum(1 for s, c in cells if not isinstance(c, Head) and c.step)
    return dict(op=o, zero=sorted(zero), stats=dict(step_cells=nstep, zero=len(zero), evaluated=len(ev),
                                                    needed=len(needed), unembed_candidates=len(cand)),
                needed=sorted(needed), sinks=sorted(sinks)), snap


# ------------------------------------------------------------------ opcode CLASSES (what evaluator v9 uses)
def family_classes(ol):
    """moe.FAMILIES (BIT, CMP, ADDSUB, MUL, DIVMOD) + CTRL (every other opcode of the build): one class each"""
    from c4_min.minparam_frames import moe as MO
    out = {}
    for l in ol:
        out.setdefault(MO.family(int(l.split("_")[1])), []).append(l)
    return [dict(name=f, ops=v) for f, v in out.items()]


def forced_sublayers(spec, plan, F):
    """step FFN sublayers after F that an evaluator computes with the generic all-cells path on every step row (the
    generated step runs exclude a sublayer with a sink cell or with more than 256 units in a pack): their cells are
    computed on every class, so their reads must be live"""
    out = []
    for s, L in enumerate(spec.sub):
        if s <= F:
            continue
        us = [c for c in L if not isinstance(c, Head)]
        if not us or not any(c.step for c in us):
            continue
        packs = [us] if plan is None else [[c for c in us if (plan[c.name] == "fp32") == t] for t in (False, True)]
        if any(c.kind == "sink" for c in us) or any(len(p) > 256 for p in packs):
            out.append(s)
    return out


def class_mask(spec, F, cls, per_op, forced):
    """the class's computed step cells after F and its live lanes.  Z_C = the cells provably 0 for EVERY opcode of
    the class; sinks = the union of the opcodes' sinks + every unembedding read (the generic unembedding reads them
    all); closure: a step cell after F is COMPUTED iff it is in a forced (generic) sublayer or it is not in Z_C and
    writes a live lane; every lane a computed cell -- or a non-step cell, evaluated on every row -- reads is live (zero
    lanes included: their writers are then computed too unless provably 0).  Cells at or before F are computed on
    every step row before any row is classified."""
    Z = set.intersection(*[set(per_op[o]["zero"]) for o in cls["ops"]])
    sinks = set().union(*[set(per_op[o]["sinks"]) for o in cls["ops"]])
    for t in spec.out_ids:
        sinks.update(l for l, _ in spec.unembed[t][0])
    live = set(sinks)
    after = [(s, c) for s, L in enumerate(spec.sub) if s > F for c in L if not isinstance(c, Head)]
    fset = set(forced)
    comp = set()
    changed = True
    while changed:
        changed = False
        for s, c in reversed(after):
            if c.name in comp:
                continue
            if s in fset or not c.step or (c.name not in Z and any(l in live for l in CR.writes(c))):
                comp.add(c.name)
                new = set(CR.reads(c)) - live
                if new:
                    live |= new
                    changed = True
    step_after = [c.name for s, c in after if c.step]
    sa = set(step_after)
    return dict(name=cls["name"], ops=cls["ops"], computed=sorted(n for n in comp if n in sa),
                zero=sorted(Z), live=sorted(live),
                stats=dict(step_cells_after_fetch=len(step_after), computed=sum(1 for n in step_after if n in comp),
                           zero_all_ops=len(Z), live_lanes=len(live)))


def verify_class(spec, plan, F, m, per_op, snaps, forced):
    """independent check of a class mask: sinks live; every computed cell (and every non-step / forced cell after F)
    reads only live lanes; every skipped step cell after F is provably 0 for every opcode of the class (re-derived on
    each opcode's snapshot) or writes no live lane"""
    bad = []
    live = set(m["live"])
    comp = set(m["computed"])
    fset = set(forced)
    is32 = lambda c: plan is not None and not isinstance(c, Head) and plan.get(c.name) == "fp32"
    sinks = set().union(*[set(per_op[o]["sinks"]) for o in m["ops"]])
    for t in spec.out_ids:
        sinks.update(l for l, _ in spec.unembed[t][0])
    for l in sorted(sinks - live):
        bad.append(f"{m['name']}: sink lane {l} not live")
    for s, L in enumerate(spec.sub):
        if s <= F:
            continue
        for c in L:
            if isinstance(c, Head):
                continue
            if c.name in comp or not c.step or s in fset:
                for l in CR.reads(c):
                    if l not in live:
                        bad.append(f"{m['name']}: computed cell {c.name} reads {l}, not live")
            elif any(l in live for l in CR.writes(c)):
                for o in m["ops"]:
                    if not CR.cell_zero(c, snaps[o][s], is32(c), spec.dtype):
                        bad.append(f"{m['name']}: skipped cell {c.name} writes a live lane and is not 0 at {o}")
                        break
    return bad


def verify(spec, plan, rec, snaps):
    """independent re-check: every claimed zero cell is a step cell and cell_zero holds on its class's snapshot"""
    bad = []
    cells = {c.name: (s, c) for s, L in enumerate(spec.sub) for c in L}
    is32 = lambda c: plan is not None and not isinstance(c, Head) and plan.get(c.name) == "fp32"
    for r in rec["ops"]:
        sn = snaps[r["op"]]
        for n in r["zero"]:
            if n not in cells:
                bad.append(f"{r['op']}: {n} not a cell")
                continue
            s, c = cells[n]
            if isinstance(c, Head) or not c.step:
                bad.append(f"{r['op']}: {n} is not a step unit")
            elif not CR.cell_zero(c, sn[s], is32(c), spec.dtype):
                bad.append(f"{r['op']}: {n} claimed zero, not provable")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(CR.FPS), required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--ops", default=None, help="subset of OPC lanes (indices), default all")
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = CR.build(a.kind)
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    skip, _ = PH.skip_fn(spec)
    fails = []
    hb, checks, _ = CR.head_bounds(spec, plan, skip, fails)
    ts = CR.token_sets(spec)
    toks = ts[("END", 0)]
    ol = opc_lanes(spec)
    F = fetch_sublayer(spec, ol)
    sel = ol if a.ops is None else [ol[int(i)] for i in a.ops.split(",")]
    ops, snaps = [], {}
    for o in sel:
        r, sn = analyse_op(spec, plan, o, ol, F, toks, hb, fails)
        ops.append(r)
        snaps[o] = sn
        print(o, json.dumps(r["stats"]), round(time.time() - t0, 1), flush=True)
    # classes: opcodes with the same zero set
    groups = {}
    for r in ops:
        groups.setdefault(tuple(r["zero"]), []).append(r["op"])
    classes = [dict(ops=v, zero=list(k)) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[0]))]
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], fetch_sublayer=F, opc_lanes=ol, step_lane=spec.step_lane,
               entry_checks=checks, ops=ops, classes=classes)
    bad = verify(spec, plan, rec, snaps)
    rec["verify"] = bad[:20]
    if bad:
        fails.append(f"verify: {bad[:3]}")
    neg = {}
    if a.negative:
        # N1: a cell evaluated non-zero on the class added to its zero set -> refuted
        m2 = copy.deepcopy(rec)
        r0 = next(r for r in m2["ops"] if r["needed"])
        extra = r0["needed"][0]
        r0["zero"].append(extra)
        neg[f"N1 non-zero cell {extra} claimed zero on {r0['op']}: refuted"] = bool(verify(spec, plan, m2, snaps))
        # N2: without the OPC premise the zero claims of an opcode class with the most zero cells do not hold
        rz = max(ops, key=lambda r: len(r["zero"]))
        r3, sn3 = analyse_op(spec, plan, rz["op"], ol, F, toks, hb, [], pin_opc=False)
        lost = len(rz["zero"]) - len(set(rz["zero"]) & set(r3["zero"]))
        m3 = copy.deepcopy(rec)
        m3["ops"] = [rz]
        neg[f"N2 OPC premise removed on {rz['op']}: {lost} zero claims lost, mask refuted"] = \
            lost > 0 and bool(verify(spec, plan, m3, {rz['op']: sn3}))
        rec["negative"] = neg
        print("negative controls", neg, flush=True)
        if not all(neg.values()):
            fails.append(f"negative controls: {neg}")
    # classes (evaluator v9): opcode families
    if len(sel) == len(ol):
        per = {r["op"]: r for r in ops}
        forced = forced_sublayers(spec, plan, F)
        cm = [class_mask(spec, F, c, per, forced) for c in family_classes(ol)]
        rec["forced_sublayers"] = forced
        rec["family_classes"] = cm
        for m in cm:
            print("class", m["name"], len(m["ops"]), json.dumps(m["stats"]), flush=True)
            b = verify_class(spec, plan, F, m, per, snaps, forced)
            if b:
                fails.append(f"verify class {m['name']}: {b[:3]}")
        if a.negative:
            m4 = copy.deepcopy(max(cm, key=lambda m: m["stats"]["computed"]))
            cell = m4["computed"][-1]
            m4["computed"].remove(cell)
            neg[f"N3 computed cell {cell} removed from class {m4['name']}: refuted"] = \
                bool(verify_class(spec, plan, F, m4, per, snaps, forced))
            m5 = copy.deepcopy(cm[0])
            lane = next(l for l in m5["live"] if not l.startswith("ROLE_") and not l.startswith("OPC_")
                        and any(l in CR.reads(c) for L in spec.sub[F + 1:] for c in L
                                if not isinstance(c, Head) and c.name in set(m5["computed"])))
            m5["live"].remove(lane)
            neg[f"N4 live lane {lane} removed from class {m5['name']}: refuted"] = \
                bool(verify_class(spec, plan, F, m5, per, snaps, forced))
            rec["negative"] = neg
            print("negative controls", neg, flush=True)
            if not all(neg.values()):
                fails.append(f"negative controls: {neg}")
    rec["fails"] = fails
    rec["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    if fails:
        print("PROOF_RESULT: " + ("REFUTED " if any("verify" in f for f in fails) else "INCONCLUSIVE ") + str(fails[:3]))
        return 1
    st = [r["stats"] for r in ops]
    print(f"PROOF_RESULT: PROVEN opcode step classes on {a.kind} {spec.fingerprint()[:8]}: {len(ops)} opcodes "
          f"(OPC one-hot after sublayer {F}, runtime-checked), {len(classes)} distinct zero sets; per opcode "
          f"{min(s['zero'] for s in st)}-{max(s['zero'] for s in st)} of {st[0]['step_cells']} step cells provably "
          f"exactly +-0 (needed {min(s['needed'] for s in st)}-{max(s['needed'] for s in st)}); mask verified"
          + ("; negative controls: " + ", ".join(k for k, v in neg.items() if v) if neg else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
