"""Evaluator v10's step-row masks: the (END, 0) role class (check_roles) intersected with v10's opcode classes
(check_steps, gpu_frames10.classes10) -- an independent verifier over the REAL built weights.  *[draft -- AI-written,
pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.21.

On a step row of opcode class C (C = one of v10's classes, or GENERIC = the row failed the opcode check) v10 evaluates

  cells  E_C = { cell c : c is END-needed, and (c is not a step cell after the fetch sublayer F, or C computes c) }
  heads  H_C = { head h : h is END-needed, and some output lane of h is held on C }
  held   L_C = (END-live  |  OPC lanes)  restricted after F to  (C-live | END-zero | OPC lanes)

(END-needed / END-live / END-zero: check_roles.analyse_class on (END, 0); C-live / C computes: check_steps.class_mask over
C's opcodes; GENERIC: every END-needed cell, every END-needed head, L = END-live | OPC.)  It adds a cell's or head's
output only to held lanes.  This script re-checks, for every class:

  (R) READS: every lane read with a non-zero weight by a cell of E_C, by the q map of a head of H_C, by the
      unembedding restricted to the END class's candidates, by the K / V / flag maps of the heads the END class is a
      support row of, by the role check (role lanes) or the opcode check (OPC lanes) is END-live, END-zero or an OPC
      lane, and -- when the reader is after F -- C-live, END-zero or an OPC lane;
  (W) WRITERS: every writer of a lane read in (R) is evaluated (in E_C / H_C) or provably exactly +-0 on the row:
      check_roles status "zero" on (END, 0), or (a step cell after F) in Z_C = the cells provably +-0 for every
      opcode of C (check_steps.analyse_op).  A head not in H_C writes no lane read in (R).
Then every lane read on the row has v2's value (induction over sublayers; +-0 terms cannot change a residual lane,
no lane is ever -0), so every lane v10 holds equals v2's, and the predictions and entries are v2's.  Premises: as
check_roles / check_steps (head one-hot, the emission-head values runtime-checked, the role / opcode checks at run
time).  Negative controls (--negative): a cell of E_C that writes a read lane removed (W must refute it); a needed head
pruned on the LI class (W must refute it); a read lane dropped from the held set (R must refute it).

    python check_v10.py --kind fp32 [--negative] [--out rec.json]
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
from c4_min.minparam_frames.proofs import check_roles as CR  # noqa: E402
from c4_min.minparam_frames.proofs import check_steps as CS  # noqa: E402


def front_end(spec):
    """the last sublayer of the front (the role lanes are final after it): v10 evaluates every cell up to it on a step
    row (so the role check reads the network's own role lanes, as v9's cls9 does)"""
    W = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            for l in CR.writes(c):
                W.setdefault(l, []).append(s)
    return max(s for l in CR.role_lanes(spec) for s in W[l])


def masks(spec, end, cls, F, opc):
    """v10's (E_C, H_C, held) for class cls (None: GENERIC) -- the generator's rule, re-stated"""
    en, el, ez = set(end["needed"]), set(end["live"]), set(end["zero_lanes"])
    comp = None if cls is None else set(cls["computed"])
    clive = None if cls is None else set(cls["live"])
    fe = front_end(spec)

    def held(lane, s):
        if lane in opc or s <= fe:
            return True
        if lane not in el:
            return False
        return s <= F or clive is None or lane in clive

    E, H = set(), set()
    for s, L in enumerate(spec.sub):
        for c in L:
            if s <= fe and not isinstance(c, Head):
                E.add(c.name)
                continue
            if c.name not in en:
                continue
            if isinstance(c, Head):
                if any(held(l, s) for od in c.o for l, _ in od):
                    H.add(c.name)
            elif not (c.step and s > F and comp is not None and c.name not in comp):
                E.add(c.name)
    return E, H, held


def verify(spec, end, cls, F, opc, Z, E, H, held, drop_lane=None):
    bad = []
    el, ez = set(end["live"]), set(end["zero_lanes"])
    clive = None if cls is None else set(cls["live"])
    status = end["status"]
    name = "GENERIC" if cls is None else cls["name"]

    fe = front_end(spec)

    def ok_read(l, s):
        if l == drop_lane:
            return False
        if l in opc or s <= fe:
            return True
        if not (l in el or l in ez):
            return False
        return s <= F or clive is None or l in clive or l in ez

    reads = {}                     # lane -> earliest reader sublayer (for W)
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                if c.name in H:
                    rs = CR.q_reads(c)
                elif c.name in set(end["support"]):
                    rs = CR.kv_reads(c) + [l for l, _ in c.k[c.flag_dim][0]]
                else:
                    rs = []
            elif c.name in E:
                rs = CR.reads(c)
            else:
                rs = []
            for l in rs:
                if not ok_read(l, s):
                    bad.append(f"{name}: {c.name} (sublayer {s}) reads lane {l}, not held")
                reads.setdefault(l, s)
    for t in end["unembed_candidates"]:
        for l, w in spec.unembed[t][0]:
            if w != 0 and not ok_read(l, len(spec.sub)):
                bad.append(f"{name}: unembedding reads lane {l}, not held")
            reads.setdefault(l, len(spec.sub))
    for l in CR.role_lanes(spec):
        reads.setdefault(l, 0)
    for l in opc:
        reads.setdefault(l, F)
    # (W) writers of read lanes
    for s, L in enumerate(spec.sub):
        for c in L:
            ws = [l for l in CR.writes(c) if l in reads and s < max(reads[l], s + 1)]
            if not ws:
                continue
            if isinstance(c, Head):
                if c.name not in H and c.name in set(end["needed"]) | {c.name}:
                    if c.name not in H:
                        bad.append(f"{name}: head {c.name} (sublayer {s}) not looked up but writes read lane(s) {ws[:3]}")
                continue
            if c.name in E:
                continue
            if status.get(c.name) in ("zero", "dropped"):
                continue
            if c.step and s > F and c.name in Z:
                continue
            bad.append(f"{name}: cell {c.name} (sublayer {s}) not evaluated, not provably 0, writes read lane(s) {ws[:3]}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=sorted(CR.FPS), required=True)
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.time()
    spec, plan = CR.build(a.kind)
    from c4_min.minparam_frames.gpu_frames8 import role_classes
    from c4_min.minparam_frames.gpu_frames10 import step_classes10
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    cl, _ = role_classes(spec, plan)
    end = [c for c in cl if c["role_lane"] == spec.step_lane][0]
    cm, F, forced = step_classes10(spec, plan)
    assert not forced, f"forced sublayers {forced}: v10 does not generate them"
    ol = CS.opc_lanes(spec)
    opc = set(ol)
    fails = []
    hb, _, _ = CR.head_bounds(spec, plan, PH.skip_fn(spec)[0], fails)
    toks = CR.token_sets(spec)[("END", 0)]
    per = {}
    for o in ol:
        r, _ = CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails)
        per[o] = r
    rec = dict(kind=a.kind, fingerprint=spec.fingerprint()[:16], fetch_sublayer=F, classes=[])
    allbad = []
    for cls in list(cm) + [None]:
        Z = set() if cls is None else set.intersection(*[set(per[o]["zero"]) for o in cls["ops"]])
        E, H, held = masks(spec, end, cls, F, opc)
        bad = verify(spec, end, cls, F, opc, Z, E, H, held)
        allbad += bad
        rec["classes"].append(dict(name="GENERIC" if cls is None else cls["name"], ops=[] if cls is None else cls["ops"],
                                   cells=len(E), heads=sorted(H), n_heads=len(H), bad=bad[:5]))
        print(rec["classes"][-1]["name"], "cells", len(E), "heads", len(H), "bad", len(bad), flush=True)
    neg = {}
    if a.negative:
        li = next(c for c in cm if c["name"] == "LI")
        Z = set.intersection(*[set(per[o]["zero"]) for o in li["ops"]])
        E, H, held = masks(spec, end, li, F, opc)
        # N1: an evaluated cell that writes a read lane removed
        cells = {c.name: (s, c) for s, L in enumerate(spec.sub) for c in L}
        victim = next(n for n in sorted(E) if not isinstance(cells[n][1], Head) and cells[n][1].step
                      and cells[n][0] > F and cells[n][1].name not in Z)
        neg[f"N1 cell {victim} removed from LI: refuted"] = bool(verify(spec, end, li, F, opc, Z, E - {victim}, H, held))
        # N2: a memory head the LI class needs pruned
        mh = next(h for h in sorted(H) if h.startswith("memory"))
        neg[f"N2 head {mh} pruned on LI: refuted"] = bool(verify(spec, end, li, F, opc, Z, E, H - {mh}, held))
        # N3: a read lane dropped from the held set
        lane = next(l for l in sorted(set(li["live"]) & set(end["live"])) if not l.startswith("ROLE_") and l not in opc)
        neg[f"N3 held lane {lane} dropped on LI: refuted"] = bool(verify(spec, end, li, F, opc, Z, E, H, held, drop_lane=lane))
        rec["negative"] = neg
        print("negative controls", neg, flush=True)
    rec["fails"] = fails + allbad[:20]
    rec["wall_s"] = round(time.time() - t0, 1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    ok = not fails and not allbad and all(neg.values())
    st = ", ".join(f"{c['name']} {c['cells']}/{c['n_heads']}" for c in rec["classes"])
    print(("PROOF_RESULT: PROVEN" if ok else "PROOF_RESULT: REFUTED") +
          f" v10 step-row masks on {a.kind} {spec.fingerprint()[:8]}: {len(rec['classes'])} classes (cells/heads: {st}); "
          f"every held read has v2's value (R, W)" + ("; negative controls: " + ", ".join(k for k, v in neg.items() if v)
                                                     if neg else "") + (f"; {allbad[:3]} {fails[:2]}" if not ok else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
