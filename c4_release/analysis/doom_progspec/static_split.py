#!/usr/bin/env python3
"""Which step-row cells / lanes of a frame network are functions of (code, PC) only?  (taint analysis on the
real built spec; program-specialised evaluation study)  *[draft — AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.18

A step row is the END row of a frame (class (END, 0) of proofs/check_roles.py; the class predicate fixes the
role / marker-type / distance lanes and the embedding of the token).  Sources:
  structural (constant on the class): ROLE_*, D_*, LT_*, TY_*, MSTF, OP_* (embedding), X (END token: 0), INROW/KB_*
  code (constant per program; the program-entry gathers read prompt rows): I*, IOP_*, IM_b*, PIN
  pc (function of the step's PC = the previous frame's PC bytes, gathered): GPC_b*
  fetch (function of code and PC, given the heads proof: the fetch head returns entry(PC) exactly): OPC_*, IMM_b*
  position: P, PM (row index)
  dynamic: every other head output (register / stack / memory-frame gathers, memory reads, emission, HALT)
A cell is STATIC if every lane it reads is structural / code / pc / fetch / static; a lane is static if every
writer is static and its sources are.  Static cells are what a per-PC kernel could constant-fold; the rest is
the per-instance work.  Negative control (--negative): reclassifying GAX_b0 as pc-only must make some cell
that is dynamic in the real analysis static (the analysis is sensitive to its sources).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def analyse(spec, extra_static=()):
    from c4_min.minparam_frames.core import Head
    lanes = spec.lanes
    cls = {}

    def src(l):
        if l in extra_static:
            return "pc"
        if l.startswith(("ROLE_", "D_", "LT_", "TY_")) or l in ("MSTF", "X", "INROW", "KB_IB", "KB_IS", "KB_F") \
                or l.startswith("OP_"):
            return "struct"
        if l.startswith(("IOP_", "IM_b")) or l in ("I0", "I1", "I2", "PIN"):
            return "code"
        if l.startswith("GPC_b"):
            return "pc"
        if l.startswith(("OPC_", "IMM_b")):
            return "fetch"
        if l in ("P", "PM"):
            return "pos"
        return None
    static_kinds = {"struct", "code", "pc", "fetch", "static"}
    # lane status: start from sources; non-source lanes are decided by their writers (flow over sublayers)
    status = {}
    for l in lanes:
        s = src(l)
        if s:
            status[l] = s
    writers = {}
    for i, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                outs = {l for od in c.o for l, _ in od}
            else:
                outs = {l for l, _ in c.out}
            for l in outs:
                writers.setdefault(l, []).append((i, c))
    cell_stat = {}
    for i, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                continue
            reads = [l for l, _ in c.w] + [l for l, _ in c.gw] + [l for kw, _ in c.keys for l, _ in kw]
            st = all(status.get(r) in static_kinds for r in reads)
            cell_stat[(i, c.name)] = st
            for l, _ in c.out:
                if src(l):
                    continue
                prev = status.get(l)
                if prev is None:
                    status[l] = "static" if st else "dyn"
                elif prev == "static" and not st:
                    status[l] = "dyn"
        # heads: outputs not covered by sources are dynamic
        for c in L:
            if isinstance(c, Head):
                for od in c.o:
                    for l, _ in od:
                        if not src(l):
                            status[l] = "dyn"
    # a lane written by a static cell in an early sublayer and a dynamic one later is dynamic; cells that read it
    # before the dynamic write were evaluated with the static value only if the write comes after -- keep the
    # conservative (flow-insensitive) answer: re-run until stable with the final lane status
    changed = True
    while changed:
        changed = False
        for i, L in enumerate(spec.sub):
            for c in L:
                if isinstance(c, Head):
                    continue
                reads = [l for l, _ in c.w] + [l for l, _ in c.gw] + [l for kw, _ in c.keys for l, _ in kw]
                st = all(status.get(r) in static_kinds for r in reads)
                if cell_stat[(i, c.name)] and not st:
                    cell_stat[(i, c.name)] = False
                    changed = True
                if not st:
                    for l, _ in c.out:
                        if not src(l) and status.get(l) != "dyn":
                            status[l] = "dyn"
                            changed = True
    units = [(i, c) for i, L in enumerate(spec.sub) for c in L if not isinstance(c, Head)]
    step_units = [(i, c) for i, c in units if c.step]
    n_static = sum(cell_stat[(i, c.name)] for i, c in units)
    n_static_step = sum(cell_stat[(i, c.name)] for i, c in step_units)
    roles_static = Counter(c.role for i, c in step_units if cell_stat[(i, c.name)])
    roles_dyn = Counter(c.role for i, c in step_units if not cell_stat[(i, c.name)])
    heads = [c for L in spec.sub for c in L if isinstance(c, Head)]
    return dict(cells=len(units), step_cells=len(step_units), static_cells=n_static, static_step_cells=n_static_step,
                dynamic_step_cells=len(step_units) - n_static_step,
                static_lanes=sum(1 for v in status.values() if v == "static"),
                dynamic_lanes=sum(1 for v in status.values() if v == "dyn"),
                heads=len(heads), step_heads=sum(h.step for h in heads),
                foldable_heads=[h.name for h in heads if h.role == "fetch"],
                static_step_cells_by_role=dict(roles_static.most_common()),
                dynamic_step_cells_by_role=dict(roles_dyn.most_common())), cell_stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from c4_min.minparam_frames.doom_run import build_net
    spec, net = build_net(a.kind)
    rep, cs = analyse(spec)
    rep["kind"] = a.kind
    rep["fingerprint"] = spec.fingerprint()[:16]
    if a.negative:
        rep2, cs2 = analyse(spec, extra_static=("GAX_b0",))
        flipped = sum(1 for k in cs if cs2[k] and not cs[k])
        rep["negative_control"] = dict(reclassified="GAX_b0 as pc-only", cells_flipped_to_static=flipped,
                                       caught=flipped > 0)
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
