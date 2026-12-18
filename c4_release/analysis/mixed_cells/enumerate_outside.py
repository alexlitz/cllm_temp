#!/usr/bin/env python3
"""List the fp32-designated cells of a mixed frame build that lie outside the step-core
certificate's next-frame slice, with their role, sublayer, read/written lanes, and where their
outputs go (forward closure to attention q/k/v reads, next-frame bytes, key cells, or nothing).
Also reports which existing checker slices already contain each cell.
*[draft -- AI-written, pending review]*

usage: enumerate_outside.py [--doom | --io neural|tool --in-wrap] OUT.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from c4_min.minparam_frames import mixed as M  # noqa: E402
from c4_min.minparam_frames.core import Head  # noqa: E402
from c4_min.minparam_frames.proofs import symbolic as S  # noqa: E402


def build(argv):
    if "--doom" in argv:
        return M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True), "doom"
    io = argv[argv.index("--io") + 1] if "--io" in argv else None
    iw = "--in-wrap" in argv
    return M.build(io=io, unbounded=bool(io and iw), in_wrap=True if iw else None), f"io={io} in_wrap={iw}"


def main(argv):
    spec, tag = build(argv)
    cp = M.cell_plan(spec)
    units = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            if not isinstance(c, Head):
                units[c.name] = (s, c)
    nb = [l for l in spec.lanes if l.startswith("NB_")] + [l for l in ("HALT_NEXT", "STORE") if l in spec.lanes]
    sl_nb = {u.name for u in S.slice_units(spec, nb)[0]}
    # existing checker slices (as sliced by check_alu / check_embed_unembed; stop sets ignored
    # here, so this is an upper bound used only for the classification column)
    ext = [l for l in ("BP4_b0", "BP4_b1", "BP4_b2", "BP4_b3", "PRT", "REQ") if l in spec.lanes]
    sl_alu = {u.name for u in S.slice_units(spec, nb + ext)[0]}
    mk = [l for l in [f"MK_b{j}" for j in range(4)] + ["MKFLAG"] if l in spec.lanes]
    sl_key = {u.name for u in S.slice_units(spec, mk)[0]} if mk else set()
    # readers of every lane
    readers = defaultdict(list)
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                for part, dims in (("q", c.q), ("k", c.k)):
                    for d, _b in dims:
                        for l, _w in d:
                            readers[l].append((s, "head", c.name, part, c.role))
                for d in c.v:
                    for l, _w in d:
                        readers[l].append((s, "head", c.name, "v", c.role))
            else:
                for l in S.unit_reads(c):
                    readers[l].append((s, "unit", c.name, "", c.role))

    def terminals(name):
        """forward closure from a unit: the attention reads / unit-free lanes it reaches."""
        seen, todo, out = set(), [name], set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            for l, _ in units[n][1].out:
                rs = readers.get(l, [])
                if not rs:
                    out.add(("lane", l))
                for s, kind, rn, part, role in rs:
                    if kind == "head":
                        out.add(("head", f"{rn}.{part}"))
                    else:
                        todo.append(rn)
        return sorted(out)

    rows = []
    for n, d in cp.items():
        if d != "fp32" or n in sl_nb:
            continue
        s, u = units[n]
        rows.append(dict(name=n, role=u.role, kind=u.kind, sublayer=s,
                         reads=sorted(set(S.unit_reads(u))), writes=[l for l, _ in u.out],
                         in_alu_slice=n in sl_alu, in_key_slice=n in sl_key,
                         terminals=[f"{a}:{b}" for a, b in terminals(n)]))
    cnt = Counter(r["role"] for r in rows)
    term = Counter(t for r in rows for t in r["terminals"])
    rep = dict(build=tag, fingerprint=spec.fingerprint()[:8], fp32_cells=sum(v == "fp32" for v in cp.values()),
               outside_nb_slice=len(rows), in_alu_slice=sum(r["in_alu_slice"] for r in rows),
               in_key_slice=sum(r["in_key_slice"] for r in rows),
               in_neither=sum(not r["in_alu_slice"] and not r["in_key_slice"] for r in rows),
               roles=dict(cnt.most_common()), terminals=dict(term.most_common()), cells=rows)
    Path(argv[-1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "cells"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
