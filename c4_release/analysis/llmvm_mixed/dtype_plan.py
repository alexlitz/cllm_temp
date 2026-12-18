#!/usr/bin/env python3
"""Per-sublayer dtype plan of the mixed frame build (mixed.dtype_plan) + coverage by the step-core
proof's slices.  *[draft -- AI-written, pending review]*   usage: dtype_plan.py [--doom] OUT.json"""
import json, sys
from collections import Counter
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from c4_min.minparam_frames import mixed as M
from c4_min.minparam_frames.core import Head
from c4_min.minparam_frames.proofs import symbolic as S

doom = "--doom" in sys.argv
spec = (M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True) if doom
        else M.build())
plan = M.dtype_plan(spec)
cp = M.cell_plan(spec)
nb = [l for l in spec.lanes if l.startswith("NB_")] + [l for l in ("HALT_NEXT", "STORE") if l in spec.lanes]
sliced, _ = S.slice_units(spec, nb)
sl = {u.name for u in sliced}
rows, roles32, cov, unc = [], Counter(), 0, Counter()
for s, L in enumerate(spec.sub):
    nz = 0
    for c in L:
        if isinstance(c, Head):
            nz += sum(w != 0 for d in c.q + c.k for w in [x for _, x in d[0]] + [d[1]])
            nz += sum(w != 0 for d in c.v for _, w in d) + sum(w != 0 for d in c.o for _, w in d)
        else:
            nz += sum(w != 0 for _, w in c.w + c.out + c.gw) + (c.b != 0)
            if plan[s] == "fp32":
                roles32[c.role or c.name] += 1
                if c.name in sl:
                    cov += 1
                else:
                    unc[c.role or c.name] += 1
    rows.append(dict(sublayer=s, kind="attn" if s % 2 == 0 else "ffn", dtype=plan[s], cells=len(L), nonzeros=int(nz)))
tot = Counter()
for r in rows:
    tot[(r["kind"], r["dtype"])] += 1
c32 = [n for n, d in cp.items() if d == "fp32"]
cell_unc = Counter()
units = {u.name: u for L in spec.sub for u in L if not isinstance(u, Head)}
for n in c32:
    if n not in sl:
        cell_unc[units[n].role or n] += 1
nzu = lambda u: int(sum(w != 0 for _, w in u.w + u.out + u.gw) + (u.b != 0))
per_cell = dict(fp32_cells=len(c32), fp64_cells=len(cp) - len(c32),
                fp32_nonzeros=sum(nzu(units[n]) for n in c32),
                fp64_ffn_nonzeros=sum(nzu(units[n]) for n, d in cp.items() if d == "fp64"),
                fp32_cells_in_stepcore_slice=sum(n in sl for n in c32), fp32_cells_outside_slice=dict(cell_unc))
rep = dict(per_cell_plan=per_cell, build="doom" if doom else "base", fingerprint=spec.fingerprint()[:8], sublayers=len(rows),
           counts={f"{k}_{d}": n for (k, d), n in sorted(tot.items())},
           nonzeros={d: int(sum(r["nonzeros"] for r in rows if r["dtype"] == d)) for d in ("fp32", "fp64")},
           fp32_units=sum(roles32.values()), fp32_units_in_stepcore_slice=cov,
           fp32_units_outside_slice=dict(unc), fp32_roles=dict(roles32.most_common()), rows=rows)
Path(sys.argv[-1]).write_text(json.dumps(rep, indent=1))
print(json.dumps({k: v for k, v in rep.items() if k not in ("rows", "fp32_roles")}))
