"""CIF radius trace on a v5 build (bounded KV): per layer input, the max radius at chosen rows and its lanes.
  python cif_v5_trace.py NPZ --set divgate --id mul_wrap [--rows 199,200] [--no-evict]
Same stream / visibility as cif_v5_run.py.  CIF_DEBUG_ROW / CIF_DEBUG_L (cif05b) print the closest keys of
one attention row."""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cif_v5_run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--set", default="divgate"); ap.add_argument("--id", required=True)
ap.add_argument("--rows", default=""); ap.add_argument("--no-evict", action="store_true"); ap.add_argument("--top", type=int, default=5)
ap.add_argument("--save", default=""); ap.add_argument("--rdo", default=""); ap.add_argument("--rdo-online", type=int, default=0)
a = ap.parse_args()
npz = str(Path(a.npz).expanduser().resolve()); os.environ["LLMVM_05B_NPZ"] = npz
meta, rec, nvm = R.setup_weights(npz)
import p05b_model as PM, cif05b as C  # noqa
from c4_min import fast_qwen05b as FQ, validate_autonomous_longrun as LRV, autonomous_qwen05b_v5_fixes as FX5  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa
A, V = FQ.load_A()
fr = rec.get("fetch_readout") or {}
e = [p for p in R.programs(a.set, A, V) if p["id"] == a.id][0]
trace = A.ref_steps(e["code"], max_steps=100000)
prompt = FX5.build_prompt(A, e["code"], anchor_base=FX5.anchor_base_for(rec))
expected = LRV.expected_tokens(A, trace, True)
vis, _ = R.visibility(prompt, e["code"], expected, A, (int(fr.get("layer", 1)), int(fr.get("kv_group", 0))), evict=not a.no_evict)
C.VIS = None if a.no_evict else vis
if a.rdo:
    C.RDO, _src = R.rdo_specs(npz, rec, a.rdo, a.rdo_online, prompt[1:33])
ids = list(prompt) + list(expected)
cif = C.CIF(); recd = {}
lC, lR, stats = cif.forward(ids, record=recd)
npr = len(prompt)
tgt = np.array([PM.to_reduced(t) for t in ids[npr:]]); rows_all = np.arange(npr - 1, len(ids) - 1)
lo = lC[rows_all, tgt] - lR[rows_all, tgt]; up = lC[rows_all] + lR[rows_all]; up[np.arange(len(rows_all)), tgt] = -np.inf
margin = lo - up.max(1); bad = rows_all[~(margin > 0)]
print(f"[trace] {PM.SHA[:8]} {a.id}: {len(ids)} tokens prompt {npr}; bad rows {bad.tolist()[:40]} (positions {(bad - npr + 1).tolist()[:40]})", flush=True)
B = BASE.Bands()
items = sorted([(v[0], v[1], n) for n in dir(B) for v in [getattr(B, n)] if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int)])
def nm(k):
    best = [f"{n}[{k-s}]" for s, l, n in items if s <= k < s + l]
    return (best[-1] if best else "?") + f"#{k}"
rows = [int(x) for x in a.rows.split(",")] if a.rows else bad[:1].tolist()
for r in rows:
    print(f"== row {r} (position {r - npr + 1}) token {ids[r]} next {ids[r + 1] if r + 1 < len(ids) else None}")
    for L in range(C.NL):
        Cc, Rr = recd[("pre", L)]
        top = np.argsort(-Rr[r])[:a.top]
        print(f"  in L{L:2d}: maxR {Rr[r].max():.3g} | " + ", ".join(f"{nm(int(k))}:{Rr[r, k]:.2g}(C{Cc[r, k]:.4g})" for k in top if Rr[r, k] > 0))
if a.save:
    np.savez_compressed(a.save, **{f"C{L}": recd[("pre", L)][0] for L in range(C.NL)}, **{f"R{L}": recd[("pre", L)][1] for L in range(C.NL)})
