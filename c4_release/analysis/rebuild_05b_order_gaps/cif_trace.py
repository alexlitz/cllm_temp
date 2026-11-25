"""CIF trace: run the certified interval forward on one program of a set and dump, for chosen
rows, the (center, radius) of named residual bands at every layer input.

  python cif_trace.py NPZ --set divgate --id mul_wrap --rows 187 --bands AZB,CMP_STK,MUL_COL
Writes a .npz of the recorded per-layer boxes for the chosen rows (--out).
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
CA = HERE.parent / "proof_complete_all"
REPO = HERE.parents[1]
sys.path.insert(0, str(CA)); sys.path.insert(0, str(HERE.parent / "proof_05b_step")); sys.path.insert(0, str(REPO))
import p05b_model as PM  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--set", default="divgate"); ap.add_argument("--id", required=True)
ap.add_argument("--rows", default=""); ap.add_argument("--bands", default="")
ap.add_argument("--out", default=""); ap.add_argument("--certify", action="store_true")
ap.add_argument("--truncate", type=int, default=0, help="feed only the first N tokens (causal: rows < N unchanged)")
a = ap.parse_args()
npz = Path(a.npz).expanduser().resolve()
meta = json.loads(bytes(np.load(npz)["meta"]).decode())
PM.NPZ, PM.SHA, PM.NONZERO = npz, meta["state_dict_sha256"], meta["nonzero"]
import cif05b as C  # noqa
import cif_run  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa
B = BASE.Bands()
progs = [p for p in cif_run.programs(a.set) if p["id"] == a.id]
assert progs, a.id
p = progs[0]
if a.truncate:
    p = dict(p, ids=p["ids"][:a.truncate])
print(f"[trace] {PM.SHA[:8]} {a.id}: {len(p['ids'])} tokens, prompt {p['npr']}", flush=True)
cif = C.CIF()
rec = {}
lC, lR, stats = cif.forward(p["ids"], record=rec)
tgt = np.array([PM.to_reduced(t) for t in p["ids"][p["npr"]:]])
rows_all = np.arange(p["npr"] - 1, len(p["ids"]) - 1)
lo = lC[rows_all, tgt] - lR[rows_all, tgt]
up = lC[rows_all] + lR[rows_all]; up[np.arange(len(rows_all)), tgt] = -np.inf
margin = lo - up.max(1)
bad_rows = rows_all[~(margin > 0)]
print(f"[trace] bad rows ({len(bad_rows)}): {bad_rows.tolist()[:80]}", flush=True)
rows = [int(x) for x in a.rows.split(",")] if a.rows else bad_rows[:1].tolist()
bands = [b for b in a.bands.split(",") if b]
_items = sorted([(v[0], v[1], n) for n in dir(B) for v in [getattr(B, n)] if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int)])
def lane_name(k):
    best = [f"{n}[{k-s}]" for s, l, n in _items if s <= k < s + l]
    return (best[-1] if best else str(k)) + f"#{k}"
for r in rows:
    print(f"== row {r} token {p['ids'][r]} (next {p['ids'][r+1] if r+1 < len(p['ids']) else None})")
    for L in range(C.NL):
        Cc, Rr = rec[("pre", L)]
        worst = int(np.argmax(Rr[r])); line = f"  in L{L:2d}: maxR {Rr[r].max():.3g}@{worst}"
        for bn in bands:
            s, n = getattr(B, bn)
            line += f" | {bn} maxR {Rr[r, s:s+n].max():.2g} maxdev {np.abs(np.abs(Cc[r, s:s+n]) - np.round(np.abs(Cc[r, s:s+n])*2)/2).max():.2g}"
        top = np.argsort(-Rr[r])[:4]
        line += " | top " + ",".join(f"{lane_name(int(k))}:{Rr[r,k]:.2g}(C{Cc[r,k]:.4g})" for k in top if Rr[r,k] > 0)
        print(line)
if a.out:
    np.savez_compressed(a.out, **{f"C{L}": rec[("pre", L)][0][rows] for L in range(C.NL)},
                        **{f"R{L}": rec[("pre", L)][1][rows] for L in range(C.NL)}, rows=np.array(rows),
                        bad=bad_rows, margin=margin)
