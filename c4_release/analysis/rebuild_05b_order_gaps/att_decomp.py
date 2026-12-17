"""Decompose a CIF attention score-difference radius by q/k lane for one query row and chosen key rows.

  python att_decomp.py NPZ --set divgate --id chained --layer 22 --head 7 --row 296 --keys 271,166
Prints, for every key, Dc (center gap vs j*) and the radius split into: q-radius x |k| (per q lane),
|q| x k-radius (per k lane), rounding; plus the top residual lanes (input radius) feeding the big q/k lanes.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
CA = HERE.parent / "proof_complete_all"
sys.path.insert(0, str(CA)); sys.path.insert(0, str(HERE.parent / "proof_05b_step")); sys.path.insert(0, str(HERE.parents[1]))
import p05b_model as PM  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--set", default="divgate"); ap.add_argument("--id", required=True)
ap.add_argument("--layer", type=int, default=22); ap.add_argument("--head", type=int, default=7)
ap.add_argument("--row", type=int, required=True); ap.add_argument("--keys", default="")
ap.add_argument("--save", default="")
a = ap.parse_args()
npz = Path(a.npz).expanduser().resolve()
meta = json.loads(bytes(np.load(npz)["meta"]).decode())
PM.NPZ, PM.SHA, PM.NONZERO = npz, meta["state_dict_sha256"], meta["nonzero"]
import cif05b as C  # noqa
import cif_run  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa
B = BASE.Bands()
_items = sorted([(v[0], v[1], n) for n in dir(B) for v in [getattr(B, n)] if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int)])


def lane(k):
    best = [f"{n}[{k-s}]" for s, l, n in _items if s <= k < s + l]
    return (best[-1] if best else str(k)) + f"#{k}"


p = [p for p in cif_run.programs(a.set) if p["id"] == a.id][0]
cif = C.CIF()
L = a.layer


class Stop(Exception):
    pass


rec = {}
orig = C.CIF.attention


def hook(self, L_, d, Q, K, V, T, stats):
    if L_ == L:
        rec["Q"], rec["K"], rec["V"] = Q, K, V
        raise Stop
    return orig(self, L_, d, Q, K, V, T, stats)


C.CIF.attention = hook
try:
    cif.forward(p["ids"], record=rec)
except Stop:
    pass
X, XR = rec[("pre", L)]
d = cif.layers[L]
hC, hR = C.san(*C.rmsnorm(X, XR, d["n1"]))
h, g = a.head, a.head // 7
qC, qR = rec["Q"][0][:, h], rec["Q"][1][:, h]
kC, kR = rec["K"][0][:, g], rec["K"][1][:, g]
r = a.row
c = qC[r] @ kC.T / 8
mask = np.arange(len(kC)) > r
cm = np.where(mask, -np.inf, c)
js = int(cm.argmax())
keys = [int(x) for x in a.keys.split(",")] if a.keys else list(np.argsort(-cm)[:4])
print(f"row {r} token {p['ids'][r]} j*={js} (token {p['ids'][js]}) score {c[js]:.6g}")
for j in [js] + [k for k in keys if k != js]:
    Dc = c[js] - c[j]
    qk_rad = qR[r] * np.abs(kC[js] - kC[j]) / 8
    kq_rad = np.abs(qC[r]) * (kR[js] + kR[j]) / 8
    print(f"  key {j} (token {p['ids'][j]}): Dc {Dc:.6g}  q-radius part {qk_rad.sum():.6g}  k-radius part {kq_rad.sum():.6g}")
    for nm, v in (("q-rad", qk_rad), ("k-rad", kq_rad)):
        top = np.argsort(-v)[:6]
        print(f"     {nm} top dims: " + ", ".join(f"d{t}:{v[t]:.4g}" for t in top if v[t] > 0))
# which residual lanes feed the big k radius at the key rows and q radius at the query row
Wk = d["k_proj"].A.tocsr()   # |W|
Wq = d["q_proj"].A.tocsr()
for nm, W, rows, base, RR in (("k", Wk, keys + [js], g * 64, hR), ("q", Wq, [r], h * 64, hR)):
    for row in rows:
        contrib = np.zeros(C.HID)
        for dd in range(64):
            sl = W[base + dd]
            w = np.abs(sl.data)
            contrib[sl.indices] += w * RR[row, sl.indices]
        top = np.argsort(-contrib)[:8]
        print(f"  {nm} row {row}: input-lane radius x |W| (summed over the head's 64 dims): " +
              ", ".join(f"{lane(int(t))}:{contrib[t]:.3g}(R{RR[row, t]:.2g})" for t in top if contrib[t] > 0))
if a.save:
    np.savez_compressed(a.save, X=X, XR=XR)
