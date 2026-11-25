"""Decompose the CIF radius that an FFN layer adds to chosen residual lanes of one row.

  python ffn_decomp.py NPZ --set divgate --id chained --row 271 --layers 8,9,10 --lanes QAXB,ADRB
For each layer: the lane's input radius, the FFN output radius, and the top units by |down| x R(h),
with each unit's gate box, up box and silu regime.  Also prints the attention-output radius per lane.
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
ap.add_argument("--row", type=int, required=True); ap.add_argument("--layers", default="9")
ap.add_argument("--lanes", default="QAXB"); ap.add_argument("--top", type=int, default=8)
a = ap.parse_args()
npz = Path(a.npz).expanduser().resolve()
meta = json.loads(bytes(np.load(npz)["meta"]).decode())
PM.NPZ, PM.SHA, PM.NONZERO = npz, meta["state_dict_sha256"], meta["nonzero"]
import cif05b as C  # noqa
import cif_run  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa
B = BASE.Bands()
lanes = []
for nm in a.lanes.split(","):
    if nm.isdigit():
        lanes.append(int(nm))
    else:
        s, n = getattr(B, nm)
        lanes += list(range(s, s + n))
p = [p for p in cif_run.programs(a.set) if p["id"] == a.id][0]
cif = C.CIF()
want = [int(x) for x in a.layers.split(",")]
cap = {}
orig_lin = C.Linear.__call__


rec = {}
cif.forward(p["ids"][: a.row + 1], record=rec)    # causal: rows <= row are exact as in the full stream
r = a.row
for L in want:
    d = cif.layers[L]
    X, XR = rec[("pre", L)]
    nxt = rec.get(("pre", L + 1))
    # recompute the FFN for this layer from the post-attention residual = pre(L+1) - ffn ... recompute attn path
    # simpler: recompute from pre(L) through attention is expensive; use the identity
    # post-attn = pre(L+1) - ffn_out; we recompute ffn on the post-attn box obtained by running attention again.
    T = len(p["ids"][: a.row + 1])
    hC, hR = C.san(*C.rmsnorm(X, XR, d["n1"]))
    if d["heads"]:
        qC, qR = d["q_proj"](hC, hR); kC, kR = d["k_proj"](hC, hR); vC, vR = d["v_proj"](hC, hR)
        qC, qR = qC.reshape(T, C.NH, C.HD), qR.reshape(T, C.NH, C.HD)
        kC, kR = kC.reshape(T, C.NKV, C.HD), kR.reshape(T, C.NKV, C.HD)
        vC, vR = vC.reshape(T, C.NKV, C.HD), vR.reshape(T, C.NKV, C.HD)
        cos, sin = cif.rope_tables(T)
        cC, sC = cos[:, None, :], sin[:, None, :]

        def rope(xC, xR):
            rC = np.concatenate([-xC[..., C.HD // 2:], xC[..., :C.HD // 2]], -1)
            rR = np.concatenate([xR[..., C.HD // 2:], xR[..., :C.HD // 2]], -1)
            aC, aR = C.iv_mul(xC, xR, cC + 0 * xC, C.EPS_TRIG + 0 * xC)
            bC, bR = C.iv_mul(rC, rR, sC + 0 * xC, C.EPS_TRIG + 0 * xC)
            return C.iv_add(aC, aR, bC, bR)
        qC, qR = C.san(*rope(qC, qR)); kC, kR = C.san(*rope(kC, kR))
        aC, aR = C.san(*cif.attention(L, d, (qC, qR), (kC, kR), (vC, vR), T, {}))
        oC, oR = d["o_proj"](aC, aR)
        X2, XR2 = C.san(*C.iv_add(X, XR, oC, oR))
    else:
        oR = np.zeros_like(XR); X2, XR2 = X, XR
    hC, hR = C.san(*C.rmsnorm(X2, XR2, d["n2"]))
    gC, gR = d["gate_proj"](hC, hR); uC, uR = d["up_proj"](hC, hR)
    sC_, sR_ = C.san(*C.iv_silu(*C.san(gC, gR))); mC, mR = C.san(*C.iv_mul(sC_, sR_, uC, uR))
    dC, dR = d["down_proj"](mC, mR)
    W = d["down_proj"].W.tocsr(); Wa = d["down_proj"].A.tocsr()
    print(f"== L{L} row {r}")
    for ln in lanes:
        sl = Wa[ln]
        contrib = sl.data * mR[r, sl.indices]
        o = np.argsort(-contrib)[: a.top]
        print(f"  lane {ln}: in R {XR[r, ln]:.3g}  attn-out R {oR[r, ln]:.3g}  ffn-out C {dC[r, ln]:.6g} R {dR[r, ln]:.3g} "
              f"(sum |w| R(h) {contrib.sum():.3g}, {len(sl.indices)} units)")
        for k in o:
            u = sl.indices[k]
            print(f"     unit {u}: |w| {sl.data[k]:.3g} R(h) {mR[r, u]:.3g} gate {gC[r, u]:.6g}+-{gR[r, u]:.3g} up {uC[r, u]:.6g}+-{uR[r, u]:.3g}")
