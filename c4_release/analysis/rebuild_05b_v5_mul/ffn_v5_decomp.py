"""Decompose the CIF radius a layer adds to chosen lanes of one row, on a v5 build (bounded KV + RDO).
  python ffn_v5_decomp.py NPZ --set corpus88 --id 376 --row 251 --layers 9,10 --lanes TB,FLr [--rdo queue:v5c]
Per layer: lane input radius, attention-output radius, FFN-output radius and the top FFN units by |down| x R(h)
with gate/up boxes."""
import argparse, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cif_v5_run as R  # noqa
ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--set", default="divgate"); ap.add_argument("--id", required=True)
ap.add_argument("--row", type=int, required=True); ap.add_argument("--layers", default="9"); ap.add_argument("--lanes", default="TB")
ap.add_argument("--top", type=int, default=8); ap.add_argument("--rdo", default=""); ap.add_argument("--heads", action="store_true")
ap.add_argument("--gate-units", default="", help="L:u,u (print each unit's gate inputs by |w| x R(h))")
a = ap.parse_args()
npz = str(Path(a.npz).expanduser().resolve()); os.environ["LLMVM_05B_NPZ"] = npz
meta, rec, nvm = R.setup_weights(npz)
import cif05b as C  # noqa
from c4_min import fast_qwen05b as FQ, validate_autonomous_longrun as LRV, autonomous_qwen05b_v5_fixes as FX5  # noqa
from c4_min import autonomous_qwen05b_divmod_base as BASE  # noqa
A, V = FQ.load_A(); B = BASE.Bands()
fr = rec.get("fetch_readout") or {}
e = [p for p in R.programs(a.set, A, V) if p["id"] == a.id][0]
tr = A.ref_steps(e["code"], max_steps=100000)
prompt = FX5.build_prompt(A, e["code"], anchor_base=FX5.anchor_base_for(rec))
exp = LRV.expected_tokens(A, tr, True)
vis, _ = R.visibility(prompt, e["code"], exp, A, (int(fr.get("layer", 1)), int(fr.get("kv_group", 0))))
ids = (list(prompt) + list(exp))[: a.row + 1]
T = len(ids)
C.VIS = {L: v[:, :T] for L, v in vis.items()}
if a.rdo:
    C.RDO, _ = R.rdo_specs(npz, rec, a.rdo, 0, prompt[1:33])
lanes = []
for nm in a.lanes.split(","):
    if nm.isdigit():
        lanes.append(int(nm))
    else:
        s, n = getattr(B, nm); lanes += list(range(s, s + n))
cif = C.CIF(); recd = {}
cif.forward(ids, record=recd)
r = a.row
# capture per-layer attention out / ffn internals by re-running one layer from its recorded input
for L in [int(x) for x in a.layers.split(",")]:
    d = cif.layers[L]; X, XR = recd[("pre", L)]; Xn, XRn = recd[("pre", L + 1)] if L + 1 < C.NL else (None, None)
    hC, hR = C.san(*C.rmsnorm(X, XR, d["n2"])) if not d["heads"] else (None, None)
    # attention-out = pre(L+1) - ffn_out is not separable from records; recompute attention exactly as forward does
    hC, hR = C.san(*C.rmsnorm(X, XR, d["n1"]))
    stats = {}
    if d["heads"]:
        qC, qR = d["q_proj"](hC, hR, stats); kC, kR = d["k_proj"](hC, hR, stats); vC, vR = d["v_proj"](hC, hR, stats)
        qC, qR = qC.reshape(T, C.NH, C.HD), qR.reshape(T, C.NH, C.HD); kC, kR = kC.reshape(T, C.NKV, C.HD), kR.reshape(T, C.NKV, C.HD)
        vC, vR = vC.reshape(T, C.NKV, C.HD), vR.reshape(T, C.NKV, C.HD)
        pre = (qC, qR, kC, kR, vC, vR)
        cos, sin = cif.rope_tables(T); cC, sC = cos[:, None, :], sin[:, None, :]
        def rope(xC, xR):
            rC = np.concatenate([-xC[..., C.HD // 2:], xC[..., :C.HD // 2]], -1); rR = np.concatenate([xR[..., C.HD // 2:], xR[..., :C.HD // 2]], -1)
            aC, aR = C.iv_mul(xC, xR, cC + 0 * xC, C.EPS_TRIG + 0 * xC); bC, bR = C.iv_mul(rC, rR, sC + 0 * xC, C.EPS_TRIG + 0 * xC)
            return C.iv_add(aC, aR, bC, bR)
        qC, qR = C.san(*rope(qC, qR)); kC, kR = C.san(*rope(kC, kR))
        aC, aR = C.san(*cif.attention(L, d, (qC, qR), (kC, kR), (vC, vR), T, stats))
        oC, oR = d["o_proj"](aC, aR, stats)
        if C.RDO is not None and L in C.RDO:
            oC, oR = C.rdo_override(C.RDO[L], L, ids, pre, oC, oR, stats)
        X2, XR2 = C.san(*C.iv_add(X, XR, oC, oR))
        if a.heads:
            Wo = d["o_proj"].A.tocsr()
            for ln in lanes:
                sl = Wo[ln]
                hs = sorted({int(c) // C.HD for c in sl.indices})
                print(f"  L{L} lane {ln}: heads writing {hs}; head-out R per head " +
                      ", ".join(f"h{h}:{aR[r, h * C.HD:(h + 1) * C.HD].max():.3g}" for h in hs))
    else:
        oC, oR = np.zeros_like(X), np.zeros_like(XR); X2, XR2 = X, XR
    hC, hR = C.san(*C.rmsnorm(X2, XR2, d["n2"]))
    gC, gR = d["gate_proj"](hC, hR); uC, uR = d["up_proj"](hC, hR)
    sC_, sR_ = C.san(*C.iv_silu(*C.san(gC, gR))); mC, mR = C.san(*C.iv_mul(sC_, sR_, uC, uR))
    dC, dR = d["down_proj"](mC, mR)
    Wa = d["down_proj"].A.tocsr()
    if a.gate_units and int(a.gate_units.split(":")[0]) == L:
        Wg = d["gate_proj"].W.tocsr()
        items = sorted([(v[0], v[1], n) for n in dir(B) for v in [getattr(B, n)] if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int)])
        nm = lambda k: ([f"{n}[{k-s0}]" for s0, l, n in items if s0 <= k < s0 + l] or ["?"])[-1] + f"#{k}"
        for u in [int(x) for x in a.gate_units.split(":")[1].split(",")]:
            row = Wg[u]
            cs = sorted(zip(row.indices, row.data), key=lambda t: -abs(t[1]) * (hR[r, t[0]] + 1e-30))
            print(f"  gate of unit {u}: {gC[r, u]:.6g}+-{gR[r, u]:.3g}; inputs: " + ", ".join(
                f"{nm(int(c))} w{w:.4g} h{hC[r, c]:.5g}+-{hR[r, c]:.2g}" for c, w in cs[:10]))
    print(f"== L{L} row {r}")
    for ln in lanes:
        sl = Wa[ln]; contrib = sl.data * mR[r, sl.indices]; o = np.argsort(-contrib)[: a.top]
        print(f"  lane {ln}: in R {XR[r, ln]:.3g} attn-out C {oC[r, ln]:.4g} R {oR[r, ln]:.3g}  ffn-out C {dC[r, ln]:.6g} R {dR[r, ln]:.3g} ({len(sl.indices)} units)")
        for k in o:
            if contrib[k] <= 0:
                continue
            u = sl.indices[k]
            print(f"     unit {u}: |w| {sl.data[k]:.3g} R(h) {mR[r, u]:.3g} gate {gC[r, u]:.6g}+-{gR[r, u]:.3g} up {uC[r, u]:.6g}+-{uR[r, u]:.3g}")
