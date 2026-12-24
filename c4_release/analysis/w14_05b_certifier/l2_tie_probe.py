"""Diagnostic (not a proof): why the L2 fetch heads of the v5i line do not separate two code rows on the
seed-frame rows of short programs (wave14-05b-certifier).
  python l2_tie_probe.py NPZ RDO_TAG SET ID ROW [HEADS]
Runs the whole-stream certifier's layer 0..2 on the program and prints, for the query row ROW and the L2
heads HEADS (default 0 7), the score centres q.k/8 of every key row <= ROW, the L1 boxes of the query, and
the L1 K boxes of the two closest keys.  *[draft — AI-written, pending review]*
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rebuild_05b_v5_mul"))
import cif_v5_run as R  # noqa

npz = str(Path(sys.argv[1]).expanduser().resolve())
tag, set_, pid, row = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
heads = [int(x) for x in sys.argv[6:]] or [0, 7]
os.environ["LLMVM_05B_NPZ"] = npz
meta, rec, nvm = R.setup_weights(npz)
import p05b_model as PM  # noqa
import cif05b as C  # noqa
from c4_min import fast_qwen05b as FQ, validate_autonomous_longrun as LRV, autonomous_qwen05b_v5_fixes as FX5  # noqa

A, V = FQ.load_A()
fr = rec.get("fetch_readout") or {}
rg = (int(fr.get("layer", 1)), int(fr.get("kv_group", 0)))
cif = C.CIF()
p = {e["id"]: e for e in R.programs(set_, A, V)}[pid]
trace = A.ref_steps(p["code"], max_steps=100000)
prompt = FX5.build_prompt(A, p["code"], anchor_base=FX5.anchor_base_for(rec))
expected = LRV.expected_tokens(A, trace, True)
vis, _ = R.visibility(prompt, p["code"], expected, A, rg)
C.VIS = vis
C.RDO, _ = R.rdo_specs(npz, rec, f"queue:{tag}", 0, prompt[1:33])
ids = list(prompt) + list(expected)
print(f"program {pid} {p['desc']}: code {len(p['code'])} bytes, prompt {len(prompt)} rows (BOS 0, anchors 1-32, "
      f"code 33-{len(prompt) - 37}, seed {len(prompt) - 36}-{len(prompt) - 1}), row {row} = seed index {row - (len(prompt) - 36)}", flush=True)
recd = {}
# stop after layer 2's attention: run the layers by hand as CIF.forward does
red = np.array([PM.to_reduced(t) for t in ids])
Cc = cif.E[red].copy()
Rr = np.zeros_like(Cc)
T = len(ids)
cos, sin = cif.rope_tables(T)
cC, sC = cos[:, None, :], sin[:, None, :]
stats = {}
for L, d in enumerate(cif.layers):
    hC, hR = C.san(*C.rmsnorm(Cc, Rr, d["n1"]))
    qC, qR = d["q_proj"](hC, hR, stats)
    kC, kR = d["k_proj"](hC, hR, stats)
    vC, vR = d["v_proj"](hC, hR, stats)
    qC, qR = qC.reshape(T, C.NH, C.HD), qR.reshape(T, C.NH, C.HD)
    kC, kR = kC.reshape(T, C.NKV, C.HD), kR.reshape(T, C.NKV, C.HD)
    vC, vR = vC.reshape(T, C.NKV, C.HD), vR.reshape(T, C.NKV, C.HD)
    if L == 2:
        g = C.NH // C.NKV
        print(f"L2 heads {d['heads']}, kv heads {C.NKV}, q per kv {g}", flush=True)
        print(f"L2 input (after L0, L1) at row {row}: max radius {Rr[row].max():.3g}, non-exact lanes {int((Rr[row] > 0).sum())}; "
              f"whole stream: rows with radius > 0.01 after L1: {np.nonzero(Rr.max(1) > 0.01)[0].tolist()[:40]}", flush=True)
        for h in heads:
            grp = h // g
            qc, qr = qC[row, h], qR[row, h]
            kc, kr = kC[:, grp], kR[:, grp]
            qcR, qrR = C.san(*C.rope_iv(qC, qR, cC, sC))[0][row, h], C.san(*C.rope_iv(qC, qR, cC, sC))[1][row, h]
            kcR, krR = C.san(*C.rope_iv(kC, kR, cC, sC))
            kcR, krR = kcR[:, grp], krR[:, grp]
            c = (qcR @ kcR.T) / 8
            ind = (np.abs(qcR) @ krR.T) / 8 + (5 * C.U + C.gam(33)) * ((np.abs(qcR) + qrR) @ (np.abs(kcR) + krR).T) / 8
            order = np.argsort(-c[:row + 1])
            print(f"--- L2 h{h} (kv group {grp}) row {row}: query radius max {qrR.max():.3g} over {int((qrR > 0).sum())} lanes; "
                  f"|q| {np.abs(qcR).sum():.4g}", flush=True)
            print("    top keys by centre: " + ", ".join(f"row {j}: c {c[j]:.4g} (ind {ind[j]:.3g}, |k| {np.abs(kcR[j]).sum():.4g}, k radius {krR[j].max():.2g})"
                                                       for j in order[:8]), flush=True)
            nz = np.nonzero(qrR > 0)[0]
            print(f"    query lanes with radius: {nz.tolist()[:32]} radii {np.round(qrR[nz], 6).tolist()[:32]}", flush=True)
            for j in order[:3]:
                nzk = np.nonzero(np.abs(kcR[j]) > 1e-6)[0]
                print(f"    key row {j}: lanes {nzk.tolist()} centre {np.round(kcR[j, nzk], 5).tolist()}", flush=True)
            nzc = np.nonzero(np.abs(qcR) > 1e-6)[0]
            print(f"    query lanes: {nzc.tolist()} centre {np.round(qcR[nzc], 5).tolist()}", flush=True)
        # the same key rows' K at L2 group of head 0, but the L1 residual of the key rows (what made K)
        for j in order[:3]:
            print(f"    L1 residual row {j}: radius max {Rr[j].max():.3g}; L1 input rows 40/48 max radius {Rr[40].max():.3g} / {Rr[48].max():.3g}", flush=True)
            break
        sys.exit(0)
    rope = lambda xC, xR: C.rope_iv(xC, xR, cC, sC)
    pre = (qC, qR, kC, kR, vC, vR)
    qC, qR = C.san(*rope(qC, qR))
    kC, kR = C.san(*rope(kC, kR))
    aC, aR = C.san(*cif.attention(L, d, (qC, qR), (kC, kR), (vC, vR), T, stats))
    oC, oR = d["o_proj"](aC, aR, stats)
    if C.RDO is not None and L in C.RDO:
        oC, oR = C.rdo_override(C.RDO[L], L, ids, pre, oC, oR, stats)
    Cc, Rr = C.san(*C.iv_add(Cc, Rr, oC, oR))
    Cc, Rr, dR, gC, gR = cif.ffn_block(d, Cc, Rr, stats)
