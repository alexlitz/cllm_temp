# posthoc.py — small follow-up measurements for the doc (one representative
# config, std / skip / TopK-8 / K=200, seeds 0-2, fp32 training):
#   * EQ fidelity split by equal vs non-equal pairs (is EQ ever detected?)
#   * how the replacement spends features: always-on fraction, #features
#     writing each output dim, feature-share of each bus
#   * input-side non-identifiability: on ADD prompts, fraction of the
#     replacement's |input attribution| landing on the designed read dims
#     (byte cols 16..23) vs redundant encodings (a,b scalars 12/13, low-byte
#     bits 24..39, op one-hot 0..11, attention lanes 40..49, signed 50/51)
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.transcoders import Transcoder, build_corpus  # noqa: E402
from analysis.interp_transcoder.substrate import R1Machine, battery, ref_result  # noqa: E402
from analysis.interp_transcoder.attribution import build_graph  # noqa: E402

torch.set_num_threads(8)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GROUPS = {"op_onehot_0_11": range(0, 12), "a_b_scalars_12_13": (12, 13), "imm_14": (14,),
          "byte_cols_16_23": range(16, 24), "lowbyte_bits_24_39": range(24, 40),
          "attn_lanes_40_49": range(40, 50), "signed_50_51": (50, 51)}


def main():
    c = build_corpus()
    M = R1Machine()
    tr, ev = c["train"], c["eval"]
    out = []
    for refit in (False, True):
        for s in (0, 1, 2):
            tc = Transcoder(64, 64, 200, topk=8, skip=True, norm="std", seed=s, steps=3000).fit(tr["xa"], tr["y"])
            if refit:
                tc.refit_decoder_fp64(tr["xa"], tr["y"])
            r = dict(seed=s, refit=refit)
            ops, a, b, imm = battery("EQ", 1024, seed=99)
            f = M.forward(ops, a, b, imm, mlp_fn=tc.predict)
            ref = ref_result("EQ", a, b, imm)
            eq = a == b
            r["EQ_exact_on_equal_pairs"] = float((f["out"][eq] == ref[eq]).double().mean())
            r["EQ_exact_on_unequal_pairs"] = float((f["out"][~eq] == ref[~eq]).double().mean())
            z = tc.encode(ev["xa"])
            act = (z > 0).double().mean(0)
            r["frac_features_always_on_gt99pct"] = float((act > 0.99).double().mean())
            r["frac_features_dead"] = float((act == 0).double().mean())
            dec = tc.Wd_raw.abs()
            for d, nm in ((52, "add_bus"), (53, "sub_bus"), (54, "mul_bus"), (57, "eq_dim"), (59, "and_bus")):
                y = z @ tc.Wd_raw[d]
                tot = (y.pow(2).mean() + 1e-300)
                r[f"n_features_writing_{nm}_gt1pct"] = int(((z * tc.Wd_raw[d]).pow(2).mean(0) > 0.01 * tot).sum())
                if tc.Ws_raw is not None:
                    sk = ev["xa"].double() @ tc.Ws_raw[d]
                    r[f"skip_share_{nm}"] = float(sk.var() / (sk.var() + y.var() + 1e-300))
            # input-side attribution distribution on ADD prompts
            ops, a, b, imm = battery("ADD", 64, seed=2024)
            fr = M.forward(ops, a, b, imm)
            gsum = {k: 0.0 for k in GROUPS}
            tot = 0.0
            for p in range(64):
                E, zz, act_, g, err = build_graph(tc, fr["xa"][p], fr["mlp_out"][p], "ADD")
                dg = tc.Wd_raw.T @ g
                per = {}
                for (kind, j, t), w in E.items():
                    if kind in ("res", "skip"):
                        per[j] = per.get(j, 0.0) + w
                    elif kind == "x":
                        per[j] = per.get(j, 0.0) + w * float(dg[t[1]])
                for j, w in per.items():
                    tot += abs(w)
                    for k, rg in GROUPS.items():
                        if j in rg:
                            gsum[k] += abs(w)
            r["ADD_input_attribution_share_by_encoding"] = {k: round(v / tot, 4) for k, v in gsum.items()}
            out.append(r)
            print(r, flush=True)
    with open(os.path.join(RES, "posthoc.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
