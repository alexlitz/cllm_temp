"""Counterexample search: the MUL column-digit down-projection is NOT robust to an
arbitrary fp32 summation order (real v2 activations).

For MUL steps with large column totals (STK, AX chosen below), the real fp32 forward
(CSR order, p05b_model) is run; at the AX-marker row, for each column c (layer 11 + c)
the down-projection dot of every ARITH_BITS digit lane is re-summed in fp32 in
several fixed orders of the SAME fp32 terms (the model's own products):
  csr        increasing unit index (the model's order; must reproduce the model)
  pos_asc    all positive terms ascending, then the negative terms (descending |t|)
  pos_desc   all positive terms descending, then the negative terms
  absdesc    by |t| descending
A lane value farther than 0.25 from its digit bit (the emission reads ARITH_BYTE
linearly; the decode box is +-0.25 on +-4-scaled lanes) is reported.  Prints
PROOF_RESULT: REFUTED <cex> if some order gives |lane - bit| >= 0.25, else INCONCLUSIVE.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402
import p05b_unit_engine as UE  # noqa: E402
from p05b_selector_lemma import V2_SHA  # noqa: E402
from c4_min import isa  # noqa: E402
from c4_min import autonomous_qwen05b_divmod_endpark as Eb  # noqa: E402

B = Eb.Bands()


def fsum(ts):
    s = np.float32(0.0)
    for t in ts:
        s = np.float32(s + t)
    return float(s)


def main():
    assert PM.SHA == V2_SHA
    m = UE.model()
    found = []
    report = []
    for stk, ax in ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0x7FFFFFFF), (0xDEADBEEF, 0xFFFFFFFF)):
        st = dict(ax=ax, sp=0x2000, bp=0x3000, stk=stk)
        ids, row_of, cur = UE.context(isa.MUL, 0, st)
        assert cur["ax"] == (stk * ax) & 0xFFFFFFFF
        R = UE.Ref(ids)
        p = row_of(6)
        prod = (stk * ax) & 0xFFFFFFFF
        for c in range(8):
            L = 11 + c
            d = m.layers[L]
            x = R.taps[("mid", L)][p][None]
            h = m._norm(x, d["n2"])
            g = m._apply(d["gate_proj"], h)
            u = m._apply(d["up_proj"], h)
            a = (F.silu(g) * u)[0].numpy().astype(np.float32)
            kind, Dn = d["down_proj"]
            Dn = Dn.tocsr()
            out_model = m._apply(d["down_proj"], F.silu(g) * u)[0].numpy()
            for bit in range(4):
                lane = B.ARITH_BITS[0] + 4 * c + bit
                s, e = Dn.indptr[lane], Dn.indptr[lane + 1]
                cols, vals = Dn.indices[s:e], Dn.data[s:e].astype(np.float32)
                t = (vals * a[cols]).astype(np.float32)
                want = (prod >> (4 * c + bit)) & 1
                base = float(x[0, lane])
                orders = {
                    "csr": t,
                    "pos_asc": np.concatenate([np.sort(t[t > 0]), -np.sort(-t[t < 0])[::-1]]),
                    "pos_desc": np.concatenate([np.sort(t[t > 0])[::-1], np.sort(t[t < 0])]),
                    "absdesc": t[np.argsort(-np.abs(t))],
                }
                res = {k: fsum(v) for k, v in orders.items()}
                assert abs(res["csr"] - float(out_model[lane])) <= 1e-6 * (1 + abs(res["csr"])), \
                    (res["csr"], float(out_model[lane]))
                lanev = {k: float(np.float32(base + v)) for k, v in res.items()}
                worst = max(lanev, key=lambda k: abs(lanev[k] - want))
                rec = dict(stk=hex(stk), ax=hex(ax), column=c, bit=bit, want=want, n_terms=len(t),
                           sum_abs=float(np.abs(t).sum()), lane=lanev, worst=worst,
                           dev=abs(lanev[worst] - want))
                report.append(rec)
                if rec["dev"] >= 0.25:
                    found.append(rec)
    out = HERE / "results" / "mul_order_cex.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    devmax = max(report, key=lambda r: r["dev"])
    print("max deviation", json.dumps(devmax))
    if found:
        f0 = max(found, key=lambda r: r["dev"])
        print("PROOF_RESULT: REFUTED MUL digit lanes are not summation-order robust: STK=%s AX=%s, "
              "column %d bit %d (want %d): same fp32 terms (n=%d, sum|t|=%.4g) summed in order %s give "
              "lane %.6g (csr order: %.6g); %d lane/order cases with |lane-bit| >= 0.25" % (
                  f0["stk"], f0["ax"], f0["column"], f0["bit"], f0["want"], f0["n_terms"],
                  f0["sum_abs"], f0["worst"], f0["lane"][f0["worst"]], f0["lane"]["csr"], len(found)))
        sys.exit(1)
    print("PROOF_RESULT: INCONCLUSIVE no order among those tried moved a digit lane by >= 0.25 "
          "(max %.3g); not a proof of order robustness" % devmax["dev"])
    sys.exit(1)


if __name__ == "__main__":
    main()
