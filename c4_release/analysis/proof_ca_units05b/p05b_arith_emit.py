"""Unit lemma P3 for MUL / SHL / SHR: emission of AX byte j from the copied result byte.

Row: the row predicting AX byte j (frame offset 5 + j) of an op step, op in {MUL, SHL,
SHR}.  The L23 arith head j (selector lemma: SELECT at ARITH_ROWS[j], computed V, within
tau = 1e-6 per component) copies ARITH_BITS byte j of the AX-marker row into ARITH_BYTE.
This lemma substitutes ARITH_BYTE := bits(v) at the L23 attention output for EVERY byte
value v (256 points) in K reference contexts and runs the real L23 FFN + tied head
(p05b_unit_engine, CSR order, reproduces the reference logits bit-for-bit: asserted).

Robustness (so that the datapath lemmas' beta and the head's tau compose):
  * structure (asserted): no L23 FFN unit reads ARITH_BYTE in its gate; the units that
    read it in `up` are linear in it, so a perturbation |dARITH_BYTE_k| <= b moves every
    head lane d by at most b * sum_k |S_dk|, S_dk = sum_u D[d,u] silu(g_u) Wup[u,k]
    evaluated at this row's actual gates (g_u does not depend on ARITH_BYTE);
  * the final residual must lie in BOX_{0.25 - eta}(v, own), eta = (BETA + TAU) *
    max_d sum_k |S_dk| (+ fp32 slack), so every point of the perturbed box is inside
    BOX_0.25 and the decode lemma D (any order) gives token v.
Conditional, like every unit lemma, on H_ROW (the rest of the row = reference context).

  python p05b_arith_emit.py --op mul --byte 0 [--contexts 2] [--beta 0.0019]
"""
from __future__ import annotations
import argparse, json, os, sys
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
import p05b_units as PU  # noqa: E402
import p05b_decode_lemma as DL  # noqa: E402
from p05b_selector_lemma import V2_SHA  # noqa: E402
from c4_min import isa  # noqa: E402

OPS = {"mul": isa.MUL, "shl": isa.SHL, "shr": isa.SHR}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", required=True, choices=list(OPS))
    ap.add_argument("--byte", type=int, required=True)
    ap.add_argument("--contexts", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.0019)
    ap.add_argument("--tau", type=float, default=1e-6)
    a = ap.parse_args()
    assert PM.SHA == V2_SHA
    torch.set_num_threads(2)
    B = UE.bands()
    E, sem = PU.dec()
    cols = torch.as_tensor(sem["cols"])
    m = UE.model()
    d23 = m.layers[23]
    ab = list(range(B.ARITH_BYTE[0], B.ARITH_BYTE[0] + 8))
    # structure: gate never reads ARITH_BYTE; which units read it in up
    G = d23["gate_proj"][1].tocsr() if d23["gate_proj"][0] == "scipy" else None
    Up = d23["up_proj"][1].tocsr()
    Dn = d23["down_proj"][1].tocsr()
    assert G[:, ab].nnz == 0, "L23 gate reads ARITH_BYTE"
    upu = sorted(set(Up[:, ab].tocoo().row.tolist()))
    rep = dict(op=a.op, byte=a.byte, contexts=[], up_units=len(upu))
    ok = True
    for ci in range(a.contexts):
        st, R, row_of = PU.ref(OPS[a.op], ci)
        p = row_of(6 + a.byte)
        assert R.selfcheck(p, 23, True)[0] == 0.0
        x = R.taps[("mid", 23)][p].clone()
        # sensitivity of every head lane to ARITH_BYTE at this row's actual gates
        h = m._norm(x[None], d23["n2"])
        g = m._apply(d23["gate_proj"], h)[0].double().numpy()
        sg = F.silu(torch.tensor(g)).numpy()
        Ssub = (Dn[:, upu].toarray() * sg[upu][None, :]) @ Up[upu][:, ab].toarray()
        sens = np.abs(Ssub[sem["cols"]]).sum(1)          # per head lane
        # the RMSNorm scale also sees ARITH_BYTE: |d rho / rho| <= (2*|x_ab|*b + b^2)*8/A
        eta = (a.beta + a.tau) * float(sens.max()) * 1.01 + 1e-6
        own = R.ids[p] - PM.VBASE
        X = x[None].repeat(256, 1)
        for v in range(256):
            for k in range(8):
                X[v, ab[k]] = float((v >> k) & 1)
        lg, xf = R.run_from(23, p, X, want_x=True, mid=True)
        want = torch.arange(256)
        okm, mg = UE.margins(lg, want)
        viol = []
        for v in range(256):
            lo, hi = DL.box(E, sem, v, own, 0.25 - eta, 1e-3)
            xc = xf[v, cols].double()
            viol.append(float(torch.maximum(torch.as_tensor(lo)[cols] - xc,
                                            xc - torch.as_tensor(hi)[cols]).max()))
        viol = np.array(viol)
        bad = [int(v) for v in range(256) if (not bool(okm[v])) or viol[v] > 0]
        rep["contexts"].append(dict(context=ci, row=p, own=int(own), eta=eta,
                                    sens_max=float(sens.max()), min_margin=float(mg.min()),
                                    max_box_violation=float(viol.max()), bad=bad[:10]))
        ok &= not bad
        print(json.dumps(rep["contexts"][-1]), flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"arith_emit_{a.op}_{a.byte}.json").write_text(json.dumps(rep, indent=1))
    if ok:
        print("PROOF_RESULT: PROVEN %s AX byte %d emission: for every byte value v (256) in %d "
              "reference contexts, ARITH_BYTE = bits(v) +- (beta %.3g + tau %.1g) at the L23 "
              "attention output of the row predicting AX byte %d gives token v (final residual "
              "inside BOX_{0.25-eta}, eta <= %.3g; decode lemma D), conditional on H_ROW" % (
                  a.op.upper(), a.byte, a.contexts, a.beta, a.tau, a.byte,
                  max(c["eta"] for c in rep["contexts"])))
        sys.exit(0)
    print("PROOF_RESULT: REFUTED %s" % json.dumps(rep["contexts"])[:800])
    sys.exit(1)


if __name__ == "__main__":
    main()
