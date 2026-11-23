"""Attribute the summation-order-sensitive positions found by p05b_coo_locate.py.

For each program with COO-wrong positions: run the CSR and COO executions with taps at
every layer, and at each wrong position report (a) the first sublayer (attn / mlp of
layer L) where the COO residual departs from the CSR residual by > 1e-3 on any lane,
the lanes involved (by band name), and (b) whether the COO final-norm input still lies
inside the decode-lemma box BOX_0.25(target, own) -- if it does NOT, the decode lemma's
hypothesis (not its conclusion) is what the order change broke.

  python p05b_coo_attrib.py [results/coo_locate.json]
Measurement only: prints PROOF_RESULT: INCONCLUSIVE.
"""
from __future__ import annotations
import json, os, sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import p05b_model as PM  # noqa: E402
import p05b_harness as H  # noqa: E402
import p05b_decode_lemma as DL  # noqa: E402


def names():
    from c4_min import autonomous_qwen05b_divmod_endpark as E
    B = E.Bands()
    out = {}
    for k, v in vars(B).items():
        if isinstance(v, tuple) and len(v) == 2:
            for i in range(v[1]):
                out.setdefault(v[0] + i, k)
    return out


def main():
    torch.set_num_threads(2)
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent / "results" / "coo_locate.json"
    loc = json.loads(src.read_text())
    from c4_min import validate_divmod_integrated as V
    progs = {n: c for n, (c, _) in V.cases().items()}
    nm = names()
    E, _ = DL.load_E()
    sem = DL.semantics(E)
    cols = sem["cols"]
    mc, mo = PM.Sparse05B(order="csr"), PM.Sparse05B(order="coo")
    wrong = loc["orders"]["coo"]["list"]
    by_prog = {}
    for w in wrong:
        by_prog.setdefault(w["program"], []).append(w)
    rows = []
    for prog, ws in by_prog.items():
        toks, npr, steps = H.program_stream(progs[prog])
        keys = {}
        for L in range(PM.NL):
            keys[("pre", L)] = None
            keys[("mid", L)] = None
        keys["resid"] = None
        tc, to = dict(keys), dict(keys)
        mc.forward(torch.tensor([toks]), taps=tc)
        mo.forward(torch.tensor([toks]), taps=to)
        seq = []
        for L in range(PM.NL):
            seq += [(f"L{L}.attn", ("mid", L)), (f"L{L}.mlp", ("pre", L + 1) if L + 1 < PM.NL else "resid")]
        for w in ws:
            p = npr - 1 + w["position"]
            first = None
            for lab, key in seq:
                d = (to[key][0, p] - tc[key][0, p]).abs()
                if float(d.max()) > 1e-3:
                    lanes = torch.nonzero(d > 1e-3)[:, 0].tolist()
                    first = (lab, sorted(Counter(nm.get(c, str(c)) for c in lanes).items()),
                             float(d.max()))
                    break
            t, o = toks[p + 1] - PM.VBASE, toks[p] - PM.VBASE
            lo, hi = DL.box(E, sem, t, o, 0.25, 1e-3)
            x = to["resid"][0, p].double().numpy()
            viol = float(np.max(np.maximum(lo[cols] - x[cols], x[cols] - hi[cols])))
            rows.append(dict(w, first_divergence=first, coo_box_violation=viol,
                             coo_inside_decode_box=viol <= 0))
    out = dict(source=str(src), n=len(rows), rows=rows,
               first_div_sublayer=Counter(r["first_divergence"][0] if r["first_divergence"]
                                          else "none" for r in rows),
               inside_box=sum(r["coo_inside_decode_box"] for r in rows))
    dst = src.with_name(src.stem + "_attrib.json")
    dst.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, default=str))
    print("PROOF_RESULT: INCONCLUSIVE measurement: %d COO-wrong positions; first divergence "
          "%s; %d/%d still inside the decode box" % (len(rows), dict(out["first_div_sublayer"]),
                                                     out["inside_box"], len(rows)))
    sys.exit(1)


if __name__ == "__main__":
    main()
