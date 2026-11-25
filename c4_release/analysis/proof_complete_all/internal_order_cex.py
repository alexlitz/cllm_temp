"""Internal-value counterexample to 'the divide pipeline is exact in every summation order' (v2):
at the DIV row (trace row 110) of the divgate program div_below, layer 3's down-projection output
lane 141 (a sum of paired +-2^-28 * s_i terms) is computed by the stock forward with L3.down_proj
summed sequentially in CSR order and in positive-terms-first order (both legal fp32 executions).
REFUTED (exit 1) iff the two values differ; the emitted tokens are compared too."""
import sys, json, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import order_cex as O, cif_run, p05b_model as PM
torch.set_num_threads(2)
p = [q for q in cif_run.programs("divgate") if q["id"] == "div_below"][0]
row = p["npr"] + 110
vals, toks = {}, {}
for order in ("csr", "posfirst"):
    m = O.SeqModel(order, "L3.down_proj"); cap = {}
    tgt = id(m.layers[3]["down_proj"]); orig = m._apply
    def ap(mm, x, orig=orig, cap=cap):
        y = orig(mm, x)
        if id(mm) == tgt: cap["y"] = y
        return y
    m._apply = ap
    lg = m.forward(torch.tensor([p["ids"]]), keep=list(range(p["npr"] - 1, len(p["ids"]) - 1)))[0]
    vals[order] = float(cap["y"][0, row, 141]); toks[order] = lg.argmax(-1).tolist()
res = dict(weights=PM.SHA, program="div_below", row=row, lane=141, values=vals,
           grid_units={k: v * 2 ** 20 for k, v in vals.items()}, tokens_equal=toks["csr"] == toks["posfirst"])
(HERE / "results" / "internal_order_cex.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res))
if vals["csr"] != vals["posfirst"]:
    print(f"PROOF_RESULT: REFUTED internal exactness on {PM.SHA[:8]}: div_below row {row} L3.down_proj lane 141 = "
          f"{vals['csr']!r} (CSR) vs {vals['posfirst']!r} (positive terms first) = {res['grid_units']['csr']} vs "
          f"{res['grid_units']['posfirst']} units of 2^-20; emitted tokens equal: {res['tokens_equal']}")
    sys.exit(1)
print("PROOF_RESULT: INCONCLUSIVE values equal for these two orders")
sys.exit(2)
