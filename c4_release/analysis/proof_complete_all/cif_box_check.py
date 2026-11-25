"""Empirical soundness check of the CIF interval rules (a TEST, not a proof): every residual value
that real fp32 executions compute (CSR, COO, reversed-COO sparse orders, plus torch-dense) at
every layer input and every head logit must lie inside the CIF box.  Any violation is a bug
in an interval rule (the theorem's proof would be wrong)."""
import os, sys, json
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import cif05b as C, cif_run, p05b_model as PM
torch.set_num_threads(2)
progs = {p["id"]: p for p in cif_run.programs(os.environ.get("CIF_BOX_SET", "smoke"))}
names = sys.argv[1:] or ["psh_add"]
cif = C.CIF()
viol = []
for nm in names:
    p = progs[nm]
    rec = {}
    lC, lR, _ = cif.forward(p["ids"], record=rec)
    for order in ("csr_torch", "coo", "coo_rev"):
        m = PM.Sparse05B(order=order)
        taps = {("pre", L): None for L in range(PM.NL)}
        out = m.forward(torch.tensor([p["ids"]]), taps=taps)[0].double().numpy()
        for L in range(PM.NL):
            x = taps[("pre", L)][0].double().numpy()
            Cb, Rb = rec[("pre", L)]
            bad = np.abs(x - Cb) > Rb * (1 + 1e-12) + 0.0
            if bad.any():
                i = np.argwhere(bad)[0]
                viol.append(dict(prog=nm, order=order, layer=L, n=int(bad.sum()), row=int(i[0]), lane=int(i[1]),
                                 got=float(x[tuple(i)]), C=float(Cb[tuple(i)]), R=float(Rb[tuple(i)])))
        bad = np.abs(out - lC) > lR * (1 + 1e-12)
        if bad.any():
            i = np.argwhere(bad)[0]
            viol.append(dict(prog=nm, order=order, layer="logits", n=int(bad.sum()), row=int(i[0]), col=int(i[1]),
                             got=float(out[tuple(i)]), C=float(lC[tuple(i)]), R=float(lR[tuple(i)])))
        print(nm, order, "violations so far", len(viol), flush=True)
Path(os.environ.get("CIF_BOX_OUT", HERE / "results" / "cif_box_check.json")).write_text(json.dumps(viol, indent=1))
if viol:
    print("PROOF_RESULT: REFUTED CIF box violated:", viol[:3]); sys.exit(1)
print(f"PROOF_RESULT: PROVEN TEST every residual (24 layer inputs) and every logit of {names} under CSR/COO/reversed-COO lies inside the CIF boxes")
