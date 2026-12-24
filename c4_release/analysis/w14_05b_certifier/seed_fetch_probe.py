"""Why the two-instruction programs do not certify on the v5i line: the L2 fetch heads on the seed-frame rows.
  python seed_fetch_probe.py NPZ RDO_TAG OUT.json
For synthetic programs (IMM 5; HALT; then k instructions that are never executed) the whole-stream certifier is
run and, per program: the rows whose box radius exceeds 1e-2 at the input of layer 3 (i.e. after the L2 fetch),
and the number of uncertified positions.  Diagnostic (not a proof)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rebuild_05b_v5_mul"))
import cif_v5_run as R  # noqa

npz = str(Path(sys.argv[1]).expanduser().resolve())
os.environ["LLMVM_05B_NPZ"] = npz
meta, rec, nvm = R.setup_weights(npz)
import p05b_model as PM  # noqa
import cif05b as C  # noqa
from c4_min import fast_qwen05b as FQ, validate_autonomous_longrun as LRV, autonomous_qwen05b_v5_fixes as FX5, isa  # noqa

A, V = FQ.load_A()
fr = rec.get("fetch_readout") or {}
rg = (int(fr.get("layer", 1)), int(fr.get("kv_group", 0)))
cif = C.CIF()
out = []
c88 = {p["id"]: p for p in R.programs("corpus88", A, V)}
print("corpus88 1012 code:", c88["1012"]["code"], flush=True)
cases = [("corpus88:1012", c88["1012"]["code"])]
cases += [(f"imm_halt_pad{k}", isa.assemble([("IMM", 5), ("HALT", 0)] + [("IMM", 7)] * k)) for k in range(0, 4)]
cases += [("imm_psh_imm_add_halt", isa.assemble([("IMM", 5), ("PSH", 0), ("IMM", 7), ("ADD", 0), ("HALT", 0)]))]
for name, code in cases:
    trace = A.ref_steps(code, max_steps=1000)
    prompt = FX5.build_prompt(A, code, anchor_base=FX5.anchor_base_for(rec))
    expected = LRV.expected_tokens(A, trace, True)
    vis, _ = R.visibility(prompt, code, expected, A, rg)
    C.VIS = vis
    C.RDO, _ = R.rdo_specs(npz, rec, f"queue:{sys.argv[2]}", 0, prompt[1:33])
    ids = list(prompt) + list(expected)
    recd = {}
    lC, lR, stats = cif.forward(ids, record=recd)
    npr = len(prompt)
    tgt = np.array([PM.to_reduced(t) for t in ids[npr:]])
    rows = np.arange(npr - 1, len(ids) - 1)
    lo = lC[rows, tgt] - lR[rows, tgt]
    up = lC[rows] + lR[rows]
    up[np.arange(len(rows)), tgt] = -np.inf
    nbad = int((~(lo - up.max(1) > 0)).sum())
    R3 = recd[("pre", 3)][1].max(1)
    big = np.nonzero(R3 > 1e-2)[0]
    row = dict(name=name, n_instr=len(code), prompt=npr, tokens=len(ids), positions=len(rows), n_bad=nbad,
               rows_radius_gt_1e2_after_L2=big.tolist(), seed_frame=[npr - 36, npr - 1], attn2=stats.get("attn2"))
    out.append(row)
    print(json.dumps(row, default=float), flush=True)
Path(sys.argv[3]).write_text(json.dumps(dict(weights=PM.SHA, rows=out), indent=1, default=float))
