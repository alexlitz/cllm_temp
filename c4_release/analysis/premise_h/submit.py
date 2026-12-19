"""Submit the premise-(H) queue jobs (docs/LLMVM_MIXED.md section 5.10)."""
import json
import os
from pathlib import Path

cwd = str(Path(__file__).resolve().parents[2])
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
PY = "/home/alexlitz/.pyenv/versions/3.12.6/bin/python3"
AUTHOR = "premise-h agent (branch proof/mixed-premise-h)"
builds = {"doom": "1b63ba67", "moe": "d9005919", "neural-unb": "08271248", "neural-unb-signed": "e9fdcdd8",
          "iw-neural": "610c8e98", "iw-tool": "9583209d"}
jobs = []
for b, fp in builds.items():
    jobs.append(dict(
        id=f"ph-mixed-{b}-{fp}", target=f"llmvm-mixed frame network {fp} ({b}) under its dtype plan",
        claim=(f"premise (H) on {fp}: on every row, under the dense, fast and routed evaluations, every residual lane "
               f"after every sublayer and every fp32 read is below float32 max / 4. Lemmas L_RV/L_QV (the DIV/MOD "
               f"island's corrected remainder/quotient lanes are integers in [0, 2^32] on every row, every 32-bit "
               f"operand pair) proven by (a) slice structure (reads only the 8 operand bytes, which the analysis "
               f"bounds to integers in [0,255] on every row), (b) check_recip --kind mixed, (c) plan float exactness "
               f"at MOD/DIV (check_alu.check_op_exactness), (d) Z3 per operand-sign case; then the plan-aware, "
               f"skip-aware interval analysis with the lemmas. Negative controls: perturbed div_r refuted, "
               f"weakened / no lemma fails the bound. Inherits check_finite's head one-hot premise (heads records)."),
        method="Z3", domain="every row; all 32-bit operand pairs (all four sign cases on signed builds); all opcodes",
        cwd=cwd,
        cmd=f"{PY} c4_min/minparam_frames/proofs/check_premise_h.py --build {b} --negative --timeout 1800 "
            f"--out analysis/premise_h/{b}.json",
        threads=2, timeout_s=3600, mem_gb=3, author=AUTHOR))
jobs.append(dict(
    id="w8mx-moe-check-plan-h", target="llmvm-mixed MoE variant d9005919 (moe_spec of 1b63ba67)",
    claim=("EXH+Z3: check_moe --kind mixed-plan with premise (H) DISCHARGED in the same run: S same cells as "
           "1b63ba67; G router top-1 == family(op) for every opcode + none x 16 MoE layers; R every skipped step cell "
           "dead at its opcode; P1 skipped fp32 zero-at cells exactly 0 in float32; P2 skip-aware plan intervals with "
           "lemmas L_RV/L_QV (proven in this run): every residual lane and every fp32 read below float32 max / 4 on "
           "every row (dense, fast, routed). Unconditional replacement of w8mx-moe-check-plan."),
    method="EXH", domain="all opcodes + none, all MoE layers, every row, all 32-bit operand pairs",
    cwd=cwd,
    cmd=f"{PY} c4_min/minparam_frames/proofs/check_moe.py --kind mixed-plan --premise-h "
        f"--out analysis/premise_h/check_moe_mixedplan_h.json",
    threads=2, timeout_s=3600, mem_gb=3, author=AUTHOR))
for j in jobs:
    p = os.path.join(Q, j["id"] + ".json")
    with open(p + ".tmp", "w") as f:
        f.write(json.dumps(j, indent=1))
    os.rename(p + ".tmp", p)
    print(j["id"])
