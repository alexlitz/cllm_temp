#!/usr/bin/env python3
"""wave 14 (open cells): queue the ISA self-emulation depth 2 / 3 runs on the unbounded frame builds
(selfemu_unbounded.py).   *[draft -- AI-written, pending review]*

    python3 analysis/wave14_open_cells/submit_isa.py fp32:3 mixed-plan:2 mixed-plan:3 fp64:3 fp32:2:tamper
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CK = os.path.expanduser("~/c4_runs/wave14_open_cells")
PY = os.path.expanduser("~/.pyenv/versions/3.12.6/bin/python3")
for spec in sys.argv[1:]:
    p = spec.split(":")
    kind, depth, tamper = p[0], int(p[1]), len(p) > 2
    name = f"isa{depth}_{kind}_unbounded" + ("_tamper" if tamper else "")
    j = {
        "id": f"w14oc-isa-depth{depth}-{kind}-unbounded" + ("-tamper-ctl" if tamper else ""),
        "target": f"{kind} frame network, unbounded build with eviction",
        "claim": (f"TEST ISA self-emulation depth {depth} (sum guest; the frame network runs "
                  f"{'E2 = the C interpreter of E1 = the C interpreter of the guest' if depth == 3 else 'E1 = the C interpreter of the guest'}"
                  f") on the {kind} UNBOUNDED frame build with KV eviction, CPU chunked causal verify: every emitted "
                  "token is the network's argmax and == the reference trace's token, HALT reached, exit == the guest's (15)"
                  + ("; NEGATIVE CONTROL: one draft+reference byte token flipped at index >= 300000 -- expected verdict "
                     "REFUTED at that index (the network emits the true token)" if tamper else "")),
        "method": "TEST", "domain": "the whole token stream of the run, from the prompt to HALT", "cwd": REPO,
        "cmd": f"{PY} analysis/wave14_open_cells/selfemu_unbounded.py --kind {kind} --depth {depth} "
               f"--out analysis/wave14_open_cells/results/{name}.json --ckpt {CK}/{name}.ckpt.pkl"
               + (" --tamper 300000" if tamper else ""),
        "threads": 2, "timeout_s": 1200 if depth == 2 else 10800, "mem_gb": 4.0, "author": "wave14-open-cells-gpu",
    }
    tmp = os.path.join(Q, f".{j['id']}.tmp")
    with open(tmp, "w") as fh:
        json.dump(j, fh, indent=1)
    os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print("queued", j["id"])
