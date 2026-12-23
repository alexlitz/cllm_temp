#!/usr/bin/env python3
"""wave 14 (open cells): queue the L5a (mechanism form) runs on the frame networks (l5a_frames.py).
*[draft -- AI-written, pending review]*

    python3 analysis/wave14_open_cells/submit_l5a.py fp32:cnt5 fp64:sum mixed-plan:addsi fp32:pshli:tamper
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
PY = os.path.expanduser("~/.pyenv/versions/3.12.6/bin/python3")
TO = dict(pshli=900, addsi=1200, cnt2=1800, cnt3=1800, cnt5=3600, sum=14400)
for spec in sys.argv[1:]:
    p = spec.split(":")
    kind, target, tamper = p[0], p[1], len(p) > 2
    name = f"l5a_{kind}_{target}" + ("_tamper" if tamper else "")
    j = {
        "id": f"w14oc-l5a-{kind}-{target}" + ("-tamper-ctl" if tamper else ""),
        "target": f"{kind} frame network, unbounded build with eviction",
        "claim": (f"TEST L5a (self-simulation, mechanism form at the token interface, depth 1) on the {kind} frame "
                  f"network: (1) the real network's plain greedy stream for target {target} == reference; (2) the "
                  "own-step emulator program (ownstep_emulator.py, all opcode bodies) run ON the network (unbounded "
                  "build, eviction, CPU chunked causal verify): every emitted token is the network's argmax and == the "
                  "emulator's reference trace, HALT; (3) the emulator's output context decoded from the MST rows the "
                  "network emitted == the target's prompt + the real network's own stream, token for token"
                  + ("; NEGATIVE CONTROL: one IMM of the emulator as run is changed -- expected verdict REFUTED"
                     if tamper else "")),
        "method": "TEST", "domain": "the whole token stream of both runs", "cwd": REPO,
        "cmd": f"{PY} analysis/wave14_open_cells/l5a_frames.py --kind {kind} --target {target} "
               f"--out analysis/wave14_open_cells/results/{name}.json" + (" --tamper 20000" if tamper else ""),
        "threads": 2, "timeout_s": TO[target], "mem_gb": 5.0, "author": "wave14-open-cells-gpu",
    }
    tmp = os.path.join(Q, f".{j['id']}.tmp")
    with open(tmp, "w") as fh:
        json.dump(j, fh, indent=1)
    os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print("queued", j["id"])
