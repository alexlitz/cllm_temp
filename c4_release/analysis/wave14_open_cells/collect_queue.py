#!/usr/bin/env python3
"""wave 14 (open cells): copy this task's queue verdicts (ISA depth, L5a, package combat_7) into
results/queue_verdicts.json.   *[draft -- AI-written, pending review]*"""
import glob
import json
import os

Q = os.path.expanduser("~/c4_runs/proof_queue/done")
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(Q + "/w14oc-isa-*.json") + glob.glob(Q + "/w14oc-l5a-*.json")
                + glob.glob(Q + "/w14oc-faithful-combat7-*.json")):
    j = json.load(open(f))
    rows.append({k: j.get(k) for k in ("id", "claim", "method", "cmd", "threads", "timeout_s", "verdict", "detail",
                                        "exit", "wall_s", "finished")})
    print(j["id"], j.get("verdict"), j.get("wall_s"))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(rows, open(os.path.join(HERE, "results", "queue_verdicts.json"), "w"), indent=1)
