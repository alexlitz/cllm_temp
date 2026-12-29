#!/usr/bin/env python3
"""gate_status.py TAG [EXPECTED=43] -- the queue's verdicts for the jobs w16int<TAG>-*.  Exit code 0: all PROVEN; 2: still running; 1: anything else."""
import collections, json, sys
from pathlib import Path
Q, pre, n = Path.home()/"c4_runs/proof_queue", f"w16int{sys.argv[1]}-", int(sys.argv[2]) if len(sys.argv) > 2 else 43
wait = [p.stem for d in ("running", "pending") for p in sorted((Q/d).glob(pre+"*.json"))]
done = [json.loads(p.read_text()) for p in sorted((Q/"done").glob(pre+"*.json"))]
print(dict(collections.Counter(j.get("verdict") for j in done)), "waiting or running:", len(wait), *wait[:3])
for j in done:
    if j.get("verdict") != "PROVEN":
        print(j["id"], j.get("verdict"), str(j.get("detail"))[:300], j.get("log"))
ok = len(done) == n and all(j.get("verdict") == "PROVEN" for j in done)
print(f"ALL {n} PROVEN" if ok and not wait else "NOT FINISHED" if wait else f"NOT ACCEPTED: {len(done)} of {n} jobs have a verdict")
sys.exit(0 if ok and not wait else 2 if wait else 1)
