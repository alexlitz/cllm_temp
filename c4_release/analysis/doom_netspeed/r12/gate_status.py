"""(round 12) the queue's records of this round's jobs: id, verdict, wall, the PROOF_RESULT line (verbatim).
*[draft -- AI-written, pending review]*
    gate_status.py [PREFIX=w13ns14] [--full]"""
import glob
import json
import os
import sys

pre = next((x for x in sys.argv[1:] if not x.startswith("--")), "w13ns14")
full = "--full" in sys.argv
q = os.path.expanduser("~/c4_runs/proof_queue")
done = {}
for f in sorted(glob.glob(f"{q}/done/{pre}-*.json")):
    d = json.load(open(f))
    done[d["id"]] = d
pend = [os.path.basename(f)[:-5] for f in sorted(glob.glob(f"{q}/pending/{pre}-*.json"))]
run = [os.path.basename(f)[:-5] for f in sorted(glob.glob(f"{q}/running/{pre}-*.json"))]
for k, d in done.items():
    det = d.get("detail") or ""
    print(f"{k} | {d['verdict']} | {d['wall_s']} s | {det if full else det[:260]}")
print(f"done {len(done)} ({sum(1 for d in done.values() if d['verdict'] == 'PROVEN')} PROVEN), running {run}, pending {len(pend)}")
