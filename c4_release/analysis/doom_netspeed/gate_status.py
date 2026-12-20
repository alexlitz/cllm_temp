#!/usr/bin/env python3
"""round-4 queue gates: verdict counts and every non-PROVEN job (prefix w8ns4).  *[draft -- AI-written, pending review]*
    gate_status.py [PREFIX]"""
import glob
import json
import os
import sys

pre = sys.argv[1] if len(sys.argv) > 1 else "w8ns4"
q = os.path.expanduser("~/c4_runs/proof_queue")
done = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{q}/done/{pre}*.json")}
pend = [os.path.basename(f)[:-5] for f in glob.glob(f"{q}/pending/{pre}*.json")]
run = [os.path.basename(f)[:-5] for f in glob.glob(f"{q}/running/{pre}*.json")]
cnt = {}
for j in done.values():
    cnt[j.get("verdict")] = cnt.get(j.get("verdict"), 0) + 1
print(f"done {len(done)} {cnt}; running {run}; pending {len(pend)}")
for k, j in sorted(done.items()):
    if j.get("verdict") != "PROVEN":
        print("  NOT PROVEN:", k, j.get("verdict"), j.get("log"))
