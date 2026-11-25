#!/usr/bin/env python3
"""Write hf_release/c4-vm-minflop-v2/tests/v2_regate_2026_11_24.txt from the proof queue's
done/ verdicts (fp64h-* from fix/fp64-horizon-and-wording, rp-fp64v2-* from release prep).
Pending jobs are listed as pending. Absolute paths are stripped from the detail text."""
import glob
import json
import os
import re
import sys

Q = os.path.expanduser("~/c4_runs/proof_queue")
out = sys.argv[1]
rows = []
for pat in ("fp64h-*.json", "rp-fp64v2-*.json"):
    for f in sorted(glob.glob(f"{Q}/done/{pat}")):
        d = json.load(open(f))
        det = re.sub(r"/home/[^\s,']+/", "", d.get("detail", ""))
        rows.append(f"{d['id']:<36} {d['verdict']:<12} {d.get('finished', ''):<20} {det}")
    for f in sorted(glob.glob(f"{Q}/pending/{pat}") + glob.glob(f"{Q}/running/{pat}")):
        d = json.load(open(f))
        rows.append(f"{d['id']:<36} {'PENDING':<12} {'':<20} {d['claim'][:160]}")
hdr = ("llmvm-fp64 version 2 (c4-vm-minflop-v2): proof/test queue verdicts, collected "
       "2026-11-25.\nTEST jobs report PROVEN for pass. 'rp-fp64v2-tests' / '-example' ran "
       "this package from a clean copy with no research-repo imports; its example.py step "
       "first failed through a harness bug (fixed; re-run as -example).\n"
       "id                                   verdict      finished             detail\n")
open(out, "w").write(hdr + "\n".join(rows) + "\n")
print(len(rows), "rows")
