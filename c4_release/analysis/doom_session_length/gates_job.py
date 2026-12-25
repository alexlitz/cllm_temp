#!/usr/bin/env python3
"""gates_job.py IMG NAME SHA8  -- a proof-queue TEST job: the fewer-steps images' four frame gates (run_gates.sh) for a
session-length image on the frame reference; PROVEN iff scripted 26/26 in both translations and walk_7 / combat_7
1,100/1,100 each equal the reference lists.  *[draft -- AI-written, pending review]*"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
img, name, sha8 = sys.argv[1:4]
sha = hashlib.sha256(Path(img).read_bytes()).hexdigest()
if not sha.startswith(sha8):
    print(f"PROOF_RESULT: INCONCLUSIVE image {sha[:16]} is not {sha8}")
    sys.exit(1)
tag = name + "_q"
subprocess.run(["bash", str(HERE / "run_gates.sh"), img, tag], stdout=subprocess.DEVNULL)
ok, parts = True, []
for g, n in (("script26_compact", 26), ("script26_full", 26), ("walk7_1100", 1100), ("combat7_1100", 1100)):
    p = HERE / "results" / f"gate_{tag}_{g}.json"
    if not p.exists():
        print(f"PROOF_RESULT: INCONCLUSIVE no result for {g}")
        sys.exit(1)
    j = json.loads(p.read_text())
    eq = sum(1 for f in j["frames"] if f["equal"])
    ok = ok and j["n_frames"] == n and eq == n and j["program"]["image_sha256"] == sha
    parts.append(f"{g} {eq}/{n}")
print("PROOF_RESULT: " + ("PROVEN " if ok else "REFUTED ") + f"image {sha[:8]}: " + ", ".join(parts))
sys.exit(0 if ok else 1)
