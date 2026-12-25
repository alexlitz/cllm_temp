#!/usr/bin/env python3
"""net_gate.py IMG NAME FRAMES [--sha HEX] [--dev cuda:0] [--past N]
A proof-queue TEST job: one machine life of a session-length image through the fp32 frame network (net.sh run),
then the verdict from the run's own result: the network accepted every token (exact, no first_bad), the run
reached FRAMES frames, every frame's sha256 equals the reference list's (the ported soak's frame list), the
image is the stated one, and the life went past frame N (default 2,491: where e8d9b910's life ends).
*[draft -- AI-written, pending review]*"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("img")
ap.add_argument("name")
ap.add_argument("frames", type=int)
ap.add_argument("--sha", default="")
ap.add_argument("--dev", default="cuda:0")
ap.add_argument("--past", type=int, default=2491)
a = ap.parse_args()
sha = hashlib.sha256(Path(a.img).read_bytes()).hexdigest()
if a.sha and not sha.startswith(a.sha):
    print(f"PROOF_RESULT: INCONCLUSIVE image {sha[:16]} is not {a.sha}")
    sys.exit(1)
env = dict(os.environ, DEV=a.dev)
rp = HERE / "results" / f"net_{a.name}_{a.frames}.json"
if rp.exists():          # (wave 16 integration) a result of an earlier run under this name (the committed ones are in a frozen
    rp.unlink()          # copy) must not stand in for this run's: a run that wrote nothing would be judged by the old file
p = subprocess.run(["bash", str(HERE / "net.sh"), "run", a.img, a.name, str(a.frames)], env=env)
rp = HERE / "results" / f"net_{a.name}_{a.frames}.json"
if not rp.exists():
    print(f"PROOF_RESULT: INCONCLUSIVE no result (net.sh rc {p.returncode})")
    sys.exit(1)
r = json.loads(rp.read_text())
ok = (r.get("exact") is True and r.get("first_bad") is None and r.get("bad") is None and r.get("frames") == a.frames
      and r.get("frames_equal") == a.frames and r.get("image_sha256") == sha and a.frames > a.past)
msg = (f"image {sha[:8]} frames 1-{r.get('frames')} in one life from the frame-0 seed on {a.dev}: exact {r.get('exact')}, "
       f"{r.get('frames_equal')} frames == reference, {r.get('tokens')} tokens checked, input rows at the end "
       f"{r.get('n_input_total')} of 2097151, stream {str(r.get('stream_sha256'))[:16]}")
print("PROOF_RESULT: " + ("PROVEN " if ok else "REFUTED ") + msg)
sys.exit(0 if ok else 1)
