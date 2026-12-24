"""(round 14) the verbatim control lines of the new float32-part controls and the verdict lines, from the queue logs of the two
controls jobs, as a block for docs/FRAMES_DOOM_FAITHFUL.md §3.29.  *[draft — AI-written, pending review]*
    verbatim14.py LOGDIR > block.txt      (LOGDIR = ~/c4_runs/proof_queue/logs)"""
import sys
from pathlib import Path

for dev in ("cuda0", "cuda1"):
    f = Path(sys.argv[1]) / f"w14nsm-controls-mixed-{dev}.log"
    lines = f.read_text().splitlines()
    print(f"# {f.name}")
    n = 0
    for ln in lines:
        if ln.startswith("control ") and ("fp32_" in ln):
            print(ln)
            n += 1
    print(f"# ({n} float32-part control lines)")
    for ln in lines:
        if ln.startswith("PROOF_RESULT"):
            print(ln)
    print()
