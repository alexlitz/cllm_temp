#!/usr/bin/env python3
"""wave 14 (open cells): queue the faithful-image combat_7 run on the fp32 / mixed runtime packages (R columns),
the same tool and reference as w8rt-faithful-combat7-fp64, frames 0..N-1.   *[draft -- AI-written, pending review]*

    python3 analysis/wave14_open_cells/submit_combat7.py [--frames 101] [fp32 mixed]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
Q = os.path.expanduser("~/c4_runs/proof_queue/pending")
CK = os.path.expanduser("~/c4_runs/wave14_open_cells")

ap = argparse.ArgumentParser()
ap.add_argument("machines", nargs="*", default=["mixed", "fp32"])
ap.add_argument("--frames", type=int, default=101)
ap.add_argument("--tag", default="")
a = ap.parse_args()
TO = {"mixed": 64800, "fp32": 93600}
for m in a.machines:
    j = {
        "id": f"w14oc-faithful-combat7-{m}{a.tag}",
        "target": "runtime packages (wave14 open cells)",
        "claim": f"TEST faithful E1M1 image b0737433, combat_7 key trace, on the llmvm-{m} runtime package under its "
                 "own sound verifier from boot (resumable): every drafted step accepted, every verified frame == "
                 "analysis/frames_doom_faithful/reference_combat7_201.json (refvm/frref reference; equals native "
                 f"except UB-only frame 74, 1 pixel); frames 0..{a.frames - 1}",
        "method": "TEST", "domain": f"boot to draft frame {a.frames}", "cwd": REPO,
        "cmd": f"python3 analysis/runtime_w8/faithful_doom.py {m} --keys combat_7 --ref "
               f"analysis/frames_doom_faithful/reference_combat7_201.json --frames {a.frames} --min-frames {a.frames} "
               f"--workers 3 --ckpt-dir {CK}/ck_combat7_{m}",
        "threads": 4, "timeout_s": TO[m], "mem_gb": 6.0, "author": "wave14-open-cells-gpu",
    }
    tmp = os.path.join(Q, f".{j['id']}.tmp")
    with open(tmp, "w") as fh:
        json.dump(j, fh, indent=1)
    os.rename(tmp, os.path.join(Q, j["id"] + ".json"))
    print("queued", j["id"])
