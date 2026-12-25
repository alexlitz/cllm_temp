#!/usr/bin/env python3
"""`python -m c4_min.minparam_frames.e1m1_faithful gpu|gpu-serve ...` with every verified frame time-stamped
(a wrapper, no harness change): the loop's frame callback is wrapped so that each frame report is also written,
with time.perf_counter() and time.time(), to the file named by FRAMES_TIMING (one JSON line per frame: k, sha256,
tokens, equal, deferred, t, wall, pid).  tools/frame_stats.py turns these lines into the frame-time statistics
of a run.  *[draft -- AI-written, pending review]*

    FRAMES_TIMING=$W/run_frames_w0.jsonl python analysis/doom_generality/tools/timed_run.py gpu-serve --kind fp32 ...
"""
import json
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import c4_min.minparam_frames.fast_verify4 as FV4  # noqa: E402

_orig_run = FV4.PipelinedVerifier3.run
OUT = os.environ.get("FRAMES_TIMING")


def run(self, *a, **k):
    """PipelinedVerifier3.run with the frame callback wrapped (e1m1_faithful.gpu sets V.on_frame just before run)"""
    orig = self.on_frame
    fh = open(OUT, "a") if OUT else None

    def timed(r):
        if fh is not None:
            fh.write(json.dumps(dict(k=r["k"], sha256=r["sha256"], tokens=r.get("tokens"), equal=r.get("equal"),
                                     deferred=bool(r.get("deferred")), t=time.perf_counter(), wall=time.time(),
                                     pid=os.getpid())) + "\n")
            fh.flush()
        if orig is not None:
            orig(r)

    self.on_frame = timed
    try:
        return _orig_run(self, *a, **k)
    finally:
        if fh is not None:
            fh.close()


FV4.PipelinedVerifier3.run = run

if __name__ == "__main__":
    if not OUT:
        print("timed_run: FRAMES_TIMING is not set", file=sys.stderr)
    sys.argv = ["c4_min.minparam_frames.e1m1_faithful"] + sys.argv[1:]
    runpy.run_module("c4_min.minparam_frames.e1m1_faithful", run_name="__main__")
