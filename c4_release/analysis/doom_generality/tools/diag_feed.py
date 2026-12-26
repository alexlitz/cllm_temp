#!/usr/bin/env python3
"""Diagnostic wrapper (no harness change): run `python -m c4_min.minparam_frames.e1m1_faithful gpu ...` with every
evaluator feed logged -- the chunk's rows, records, whether the runner is in safe mode, whether the token context is
set, the positions' kind -- to see which chunk takes the dense path.  *[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/diag_feed.py <the e1m1_faithful gpu arguments...>
"""
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import c4_min.minparam_frames.gpu_frames11 as G11  # noqa: E402
import c4_min.minparam_frames.gpu_frames12 as G12  # noqa: E402
import c4_min.minparam_frames.gpu_frames13 as G13  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"DIAG {time.time() - T0:8.3f}s {msg}", flush=True)


def wrap(cls, name):
    orig = getattr(cls, name)

    def w(self, toks=None, positions=None, *a, **k):
        n = None if toks is None else len(toks)
        pk = type(positions).__name__ if positions is not None else None
        log(f"{name} rows={n} pos={pk} safe={getattr(self, '_safe', None)} ctx={'set' if getattr(self, '_ctx', None) is not None else 'None'} "
            f"v11on={getattr(self, '_v11on', None)} rec_args={'y' if getattr(self, '_rec_args', None) is not None else 'n'} "
            f"next_pos={getattr(self, 'next_pos', None)}")
        try:
            return orig(self, toks, positions, *a, **k) if toks is not None else orig(self, None, positions, *a, **k)
        except Exception as e:  # noqa: BLE001
            log(f"{name} RAISED {type(e).__name__}: {str(e)[:160]}")
            raise
    setattr(cls, name, w)


for c, n in ((G11.V11Runner, "feed_chunk"), (G11.V11Runner, "feed_records"), (G12.V12Runner, "feed_records_merged"),
             (G12.V12Runner, "feed_records_merged_lazy"), (G13.V13Runner, "resolve13")):
    if hasattr(c, n):
        wrap(c, n)
# V11Runner._feed: the three-way choice
_orig_feed = G11.V11Runner._feed


def _feed(self, toks=None, positions=None, record=False):
    why = ("safe" if getattr(self, "_safe", False) else "not_v11" if not getattr(self, "_v11on", False) else
           "positions" if positions is not None else "no_ctx" if getattr(self, "_ctx", None) is None else "v11")
    if why != "v11":
        log(f"_feed -> DENSE path ({why}); rows={None if toks is None else len(toks)}")
    return _orig_feed(self, toks, positions, record)


G11.V11Runner._feed = _feed

if __name__ == "__main__":
    sys.argv = ["c4_min.minparam_frames.e1m1_faithful"] + sys.argv[1:]
    runpy.run_module("c4_min.minparam_frames.e1m1_faithful", run_name="__main__")
