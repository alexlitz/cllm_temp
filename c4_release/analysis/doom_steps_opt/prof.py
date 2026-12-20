#!/usr/bin/env python3
"""Per-instruction step profile of an E1M1 image on the frame reference (frref.c).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

A profiling copy of c4_min/minparam_frames/frref.c (one counter per executed instruction index;
the reference itself is unchanged) runs the image under the given key trace.  Counts are taken
between the fd-0 reads that detect frame `--from` and frame `--to` (so they cover the steps of
frames from+1 .. to).  Output: <out>.npz (per translated-instruction counts) + <out>.json
(per-frame steps, frame hashes).

    python analysis/doom_steps_opt/prof.py --img X.c4img --compact --planar --keys walk_7 \
        --from 1 --to 51 --out ~/c4_runs/steps_opt/prof_lean_walk7
"""
import argparse
import ctypes as ct
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from c4_min.minparam_frames import frref as FR  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402

PROF_SRC = Path.home() / ".cache" / "c4_frref" / "frref_prof_src.c"


def prof_lib():
    t = FR.SRC.read_text()
    t = t.replace("enum { ST_FULL", "uint64_t *frref_prof = 0;\n\nenum { ST_FULL", 1)
    a = "        int op = s->op[i];\n"
    assert t.count(a) == 1
    t = t.replace(a, a + "        if (frref_prof) frref_prof[i]++;\n")
    # (a request instruction is counted when run() stops before it; frref_finish_req executes it)
    PROF_SRC.parent.mkdir(parents=True, exist_ok=True)
    PROF_SRC.write_text(t)
    FR.SRC = PROF_SRC
    FR._LIB = None
    return FR.lib()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--planar", action="store_true")
    ap.add_argument("--wordhex", action="store_true")
    ap.add_argument("--keys", default="walk_7")
    ap.add_argument("--from", dest="f0", type=int, default=1)
    ap.add_argument("--to", dest="f1", type=int, default=51)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.wordhex:
        a.planar = "word"
    L = prof_lib()
    prog = EF.load_program(a.img, None, a.compact)
    tool = EF.make_tool(a.keys, a.planar)
    fr = FR.FastRef(prog, tool)
    n = len(prog["code"])
    counts = np.zeros(n + 8, np.uint64)
    ptr = ct.c_void_p.in_dll(L, "frref_prof")
    out_buf = np.empty(35 * (1 << 20) + 1, np.uint16)
    rec = []
    nf = 0
    t0 = time.time()
    snap = None
    while len(tool.frames) <= a.f1:
        _, _, halted = fr.run(1 << 20, out_buf)
        if halted:
            raise SystemExit("halted")
        while nf < len(tool.frames):
            rec.append(dict(frame=nf, sha256=tool.frames[nf], step=fr.steps))
            if nf == a.f0:
                ptr.value = counts.ctypes.data          # start counting at the read that detected f0
                snap = fr.steps
            if nf == a.f1:
                ptr.value = None
            nf += 1
    ptr.value = None
    # run() stops right after every request, and frames are detected at an fd-0 read request, so
    # counting starts/stops exactly at the detecting reads: counted_steps == steps_f0_f1
    total = int(counts.sum())
    res = dict(img=a.img, keys=a.keys, compact=a.compact, frames=rec, counted_from=a.f0, counted_to=a.f1,
               counted_steps=total, steps_f0_f1=rec[a.f1]["step"] - rec[a.f0]["step"],
               wall_s=round(time.time() - t0, 1), translated=n, n_doom=prog["n_doom"])
    np.savez_compressed(a.out + ".npz", counts=counts[:n])
    Path(a.out + ".json").write_text(json.dumps(res, indent=0))
    print(json.dumps({k: v for k, v in res.items() if k != "frames"}))


if __name__ == "__main__":
    main()
