#!/usr/bin/env python3
"""Native frame reference (frref.c through FastRef) of a program image with the Doom host rule, as
e1m1_faithful.reference() runs it, and the reference stdout written out for the native (gcc) comparison.
*[draft -- AI-written, pending review]*

    python analysis/doom_generality/tools/vm_ref.py --img IMG.c4img --keys K.bin --frames N --out X.json \
        [--stdout X.txt] [--ckpt-dir D] [--ckpt-frames 0,10] [--compact] [--wordhex]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from c4_min.minparam_frames import doom_e1m1 as E  # noqa: E402
from c4_min.minparam_frames import e1m1_faithful as EF  # noqa: E402
from c4_min.minparam_frames.frref import FastRef  # noqa: E402

F = 35


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stdout", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--ckpt-frames", default="0")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--wordhex", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    prog = E.load_program(Path(a.img), expect_sha=None, compact=a.compact)
    tool = E.E1M1Tool(E.read_wad(), script=EF.load_keys(a.keys))
    tool.planar = "word" if a.wordhex else False
    fr = FastRef(prog, tool)
    out_buf = np.empty(F * (1 << 20) + 1, np.uint16)
    rec, n_req = [], 0
    ck = {int(x) for x in a.ckpt_frames.split(",") if x}
    if a.ckpt_dir:
        Path(a.ckpt_dir).mkdir(parents=True, exist_ok=True)
    nf = 0
    while len(tool.frames) < a.frames:
        _, evs, halted = fr.run(1 << 20, out_buf)
        if halted:
            break
        n_req += len(evs)
        while nf < len(tool.frames):
            rec.append(dict(frame=nf, sha256=tool.frames[nf], detected_at_step=fr.steps, n_input=fr.n_input))
            if nf in ck and a.ckpt_dir:
                EF.save_state(Path(a.ckpt_dir) / f"frame{nf:02d}_read.pkl", fr.state(),
                              dict(label=f"frame {nf} (at the fd-0 read that detected it)", frame=nf,
                                   image_sha256=prog["image"]["sha256"], compact=a.compact,
                                   planar=tool.planar, keys=str(a.keys),
                                   translation_sha256=prog["translation_sha256"]))
            nf += 1
    per = [dict(frame=r["frame"], steps=r["detected_at_step"] - p["detected_at_step"]) for p, r in zip(rec, rec[1:])]
    so = bytes(tool.stdout)
    steps = [x["steps"] for x in per]
    res = dict(image=a.img, image_sha256=prog["image"]["sha256"], keys=a.keys, frames=rec, n_frames=len(rec),
               steps_total=fr.steps, requests=n_req, input_rows_total=fr.n_input, halted=fr.halted,
               per_frame=per, steps_per_frame_mean=float(np.mean(steps)) if steps else None,
               steps_per_frame_min=int(min(steps)) if steps else None, steps_per_frame_max=int(max(steps)) if steps else None,
               stdout_bytes=len(so), stdout_sha256=hashlib.sha256(so).hexdigest(), tool_hash_chain=tool.hash_hex,
               wall_s=round(time.time() - t0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.stdout:
        Path(a.stdout).write_bytes(so)
    print(json.dumps({k: v for k, v in res.items() if k not in ("frames", "per_frame")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
