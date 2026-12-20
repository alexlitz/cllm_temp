#!/usr/bin/env python3
"""Speed of the drafter process alone (round 6): DraftProc from a reference checkpoint, every slot released at
once, tokens/s and the sha256 of the drafted stream (chunk inputs) -- python path vs NS_DRAFT_NATIVE=1 must give
the same hash and the same chunk boundaries.  *[draft -- AI-written, pending review]*
    draft_speed6.py --ckpt refck/frame00_read.pkl --img IMG --tokens 1300000000 [--native]"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--tokens", type=int, default=1_300_000_000)
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ["NS_DRAFT_PIN"] = "0"
    os.environ["NS_DRAFT_NATIVE"] = "1" if a.native else "0"
    from c4_min.minparam_frames import codec as C, doom_frames as D, e1m1_faithful as EF
    from c4_min.minparam_frames.draft_proc import DraftProc
    from c4_min.minparam_frames.frref import FastRef, FastStream
    prog = EF.load_program(a.img, None, True)
    keys, planar = "script", "word"
    fr = FastRef(prog, EF.make_tool(keys, planar, EF.E.read_wad()))
    stc = pickle.load(open(a.ckpt, "rb"))
    fr.load(stc["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    stream = FastStream(fr)
    ops = np.asarray([c.op for c in prog["code"]], np.int64)
    cfg = dict(n=0, prev=int(f[-1]), ptail=[int(x) for x in f][-2 * 35:], chunk=a.chunk, stop_at=None, cross=True,
               ops=ops, max_merge=4096, max_cross=64, tamper=None)
    t0 = time.time()
    dp = DraftProc(stream, cfg, 8, (keys, planar))
    h = hashlib.sha256()
    hb = hashlib.sha256()
    tot, nch, t_first = 0, 0, None
    while tot < a.tokens:
        it = dp.get()
        if it is None:
            break
        n, t, exp, inp, ev, dreqs, k = it
        if t_first is None:
            t_first = time.time()
        assert n == tot, (n, tot)
        h.update(np.asarray(inp).tobytes())
        hb.update(json.dumps([int(n), int(t), [int(s) for s, _ in dreqs]]).encode())
        tot += t + 1
        nch += 1
        dp.release(k)
    t1 = time.time()
    dp.close()
    r = dict(native=a.native, tokens=tot, chunks=nch, wall_s=round(t1 - t_first, 3), startup_s=round(t_first - t0, 2),
             tok_s=round(tot / max(t1 - t_first, 1e-9)), inputs_sha256=h.hexdigest(), bounds_sha256=hb.hexdigest())
    print(json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
