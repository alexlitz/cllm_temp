#!/usr/bin/env python3
"""Speed and identity of the drafter process alone (round 8): from a reference checkpoint, every slot released at once.
--impl native: round 6's DraftProc with NS_DRAFT_NATIVE=1; --impl fast: fastdraft.FastDraftProc (tokens or records).
Reports tokens/s, VM steps/s, ns per step, and the sha256 of the chunk inputs and boundaries (must be equal across
implementations; records are expanded on the host for the hash only, outside the timed loop when --no-hash is not
given the hash time is reported separately).  *[draft -- AI-written, pending review]*
    draft_speed8.py --ckpt refck/frame00_read.pkl --img IMG --tokens 1270000000 --impl fast --mode records"""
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
    ap.add_argument("--compact", type=int, default=1)
    ap.add_argument("--planar", default="word")
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--tokens", type=int, default=1_270_000_000)
    ap.add_argument("--impl", default="fast", choices=["fast", "native"])
    ap.add_argument("--mode", default="tokens", choices=["tokens", "records"])
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ["NS_DRAFT_PIN"] = "0"
    os.environ["NS_DRAFT_NATIVE"] = "1"
    from c4_min.minparam_frames import e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef, FastStream
    prog = EF.load_program(a.img, None, bool(a.compact))
    keys, planar = "script", (a.planar if a.planar not in ("0", "") else False)
    fr = FastRef(prog, EF.make_tool(keys, planar, EF.E.read_wad()))
    fr.load(pickle.load(open(a.ckpt, "rb"))["ref"])
    while True:
        f, ev = fr.step()
        if ev is None:
            break
    stream = FastStream(fr)
    ops = np.asarray([c.op for c in prog["code"]], np.int64)
    cfg = dict(n=0, prev=int(f[-1]), ptail=[int(x) for x in f][-2 * 35:], chunk=a.chunk, stop_at=None, cross=True,
               ops=ops, max_merge=4096, max_cross=64, tamper=None)
    t0 = time.time()
    if a.impl == "fast":
        from c4_min.minparam_frames.fastdraft import FastDraftProc, expand_host
        dp = FastDraftProc(stream, cfg, a.slots, (keys, planar), mode=a.mode)
    else:
        from c4_min.minparam_frames.draft_proc import DraftProc
        dp = DraftProc(stream, cfg, a.slots, (keys, planar))
    t_ready = time.time()
    h = hashlib.sha256()
    hb = hashlib.sha256()
    tot, nch, t_first, hash_s = 0, 0, None, 0.0
    while tot < a.tokens:
        it = dp.get()
        if it is None:
            break
        if t_first is None:
            t_first = time.time()
        th = time.time()
        if a.impl == "fast" and a.mode == "records":
            n, t, recs, info, ev, dreqs, k = it
            if not a.no_hash:
                toks = expand_host(recs)
                h.update(np.concatenate([[info["prev"]], toks[:t]]).astype(np.uint16).tobytes())
        else:
            n, t, exp, inp, ev, dreqs, k = it
            if not a.no_hash:
                h.update(np.asarray(inp).tobytes())
        hb.update(json.dumps([int(n), int(t), [int(s) for s, _ in dreqs]]).encode())
        hash_s += time.time() - th
        assert n == tot, (n, tot)
        tot += t + 1
        nch += 1
        dp.release(k)
    t1 = time.time()
    st = dp.stats() if hasattr(dp, "stats") else None
    dp.close()
    wall = t1 - t_first
    steps = tot / 35
    r = dict(impl=a.impl, mode=a.mode if a.impl == "fast" else "tokens", tokens=tot, steps=int(steps), chunks=nch,
             wall_s=round(wall, 3), consumer_hash_s=round(hash_s, 3), startup_s=round(t_ready - t0, 2),
             first_item_s=round(t_first - t_ready, 3), tok_s=round(tot / max(wall, 1e-9)),
             steps_s=round(steps / max(wall, 1e-9)), ns_per_step=round(wall / steps * 1e9, 3),
             inputs_sha256=None if a.no_hash else h.hexdigest(), bounds_sha256=hb.hexdigest(),
             env={k: v for k, v in os.environ.items() if k.startswith("NS_FD")}, stats=st)
    print(json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
