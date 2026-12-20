#!/usr/bin/env python3
"""Speed of the reference draft alone (the verify loop's drafter work per chunk, no GPU): FastStream tokens
from a seeded checkpoint, then the drafter's per-chunk array passes.  *[draft -- AI-written, pending review]*
    draft_speed.py --seed DIR --img IMG --chunk 8400000 --chunks 20 [--wordhex]"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--wordhex", action="store_true")
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef, FastStream
    prog = EF.load_program(a.img, None, True)
    fr = FastRef(prog, EF.make_tool("script", "word" if a.wordhex else True, EF.E.read_wad()))
    s = FastStream(fr)
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    s.load(st["stream"])
    n = st["S"]["n_em"]
    stopn = np.zeros(1 << 16, bool)
    stopn[[C.L_HALT, C.L_TOOL]] = True
    t_gen = t_pass = 0.0
    tot = 0
    for _ in range(a.chunks):
        t0 = time.time()
        full = np.array(s(n, a.chunk), np.uint16)
        t1 = time.time()
        m = len(full) - 1
        st_ = np.nonzero(stopn[full[:m]])[0]
        t = m if not len(st_) else int(st_[0])
        inp = np.empty(t + 1, np.uint16)
        inp[1:] = full[:t]
        s.drop(n)
        t2 = time.time()
        t_gen += t1 - t0
        t_pass += t2 - t1
        n += t + 1
        tot += t + 1
    print(dict(tokens=tot, gen_s=round(t_gen, 3), pass_s=round(t_pass, 3),
               tok_s_gen=round(tot / t_gen), tok_s_all=round(tot / (t_gen + t_pass))))


if __name__ == "__main__":
    main()
