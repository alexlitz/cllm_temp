#!/usr/bin/env python3
"""NS_FAST_SEED (round 5) == the Python seeding: for every given reference checkpoint, the memory word list
(memory_words_np vs memory_words) and the seed token array (seed_tokens_np vs the frame_ids loop) are equal,
element for element, at the seeding step e1m1_faithful.gpu uses.  *[draft -- AI-written, pending review]*
    seed_check.py --img IMG [--wordhex] [--keys script] CKPT...      (CPU only)"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--wordhex", action="store_true")
    ap.add_argument("--keys", default="script")
    ap.add_argument("--no-compact", action="store_true")
    ap.add_argument("--no-planar", action="store_true")
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    from c4_min.minparam_frames import doom_frames as D, e1m1_faithful as EF
    from c4_min.minparam_frames.e1m1_lanes import frame_ids, memory_words, memory_words_np, seed_tokens_np
    from c4_min.minparam_frames.frref import FastRef
    prog = EF.load_program(a.img, None, not a.no_compact)
    ok, tot_w = True, 0
    for ck in a.ckpts:
        fr = FastRef(prog, EF.make_tool(a.keys, "word" if a.wordhex else (False if a.no_planar else True), EF.E.read_wad()))
        fr.load(pickle.load(open(ck, "rb"))["ref"])
        while True:
            pc_prev = fr.pc
            f, ev = fr.step()
            if ev is None:
                break
        snap = D.Mem()
        snap.pages = fr.mem.pages
        S = type("S", (), {"mem": snap})()
        t0 = time.time()
        w_py = memory_words(S, prog)
        t1 = time.time()
        w_np = memory_words_np(S, prog)
        t2 = time.time()
        regs = dict(ax=fr.ax, sp=fr.sp, bp=fr.bp, stk=fr.mem.rw(fr.sp))
        toks = []
        for x, wv in w_py:
            toks += frame_ids(0, mrow=(x, wv), **regs)
        t3 = time.time()
        tn = seed_tokens_np(w_np, regs)
        t4 = time.time()
        eq_w = w_py == w_np
        eq_t = len(toks) == len(tn) and np.array_equal(np.asarray(toks, np.int64), tn)
        ok = ok and eq_w and eq_t
        tot_w += len(w_py)
        print(dict(ckpt=ck, words=len(w_py), words_equal=eq_w, tokens=len(toks), tokens_equal=eq_t,
                   py_s=round(t1 - t0 + t3 - t2, 2), np_s=round(t2 - t1 + t4 - t3, 2)), flush=True)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} numpy seeding == Python seeding on {len(a.ckpts)} reference "
          f"checkpoints ({tot_w} memory words): word lists and seed token arrays equal element for element")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
