"""(round 11) the bench token file tokens_{K}x{C}.npy of a seed (bench_chunks.py's generation: the reference stream from
the seed's checkpoint, cut at the first request).  *[draft -- AI-written, pending review]*

    mktoks.py --seed $S/seed_e_fp32 --img IMG --chunks 5 --chunk 8400000
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=Path, required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=8_400_000)
    a = ap.parse_args()
    import numpy as np
    from c4_min.minparam_frames import codec as C, e1m1_faithful as EF
    from c4_min.minparam_frames.frref import FastRef, FastStream
    st = pickle.load(open(a.seed / "ckpt.pkl", "rb"))
    prog = EF.load_program(a.img, None, True)
    fr = FastRef(prog, EF.make_tool("script", "word", EF.E.read_wad()))
    s = FastStream(fr)
    s.load(st["stream"])
    toks = np.asarray(s(st["S"]["n_em"], a.chunks * a.chunk + 1), np.int64)
    stop = np.nonzero((toks == C.L_TOOL) | (toks == C.L_HALT))[0]
    if len(stop):
        toks = toks[:stop[0]]
    np.save(a.seed / f"tokens_{a.chunks}x{a.chunk}.npy", toks.astype(np.int16))
    print(len(toks))


if __name__ == "__main__":
    main()
