"""in-process FastDraft from a frame-0 checkpoint: time per request kind (cProfile of the request path).
*[draft -- AI-written, pending review]*"""
import cProfile
import os
import pickle
import pstats
import sys
import time

import numpy as np

from c4_min.minparam_frames import e1m1_faithful as EF
from c4_min.minparam_frames.fastdraft import FastDraft
from c4_min.minparam_frames.frref import FastRef

img = "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
prog = EF.load_program(img, None, True)
fr = FastRef(prog, EF.make_tool("script", "word"))
fr.load(pickle.load(open("/dev/shm/w8fd/refck_e/frame00_read.pkl", "rb"))["ref"])
fd = FastDraft(fr, nw=int(os.environ.get("W", "4")))
buf = np.empty((240000 + 8, 8), np.uint32)
n = 0
pr = cProfile.Profile()
t0 = time.time()
pr.enable()
while len(fr.tool.frames) < 11:
    t, ev, dr, h, rr = fd.run_chunk(buf.ctypes.data, 1, 8400000, n, True, 4096, 64)
    fd.wait(*rr)
    n += t + 1
pr.disable()
print("wall", time.time() - t0, fd.stats())
pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
