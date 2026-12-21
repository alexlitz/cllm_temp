"""time FastRef (frref.c, token output) and the tool from a frame-0 checkpoint. *[draft -- AI-written, pending review]*"""
import pickle
import sys
import time

import numpy as np

from c4_min.minparam_frames import e1m1_faithful as EF
from c4_min.minparam_frames.frref import FastRef

img = sys.argv[1] if len(sys.argv) > 1 else "/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img"
ck = sys.argv[2] if len(sys.argv) > 2 else "/dev/shm/w8fd/refck_e/frame00_read.pkl"
prog = EF.load_program(img, None, True)
tool = EF.make_tool("script", "word")
fr = FastRef(prog, tool)
fr.load(pickle.load(open(ck, "rb"))["ref"])
out = np.empty(35 * (1 << 20) + 1, np.uint16)
th = [0.0]
orig = tool.handle


def h(*a):
    t = time.perf_counter()
    r = orig(*a)
    th[0] += time.perf_counter() - t
    return r


tool.handle = h
s0 = fr.steps
t0 = time.perf_counter()
nreq = 0
while len(tool.frames) < 11:
    toks, evs, halted = fr.run(1 << 20, out)
    nreq += len(evs)
dt = time.perf_counter() - t0
n = fr.steps - s0
print(dict(steps=n, s=round(dt, 3), ns_per_step=round(dt / n * 1e9, 2), tool_s=round(th[0], 3), reqs=nreq,
           tool_ms_per_req=round(th[0] / nreq * 1e3, 3), frames=len(tool.frames)))
