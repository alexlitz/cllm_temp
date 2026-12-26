#!/usr/bin/env python3
"""fdiff.py IMG_A IMG_B KEYS K  -- frame K of two images on the frame reference: the differing pixels.
*[draft -- AI-written, pending review]*"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c4_min.minparam_frames import e1m1_faithful as EF
from c4_min.minparam_frames.frref import FastRef


def frame(img, keys, k):
    prog = EF.load_program(img, None, True)
    tool = EF.make_tool(keys, "word")
    fr = FastRef(prog, tool)
    tool.slot = 4
    buf = np.empty(35 * (1 << 20) + 1, np.uint16)
    while len(tool.frames) <= k:
        fr.run(1 << 20, buf)
    return np.frombuffer(tool.frame_bytes(k), np.uint8).reshape(200, 320)


a = frame(sys.argv[1], sys.argv[3], int(sys.argv[4]))
b = frame(sys.argv[2], sys.argv[3], int(sys.argv[4]))
d = np.argwhere(a != b)
print("differing pixels", len(d))
if len(d):
    print("rows", d[:, 0].min(), d[:, 0].max(), "cols", d[:, 1].min(), d[:, 1].max(), "distinct cols", len(set(d[:, 1])))
    for y, x in d[:int(sys.argv[5]) if len(sys.argv) > 5 else 30]:
        print(y, x, a[y, x], b[y, x])
