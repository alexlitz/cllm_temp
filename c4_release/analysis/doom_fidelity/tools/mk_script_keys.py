#!/usr/bin/env python3
"""Write the scripted 26-frame E1M1 input (doom_rt io.rs batch_for_frame) as a keys file:
repeated (u32 batch index, u32 length, bytes), little-endian.
*[draft -- AI-written, pending review]*"""
import struct, sys
RIGHT, LEFT, UP, FIRE = 0xae, 0xac, 0xad, 157
EV = {8: [(0, RIGHT)], 12: [(1, RIGHT)], 13: [(0, UP)], 17: [(1, UP)],
      18: [(0, LEFT)], 21: [(1, LEFT)], 22: [(0, FIRE)], 23: [(1, FIRE)]}
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64
with open(out, "wb") as f:
    for k in range(n):
        b = bytes(x for ev in EV.get(k % 26, []) for x in ev) + b"\xff\x00"
        f.write(struct.pack("<II", k, len(b)) + b)
