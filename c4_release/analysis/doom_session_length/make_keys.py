#!/usr/bin/env python3
"""make_keys.py OUT N  -- a long key log for session-length runs: the batches of walk_7 and combat_7
(analysis/doom_fidelity/results/keys_*.bin, batches 1..1099 each) alternating, cyclically, for frames 1..N
(batch k of cycle c: walk_7 if c is even, combat_7 if odd).  Same file format (u32 batch, u32 len, bytes).
*[draft -- AI-written, pending review]*"""
import struct
import sys
from pathlib import Path

FID = Path(__file__).resolve().parents[1] / "doom_fidelity" / "results"


def load(name):
    b = (FID / f"keys_{name}.bin").read_bytes()
    i, d = 0, {}
    while i < len(b):
        k, n = struct.unpack_from("<II", b, i)
        i += 8
        d[k] = bytes(b[i:i + n])
        i += n
    return d


src = [load("walk_7"), load("combat_7")]
out, n = Path(sys.argv[1]), int(sys.argv[2])
buf = bytearray()
ev = 0
if 0 in src[0]:
    buf += struct.pack("<II", 0, len(src[0][0])) + src[0][0]
for k in range(1, n + 1):
    c, j = divmod(k - 1, 1099)
    b = src[c % 2].get(j + 1, b"\xff\x00")
    ev += b != b"\xff\x00"
    buf += struct.pack("<II", k, len(b)) + b
out.write_bytes(buf)
print(f"{out}: batches 1..{n}, {ev} with key events, {len(buf)} bytes")
