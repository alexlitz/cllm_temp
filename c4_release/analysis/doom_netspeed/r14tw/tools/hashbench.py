"""hashbench.py: the stream-hash thread's unit of work (fastdraft.c fd_expand_range over one 2 MB block of records, then
hashlib.sha256) timed on one pinned core, with / without a busy SMT sibling / a DRAM-streaming neighbour.
usage: hashbench.py CPU [RECS_MB] [BLOCKS]   -> JSON line with ms per block (median of the last 60%)"""
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a697116ed71bc421f/c4_release")
from c4_min.minparam_frames.fastdraft import IDS, lib  # noqa: E402

cpu = int(sys.argv[1]); mb = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 200
os.sched_setaffinity(0, {cpu})
L = lib()
BT = 1 << 20                                   # tokens per 2 MB block
nrec = int(mb * 1e6 // 32) // 4096 * 4096       # records (32 B each)
recs = np.random.default_rng(1).integers(0, 255, size=(nrec, 8), dtype=np.uint32)
recs[:, 0] = np.arange(nrec, dtype=np.uint32)
ntok = nrec * 35
buf = np.empty(BT, np.uint16)
rp, rp_ = recs.ctypes.data, IDS.ctypes.data
nb = ntok // BT
ts = []
for j in range(blocks):
    o = (j % nb) * BT
    t0 = time.perf_counter()
    k = L.fd_expand_range(IDS.ctypes.data, rp, nrec, o, o + BT, buf.ctypes.data)
    d = hashlib.sha256(memoryview(buf).cast("B")).digest()
    ts.append((time.perf_counter() - t0) * 1e3)
tail = sorted(ts[len(ts) // 3:])
print({"cpu": cpu, "ms_per_block_median": round(tail[len(tail) // 2], 3), "min": round(tail[0], 3),
       "expand_check": k, "n": len(ts), "cpu_pct": round(100 * sum(ts[-40:]) / 40 / 1.0, 1)})
