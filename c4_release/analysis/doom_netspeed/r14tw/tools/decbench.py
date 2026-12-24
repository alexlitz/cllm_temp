"""decbench.py: the host thread's record decode (fastdraft.c fd_dec_apply2, the loop's own function) on a 16.8M-row chunk of
synthetic records (29% stores with random addresses over 90 pages, as the Doom stream), on one pinned core, with the records
  local  : written by this thread just before (in the local L3, 15.4 MB < 32 MB)
  dram   : evicted to DRAM (a 64 MB junk sweep between passes)
  remote : written by a helper thread pinned to another CCD just before (dirty in that CCD's L3)
and optionally under a DRAM-streaming load (memprobe read) on other CCDs.
usage: decbench.py CPU MODE [PASSES] [HELPER_CPU]   -> JSON {mode, ms_per_pass (median), GB/s}"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a697116ed71bc421f/c4_release")
from c4_min.minparam_frames.fastdraft import lib  # noqa: E402

cpu = int(sys.argv[1]); mode = sys.argv[2]; passes = int(sys.argv[3]) if len(sys.argv) > 3 else 12
hcpu = int(sys.argv[4]) if len(sys.argv) > 4 else None
os.sched_setaffinity(0, {cpu})
L = lib()
NREC = 16800000 // 35                 # records per chunk (16.8M rows / 35)
ops = np.zeros(600000, np.int32)      # opcodes (0 = SC byte store .. we mix: 1 byte store on 20% of pcs)
ops[::5] = 1
pages = [bytearray(65536) for _ in range(90)]
ptrs = np.zeros(65536, np.uint64)
for p in range(90):
    ptrs[p + 100] = np.frombuffer(pages[p], np.uint8).ctypes.data
put = np.zeros(1 << 20, np.uint8)
rng = np.random.default_rng(7)
recs = np.zeros((NREC, 8), np.uint32)
recs[:, 0] = rng.integers(0, 500000, NREC, dtype=np.uint32)       # pc
m = rng.random(NREC) < 0.29
idx = np.nonzero(m)[0]
recs[idx, 7] = 4                                                     # FL_M
recs[idx, 5] = (rng.integers(0, 90, idx.size) + 100) * 65536 + rng.integers(0, 65536, idx.size)   # ma
recs[idx, 6] = rng.integers(0, 2**32, idx.size, dtype=np.uint64).astype(np.uint32)                # mv
rp = recs.ctypes.data
junk = np.zeros(64 * 1024 * 1024 // 8, np.uint64)
junk_p = junk.ctypes.data


def sweep():
    """evict the records from every cache level: touch 64 MB"""
    junk[:] = 1


def decode():
    k = L.fd_dec_apply2(rp, NREC, 0, ops.ctypes.data, len(ops), 1, ptrs.ctypes.data, put.ctypes.data)
    return k


def write_records(pid_cpu):
    """the 'remote' writer: a thread on another CCD rewrites the records (dirty in that CCD's L3)"""
    os.sched_setaffinity(0, {pid_cpu})
    recs[:, 1] = (recs[:, 1] + 1).astype(np.uint32)
    ev.set()


ts = []
ev = threading.Event()
for p in range(passes):
    if mode == "local":
        recs[:, 1] = p                                 # write on this thread (in L3)
    elif mode == "dram":
        recs[:, 1] = p
        sweep()
    elif mode == "remote":
        ev.clear()
        th = threading.Thread(target=write_records, args=(hcpu,)); th.start(); ev.wait(); th.join()
    t0 = time.perf_counter()
    k = decode()
    ts.append((time.perf_counter() - t0) * 1e3)
ts = ts[2:]
tail = sorted(ts)
print(json.dumps(dict(cpu=cpu, mode=mode, ms_per_pass_median=round(tail[len(tail) // 2], 3), min=round(tail[0], 3),
                      max=round(tail[-1], 3), gbps=round(NREC * 32 / tail[len(tail) // 2] / 1e6, 2), put=k, n=len(ts))))
