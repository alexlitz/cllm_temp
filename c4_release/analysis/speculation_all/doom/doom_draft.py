"""Untrusted draft for the Doom window: the plain-bytes reference interpreter
(bytecam.FlatM3, the lockstep reference of the continuous fp64 run) seeded from a
saved MACHINE checkpoint, recording per-step (pc, AX, SP, BP) and, per segment of K
steps, the byte delta it claims (address -> final byte value of every byte it stored).

Nothing here is trusted by the verifier: registers are checked per step by the lanes
(C1), seam registers by construction (C2), each segment's byte delta against the lane's
own computed writes (C3), and the op at every verified PC against the program (C4).
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))

MASK = 0xFFFFFFFF
DEFAULT_PKL = ("/home/alexlitz/Documents/misc/c4_release/c4_release/c4_min/"
               "doom_nameeq_work/_doom_bytecode.pkl")
WAD_DIR = "/home/alexlitz/c4_runs/doom_fp64_continuous"     # doom1.wad (read-only)


def load_program(pkl=DEFAULT_PKL):
    from translate import translate_doom
    d = pickle.load(open(pkl, "rb"))
    tcode, src = translate_doom(d["code"], d["argc_at"])
    return tcode, src, d["data"]


def make_draft_class():
    import bytecam
    _S2, _F2, FlatM3 = bytecam.make_replicas()

    class DraftM3(FlatM3):
        """FlatM3 + a byte-delta recorder on its two store paths."""

        def __init__(self, tcode, data, stack_top=0x10000000):
            self.delta = {}
            super().__init__(tcode, data, stack_top=stack_top)

        def ww(self, a, v):
            a &= MASK
            v &= MASK
            d = self.delta
            d[a] = v & 0xFF
            d[(a + 1) & MASK] = (v >> 8) & 0xFF
            d[(a + 2) & MASK] = (v >> 16) & 0xFF
            d[(a + 3) & MASK] = (v >> 24) & 0xFF
            self.flat.ww(a, v)

        def wb(self, a, b):
            self.delta[a & MASK] = b & 0xFF
            self.flat.wb(a, b)

    return DraftM3


def seed_draft(DraftM3, tcode, data, ck):
    """Seed the draft from a checkpoint dict (regs, pages, stdout, fds, next_fd)."""
    dr = DraftM3(tcode, bytes(data))
    dr.flat.pages = {k: bytearray(v) for k, v in ck["pages"].items()}
    dr.pc, dr.ax, dr.sp, dr.bp = (int(x) for x in ck["regs"])
    dr.stdout = bytearray(ck["stdout"])
    dr.next_fd = ck["next_fd"]
    dr.files = {}
    for fd, (name, off) in ck["fds"].items():
        f = open(os.path.join(WAD_DIR, name), "rb")      # as opened by the serial run (cwd)
        f.seek(off)
        dr.files[fd] = f
    dr.halted = bool(ck.get("halted", False))
    dr.delta = {}
    return dr


def ext_state(dr):
    """The draft's external state: (fd table as sorted (fd, absolute path, offset),
    next_fd).  The path is doom_verify.fd_path (complete fd identity; was the basename)."""
    from doom_verify import fd_path
    return (tuple(sorted((int(fd), fd_path(f), int(f.tell()))
                         for fd, f in dr.files.items())), int(dr.next_fd))


def run_round(dr, tcode, io_ops, nseg, K, max_steps):
    """Advance the draft by up to nseg*K steps (stopping BEFORE an op in ``io_ops``,
    if any are given, or at halt).  Returns (start_regs, states (n,4) int64, segs,
    end_ext, stopped_at_io) where segs[i] = dict(delta=byte delta, out=stdout bytes
    emitted in the segment, ext=external state at the segment start)."""
    start = (dr.pc, dr.ax & MASK, dr.sp, dr.bp)
    states = []
    segs = []
    app = states.append
    n_lim = min(nseg * K, max_steps)
    n = 0
    io = False
    code = tcode
    out0 = len(dr.stdout)
    while n < n_lim and not dr.halted:
        if n % K == 0:
            if segs:
                segs[-1]["out"] = bytes(dr.stdout[out0:])
                out0 = len(dr.stdout)
            dr.delta = {}
            segs.append(dict(delta=dr.delta, ext=ext_state(dr)))
        if io_ops and code[dr.pc][0] in io_ops:
            io = True
            if n % K == 0:
                segs.pop()
            break
        dr.step(None)
        app((dr.pc, dr.ax & MASK, dr.sp, dr.bp))
        n += 1
    if segs and "out" not in segs[-1]:
        segs[-1]["out"] = bytes(dr.stdout[out0:])
    arr = np.array(states, dtype=np.int64).reshape(-1, 4)
    return start, arr, segs, ext_state(dr), io
