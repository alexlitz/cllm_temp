"""The verify loop's drafter in its own process (round 5, opt-in NS_DRAFT_PROC=1).
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.16

fast_verify3's drafter thread (the native reference VM producing the draft, then a few whole-chunk array
passes) shares the interpreter lock with the dispatching main thread and the checking/decoding host
thread; at ~90M tokens/s the three together were bound by the lock (measured: main ~6 s + host ~7 s +
drafter ~11 s per 10 frames == the wall).  Here the same drafter code runs in a forked child process
that writes every chunk's tokens into a ring of shared-memory slots: slot = [prev, full[0..t]], so the
chunk's input rows are slot[0:t+1] and its expected tokens slot[1:t+2] (fast_verify3's `inp` and `exp`),
and sends (n, t, slot, events, deferred requests) through a queue.  The parent releases a slot when the
host thread has compared and decoded it.  The draft is the same reference stream (FastStream); nothing
about the chunking, the requests or the checks changes -- and a wrong draft token cannot pass: every
prediction is compared with it and the stream hash is recorded.  The child keeps its stream buffer from
the oldest unreleased slot, so its state() (for checkpoints) covers the parent's position.
"""
from __future__ import annotations

import mmap
import multiprocessing as mp
import os
import queue

import numpy as np

from . import codec as C
from . import doom_frames as D

F = C.FRAME
REGISTERED = []          # (lo, hi) host address ranges registered with CUDA (page-locked): direct uploads


def _child(stream, cfg, slots_mm, nslot, cap, inq, outq):
    try:
        bufs = [np.frombuffer(slots_mm, np.uint16, count=cap, offset=k * cap * 2) for k in range(nslot)]
        free = list(range(nslot))
        outst = {}
        n, prev, ptail = cfg["n"], cfg["prev"], np.asarray(cfg["ptail"], np.uint16)
        chunk, stop_at, cross = cfg["chunk"], cfg["stop_at"], cfg["cross"]
        ops, max_merge, max_cross, td = cfg["ops"], cfg["max_merge"], cfg["max_cross"], cfg["tamper"]
        stopn = np.zeros(1 << 16, bool)
        stopn[[C.L_HALT, C.L_TOOL]] = True

        def service(block):
            while True:
                try:
                    m = inq.get() if block else inq.get_nowait()
                except queue.Empty:
                    return True
                if m[0] == "free":
                    free.append(m[1])
                    outst.pop(m[1], None)
                    block = False
                elif m[0] == "state":
                    outq.put(("state", stream.state()))
                elif m[0] == "stop":
                    return False

        def prtf_at(full, s_):                      # (fast_verify3 drafter, verbatim)
            if (n + s_ + 1) % F:
                return None
            if s_ >= 2 * F - 1:
                f2 = full[s_ - 2 * F + 1:s_ - F + 1]
            else:
                buf = np.concatenate([ptail, full[:s_ + 1]])
                if len(buf) < 2 * F:
                    return None
                f2 = buf[-2 * F:-F]
            pc = int(f2[1]) | (int(f2[2]) << 8) | (int(f2[3]) << 16) | (int(f2[4]) << 24)
            add = stream.events.get(n + s_)
            if not (0 <= pc < len(ops)) or ops[pc] != D.PRTF or add is None or len(add) > max_merge:
                return None
            return bytes(add)
        while True:
            if not service(False):
                return
            while not free:
                if not service(True):
                    return
            ck = chunk if stop_at is None else min(chunk, stop_at - n)
            if ck <= 0:
                outq.put(("end",))
                break
            full = stream(n, ck)
            if td is not None and n <= td < n + len(full):
                full = np.array(full, np.uint16)
                full[td - n] = full[td - n] ^ 1
            m = min(len(full), ck - 1)
            st_ = np.nonzero(stopn[full[:m]])[0]
            t, dreqs = m, []
            for s_ in st_.tolist():
                add = prtf_at(full, s_) if (cross and full[s_] == C.L_TOOL and len(dreqs) < max_cross) else None
                if add is None:
                    t = s_
                    break
                dreqs.append((s_, add))
            ev = {k: v for k, v in stream.events.items() if n <= k <= n + t}
            k = free.pop()
            b = bufs[k]
            b[0] = prev
            b[1:t + 2] = full[:t + 1]
            outst[k] = n
            halted = len(full) <= t or full[t] == C.L_HALT
            ptail = np.concatenate([ptail, full[max(0, t + 1 - 2 * F):t + 1]])[-2 * F:]
            nxt_prev = int(full[t]) if len(full) > t else prev
            outq.put(("item", n, t, k, ev, dreqs))
            stream.drop(min([n] + list(outst.values())))
            if halted:
                outq.put(("end",))
                break
            prev = nxt_prev
            n += t + 1
        while service(True):                        # (state requests until stopped)
            pass
    except BaseException as e:                     # noqa: BLE001
        import traceback
        outq.put(("err", traceback.format_exc()))


class DraftProc:
    """parent side: get() -> (n, t, exp, inp, ev, dreqs, slot) | None (end); release(slot); state(); close()"""

    def __init__(self, stream, cfg, nslot):
        ctx = mp.get_context("fork")
        self.cap = cfg["chunk"] + 2
        self.nslot = nslot
        self.mm = mmap.mmap(-1, nslot * self.cap * 2)
        self.bufs = [np.frombuffer(self.mm, np.uint16, count=self.cap, offset=k * self.cap * 2) for k in range(nslot)]
        self.reg = None
        if os.environ.get("NS_DRAFT_PIN", "1") == "1":
            # page-lock the slots (after the fork would be too late for nothing; before it, the child only reads
            # and writes them as ordinary memory): the GPU runner uploads a chunk straight from its slot
            import ctypes
            import torch
            addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
            size = nslot * self.cap * 2
            if torch.cuda.cudart().cudaHostRegister(addr, size, 0) == 0:
                self.reg = (addr, addr + size)
                REGISTERED.append(self.reg)
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.p = ctx.Process(target=_child, args=(stream, cfg, self.mm, nslot, self.cap, self.inq, self.outq),
                             daemon=True)
        self.p.start()
        self._pending_state = []
        self._stash = []

    def _recv(self):
        while True:
            m = self._stash.pop(0) if self._stash else self.outq.get()
            if m[0] == "state":
                self._pending_state.append(m[1])
                continue
            return m

    def get(self):
        m = self._recv()
        if m[0] == "end":
            return None
        if m[0] == "err":
            raise RuntimeError("drafter process: " + m[1])
        _, n, t, k, ev, dreqs = m
        b = self.bufs[k]
        return (n, t, b[1:t + 2], b[0:t + 1], ev, dreqs, k)

    def release(self, k):
        self.inq.put(("free", k))

    def state(self):
        self.inq.put(("state",))
        while not self._pending_state:
            m = self.outq.get()
            if m[0] == "state":
                self._pending_state.append(m[1])
            else:
                self._stash.append(m)
        return self._pending_state.pop(0)

    def close(self):
        try:
            self.inq.put(("stop",))
            self.p.join(timeout=10)
        finally:
            if self.p.is_alive():
                self.p.terminate()
            if self.reg is not None:
                import torch
                torch.cuda.synchronize()
                REGISTERED.remove(self.reg)
                torch.cuda.cudart().cudaHostUnregister(self.reg[0])
                self.reg = None
