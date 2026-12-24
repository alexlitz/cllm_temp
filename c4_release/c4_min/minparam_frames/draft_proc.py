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
        # the token source: FastStream's frames from its FastRef, without FastStream's growing buffer (its
        # ensure() re-concatenates the whole kept buffer per call, which here would hold every unreleased slot):
        # `carry` = the tokens generated from position n on, `events` = the tool events at or after n
        ref, block, done = stream.ref, stream.block, stream.done
        carry = np.array(stream.buf[n - stream.base:], np.uint16)
        events = {k: v for k, v in stream.events.items() if k >= n}
        rout = np.empty(35 * block + 1, np.uint16)
        slot_ev = {}

        def take(ck):
            nonlocal done
            parts, have = [carry], len(carry)
            while not done and have < ck:
                want = max(1, min(block, (ck - have + 34) // 35))     # (FastStream.ensure's request size)
                toks, evs, halted = ref.run(want, rout)
                for i, add in evs:
                    events[n + have + i] = add
                parts.append(toks.copy())
                have += len(toks)
                if halted:
                    done = True
            return np.concatenate(parts) if len(parts) > 1 else carry

        def state():
            """FastStream.state() as of the oldest unreleased chunk (== the parent's position after a drain)"""
            ks = sorted(outst, key=lambda k: outst[k])
            base = outst[ks[0]] if ks else n
            segs = [bufs[k][1:outst_t[k] + 2] for k in ks] + [carry]
            ev = {}
            for k in ks:
                ev.update(slot_ev[k])
            ev.update(events)
            return dict(ref=ref.state(), buf=np.concatenate(segs).astype(np.uint16), base=base, done=done, events=ev)
        outst_t = {}

        def service(block):
            while True:
                try:
                    m = inq.get() if block else inq.get_nowait()
                except queue.Empty:
                    return True
                if m[0] == "free":
                    free.append(m[1])
                    outst.pop(m[1], None)
                    slot_ev.pop(m[1], None)
                    block = False
                elif m[0] == "state":
                    outq.put(("state", state()))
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
            add = events.get(n + s_)
            if not (0 <= pc < len(ops)) or ops[pc] != D.PRTF or add is None or len(add) > max_merge:
                return None
            return bytes(add)
        native = bool(cfg.get("native"))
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
            if native:
                # round 6 (opt-in NS_DRAFT_NATIVE=1): the native reference writes the chunk straight into the
                # slot (no per-call copies, no concatenation, no whole-chunk stop-token scan).  The stop tokens
                # are known from the reference itself: frref.c writes TOOL_CALL only in a request frame (an
                # event of run()) and HALT only after the EXIT frame, and run() returns right after either.
                # The draft stays untrusted: every prediction is compared with these tokens.
                k = free.pop()
                b = bufs[k]
                b[0] = prev
                have = len(carry)
                rest = None
                if have > ck:
                    # (2026-12-23) a resumed run: the checkpoint's stream buffer is what the previous piece's
                    # drafter had generated ahead of the parent when that piece stopped at its frame count
                    # (up to nslot chunks, 42M tokens for a 4.2M chunk) -- more than one slot holds.  Only the
                    # first ck tokens are this chunk's; the rest is carried on to the next chunks.  They are the
                    # same reference tokens either way, and every one is still compared with the network's
                    # prediction; before this, the slice assignment raised and the parent hung in dp.state().
                    rest, carry, have = carry[ck:], carry[:ck], ck
                b[1:1 + have] = carry
                # stops already in the carry (generated for the previous chunk, past its end)
                stops = sorted(kk - n for kk in events if n <= kk < n + have)
                if have and done and int(carry[-1]) == C.L_HALT:
                    stops.append(have - 1)
                halted = False

                def merge_ok(s_):
                    return cross and int(b[1 + s_]) == C.L_TOOL and prtf_at(b[1:1 + have], s_) is not None
                while not done and have < ck and not halted and all(merge_ok(s_) for s_ in stops):
                    want = max(1, min(1 << 20, (ck - have + 34) // 35))
                    o = b[1 + have:]
                    toks, evs, halted = ref.run(want, o)
                    assert toks.ctypes.data == o.ctypes.data, "native draft: the reference wrote outside the slot"
                    for i, add in evs:
                        events[n + have + i] = add
                        stops.append(have + i)
                    have += len(toks)
                    if halted:
                        done = True
                        stops.append(have - 1)      # (a request the loop does not defer ends generation)
                full = b[1:1 + have]
                if os.environ.get("NS_DRAFT_NATIVE_SCAN") == "1":        # (diagnostics) the scan agrees
                    m_ = min(len(full), ck - 1)
                    assert sorted(s_ for s_ in stops if s_ < m_) == np.nonzero(stopn[full[:m_]])[0].tolist()
                if td is not None and n <= td < n + len(full):
                    full[td - n] = full[td - n] ^ 1
                m = min(len(full), ck - 1)
                t, dreqs = m, []
                for s_ in sorted(s_ for s_ in stops if s_ < m):
                    add = prtf_at(full, s_) if (cross and full[s_] == C.L_TOOL and len(dreqs) < max_cross) else None
                    if add is None:
                        t = s_
                        break
                    dreqs.append((s_, add))
                ev = {kk: v for kk, v in events.items() if n <= kk <= n + t}
                for kk in ev:
                    del events[kk]
                outst[k] = n
                outst_t[k] = t
                slot_ev[k] = ev
                halted = len(full) <= t or full[t] == C.L_HALT
                ptail = np.concatenate([ptail, full[max(0, t + 1 - 2 * F):t + 1]])[-2 * F:]
                nxt_prev = int(full[t]) if len(full) > t else prev
                carry = full[t + 1:].copy()
                if rest is not None and len(rest):
                    carry = np.concatenate([carry, rest]) if len(carry) else rest
                outq.put(("item", n, t, k, ev, dreqs))
                if halted:
                    outq.put(("end",))
                    break
                prev = nxt_prev
                n += t + 1
                for kk in [kk for kk in events if kk < n]:
                    del events[kk]
                continue
            fall = take(ck)
            full = fall[:ck]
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
            ev = {k: v for k, v in events.items() if n <= k <= n + t}
            for kk in ev:
                del events[kk]
            k = free.pop()
            b = bufs[k]
            b[0] = prev
            b[1:t + 2] = full[:t + 1]
            outst[k] = n
            outst_t[k] = t
            slot_ev[k] = ev
            halted = len(full) <= t or full[t] == C.L_HALT
            ptail = np.concatenate([ptail, full[max(0, t + 1 - 2 * F):t + 1]])[-2 * F:]
            nxt_prev = int(full[t]) if len(full) > t else prev
            carry = fall[t + 1:].copy()
            outq.put(("item", n, t, k, ev, dreqs))
            if halted:
                outq.put(("end",))
                break
            prev = nxt_prev
            n += t + 1
            for kk in [kk for kk in events if kk < n]:
                del events[kk]
        while service(True):                        # (state requests until stopped)
            pass
    except BaseException as e:                     # noqa: BLE001
        import traceback
        outq.put(("err", traceback.format_exc()))


def _child_spawn(payload, shm_name, nslot, cap, inq, outq):
    """spawned child: rebuild the reference stream from (program, tool, stream state) and run _child"""
    import pickle
    from multiprocessing import resource_tracker, shared_memory
    from .frref import FastRef, FastStream
    shm = shared_memory.SharedMemory(name=shm_name)
    if resource_tracker._resource_tracker._pid is not None:         # (round 14) only this process's OWN tracker's registration:
        try:                                                        # a spawned child shares its parent's tracker, and unregistering
            resource_tracker.unregister(shm._name, "shared_memory")  # here could remove the parent's (the parent owns and unlinks it)
        except Exception:                                          # noqa: BLE001
            pass
    prog, (keys, planar), st, block, cfg = pickle.loads(payload)
    from . import e1m1_faithful as EF
    tool = EF.make_tool(keys, planar, EF.E.read_wad())
    stream = FastStream(FastRef(prog, tool), block=block)
    stream.load(st)
    _child(stream, cfg, shm.buf, nslot, cap, inq, outq)


class DraftProc:
    """parent side: get() -> (n, t, exp, inp, ev, dreqs, slot) | None (end); release(slot); state(); close()

    The child is SPAWNED (a fresh interpreter, no inherited CUDA context or page-locked buffers: forking a
    process that holds page-locked memory is unsafe -- a parent page touched after the fork is copied away
    from the physical page the GPU uses); the slots are a named shared-memory block."""

    def __init__(self, stream, cfg, nslot, tool_args, dev=None):
        import pickle
        from multiprocessing import shared_memory
        ctx = mp.get_context("spawn")
        cfg = dict(cfg)
        cfg["native"] = os.environ.get("NS_DRAFT_NATIVE") == "1"
        # (native: the reference writes whole frames and request frames into the slot -> room for one more frame)
        self.cap = cfg["chunk"] + 2 + (2 * 35 + 2 if cfg["native"] else 0)
        self.nslot = nslot
        self.shm = shared_memory.SharedMemory(create=True, size=nslot * self.cap * 2)
        self.mm = self.shm.buf
        self.bufs = [np.frombuffer(self.mm, np.uint16, count=self.cap, offset=k * self.cap * 2) for k in range(nslot)]
        self.reg = None
        if os.environ.get("NS_DRAFT_PIN", "1") == "1":
            # page-lock the slots (after the fork would be too late for nothing; before it, the child only reads
            # and writes them as ordinary memory): the GPU runner uploads a chunk straight from its slot
            import ctypes
            import torch
            addr = self.bufs[0].ctypes.data
            size = nslot * self.cap * 2
            # cudaHostRegisterPortable (1): page-locked for every CUDA context of the process, not only the
            # current device's (the runner's device need not be the current device)
            self.dev = torch.device(dev) if dev is not None else torch.device("cuda", torch.cuda.current_device())
            with torch.cuda.device(self.dev):
                rc = torch.cuda.cudart().cudaHostRegister(addr, size, 1)
            if rc == 0:
                self.reg = (addr, addr + size)
                REGISTERED.append(self.reg)
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        payload = pickle.dumps((stream.ref.prog, tool_args, stream.state(), stream.block, cfg),
                               protocol=pickle.HIGHEST_PROTOCOL)
        self.p = ctx.Process(target=_child_spawn, args=(payload, self.shm.name, nslot, self.cap, self.inq, self.outq),
                             daemon=True)
        self.p.start()
        self._pending_state = []
        self._stash = []

    def _get(self, timeout=5.0):
        """outq.get() that raises instead of hanging when the child has exited: the parent holds the queue's
        write end too, so a dead child never gives EOF (2026-12-23: a resume whose child raised in its first
        chunk left the parent blocked here for hours, holding the GPU)."""
        while True:
            try:
                return self.outq.get(timeout=timeout)
            except queue.Empty:
                if self.p.is_alive():
                    continue
                try:
                    return self.outq.get_nowait()
                except queue.Empty:
                    raise RuntimeError("drafter process exited without an answer (exit code %r)" % (self.p.exitcode,)) from None

    def _recv(self):
        while True:
            m = self._stash.pop(0) if self._stash else self._get()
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
            m = self._get()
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
                for i in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(i)
                REGISTERED.remove(self.reg)
                with torch.cuda.device(self.dev):
                    torch.cuda.cudart().cudaHostUnregister(self.reg[0])
                self.reg = None
            self.bufs = None
            self.mm = None
            try:
                self.shm.close()
            except BufferError:
                pass                                   # (a view is still alive: the name is unlinked anyway)
            self.shm.unlink()
