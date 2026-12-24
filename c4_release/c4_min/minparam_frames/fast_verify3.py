"""The Doom verify loop, round 4: the next chunk is dispatched before the previous chunk's predictions
are compared, and a tool request's input rows ride at the head of the next chunk.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.15

Same chunks, same rows, same positions and the same GPU work in the same order as
fast_verify.PipelinedVerifier, except where stated:

  * predictions go to the host asynchronously (pinned buffers, a CUDA event); a checker (the host
    thread) compares every prediction with the draft, in stream order, before it decodes the chunk.
    The main thread commits the chunk's cache entries and dispatches the next chunk without waiting
    for the comparison.  If a comparison fails the run is FAILED at that index (as before); what the
    GPU did after it is discarded (the checkpoint of a failed run is not written with those caches).
  * merge_input: the input rows that answer a tool request are not fed as a separate 4-row chunk; they
    are the first rows of the next chunk, at their reserved positions (gpu_frames6.MergedPositions).
    merge_gate.py checks that this is the same computation (every residual lane, predictions, caches).
  * PRTF requests (16 per frame on the word-hex image) are not drained: the input rows are the
    draft's delivered bytes, and the host thread -- in stream order, from its own memory -- answers
    the request itself and compares its answer with those bytes; a difference FAILS the run at that
    request (the serial loop compares the same two byte strings before feeding).  Every other request
    (fd-0 READ: frame detection and the stop point; file I/O) drains the host first, as before.
"""
from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np
import torch

from . import codec as C
from . import doom_frames as D
from .fast_verify import PipelinedVerifier

F = C.FRAME


M32 = 0xFFFFFFFF


def host_frames_u16(host, toks):
    """fast_verify.host_frames_fast on a uint16 token array, without int64 copies of the whole chunk:
    the word fields are assembled (with the same int64 formula) only on the frames that need them --
    the MST frames, the frames before them (their opcode), the THEND frames and the last two.  Same
    memory writes (last write per address), stdout bytes, request and prev_pc."""
    toks = np.asarray(toks, np.uint16)
    buf = np.concatenate([np.asarray(host.frame, np.uint16), toks]) if host.frame else toks
    k = len(buf) // F
    fr = buf[:k * F].reshape(k, F)
    host.frame = buf[k * F:].tolist()
    if k == 0:
        return None

    def w(rows, o):
        f = fr[rows]
        return (f[:, o].astype(np.int64) | (f[:, o + 1].astype(np.int64) << 8) | (f[:, o + 2].astype(np.int64) << 16)
                | (f[:, o + 3].astype(np.int64) << 24))

    def prev_pc(rows):                        # the pc word of the frame before each row's frame
        pr = rows - 1
        pc = w(np.maximum(pr, 0), 1)
        return np.where(pr >= 0, pc, host.prev_pc)
    ops = getattr(host, "_ops", None)
    if ops is None:
        ops = host._ops = np.asarray([c.op for c in host.code], np.int64)
    c25 = fr[:, 25]
    mst = np.nonzero(c25 == C.L_MST)[0]
    if len(mst):
        a = w(mst, 26) & M32
        v = w(mst, 30)
        sc = ops[prev_pc(mst)] == D.SC
        nb = np.where(sc, 1, 4)
        idx = np.repeat(np.arange(len(mst)), nb)
        j = np.arange(len(idx)) - np.repeat(np.cumsum(nb) - nb, nb)
        addr = (a[idx] + j) & M32
        byte = (v[idx] >> (8 * j)) & 255
        o = np.argsort(addr, kind="stable")
        addr, byte = addr[o], byte[o]
        last = np.ones(len(addr), bool)
        last[:-1] = addr[1:] != addr[:-1]
        addr, byte = addr[last], byte[last].astype(np.uint8)
        pg = addr >> 16
        cut = np.nonzero(np.diff(pg))[0] + 1
        for s0, s1 in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(pg)]])):
            key = int(pg[s0])
            p = host.mem.pages.get(key)
            if p is None:
                p = host.mem.pages[key] = bytearray(65536)
            np.frombuffer(p, np.uint8)[addr[s0:s1] & 0xFFFF] = byte[s0:s1]
    th = np.nonzero(c25 == C.L_THEND)[0]
    if len(th):
        host.stdout.extend(bytes(fr[th, 26].astype(np.uint8).tolist()))
    req = None
    lastrow = np.array([k - 1])
    if fr[-1, 34] == C.L_TOOL:
        pc = int(prev_pc(lastrow)[0])
        op = host.code[pc].op
        imm = host.code[pc].imm
        req = ("req", op, imm, int(w(lastrow, 11)[0]))
    host.prev_pc = int(w(lastrow, 1)[0])
    return req


_HD = None


def _hd():
    """hostdec.c (round 6): the memory part of the frame decode in C"""
    global _HD
    if _HD is None:
        import ctypes as ct
        import hashlib
        import subprocess
        from pathlib import Path
        src = Path(__file__).with_name("hostdec.c")
        h = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        d = Path(os.environ.get("FRREF_CACHE", Path.home() / ".cache" / "c4_frref"))
        d.mkdir(parents=True, exist_ok=True)
        so = d / f"hostdec_{h}.so"
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}.tmp.so")
            subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-static-libgcc", "-o", str(tmp), str(src)])
            os.replace(tmp, so)
        L = ct.CDLL(str(so))
        L.hd_pages.restype = ct.c_int64
        L.hd_pages.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_void_p, ct.c_int64, ct.c_int32, ct.c_int32,
                               ct.c_void_p]
        L.hd_apply.argtypes = [ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_void_p]
        _HD = L
    return _HD


def host_frames_native(host, toks):
    """host_frames_u16 with the memory writes applied in C, in stream order (hostdec.c): the same pages, stdout bytes,
    request and prev_pc (host_speed6.py compares both on real chunks)"""
    toks = np.asarray(toks, np.uint16)
    buf = np.concatenate([np.asarray(host.frame, np.uint16), toks]) if host.frame else toks
    k = len(buf) // F
    fr = np.ascontiguousarray(buf[:k * F]).reshape(k, F)
    host.frame = buf[k * F:].tolist()
    if k == 0:
        return None
    ops = getattr(host, "_ops32", None)
    if ops is None:
        ops = host._ops32 = np.ascontiguousarray([c.op for c in host.code], np.int32)
    L = _hd()
    touched = np.zeros(65536, np.uint8)
    n = L.hd_pages(fr.ctypes.data, k, int(host.prev_pc), ops.ctypes.data, len(ops), C.L_MST, D.SC, touched.ctypes.data)
    if n < 0:
        raise IndexError("frame decode: an opcode index out of range")
    if n:
        ptrs = np.zeros(65536, np.uint64)
        keep = []
        for key in np.nonzero(touched)[0].tolist():
            p = host.mem.pages.get(key)
            if p is None:
                p = host.mem.pages[key] = bytearray(65536)
            a = np.frombuffer(p, np.uint8)
            keep.append(a)
            ptrs[key] = a.ctypes.data
        L.hd_apply(fr.ctypes.data, k, int(host.prev_pc), ops.ctypes.data, C.L_MST, D.SC, ptrs.ctypes.data)
    c25 = fr[:, 25]
    th = np.nonzero(c25 == C.L_THEND)[0]
    if len(th):
        host.stdout.extend(bytes(fr[th, 26].astype(np.uint8).tolist()))
    req = None

    def w1(r, o):
        f = fr[r]
        return int(f[o]) | (int(f[o + 1]) << 8) | (int(f[o + 2]) << 16) | (int(f[o + 3]) << 24)
    if fr[-1, 34] == C.L_TOOL:
        pc = w1(k - 2, 1) if k >= 2 else int(host.prev_pc)
        op = host.code[pc].op
        imm = host.code[pc].imm
        req = ("req", op, imm, w1(k - 1, 11))
    host.prev_pc = w1(k - 1, 1)
    return req


class PipelinedVerifier2(PipelinedVerifier):
    depth = 3
    ring = 4                                    # pinned prediction buffers in flight
    merge_input = os.environ.get("NS_MERGE_INPUT", "1") == "1"
    defer_prtf = os.environ.get("NS_DEFER_PRTF", "1") == "1"
    max_merge = 4096                            # larger tool answers (WAD reads) are fed as before
    cross = os.environ.get("NS_CROSS", "1") == "1"   # PRTF requests inside a chunk (MergedPositions.reqs)
    max_cross = 64
    host_frames = staticmethod(host_frames_native if os.environ.get("NS_HOST_NATIVE") == "1" else host_frames_u16)

    def run(self, chunk, max_tokens=None, frames=None, ckpt_every=1200.0, log_every=60.0, stop_at=None):
        from .gpu_frames6 import MergedPositions, MergeViolation, V6Runner
        S, G, stream, host = self.S, self.G, self.stream, self.host
        merge = self.merge_input and isinstance(G, V6Runner)
        t_seg = time.time()
        wall0, n0 = S["wall"], S["n_em"]
        last_ck = last_log = time.time()
        stopn = np.zeros(1 << 16, bool)
        stopn[[C.L_HALT, C.L_TOOL]] = True
        slock = threading.Lock()
        consumed = [S["n_em"]]
        dq: queue.Queue = queue.Queue(maxsize=self.depth)
        stop = threading.Event()
        ops = np.asarray([c.op for c in host.code], np.int64)

        cross = merge and self.defer_prtf and self.cross
        if os.environ.get("NS_SWITCH"):                # (round 5, opt-in) the GIL switch interval of the loop's threads
            import sys
            sys.setswitchinterval(float(os.environ["NS_SWITCH"]))

        def drafter():
            n = S["n_em"]
            prev = S["last"]
            ptail = np.asarray(S.get("tail", []), np.uint16)[-2 * F:]

            def prtf_at(full, s_):                  # the TOOL_CALL at full[s_]: a PRTF the loop may defer?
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
                if not (0 <= pc < len(ops)) or ops[pc] != D.PRTF or add is None or len(add) > self.max_merge:
                    return None
                return bytes(add)
            try:
                while not stop.is_set():
                    ck = chunk if stop_at is None else min(chunk, stop_at - n)
                    if ck <= 0:
                        dq.put(None)
                        return
                    with slock:
                        full = np.array(stream(n, ck), np.uint16)
                        td = self.tamper_draft
                        if td is not None and n <= td < n + len(full):
                            full[td - n] = full[td - n] ^ 1
                        m = min(len(full), ck - 1)
                        st_ = np.nonzero(stopn[full[:m]])[0]
                        t, dreqs = m, []
                        for s_ in st_.tolist():
                            add = prtf_at(full, s_) if (cross and full[s_] == C.L_TOOL and len(dreqs) < self.max_cross) else None
                            if add is None:
                                t = s_
                                break
                            dreqs.append((s_, add))
                        ev = {k: v for k, v in stream.events.items() if n <= k <= n + t}
                        stream.drop(min(consumed[0], n))
                    exp = full[:t + 1]
                    inp = np.empty(t + 1, np.uint16)
                    inp[0] = prev
                    inp[1:] = full[:t]
                    item = (n, t, exp, inp, ev, dreqs)
                    ptail = np.concatenate([ptail, full[max(0, t + 1 - 2 * F):t + 1]])[-2 * F:]
                    while not stop.is_set():
                        try:
                            dq.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                    if len(full) <= t or full[t] == C.L_HALT:
                        return
                    prev = int(full[t])
                    n += t + 1
            except BaseException as e:
                dq.put(e)

        # ---- checker + host thread: compares every prediction with the draft (in order), then decodes
        hq: queue.Queue = queue.Queue()
        herr = []
        hdone = threading.Condition()
        pending = [0]
        slots = threading.Semaphore(self.ring)
        nchunk = max(chunk, 1) + self.max_merge * (self.max_cross + 1) + 8
        pins = [torch.empty(nchunk, dtype=torch.int16).pin_memory() for _ in range(self.ring)]
        free_pins = list(range(self.ring))
        acc = [S["n_em"]]                       # tokens accepted by the checker

        def fail(b):
            if S["bad"] is None or b["index"] < S["bad"]["index"]:
                S["bad"] = b

        def hoster():
            while True:
                item = hq.get()
                if item is None:
                    return
                th = time.time()
                try:
                    n, t, exp, pin, ev_done, kind, dreq, nskip, cdreqs, slot = item
                    if pin is not None:
                        ev_done.synchronize()
                        p = pins[pin][nskip:nskip + t + 1].numpy()
                        e16 = exp.view(np.int16)
                        if len(exp) != t + 1 or not np.array_equal(p, e16):
                            k = int(np.argmax(p[:len(exp)] != e16[:len(p)])) if len(exp) == t + 1 else len(exp)
                            fail(dict(index=n + k, step=(n + k) // F, offset=(n + k) % F, got=int(p[k]),
                                      expected=int(exp[k]) if k < len(exp) else None))
                            herr.append(RuntimeError("prediction differs"))
                        free_pins.append(pin)
                        slots.release()
                    if not herr:
                        new = exp
                        nf = len(getattr(host.tool, "frames", ()))
                        (self._hash_fast if os.environ.get("NS_HOST_NATIVE") == "1" else self._hash)(new)
                        S["tail"] = (list(S.get("tail", [])) + [int(x) for x in new[-F:]])[-F:]
                        o = 0
                        for s_, add, i0 in cdreqs:          # requests inside the chunk, in order
                            req = self.host_frames(host, new[o:s_ + 1])
                            assert req is not None, "request framing differs from the draft's"
                            self._deferred_request(req, (n + s_, add, i0), fail, herr)
                            o = s_ + 1
                            if herr:
                                break
                        if herr:
                            pass
                        elif kind == "halt":
                            self.host_frames(host, new[o:-1])
                        else:
                            req = self.host_frames(host, new[o:])
                            assert (req is not None) == (kind in ("req", "dreq")), "request framing differs from the draft's"
                            if kind == "req":
                                self._req = req
                            elif kind == "dreq":
                                self._deferred_request(req, dreq, fail, herr)
                        if len(getattr(host.tool, "frames", ())) != nf:
                            herr.append(AssertionError("a frame was detected outside a request"))
                        acc[0] = n + t + 1
                except BaseException as e:
                    herr.append(e)
                S["host_s"] += time.time() - th
                if slot is not None:
                    dp.release(slot)
                with hdone:
                    pending[0] -= 1
                    hdone.notify_all()

        def drain():
            with hdone:
                while pending[0]:
                    hdone.wait()
            if herr and S["bad"] is None:
                raise herr[0]

        dp = None
        if os.environ.get("NS_DRAFT_PROC") == "1" and getattr(self, "tool_args", None) is not None:
            # round 5 (opt-in): the drafter in its own process (draft_proc.py)
            from .draft_proc import DraftProc
            if os.environ.get("NS_DRAFT_FAST") == "1":     # round 8 (opt-in): fast pass + parallel expanders, tokens
                from .fastdraft import FastDraftProc as DraftProc
            dp = DraftProc(stream, dict(n=S["n_em"], prev=S["last"], ptail=list(S.get("tail", []))[-2 * F:], chunk=chunk,
                                        stop_at=stop_at, cross=cross, ops=ops, max_merge=self.max_merge,
                                        max_cross=self.max_cross, tamper=self.tamper_draft),
                           self.depth + self.ring + 3, self.tool_args, dev=G.dev)
            self._dp = dp
        dt = threading.Thread(target=drafter, daemon=True)
        ht = threading.Thread(target=hoster, daemon=True)
        if dp is None:
            dt.start()
        ht.start()
        self._req = None
        pend_in = None                           # (tokens, positions) of a tool answer not fed yet
        n_in = host.n_input
        tail = np.asarray(S.get("tail", []), np.int64)[-2 * F:]

        def feed_pending():
            nonlocal pend_in
            if pend_in is not None:
                itok, ipos = pend_in
                pend_in = None
                G.feed_chunk(itok.astype(np.int64), positions=ipos)

        prof = None
        if os.environ.get("NS_CPROF"):                 # (diagnostics) cProfile of the main thread
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        try:
            while S["bad"] is None and not S["halted"] and not herr:
                if max_tokens is not None and S["n_em"] >= max_tokens:
                    break
                if frames is not None and len(S["frames"]) >= frames:
                    break
                tr = time.time()
                item = dq.get() if dp is None else dp.get()
                if isinstance(item, BaseException):
                    raise item
                if item is None:
                    break
                slot = None
                if dp is not None:
                    n, t, exp, inp, ev, dreqs, slot = item
                else:
                    n, t, exp, inp, ev, dreqs = item
                assert n == S["n_em"], (n, S["n_em"])
                assert int(inp[0]) == S["last"]
                S["ref_s"] += time.time() - tr
                tg = time.time()
                nskip = 0
                cd = []                                   # (index in exp, bytes, i0) of requests inside the chunk
                for s_, add in dreqs:
                    assert n_in + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
                    cd.append((s_, add, n_in))
                    n_in += len(add)
                if cd:
                    heads = [] if pend_in is None else [pend_in]
                    n_ready = 0 if pend_in is None else len(pend_in[0])
                    pend_in = None
                    for s_, add, i0 in cd:
                        heads.append((np.asarray([C.L_IS0 + b for b in add], np.uint16),
                                      np.asarray([self.pin + 1 + i0 + k for k in range(len(add))], np.int64)))
                    itok = np.concatenate([h[0] for h in heads])
                    ipos = np.concatenate([h[1] for h in heads])
                    nskip = len(itok)
                    reqs = [(self.pin + 1 + i0, self.pin + 1 + i0 + len(add), nskip + s_ + 1) for s_, add, i0 in cd]
                    try:
                        preds = G.feed_chunk(np.concatenate([itok, inp]),
                                             positions=MergedPositions(ipos, G.next_pos, nskip + len(inp), reqs, n_ready),
                                             commit=False)
                    except MergeViolation:
                        # evaluate it split at the requests (each answer at the head of the next piece)
                        S["merge_fallbacks"] = S.get("merge_fallbacks", 0) + 1
                        nskip = 0
                        cuts = [0] + [s_ + 1 for s_, _, _ in cd] + [len(inp)]
                        hs = ([heads[0]] if n_ready else [None]) + heads[1 if n_ready else 0:]
                        parts = []
                        for k in range(len(cuts) - 1):
                            rows = inp[cuts[k]:cuts[k + 1]]
                            h = hs[k]
                            if k:
                                G.commit_pending()
                            if h is not None:
                                pk = G.feed_chunk(np.concatenate([h[0], rows]),
                                                  positions=MergedPositions(h[1], G.next_pos, len(h[0]) + len(rows)), commit=False)
                                parts.append(pk[len(h[0]):])
                            else:
                                parts.append(G.feed_chunk(rows, commit=False))
                        preds = torch.cat(parts)
                elif pend_in is not None and merge:
                    itok, ipos = pend_in
                    pend_in = None
                    nskip = len(itok)
                    preds = G.feed_chunk(np.concatenate([itok, inp]), positions=MergedPositions(ipos, G.next_pos, nskip + len(inp)),
                                         commit=False)
                else:
                    feed_pending()
                    preds = G.feed_chunk(inp, commit=False)
                slots.acquire()
                pin = free_pins.pop()
                with torch.cuda.device(G.dev):
                    pins[pin][:preds.shape[0]].copy_(preds, non_blocking=True)
                    ev_done = torch.cuda.Event()
                    ev_done.record(torch.cuda.current_stream(G.dev))
                G.commit_pending()
                S["gpu_s"] += time.time() - tg
                S["n_em"] += len(exp)
                S["chunks"] += 1
                S["last"] = int(exp[-1])
                consumed[0] = S["n_em"]
                kind = "halt" if S["last"] == C.L_HALT else ("req" if S["last"] == C.L_TOOL else "plain")
                tail = np.concatenate([tail, exp[-2 * F:].astype(np.int64)])[-2 * F:]
                dreq = None
                if kind == "req" and self.defer_prtf and len(tail) == 2 * F and S["n_em"] % F == 0:
                    pc = int(tail[1]) | (int(tail[2]) << 8) | (int(tail[3]) << 16) | (int(tail[4]) << 24)
                    add = ev.get(S["n_em"] - 1)
                    if 0 <= pc < len(ops) and ops[pc] == D.PRTF and add is not None and len(add) <= self.max_merge:
                        assert n_in + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
                        dreq = (S["n_em"] - 1, bytes(add), n_in)
                        kind = "dreq"
                with hdone:
                    pending[0] += 1
                hq.put((n, t, exp, pin, ev_done, kind, dreq, nskip, cd, slot))
                if kind == "dreq":
                    itok = np.asarray([C.L_IS0 + b for b in dreq[1]], np.uint16)
                    ipos = np.asarray([self.pin + 1 + n_in + k for k in range(len(itok))], np.int64)
                    n_in += len(itok)
                    pend_in = (itok, ipos)
                    if not merge:
                        feed_pending()
                elif kind != "plain":
                    nf = len(getattr(host.tool, "frames", ()))
                    tw = time.time()
                    drain()
                    S["wait_s"] = S.get("wait_s", 0.0) + time.time() - tw
                    if S["bad"] is not None:
                        break
                    if kind == "halt":
                        S["halted"] = True
                    else:
                        req, self._req = self._req, None
                        th = time.time()
                        assert host.n_input == n_in, (host.n_input, n_in)
                        add = self._answer(req, ev)
                        if add is not None:
                            if merge and len(add) <= self.max_merge:
                                pend_in = (np.asarray([C.L_IS0 + b for b in add], np.uint16),
                                           np.asarray([self.pin + 1 + n_in + k for k in range(len(add))], np.int64))
                            else:
                                B = 1 << 20
                                for j0 in range(0, len(add), B):
                                    seg = add[j0:j0 + B]
                                    G.feed_chunk([C.L_IS0 + b for b in seg],
                                                 positions=[self.pin + 1 + n_in + j0 + k for k in range(len(seg))])
                            n_in += len(add)
                        S["host_s"] += time.time() - th
                        S["req_feed_s"] = S.get("req_feed_s", 0.0) + time.time() - th
                    for k in range(nf, len(getattr(host.tool, "frames", ()))):
                        fr = dict(k=k, sha256=host.tool.frames[k], wall_s=round(wall0 + time.time() - t_seg, 2),
                                  seg_wall_s=round(time.time() - t_seg, 2), tokens=S["n_em"])
                        if self.on_frame:
                            self.on_frame(fr)
                        S["frames"].append(fr)
                        self.log(dict(event="frame", **fr))
                now = time.time()
                S["wall"] = wall0 + (now - t_seg)
                if now - last_log >= log_every:
                    last_log = now
                    self.log(self.progress(now - t_seg, S["n_em"] - n0))
                if now - last_ck >= ckpt_every:
                    drain()
                    feed_pending()
                    if S["bad"] is None:
                        with slock:
                            if dp is not None:
                                self.stream.load(dp.state())
                            self.save()
                    last_ck = time.time()
            drain()
            if S["bad"] is None:
                feed_pending()                   # the serial loop feeds a request's answer at once
                torch.cuda.synchronize(G.dev)
        finally:
            if prof is not None:
                prof.disable()
                import io
                import pstats
                sio = io.StringIO()
                ps = pstats.Stats(prof, stream=sio)
                ps.sort_stats("tottime").print_stats(40)
                ps.sort_stats("cumulative").print_stats(40)
                open(os.environ["NS_CPROF"], "w").write(sio.getvalue())
            stop.set()
            hq.put(None)
            try:
                while True:
                    dq.get_nowait()
            except queue.Empty:
                pass
            ht.join(timeout=60)
            if dp is not None:
                # (2026-12-23) dp.p.is_alive(): a child that raised in its first chunk has exited and sent
                # "err"; asking it for a state here would hide that error (and before draft_proc._get it hung)
                if S["bad"] is None and os.environ.get("NS_NO_FINAL_CKPT") != "1" and dp.p.is_alive():
                    self.stream.load(dp.state())   # (the child's stream covers S["n_em"]: for the final save)
                dp.close()
            else:
                dt.join(timeout=10)
        if S["bad"] is not None:
            S["n_em"] = min(S["n_em"], acc[0])    # tokens the checker accepted before the failure
        S["wall"] = wall0 + (time.time() - t_seg)
        res = self.progress(time.time() - t_seg, S["n_em"] - n0)
        res.update(wait_s=round(S.get("wait_s", 0.0), 2), req_feed_s=round(S.get("req_feed_s", 0.0), 2),
                   loop="v3", merge_input=merge, defer_prtf=self.defer_prtf, cross=cross,
                   merge_fallbacks=S.get("merge_fallbacks", 0),
                   ev_stats={k: v for k, v in getattr(G, "stats", {}).items() if isinstance(v, (int, float))})
        ts = time.time()
        if S["bad"] is None and os.environ.get("NS_NO_FINAL_CKPT") != "1":   # (round 5: segments need no checkpoint)
            with slock:
                self.save()
        res["final_ckpt_s"] = round(time.time() - ts, 2)
        return res

    def _answer(self, req, ev):
        """the host answers a drained request from its own memory; == the draft's bytes, else FAIL"""
        S, host = self.S, self.host
        _, op, imm, sp = req
        add = host.tool.handle(op, imm, sp, host.mem)
        want = ev.get(S["n_em"] - 1)
        if want is None or bytes(want) != bytes(add):
            S["bad"] = dict(index=S["n_em"] - 1, kind="tool_result", op=op, got=bytes(add).hex()[:64],
                            expected=None if want is None else bytes(want).hex()[:64])
            return None
        i0 = host.n_input
        assert i0 + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
        for k, b in enumerate(add):
            host.mem.wb(C.STDIN_BASE + i0 + k, b)
        host.n_input += len(add)
        S["reqs"] += 1
        S["input_rows"] += len(add)
        return bytes(add)

    def _deferred_request(self, req, dreq, fail, herr, any_op=False):
        """host thread: a PRTF request whose input rows (the draft's bytes) were already fed -- the host
        answers it now, in stream order, from its own memory; a different answer FAILS the run there"""
        S, host = self.S, self.host
        index, want, i0 = dreq
        _, op, imm, sp = req
        if op != D.PRTF and not any_op:
            fail(dict(index=index, kind="tool_op", op=op))
            herr.append(AssertionError("deferred request is not PRTF"))
            return
        add = host.tool.handle(op, imm, sp, host.mem)
        if bytes(add) != want or host.n_input != i0:
            fail(dict(index=index, kind="tool_result", op=op, got=bytes(add).hex()[:64], expected=want.hex()[:64]))
            herr.append(AssertionError("tool result differs"))
            return
        for k, b in enumerate(add):
            host.mem.wb(C.STDIN_BASE + i0 + k, b)
        host.n_input += len(add)
        S["reqs"] += 1
        S["input_rows"] += len(add)
