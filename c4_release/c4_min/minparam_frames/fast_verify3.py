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


class PipelinedVerifier2(PipelinedVerifier):
    depth = 3
    ring = 4                                    # pinned prediction buffers in flight
    merge_input = os.environ.get("NS_MERGE_INPUT", "1") == "1"
    defer_prtf = os.environ.get("NS_DEFER_PRTF", "1") == "1"
    max_merge = 4096                            # larger tool answers (WAD reads) are fed as before

    def run(self, chunk, max_tokens=None, frames=None, ckpt_every=1200.0, log_every=60.0, stop_at=None):
        from .gpu_frames6 import MergedPositions, V6Runner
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

        def drafter():
            n = S["n_em"]
            prev = S["last"]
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
                        t = int(st_[0]) if len(st_) else m
                        ev = {k: v for k, v in stream.events.items() if n <= k <= n + t}
                        stream.drop(min(consumed[0], n))
                    exp = full[:t + 1]
                    inp = np.empty(t + 1, np.uint16)
                    inp[0] = prev
                    inp[1:] = full[:t]
                    item = (n, t, exp, inp, ev)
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
        nchunk = max(chunk, 1) + self.max_merge + 8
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
                    n, t, exp, pin, ev_done, kind, dreq, nskip = item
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
                        new = exp.astype(np.int64)
                        nf = len(getattr(host.tool, "frames", ()))
                        self._hash(new)
                        S["tail"] = (list(S.get("tail", [])) + [int(x) for x in new[-F:]])[-F:]
                        if kind == "halt":
                            self.host_frames(host, new[:-1])
                        else:
                            req = self.host_frames(host, new)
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
                with hdone:
                    pending[0] -= 1
                    hdone.notify_all()

        def drain():
            with hdone:
                while pending[0]:
                    hdone.wait()
            if herr and S["bad"] is None:
                raise herr[0]

        dt = threading.Thread(target=drafter, daemon=True)
        ht = threading.Thread(target=hoster, daemon=True)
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

        try:
            while S["bad"] is None and not S["halted"] and not herr:
                if max_tokens is not None and S["n_em"] >= max_tokens:
                    break
                if frames is not None and len(S["frames"]) >= frames:
                    break
                tr = time.time()
                item = dq.get()
                if isinstance(item, BaseException):
                    raise item
                if item is None:
                    break
                n, t, exp, inp, ev = item
                assert n == S["n_em"], (n, S["n_em"])
                assert int(inp[0]) == S["last"]
                S["ref_s"] += time.time() - tr
                tg = time.time()
                nskip = 0
                if pend_in is not None and merge:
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
                tail = np.concatenate([tail, exp.astype(np.int64)])[-2 * F:]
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
                hq.put((n, t, exp, pin, ev_done, kind, dreq, nskip))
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
                            self.save()
                    last_ck = time.time()
            drain()
            if S["bad"] is None:
                feed_pending()                   # the serial loop feeds a request's answer at once
                torch.cuda.synchronize(G.dev)
        finally:
            stop.set()
            hq.put(None)
            try:
                while True:
                    dq.get_nowait()
            except queue.Empty:
                pass
            dt.join(timeout=10)
            ht.join(timeout=60)
        if S["bad"] is not None:
            S["n_em"] = min(S["n_em"], acc[0])    # tokens the checker accepted before the failure
        S["wall"] = wall0 + (time.time() - t_seg)
        res = self.progress(time.time() - t_seg, S["n_em"] - n0)
        res.update(wait_s=round(S.get("wait_s", 0.0), 2), req_feed_s=round(S.get("req_feed_s", 0.0), 2),
                   loop="v3", merge_input=merge, defer_prtf=self.defer_prtf)
        if S["bad"] is None:
            with slock:
                self.save()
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

    def _deferred_request(self, req, dreq, fail, herr):
        """host thread: a PRTF request whose input rows (the draft's bytes) were already fed -- the host
        answers it now, in stream order, from its own memory; a different answer FAILS the run there"""
        S, host = self.S, self.host
        index, want, i0 = dreq
        _, op, imm, sp = req
        if op != D.PRTF:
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
