"""The Doom verify loop with the draft and the host's token processing off the GPU's critical path.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.11

Same verdicts, counters, stream hash, frames, requests and checkpoints as doom_gpu.Verifier.run
(which runs draft -> network -> host one after the other).  Here:
  * a draft thread produces the reference chunks ahead (the reference never depends on the
    network: its tool answers its own requests), each with the events (delivered bytes) it saw;
  * the main thread feeds each chunk to the network, compares every prediction with the draft,
    commits, and hands the accepted tokens to a host thread;
  * the host thread decodes them into the host's memory / stdout and the stream hash (in order).
The main thread waits for the host thread to drain before every request (a chunk that ends in
TOOL_CALL: the host answers it from its own memory, then the input rows go through the network),
at HALT, before a checkpoint and at the end, so every host-visible effect happens in the serial
loop's order.  Frames are only detected inside requests (E1M1Tool.scan runs in READ), so the run
stops after the same chunk as the serial loop.
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np
import torch

from . import codec as C
from . import doom_frames as D
from .doom_gpu import Verifier
from .e1m1_gpu import host_frames

F = C.FRAME
M32 = 0xFFFFFFFF


def host_frames_fast(host, toks):
    """e1m1_gpu.host_frames with the memory writes vectorised (numpy): every store frame's bytes
    (one for SC, four for the word stores, addresses wrapping mod 2^32 as Mem.wb/ww) are expanded
    to (address, byte) in stream order, the LAST write of every address is kept, and the pages are
    written in place -- the same final memory as applying the writes one by one.  Same stdout
    bytes, request and prev_pc as host_frames."""
    buf = np.concatenate([np.asarray(host.frame, np.int64), toks]) if host.frame else np.asarray(toks, np.int64)
    k = len(buf) // F
    fr = buf[:k * F].reshape(k, F)
    host.frame = buf[k * F:].tolist()
    if k == 0:
        return None
    w = lambda o: fr[:, o] | (fr[:, o + 1] << 8) | (fr[:, o + 2] << 16) | (fr[:, o + 3] << 24)
    pcs = w(1)
    prev = np.concatenate([[host.prev_pc], pcs[:-1]])
    ops = getattr(host, "_ops", None)
    if ops is None:
        ops = host._ops = np.asarray([c.op for c in host.code], np.int64)
    mst = np.nonzero(fr[:, 25] == C.L_MST)[0]
    if len(mst):
        a = w(26)[mst] & M32
        v = w(30)[mst]
        sc = ops[prev[mst]] == D.SC
        nb = np.where(sc, 1, 4)
        idx = np.repeat(np.arange(len(mst)), nb)
        j = np.arange(len(idx)) - np.repeat(np.cumsum(nb) - nb, nb)
        addr = (a[idx] + j) & M32
        byte = (v[idx] >> (8 * j)) & 255
        # last write per address: stable sort by address, keep each run's final element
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
    th = np.nonzero(fr[:, 25] == C.L_THEND)[0]
    if len(th):
        host.stdout.extend(bytes(fr[th, 26].astype(np.uint8).tolist()))
    req = None
    if fr[-1, 34] == C.L_TOOL:
        op = host.code[int(prev[-1])].op
        imm = host.code[int(prev[-1])].imm
        req = ("req", op, imm, int(w(11)[-1]))
    host.prev_pc = int(pcs[-1])
    return req


class PipelinedVerifier(Verifier):
    depth = 3                                   # drafts produced ahead
    tamper_draft = None                         # (negative control) stream index of a flipped draft token
    host_frames = staticmethod(host_frames_fast)

    def run(self, chunk, max_tokens=None, frames=None, ckpt_every=1200.0, log_every=60.0, stop_at=None):
        """stop_at: stop exactly when this many tokens are accepted (chunks are shortened to end there)"""
        S, G, stream, host = self.S, self.G, self.stream, self.host
        t_seg = time.time()
        wall0, n0 = S["wall"], S["n_em"]
        last_ck = last_log = time.time()
        stopn = np.zeros(1 << 16, bool)
        stopn[[C.L_HALT, C.L_TOOL]] = True
        slock = threading.Lock()               # the stream (draft thread vs checkpoint)
        consumed = [S["n_em"]]
        dq: queue.Queue = queue.Queue(maxsize=self.depth)
        stop = threading.Event()

        def drafter():
            n = S["n_em"]
            try:
                while not stop.is_set():
                    ck = chunk if stop_at is None else min(chunk, stop_at - n)
                    if ck <= 0:
                        dq.put(None)
                        return
                    with slock:
                        full = np.array(stream(n, ck), np.int64)
                        td = self.tamper_draft            # negative control: one wrong draft token
                        if td is not None and n <= td < n + len(full):
                            full[td - n] = full[td - n] ^ 1
                        m = min(len(full), ck - 1)
                        st_ = np.nonzero(stopn[full[:m]])[0]
                        t = int(st_[0]) if len(st_) else m       # serial loop: d = draft[:t]
                        ev = {k: v for k, v in stream.events.items() if n <= k <= n + t}
                        stream.drop(min(consumed[0], n))
                    item = (n, full[:t], full[:t + 1], ev)
                    while not stop.is_set():
                        try:
                            dq.put(item, timeout=0.5)
                            break
                        except queue.Full:
                            pass
                    if len(full) <= t or full[t] == C.L_HALT:
                        return
                    n += t + 1
            except BaseException as e:          # surfaced by the main thread
                dq.put(e)

        hq: queue.Queue = queue.Queue()
        herr = []
        hdone = threading.Condition()
        pending = [0]

        def hoster():
            while True:
                item = hq.get()
                if item is None:
                    return
                new, kind = item
                th = time.time()
                try:
                    nf = len(getattr(host.tool, "frames", ()))
                    self._hash(new)
                    S["tail"] = (list(S.get("tail", [])) + [int(x) for x in new[-F:]])[-F:]
                    if kind == "halt":
                        self.host_frames(host, new[:-1])
                    else:
                        req = self.host_frames(host, new)
                        assert (req is not None) == (kind == "req"), "request framing differs from the draft's"
                        if req is not None:
                            self._req = req
                    if len(getattr(host.tool, "frames", ())) != nf:
                        herr.append(AssertionError("a frame was detected outside a request"))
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
            if herr:
                raise herr[0]

        dt = threading.Thread(target=drafter, daemon=True)
        ht = threading.Thread(target=hoster, daemon=True)
        dt.start()
        ht.start()
        self._req = None
        try:
            while S["bad"] is None and not S["halted"]:
                if max_tokens is not None and S["n_em"] >= max_tokens:
                    break
                if frames is not None and len(S["frames"]) >= frames:
                    break
                tr = time.time()
                item = dq.get()
                if isinstance(item, BaseException):
                    raise item
                if item is None:                        # stop_at reached
                    break
                n, d, exp, ev = item
                assert n == S["n_em"], (n, S["n_em"])
                S["ref_s"] += time.time() - tr
                tg = time.time()
                preds = G.feed_chunk(np.concatenate([[S["last"]], d]), commit=False).cpu().numpy()
                if len(d) and np.any(preds[:len(d)] != d):
                    j = int(np.argmax(preds[:len(d)] != d))
                    S["bad"] = dict(index=n + j, step=(n + j) // F, offset=(n + j) % F,
                                    got=int(preds[j]), expected=int(d[j]))
                    break
                if len(exp) != len(d) + 1 or preds[len(d)] != exp[-1]:
                    k = len(d)
                    S["bad"] = dict(index=n + k, step=(n + k) // F, offset=(n + k) % F,
                                    got=int(preds[k]), expected=int(exp[k]) if k < len(exp) else None)
                    break
                G.commit_pending()
                S["gpu_s"] += time.time() - tg
                new = exp
                S["n_em"] += len(new)
                S["chunks"] += 1
                S["last"] = int(new[-1])
                consumed[0] = S["n_em"]
                kind = "halt" if S["last"] == C.L_HALT else ("req" if S["last"] == C.L_TOOL else "plain")
                nf = len(getattr(host.tool, "frames", ()))
                with hdone:
                    pending[0] += 1
                hq.put((new, kind))
                if kind != "plain":
                    tw = time.time()
                    drain()
                    S["wait_s"] = S.get("wait_s", 0.0) + time.time() - tw
                    if kind == "halt":
                        S["halted"] = True
                    else:
                        req, self._req = self._req, None
                        th = time.time()
                        self._request_ev(req, ev)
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
                    with slock:
                        self.save()
                    last_ck = time.time()
            drain()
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
        S["wall"] = wall0 + (time.time() - t_seg)
        res = self.progress(time.time() - t_seg, S["n_em"] - n0)
        res.update(wait_s=round(S.get("wait_s", 0.0), 2), req_feed_s=round(S.get("req_feed_s", 0.0), 2))
        with slock:
            self.save()
        return res

    def _request_ev(self, req, ev):
        """Verifier._request, the delivered bytes compared against the draft chunk's events"""
        S, host, G = self.S, self.host, self.G
        _, op, imm, sp = req
        add = host.tool.handle(op, imm, sp, host.mem)
        want = ev.get(S["n_em"] - 1)
        if want is None or bytes(want) != bytes(add):
            S["bad"] = dict(index=S["n_em"] - 1, kind="tool_result", op=op, got=bytes(add).hex()[:64],
                            expected=None if want is None else bytes(want).hex()[:64])
            return
        i0 = host.n_input
        assert i0 + len(add) <= self.n_data + self.gap_len, "input reservation exhausted"
        B = 1 << 20
        for j0 in range(0, len(add), B):
            seg = add[j0:j0 + B]
            G.feed_chunk([C.L_IS0 + b for b in seg], positions=[self.pin + 1 + i0 + j0 + k for k in range(len(seg))])
        for k, b in enumerate(add):
            host.mem.wb(C.STDIN_BASE + i0 + k, b)
        host.n_input += len(add)
        S["reqs"] += 1
        S["input_rows"] += len(add)
