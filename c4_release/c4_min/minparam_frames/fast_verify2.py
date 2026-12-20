"""Two GPUs, two processes: every long chunk split in two halves of rows, evaluated concurrently.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.11

Same split as gpu_frames2.TwoGpuRunner (rows [0, h) on GPU a, [h, N) on GPU b, lock step per
attention sublayer: b's rows attend to a's support entries, which a exports at every attention
sublayer before b's lookups there), but GPU b is driven by its own process, so the two halves do
not share one Python interpreter lock.  Exactness is by construction (b sees exactly the support
entries a single runner would see: the accepted cache plus every earlier row of the chunk), and
it is checked twice:
  * every prediction of both halves is compared with the draft (the verify loop);
  * after every chunk both GPUs must hold bit-identical caches (an exact integer checksum of every
    cache's positions, keys and values; GpuFrameRunner2 caches are what the next chunk attends to,
    so a corrupted transfer or a diverging merge stops the run at the chunk where it happens).
Cross-GPU copies go through host memory (the direct peer copy returns zeros on this machine).
"""
from __future__ import annotations

import os
import queue
import time

import numpy as np
import torch
import torch.multiprocessing as mp

# shorter chunks (input rows, short tails) run whole on both GPUs (NS_SPLIT_MIN: gates split small chunks too)
SPLIT_MIN = int(os.environ.get("NS_SPLIT_MIN", 1 << 16))


def cache_checksum(G) -> list:
    """exact per-cache checksum: row count and wrapping int64 sums of the raw bits"""
    from .doom_gpu import unique_caches
    out = []
    for c in unique_caches(G):
        parts = [c.n, int(c.pos.sum().item()) if c.n else 0]
        for t in (c.K, c.V):
            b = t.contiguous().view(torch.int64 if t.dtype == torch.float64 else torch.int32).to(torch.int64)
            w = torch.arange(1, b.shape[1] + 1, device=b.device, dtype=torch.int64) if b.dim() == 2 else 1
            parts.append(int((b * w).sum().item()) if c.n else 0)
        out.append(tuple(parts))
    return out


def _cpu(t):
    return tuple(x.detach().cpu() for x in t)


def _worker(kind, dev, ev, cmd_q, res_q, ab_q, ba_q, moe):
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        torch.set_num_threads(2)
        from .doom_gpu import make_runner, unique_caches
        from .doom_run import build_net
        spec, net = build_net(kind, moe=moe) if moe else build_net(kind)
        B = make_runner(net, dev, ev=ev)
        res_q.put(("ready", spec.fingerprint()))
        tamper = None
        tamper_cache = False
        while True:
            cmd = cmd_q.get()
            op = cmd[0]
            if op == "stop":
                return
            if op == "load":
                for c, d in zip(unique_caches(B), cmd[1], strict=True):
                    c.pos, c.K, c.V, c.hk = (torch.as_tensor(d[k]).to(B.dev) for k in ("pos", "K", "V", "hk"))
                    c._grp = None
                B._smax = {}
                res_q.put(("ok",))
            elif op == "tamper":
                tamper = cmd[1]
                res_q.put(("ok",))
            elif op == "feed":
                _, toks, pos, split, record = cmd
                btail = {}
                if split:
                    cnt = [0]
                    done = [False]

                    def imp(li, own):
                        k, t = ab_q.get(timeout=600)
                        assert k == (li, own), (k, li, own)
                        t = tuple(x.to(B.dev) for x in t)
                        cnt[0] += 1
                        if tamper and cnt[0] >= tamper and t[2].numel() and not done[0]:
                            t = (t[0], t[1], t[2].clone())
                            t[2].view(-1)[-1] += 1.0                # one value of the newest support entry
                            done[0] = True
                            import sys
                            print(f"[worker] tampered transfer {cnt[0]} {k}", file=sys.stderr, flush=True)
                        return t
                    B.imp = imp
                    B.export = lambda li, own, t: btail.__setitem__((li, own), _cpu(t))
                else:
                    B.imp = None
                    B.export = None
                p = B.feed_chunk(toks, positions=pos, commit=False, record=record)
                B.imp = B.export = None
                res_q.put(("fed", p.cpu(), btail if split else None,
                           B.last_X.T.cpu().numpy() if record else None))
            elif op == "tamper_cache":
                tamper_cache = True
                res_q.put(("ok",))
            elif op == "commit":
                B.commit_pending()
                if tamper_cache:                # negative control: b's accepted state diverges silently
                    c = max(unique_caches(B), key=lambda c: c.n)
                    c.V = c.V.clone()
                    c.V.view(-1)[-1] += 1.0
                    tamper_cache = False
                res_q.put(("committed", cache_checksum(B) if cmd[1] else None))
            elif op == "stats":
                res_q.put(("stats", {k: v for k, v in B.stats.items() if isinstance(v, int)},
                           torch.cuda.max_memory_allocated(B.dev)))
    except BaseException as e:      # pragma: no cover
        import traceback
        res_q.put(("error", repr(e), traceback.format_exc()))


class TwoGpuProc:
    """drop-in for the verify loop's runner: feed_chunk / commit_pending / caches / next_pos"""

    def __init__(self, net, kind, devs, ev=None, moe=False, check_every=1):
        from .doom_gpu import make_runner
        ctx = mp.get_context("spawn")
        self.cmd_q, self.res_q, self.ab_q, self.ba_q = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=_worker, args=(kind, devs[1], ev, self.cmd_q, self.res_q, self.ab_q,
                                                      self.ba_q, moe), daemon=True)
        self.proc.start()
        self.A = make_runner(net, devs[0], ev=ev)
        r = self._get()
        assert r[0] == "ready" and r[1] == net.spec.fingerprint(), r
        self.dev = self.A.dev
        self.prof = None
        self.check_every = check_every
        self.nchunks = 0
        self.stats = self.A.stats
        self.stats.update(split_chunks=0, whole_chunks=0, checksum_checks=0, xfer_s=0.0)
        self._b = None

    # ------------------------------------------------------------- plumbing
    def _get(self, timeout=3600):
        r = self.res_q.get(timeout=timeout)
        if r[0] == "error":
            raise RuntimeError("GPU b worker failed: " + r[1] + "\n" + r[2])
        return r

    def close(self):
        try:
            self.cmd_q.put(("stop",))
            self.proc.join(timeout=30)
        except Exception:
            pass

    @property
    def caches(self):
        return self.A.caches

    @property
    def L(self):
        return self.A.L

    @property
    def next_pos(self):
        return self.A.next_pos

    @next_pos.setter
    def next_pos(self, v):
        self.A.next_pos = v

    @property
    def n(self):
        return self.A.n

    @n.setter
    def n(self, v):
        self.A.n = v

    def cache_rows(self):
        return self.A.cache_rows()

    def sync_to_worker(self):
        """GPU b's caches := GPU a's (after a checkpoint load or a CPU prefill), staged via host"""
        from .doom_gpu import save_caches
        self.cmd_q.put(("load", save_caches(self.A)))
        assert self._get()[0] == "ok"
        self.A._smax = {}

    def load_cpu_runner(self, R):
        self.A.load_cpu_runner(R)
        self.sync_to_worker()

    def tamper_cache_next(self):
        """negative control: after the next commit GPU b changes one value of its largest cache"""
        self.cmd_q.put(("tamper_cache",))
        assert self._get()[0] == "ok"

    def tamper_next(self, k):
        """negative control: GPU b adds 1 to one value of the k-th support-entry transfer it receives"""
        self.cmd_q.put(("tamper", k))
        assert self._get()[0] == "ok"

    # ------------------------------------------------------------- evaluation
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        toks = np.asarray(toks, np.int64)
        N = len(toks)
        pos = np.arange(self.A.next_pos, self.A.next_pos + N) if positions is None else np.asarray(positions, np.int64)
        split = N >= SPLIT_MIN
        h = N // 2 if split else N
        A = self.A
        if split:
            self.stats["split_chunks"] += 1
            self.cmd_q.put(("feed", toks[h:], pos[h:], True, record))
            xs = [0.0]

            def export(li, own, t):
                t0 = time.time()
                self.ab_q.put(((li, own), _cpu(t)))         # .cpu() synchronises a's stream first
                xs[0] += time.time() - t0
            A.export = export
            A.imp = None
            try:
                pa = A.feed_chunk(toks[:h], positions=pos[:h], commit=False, record=record)
            finally:
                A.export = None
            self.stats["xfer_s"] += xs[0]
        else:
            self.stats["whole_chunks"] += 1
            self.cmd_q.put(("feed", toks, pos, False, False))
            pa = A.feed_chunk(toks, positions=pos, commit=False, record=record)
        r = self._get()
        assert r[0] == "fed"
        self._b = r[2]
        self._split = split
        self._adv = (N, positions is None)
        preds = torch.cat([pa.cpu(), r[1]]) if split else pa.cpu()
        if record:
            xa = A.last_X.T.cpu().numpy()
            self.last_X_rows = np.concatenate([xa, r[3]]) if split else xa
        if commit:
            self.commit_pending()
        return preds

    def commit_pending(self):
        A = self.A
        check = (self.nchunks % self.check_every) == 0
        self.cmd_q.put(("commit", check))
        if self._b is not None:
            # a's pending entries are its own half; append b's own entries (b already holds a ++ b)
            bown = {own: t for (li, own), t in self._b.items()}
            for cid, (c, cp, cK, cV) in list(A._pend.items()):
                t = bown.get(c.owner)
                if t is not None:
                    bp, bK, bV = (x.to(A.dev) for x in t)
                    A._pend[cid] = (c, torch.cat([cp, bp]), torch.cat([cK, bK]), torch.cat([cV, bV]))
        A.commit_pending()                    # a fed its rows at explicit positions: n += its own rows
        N, adv = self._adv
        if self._split:
            A.n += N - N // 2
        if adv:
            A.next_pos += N
        r = self._get()
        assert r[0] == "committed"
        if check:
            self.stats["checksum_checks"] += 1
            ca = cache_checksum(A)
            if ca != r[1]:
                raise AssertionError("two-GPU state check: the GPUs' caches differ after chunk "
                                     f"{self.nchunks} (a {ca[:3]}... b {r[1][:3]}...)")
        self.nchunks += 1
        self._b = None

    def reset(self):
        """empty caches on both GPUs (a fresh context)"""
        self.A.reset()
        self.sync_to_worker()
        self.nchunks = 0

    def worker_stats(self):
        self.cmd_q.put(("stats",))
        r = self._get()
        return r[1], r[2]


def make_two_gpu(net, kind, devs, ev=None):
    G = TwoGpuProc(net, kind, devs, ev=ev)
    return G
