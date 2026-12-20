"""GPU teacher-forced frame evaluator, v6: v5 with fewer per-chunk costs.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.15)

v6 changes only how a chunk is set up and dispatched; every value that reaches the residual is
computed by v5's operations in v5's order:

* residual storage with a capacity: a chunk whose length differs from the previous chunk's (every
  tool request ends a chunk early) no longer frees and re-allocates the 283-lane buffer and fills it
  with zeros through torch; the storage is kept and viewed as (lanes, N), and one kernel (v5's
  k_embed) writes every lane of every row: 0 on every lane that is not an embedding lane, the
  embedding on the embedding lanes, the positional lane added -- the values of v3's
  `zeros; X[elanes] = ETe[:, toks]; X[pos] += pl` (an all-zero buffer with the same writes).
* merged positions (`MergedPositions`): a chunk may start with explicit-position rows (the input rows
  of a tool request, at their reserved positions) followed by stream rows at next_pos, next_pos+1, ...;
  the position vector is built on the device.  The verifier advances next_pos by the stream rows.

Gate: netspeed_gate.py --ev v6 (every residual lane bit-identical to v2), plus merge_gate.py (a merged
chunk == the split feeds, every residual lane).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import gpu_frames2 as G2
from .gpu_frames4 import CompactRunner
from .gpu_frames5 import FusedRunner, ext5


class MergedPositions:
    """positions of a chunk: `pre` (explicit, host array) then `n - len(pre)` consecutive positions
    from `start`"""
    __slots__ = ("pre", "start", "n")

    def __init__(self, pre, start, n):
        self.pre = np.asarray(pre, np.int64)
        self.start = int(start)
        self.n = int(n)
        assert self.n >= len(self.pre)

    def __len__(self):
        return self.n

    def min(self):
        m = self.start if self.n > len(self.pre) else None
        if len(self.pre):
            m = int(self.pre.min()) if m is None else min(m, int(self.pre.min()))
        return m

    def array(self):
        return np.concatenate([self.pre, np.arange(self.start, self.start + self.n - len(self.pre), dtype=np.int64)])


class V6Runner(FusedRunner):
    _store = None
    _zl_all = None
    _adv = 0

    # ------------------------------------------------------------------ embedding into kept storage
    def _embed5(self, toks, pos):
        N = toks.shape[0]
        X = self._xbuf
        if os.environ.get("NS6_NOSTORE") == "1":
            return FusedRunner._embed5(self, toks, pos)
        if X is not None and self._xdone and self._xlog is not None and (X.shape[1] == N or 4 * N < X.shape[1]):
            return FusedRunner._embed5(self, toks, pos)     # same length (v5's reuse) or a short chunk (temporary)
        if G2.ext() is None:
            return FusedRunner._embed5(self, toks, pos)
        self.Xs = None
        self.st = None
        self._deferred = []
        nA = self._xrows
        if self._store is None or self._store.numel() < nA * N:
            self._xbuf = None
            self._store = None
            self._store = torch.empty(nA * N, dtype=self.ET.dtype, device=self.dev)
        X = self._store[:nA * N].view(nA, N)
        if self._zl_all is None:
            el = set(self.elanes.cpu().tolist())
            self._zl_all = self._h2d(sorted(set(range(nA)) - el))
        ext5().embed(X, self._zl_all, self.elanes, self.ETe, toks, pos,
                     -1 if self.pos_lane is None else int(self._xpos), int(self.pos_mod or 0))
        self._xbuf = X
        self._xdone = False
        self._xlog = []
        from .gpu_frames3 import _RecordingExt
        if not isinstance(G2._EXT, _RecordingExt):
            G2._EXT = _RecordingExt(G2.ext())
        G2._EXT.log = (X, self._xlog)
        return X

    def reset(self):
        super().reset()
        self._store = None

    _pins6 = None

    def _upload_tokens(self, toks):
        """v5's upload through pinned memory, with two buffers that are reused only after their previous
        copy completed (an event), so the verify loop may upload a chunk while the previous one runs; a
        uint16 / int16 host array is copied as is (local ids < 2^15, checked) instead of through int64"""
        a = toks.view(np.int16) if isinstance(toks, np.ndarray) and toks.dtype in (np.uint16, np.int16) \
            else np.asarray(toks, np.int64)
        n = a.shape[0]
        assert n == 0 or (int(a.min()) >= 0 and int(a.max()) < 2 ** 15)
        if self._pins6 is None:
            self._pins6 = [[None, None], [None, None]]
            self._pin_k = 0
        self._pin_k ^= 1
        slot = self._pins6[self._pin_k]
        if slot[1] is not None:
            slot[1].synchronize()
        if slot[0] is None or slot[0].shape[0] < n:
            slot[0] = torch.empty(max(n, 1 << 16), dtype=torch.int16).pin_memory()
        slot[0][:n].numpy()[:] = a
        with torch.cuda.device(self.dev):
            t = slot[0][:n].to(self.dev, non_blocking=True)
            slot[1] = torch.cuda.Event()
            slot[1].record(torch.cuda.current_stream(self.dev))
        return t

    # ------------------------------------------------------------------ chunk with merged positions
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        """v5's feed_chunk (fast, then safe retry if a certificate failed), accepting MergedPositions"""
        self._adv = 0
        if isinstance(positions, MergedPositions):
            assert len(positions) == len(toks)
            self._adv = positions.n - len(positions.pre)
            self._pmin = positions.min()
        else:
            self._pmin = self.next_pos if positions is None else int(np.min(positions))
        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
        if not self._safe:
            preds = self._feed(toks, positions, record)
            if not int(self._fail[0]) and not self.force_retry:
                return self._finish(preds, commit)
            self.stats["safe_retries"] = self.stats.get("safe_retries", 0) + 1
            self._safe = True
            try:
                preds = self._feed(toks, positions, record)
            finally:
                self._safe = False
            return self._finish(preds, commit)
        return self._finish(self._feed(toks, positions, record), commit)

    def _feed(self, toks, positions=None, record=False):
        """v5's _feed; positions: None (next_pos, ...), an array, or MergedPositions (built on the device)"""
        import time
        self._sel = None
        self._graph_done = False
        dev = self.dev
        toks = self._upload_tokens(toks)
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        elif isinstance(positions, MergedPositions):
            mp = positions
            parts = [self._h2d(mp.pre)] if len(mp.pre) else []
            parts.append(torch.arange(mp.start, mp.start + N - len(mp.pre), dtype=torch.int64, device=dev))
            pos = torch.cat(parts) if len(parts) > 1 else parts[0]
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        t0 = time.time()
        X = self._embed5(toks, pos)
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._coll[0] != 0)
        self._lsmC = {}
        t0 = self._tick("embed", t0)
        pend = {}
        self._pend = pend
        self._memo = {}
        for li, L in enumerate(self.L):
            if L is None:
                continue
            if L["kind"] == "attn":
                self._li = li
                self._attn(L, X, pos, pend)
                t0 = self._tick(f"attn{li}", t0)
            else:
                self._ffn(L, X)
                t0 = self._tick(f"ffn{li}", t0)
        self._memo = {}
        lane, w, b = self._U5
        preds = ext5().unembed_argmax(X, lane, w, b, self.out_ids)
        t0 = self._tick("unembed", t0)
        self._pend_n = (N, positions is None)
        self._xdone = True
        if record:
            full = torch.zeros((self.D, X.shape[1]), dtype=X.dtype, device=dev)
            full[self.A] = X
            if self.st is not None and self.st[2]:
                full[self._lanesB.unsqueeze(1), self.st[1].unsqueeze(0)] = self.Xs
            self.last_X = full
        return preds

    def commit_pending(self):
        super().commit_pending()
        if self._adv:
            self.next_pos += self._adv          # the stream rows of a merged chunk (v2 advances only implicit positions)
            self._adv = 0
