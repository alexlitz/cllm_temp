"""Batched causal evaluator with proven-exact eviction, explicit row positions and unbounded
positions (chunked verify for long runs).  *[draft — AI-written, pending review]*

Same network semantics as `core.Runner(mode="fast", evict=True)` evaluated one token at a time
(checked bit for bit by `batch_u_check.py`), with the grouping of `batch.BatchRunner`:

* positions: the positional lane is `pos mod pos_mod` (unbounded builds); every ALiBi distance is
  the exact integer `r - r_i`, clipped to the head's dcap, then converted (as core.Runner);
* rows carry explicit positions.  Ordinary rows take consecutive positions; `feed_gap` feeds rows
  at positions the prompt reserved earlier (mid-run input, the v5i rule): attention is causal by
  position -- a query sees cached rows at positions <= its own;
* eviction = core.Runner's (D) dominance and (Z) zero-word rules, applied after the whole chunk
  has been evaluated (a dominated row may still be read by chunk rows older than its dominator),
  logged so `truncate` (speculation rollback) can restore it; `commit` forgets the log;
* heads whose key/value projections, flag, ALiBi constants and cap are identical (the I/O
  builds' 16 byte-memory heads) share ONE cache: every row inserts the same (key, value) into
  each of them (asserted bit for bit at every insertion), so the shared cache holds exactly the
  entries each head's own cache would hold.

Caches are slabs (numpy arrays of positions, keys, values + free list); a flag head keeps one
position-sorted list of slots, a content head a dict key -> position-sorted list of slots.
"""
from __future__ import annotations

import bisect
from typing import Dict, List, Optional, Sequence

import numpy as np

from .batch import BatchRunner
from .evict import dominance_gap


class Slab:
    def __init__(self, dk, dv, dt, cap=64):
        self.rows = np.zeros(cap, np.int64)
        self.K = np.zeros((cap, dk), dt)
        self.V = np.zeros((cap, dv), dt)
        self.free: List[int] = list(range(cap - 1, -1, -1))

    def alloc(self, m):
        if len(self.free) < m:
            cap = len(self.rows)
            new = max(2 * cap, cap + m)
            for name in ("rows", "K", "V"):
                a = getattr(self, name)
                b = np.zeros((new,) + a.shape[1:], a.dtype)
                b[:cap] = a
                setattr(self, name, b)
            self.free.extend(range(new - 1, cap - 1, -1))
        out = self.free[-m:]
        del self.free[-m:]
        return out[::-1]


class HC:
    """One (possibly shared) head cache."""

    def __init__(self, h, dk, dv, dt, evict):
        self.cam = h.support == "cam"
        self.cam_dims = list(h.cam_dims)
        self.slab = Slab(dk, dv, dt)
        self.lst: List[int] = []                 # flag heads: slots sorted by position
        self.buckets: Dict[tuple, List[int]] = {}
        self.g = dominance_gap(h, dt) if (evict and h.rho > 0) else None
        self.zero = evict and h.role == "memory"
        self.window = int(800.0 / float(h.rho)) + 1 if h.rho > 0 else None
        self.dcap = h.dcap
        self.pending: List[tuple] = []           # (slot, key) inserted in the current chunk
        self.recent: List[tuple] = []            # (slot, key) inserted since the last commit
        self.owner = None                        # (li, hi) of the inserting head
        self.check = {}                          # chunk check values for shared heads
        self.n = 0

    def bucket(self, key):
        if not self.cam:
            return self.lst
        return self.buckets.setdefault(key, [])

    def insert(self, rows, K, V):
        slots = self.slab.alloc(len(rows))
        s = self.slab
        s.rows[slots] = rows
        s.K[slots] = K
        s.V[slots] = V
        for j, sl in enumerate(slots):
            key = tuple(K[j, self.cam_dims].tolist()) if self.cam else None
            b = self.bucket(key)
            r = rows[j]
            if not b or s.rows[b[-1]] < r:
                b.append(sl)
            else:                                # an earlier position (mid-run input row)
                b.insert(bisect.bisect_left([int(s.rows[x]) for x in b], r), sl)
            self.pending.append((sl, key))
            self.recent.append((sl, key))
        self.n += len(slots)

    def remove(self, b, sl, key):
        b.remove(sl)
        self.n -= 1
        if self.cam and not b:
            del self.buckets[key]

    def evict_pending(self, log):
        """core.Runner._insert's (D) then (Z), as if each pending row had been inserted one at a
        time in position order, applied after the chunk.  Each removal is logged with the
        position of the row whose insertion caused it."""
        s = self.slab
        pend = self.pending
        self.pending = []
        if not self.cam:
            if self.g is None:
                return
            # flag heads (no Z): x is dropped by the earliest pending e with an identical key and
            # e - x >= g (sequential insertion drops it exactly there)
            b = self.lst
            if not b:
                return
            arr = np.asarray(b, np.int64)
            rows = s.rows[arr]
            KU = np.ascontiguousarray(s.K[arr]).view(np.uint8)
            groups: Dict[bytes, List[int]] = {}
            for sl, _ in pend:
                groups.setdefault(s.K[sl].tobytes(), []).append(int(s.rows[sl]))
            drop = {}
            for kb, P in groups.items():
                P = np.asarray(sorted(P), np.int64)
                same = np.all(KU == np.frombuffer(kb, np.uint8)[None, :], axis=1)
                j = np.searchsorted(P, rows + self.g, side="left")
                hit = same & (j < len(P))
                for t in np.nonzero(hit)[0]:
                    ev = int(P[j[t]])
                    if int(arr[t]) not in drop or ev < drop[int(arr[t])]:
                        drop[int(arr[t])] = ev
            if drop:
                self.lst = [x for x in b if x not in drop]
                self.n -= len(drop)
                for x, ev in sorted(drop.items(), key=lambda kv: kv[1]):
                    log.append((ev, self, None, x))
            return
        by_key: Dict[tuple, List[int]] = {}
        for sl, key in pend:
            by_key.setdefault(key, []).append(sl)
        for key, sls in by_key.items():
            b = self.buckets.get(key)
            if b is None:
                continue
            for sl in sorted(sls, key=lambda x: int(s.rows[x])):
                if sl not in b:
                    continue
                r = int(s.rows[sl])
                kb = s.K[sl].tobytes()
                if self.g is not None:
                    for x in list(b):
                        if x != sl and r - int(s.rows[x]) >= self.g and s.K[x].tobytes() == kb:
                            self.remove(b, x, key)
                            log.append((r, self, key, x))
                if self.zero and not np.any(s.V[sl]) and \
                        not any(x != sl and int(s.rows[x]) < r and s.K[x].tobytes() == kb
                                for x in b):
                    self.remove(b, sl, key)
                    log.append((r, self, key, sl))
                if key not in self.buckets:
                    break
                b = self.buckets[key]

    def truncate(self, cut):
        """drop entries at positions >= cut.  Only rows fed since the last commit can be at
        such positions, so only those (self.recent) are examined."""
        s = self.slab
        dead = []
        if not self.cam:            # position-sorted: the rolled-back entries are the tail
            b = self.lst
            while b and s.rows[b[-1]] >= cut:
                b.pop()
                self.n -= 1
        for sl, key in self.recent:
            if s.rows[sl] < cut:
                continue
            if self.cam:
                b = self.buckets.get(key)
                if b is not None and sl in b:
                    self.remove(b, sl, key)
            dead.append(sl)
        self.recent = [(sl, key) for sl, key in self.recent if s.rows[sl] < cut]
        s.free.extend(dead)
        self.pending = []

    def restore(self, key, sl):
        s = self.slab
        b = self.bucket(key)
        b.insert(bisect.bisect_left([int(s.rows[x]) for x in b], int(s.rows[sl])), sl)
        self.n += 1


def _share_key(layer_heads, hd, h):
    return (h.support, h.rho, h.dcap, h.flag_dim, tuple(h.cam_dims), h.role,
            hd["K"].tobytes(), hd["kb"].tobytes(), hd["V"].tobytes())


class EvictBatchRunner(BatchRunner):
    def __init__(self, net, step_lane: str = "ROLE_END_0", record: bool = False, evict=True,
                 share=True):
        super().__init__(net, step_lane=step_lane, record=record)
        dt = self.dt
        self.evict = evict
        self.hc = []
        groups: Dict[tuple, HC] = {}
        for li, (kind, layer) in enumerate(net.layers):
            if kind != "attn":
                self.hc.append(None)
                continue
            lc = []
            for hi, hd in enumerate(layer["heads"]):
                h = hd["h"]
                key = _share_key(layer, hd, h) if (share and h.role == "memory") else None
                if key is not None and key in groups:
                    lc.append(groups[key])
                    continue
                c = HC(h, hd["K"].shape[0], hd["V"].shape[0], dt, evict)
                c.owner = (li, hi)
                if key is not None:
                    groups[key] = c
                lc.append(c)
            self.hc.append(lc)
        self.cache = None                         # (the parent's caches are not used)
        self.pos_mod = net.pos_mod
        self.next_pos = 0
        self.n_fixed = 0                          # rows before this count are never rolled back
        self.log: List[tuple] = []
        self.n_dom = self.n_zero = 0

    # ------------------------------------------------------------------ feeding --
    def feed_many(self, toks: Sequence[int], positions=None) -> np.ndarray:
        net, dt = self.net, self.dt
        N = len(toks)
        if positions is None:
            pos = np.arange(self.next_pos, self.next_pos + N, dtype=np.int64)
        else:
            pos = np.asarray(positions, np.int64)
            assert len(pos) == N
        toks = np.asarray(toks, np.int64)
        if getattr(self, "_buf", None) is None or len(self._buf) < N:
            self._buf = np.zeros((max(N, 64), net.D), dt)
        X = self._buf[:N]
        assert toks.min() >= 0 and toks.max() < len(net.E)
        np.take(net.E, toks, axis=0, out=X, mode="clip")
        if net.pos is not None:
            X[:, net.pos] += (pos % self.pos_mod if self.pos_mod else pos).astype(dt)
        self._chunk_id = getattr(self, "_chunk_id", 0) + 1
        for li, (kind, layer) in enumerate(net.layers):
            if self.L[li] is None and kind == "attn":
                continue
            if kind == "attn":
                self._attn(li, layer, X, pos)
            else:
                self._ffn(li, layer, X)
        if self.record:
            self.residuals.extend(list(X.copy()))
        self.last_x = X[-1].copy()
        logits = X[:, self.Ul] @ self.UT + net.ub
        self.n += N
        if positions is None:
            self.next_pos += N
        if self.evict:
            seen = set()
            for lc in self.hc:
                if lc is None:
                    continue
                for c in lc:
                    if id(c) not in seen:
                        seen.add(id(c))
                        if c.pending:
                            k0 = len(self.log)
                            c.evict_pending(self.log)
                            self.n_dom += sum(1 for e in self.log[k0:] if e[1] is c)
        else:
            for lc in self.hc:
                for c in lc or ():
                    c.pending = []
        return net.out_ids[np.argmax(logits, axis=1)]

    def feed_gap(self, toks, positions):
        """mid-run input rows at reserved earlier positions (never rolled back)."""
        assert not self.log or self.n == self.n_fixed, "feed_gap inside an uncommitted round"
        out = self.feed_many(toks, positions)
        self.commit()
        return out

    def _attn(self, li, layer, X, pos):
        dt = self.dt
        N = len(X)
        G = self.L[li]
        Xin = X[:, G["inl"]]
        kall = Xin @ G["KcT"] + layer["kb"]
        vall = Xin @ G["VcT"]
        qall = None
        stepm = None
        adds = []
        for hi, hd in enumerate(layer["heads"]):
            h = hd["h"]
            c = self.hc[li][hi]
            k = kall[:, hd["ks"]]
            fl = k[:, h.flag_dim]
            sup = np.nonzero(fl != 0)[0]
            if len(sup):
                if not np.all(fl[sup] == 1):
                    raise AssertionError(f"{h.name}: support flag != 1")
                vs = vall[sup, hd["vs"]]
                ks = k[sup]
                if c.owner == (li, hi) or c.check.get("chunk") != self._chunk_id:
                    if c.owner != (li, hi):
                        raise AssertionError(f"{h.name}: shared cache inserted out of order")
                    c.insert(pos[sup], ks, vs)
                    c.check = dict(chunk=self._chunk_id, rows=pos[sup].copy(), K=ks.copy(),
                                   V=vs.copy())
                else:                              # shared: must be the owner's entries
                    ck = c.check
                    if not (np.array_equal(ck["rows"], pos[sup]) and
                            ck["K"].tobytes() == np.ascontiguousarray(ks).tobytes() and
                            ck["V"].tobytes() == np.ascontiguousarray(vs).tobytes()):
                        raise AssertionError(f"{h.name}: shared cache entry differs")
            elif c.owner == (li, hi):
                c.check = dict(chunk=self._chunk_id, rows=pos[:0].copy(), K=k[:0].copy(),
                               V=vall[:0, hd["vs"]].copy())
            elif len(c.check.get("rows", ())) and c.check.get("chunk") == self._chunk_id:
                raise AssertionError(f"{h.name}: shared cache entry differs (no support rows)")
            if c.n == 0:
                continue
            if h.step:
                if stepm is None:
                    stepm = np.nonzero(self._stepmask(X))[0]
                qi = stepm
                if not len(qi):
                    continue
            else:
                qi = np.arange(N)
            if qall is None:
                qall = Xin @ G["QcT"] + layer["qb"]
            q = qall[qi, hd["qs"]]
            r = pos[qi]
            s = c.slab
            if not c.cam:
                lst = c.lst
                rows = s.rows[lst]
                last = np.searchsorted(rows, r, side="right") - 1
                ok = last >= 0
                if not ok.any():
                    continue
                if not ok.all():
                    qi, q, r, last = qi[ok], q[ok], r[ok], last[ok]
                if c.window is not None:
                    lo = np.searchsorted(rows, rows[last] - c.window, side="left")
                else:
                    lo = np.zeros_like(last)
                W = int((last - lo).max()) + 1
                idx = lo[:, None] + np.arange(W)[None, :]
                valid = idx <= last[:, None]
                if valid.all():
                    valid = None
                idxc = idx if valid is None else np.where(valid, idx, 0)
                slots = np.asarray(lst, np.int64)[idxc]
            else:
                qa = q[:, list(h.cam_qdims)] * dt(h.cam_qscale)
                sels, keep = [], []
                for j, key in enumerate(map(tuple, qa.tolist())):
                    b = c.buckets.get(key)
                    if not b:
                        continue
                    rr = r[j]
                    hi_ = len(b)
                    while hi_ > 0 and s.rows[b[hi_ - 1]] > rr:
                        hi_ -= 1
                    if hi_ == 0:
                        continue
                    sels.append(b[:hi_])
                    keep.append(j)
                if not keep:
                    continue
                keep = np.array(keep)
                qi, q, r = qi[keep], q[keep], r[keep]
                W = max(len(x) for x in sels)
                slots = np.zeros((len(sels), W), np.int64)
                valid = np.zeros((len(sels), W), bool)
                for j, x in enumerate(sels):
                    slots[j, :len(x)] = x
                    valid[j, :len(x)] = True
                if valid.all():
                    valid = None
            Kw = s.K[slots]
            d = r[:, None] - s.rows[slots]
            if c.dcap:
                d = np.minimum(d, c.dcap)
            logits = np.einsum("nwd,nd->nw", Kw, q) - hd["rho"] * d.astype(dt)
            if valid is not None:
                logits = np.where(valid, logits, -np.inf)
            m = np.maximum(dt(0.0), logits.max(axis=1))
            e = np.exp(logits - m[:, None])
            den = np.exp(-m) + e.sum(axis=1)
            w = e / den[:, None]
            out = np.einsum("nw,nwd->nd", w, s.V[slots])
            hg = G["heads"][hi]
            adds.append((qi, hg["outl"], out @ hg["OcT"]))
        for qi, outl, contrib in adds:
            X[np.ix_(qi, outl)] += contrib

    # ------------------------------------------------------------------ rollback --
    def truncate(self, n: int):
        assert self.n_fixed <= n <= self.n, (self.n_fixed, n, self.n)
        cut = self.next_pos - (self.n - n)
        seen = set()
        for lc in self.hc:
            for c in lc or ():
                if id(c) not in seen:
                    seen.add(id(c))
                    c.truncate(cut)
        keep = []
        for e in self.log:                  # (the log is not ordered by evictor across heads)
            r, c, key, sl = e
            if r < cut:
                keep.append(e)
            elif int(c.slab.rows[sl]) < cut:
                c.restore(key, sl)
        self.log = keep
        if self.record:
            del self.residuals[n:]
        self.next_pos = cut
        self.n = n

    def commit(self):
        """every row fed so far is final: free the slots the log kept for rollback."""
        for r, c, key, sl in self.log:
            c.slab.free.append(sl)
        self.log = []
        for lc in self.hc:
            for c in lc or ():
                c.recent = []
        self.n_fixed = self.n

    def cache_rows(self):
        seen, n = set(), 0
        for lc in self.hc:
            for c in lc or ():
                if id(c) not in seen:
                    seen.add(id(c))
                    n += c.n
        return n

    def cache_by_role(self):
        seen, per = set(), {}
        for li, lc in enumerate(self.hc):
            for hi, c in enumerate(lc or ()):
                if id(c) not in seen:
                    seen.add(id(c))
                    role = self.net.layers[li][1]["heads"][hi]["h"].role
                    per[role] = per.get(role, 0) + c.n
        return per

    # ------------------------------------------------------------------ checkpoint --
    def state(self):
        caches = []
        seen = {}
        for li, lc in enumerate(self.hc):
            for hi, c in enumerate(lc or ()):
                if id(c) in seen:
                    continue
                seen[id(c)] = 1
                s = c.slab
                caches.append(dict(owner=c.owner, rows=s.rows, K=s.K, V=s.V, free=s.free,
                                   lst=c.lst, buckets=c.buckets, n=c.n))
        assert not self.log, "checkpoint inside an uncommitted round"
        return dict(caches=caches, n=self.n, next_pos=self.next_pos, n_dom=self.n_dom)

    def load(self, st):
        by_owner = {tuple(cs["owner"]): cs for cs in st["caches"]}
        seen = set()
        for lc in self.hc:
            for c in lc or ():
                if id(c) in seen:
                    continue
                seen.add(id(c))
                cs = by_owner[tuple(c.owner)]
                c.slab.rows, c.slab.K, c.slab.V, c.slab.free = cs["rows"], cs["K"], cs["V"], cs["free"]
                c.lst, c.buckets, c.n = cs["lst"], cs["buckets"], cs["n"]
        self.n = self.n_fixed = st["n"]
        self.next_pos = st["next_pos"]
        self.n_dom = st["n_dom"]
