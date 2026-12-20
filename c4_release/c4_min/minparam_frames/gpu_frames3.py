"""GPU teacher-forced frame evaluator, v3: winner-first attention with a per-query exactness
certificate, incremental eviction merge.  *[draft — AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.11)

Same network, same candidate sets and the same arithmetic on every value that reaches the residual
as gpu_frames2.GpuFrameRunner2 (+ doom_gpu's unbounded rule for capped content heads).  What changes
is how many cached rows a lookup touches:

* v2 gathers, for every query, a window of up to W candidate rows (W = the widest window present in
  the batch: up to 800/rho + 1 positions, every cached entry of the key for capped content heads past
  the cap) and runs softmax1 over all of them.
* v3 evaluates the query's LATEST candidate (the newest support row at or before it, with the query's
  key for content heads) and certifies, per query, that every OTHER candidate's weight is exactly 0:
  every other candidate is older, so its ALiBi distance is >= d1 (the distance of the second newest
  candidate) and its content score is <= B(q) = sum_j |q_j| * max_i |K_ij| (max over the group's
  entries); if  B(q) - rho*min(d1, cap) - m <= -(U + slack)  with m = max(0, l_latest), the
  computed exp(l_i - m) of every other candidate is exactly 0 (U: the device's exp underflow point,
  measured at start-up on a grid well past it; slack: a generous bound on the rounding of the
  computed logits).  Then softmax1's output is e/(exp(-m)+e) * V_latest, which is what v2 computes
  (its other terms are exact zeros: adding them changes no bit).  A query with no second candidate
  needs no bound.  Every query whose certificate fails is evaluated by the v2 window code itself.
  So the result is v2's for every query, by construction plus the certificate, not by assumption;
  the head proofs (fdoom-*-heads: every head one-hot) are why the certificate almost always holds.
* the eviction merge after a chunk inserts the chunk's support rows into the sorted base instead of
  re-sorting the whole cache, and evicts only within the key groups the chunk touched (other groups'
  entries cannot change status: (D) and (Z) depend only on entries with the same full key).
"""
from __future__ import annotations

import numpy as np
import torch

from . import gpu_frames2 as G2
from .doom_gpu import UnboundedRunner
from .gpu_frames import _hash_cols, keyspace


_EXT3 = None


def ext3():
    """helper kernels (cuda/ns3.cu), compiled once with the same toolchain as gpu_frames2.ext()"""
    global _EXT3
    if _EXT3 is None:
        import os
        G2.ext()                         # sets the toolchain environment
        from torch.utils.cpp_extension import load
        import hashlib
        here = os.path.dirname(os.path.abspath(__file__))
        src = os.path.join(here, "cuda", "ns3.cu")
        tag = hashlib.sha256(open(src, "rb").read()).hexdigest()[:10]     # one build per source text
        _EXT3 = load(name="rv_ns3_" + tag, sources=[src],
                     extra_cuda_cflags=["--fmad=false", "-ccbin", "g++-15", "-O3"], extra_cflags=["-O2"])
    return _EXT3


def merge_sorted(base, new, maxrun=64):
    """base and new: (pos, K, V, hk), each sorted by (hk, pos), no (hk, pos) pair in both.
    Returns the union sorted by (hk, pos) -- the order Cache.combined produces by two stable
    argsorts of the concatenation -- by inserting new into base.  None if some hash run of base
    that a new entry falls into is longer than maxrun (the caller then sorts)."""
    bpos, bK, bV, bhk = base
    npos, nK, nV, nhk = new
    n, m = bpos.shape[0], npos.shape[0]
    if m == 0:
        return base
    lo = torch.searchsorted(bhk, nhk)
    hi = torch.searchsorted(bhk, nhk, right=True)
    run = hi - lo
    W = int(run.max().item()) if n else 0
    if W > maxrun:
        return None
    p = lo.clone()
    for w in range(W):
        j = (lo + w).clamp(max=max(n - 1, 0))
        p += ((w < run) & (bpos[j] < npos)).to(torch.int64)
    dev = bpos.device
    nf = p + torch.arange(m, device=dev)
    isn = torch.zeros(n + m, dtype=torch.bool, device=dev)
    isn[nf] = True
    bf = torch.nonzero(~isn).squeeze(1)

    def put(b, x):
        out = torch.empty((n + m,) + tuple(b.shape[1:]), dtype=b.dtype, device=dev)
        out[bf] = b
        out[nf] = x
        return out
    return put(bpos, npos), put(bK, nK), put(bV, nV), put(bhk, nhk)


def sort_new(c, cpos, cK, cV):
    """chunk entries with their cam hash, sorted by (hk, pos)"""
    chk = c.key_hash(cK)
    o = torch.argsort(cpos, stable=True)
    o = o[torch.argsort(chk[o], stable=True)]
    return cpos[o], cK[o], cV[o], chk[o]


def combined_fast(c, cpos, cK, cV):
    """Cache.combined without re-sorting the base"""
    if cpos.shape[0] == 0:
        return c.pos, c.K, c.V, c.hk
    r = merge_sorted((c.pos, c.K, c.V, c.hk), sort_new(c, cpos, cK, cV))
    return r if r is not None else c.combined(cpos, cK, cV)


def evict_merge_fast(c, cpos, cK, cV):
    """Cache.evict_merge for a content cache whose base is already fully evicted (every earlier
    merge ran the rules over all entries): (D) and (Z) decide an entry from the entries with the
    same full key only, so only the hash groups the chunk touches can change.  Those groups'
    base entries and the chunk's entries go through Cache.evict_merge itself; the result is
    inserted back into the untouched remainder (disjoint hashes)."""
    import copy
    if cpos.shape[0] == 0:
        return
    nw = sort_new(c, cpos, cK, cV)
    uh = torch.unique(nw[3])
    lo = torch.searchsorted(c.hk, uh)
    hi = torch.searchsorted(c.hk, uh, right=True)
    cnt = hi - lo
    n = c.pos.shape[0]
    aff = torch.zeros(n, dtype=torch.bool, device=c.pos.device)
    tot = int(cnt.sum().item())
    if tot:
        start = torch.repeat_interleave(lo, cnt)
        off = torch.arange(tot, device=c.pos.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        aff[start + off] = True
    t = copy.copy(c)
    t.pos, t.K, t.V, t.hk = c.pos[aff], c.K[aff], c.V[aff], c.hk[aff]
    Cache_evict_merge(t, nw[0], nw[1], nw[2])        # the v2 rules on the touched groups
    keep = ~aff
    r = merge_sorted((c.pos[keep], c.K[keep], c.V[keep], c.hk[keep]), (t.pos, t.K, t.V, t.hk), maxrun=0)
    assert r is not None
    c.pos, c.K, c.V, c.hk = r
    c._grp = None


def Cache_evict_merge(c, cpos, cK, cV):
    from .gpu_frames import Cache
    return Cache.evict_merge(c, cpos, cK, cV)


class _RecordingExt:
    """gpu_frames2.ext() stand-in during a v3 chunk: records which (lanes, rows) of the residual
    were written, so the next chunk can reuse the buffer after zeroing exactly those entries"""

    def __init__(self, real):
        self.real = real
        self.log = None

    def splin(self, *a):
        return self.real.splin(*a)

    def addto(self, X, outl, rows, Y):
        if self.log is not None and X is self.log[0]:
            self.log[1].append((outl, rows))
        return self.real.addto(X, outl, rows, Y)


def device_underflow(dev, dtype) -> float:
    """smallest x on a 1/64 grid such that torch.exp(-y) == 0 on this device for EVERY grid y in
    [x, x + 4096] (so any computed exponent <= -x underflows to exactly 0 here)"""
    ys = torch.arange(0, 4096 * 64 + 1, dtype=torch.float64, device=dev) / 64.0
    for x0 in range(60, 1000):
        y = (x0 + ys).to(dtype)
        if bool((torch.exp(-y) == 0).all()):
            # refine down to the 1/64 grid
            x = float(x0)
            while x > x0 - 1 and bool((torch.exp(-((x - 1 / 64) + ys).to(dtype)) == 0).all()):
                x -= 1 / 64
            return x
    raise RuntimeError("no exp underflow point found")


class FastRunner(UnboundedRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        dt = torch.float64 if self.net.spec.dtype == np.float64 else torch.float32
        self.Udev = device_underflow(self.dev, dt)
        self.eps = float(torch.finfo(dt).eps)    # rounding allowance per operation (see _cert)
        self.stats.update(cert_fail=0)
        sp = self.net.spec
        emb = sorted({sp.lanes[l] for lin in sp.embed.values() for l, _ in lin} |
                     ({self.pos_lane} if self.pos_lane is not None else set()))
        self.elanes = torch.as_tensor(emb, dtype=torch.int64, device=self.dev)
        self.ETe = self.ET[self.elanes].contiguous()
        self._xrows, self._xpos = self.D, self.pos_lane     # residual rows / positional lane (v4 remaps)
        self._xbuf = None
        self._xlog = None
        self._lid = {id(L): li for li, L in enumerate(self.L) if L is not None}
        self._step_ready = int(sp.ready.get(sp.step_lane, 10 ** 9)) if sp.step_lane else 10 ** 9
        self._sel = None
        self.mixed_plan = any(L is not None and L["kind"] == "ffn" and len(L["parts"]) > 1 for L in self.L)
        import os
        self._graph = None
        self._graph_done = False
        self._graph_tries = 0
        self._graph_max_tries = int(os.environ.get("NS_GRAPH_TRIES", "3"))
        if os.environ.get("NS_GRAPH") == "1" and not self.mixed_plan:
            seg = self._graph_segment()
            if len(seg) >= 8:
                self._graph = dict(seg=seg, set=set(seg), cg=None, X=None, nst=None, st=None, log=None)
        # every own head's key-flag map of an attention sublayer stacked into one sparse map
        self._stackF = {}
        for L in self.L:
            if L is None or L["kind"] != "attn":
                continue
            hs = [hd for hd in L["heads"] if hd["own"]]
            if len(hs) < 2:
                continue
            Fs = [hd["F"] for hd in hs]
            P = max(f.P for f in Fs)
            dev = self.dev
            lane = torch.zeros((len(Fs), P), dtype=torch.int64, device=dev)
            w = torch.zeros((len(Fs), P), dtype=Fs[0].w.dtype, device=dev)
            b = torch.zeros(len(Fs), dtype=Fs[0].w.dtype, device=dev)
            for i, f in enumerate(Fs):
                lane[i, :f.P] = f.lane[0]
                w[i, :f.P] = f.w[0]
                if f.b is not None:
                    b[i] = f.b[0]
            st = object.__new__(G2.SpLin)
            st.P, st.out, st.lane, st.w, st.b, st.nnz = P, len(Fs), lane, w, b, sum(f.nnz for f in Fs)
            self._stackF[id(L)] = (st, hs)
        self._sup = {}
        self.block = 1 << 19             # unembedding row block (v2: 2^16); per-row arithmetic unchanged
        # step-row FFN parts: the same sparse maps re-indexed onto a compact copy of their input lanes
        self._compact = {}
        for L in self.L:
            if L is None or L["kind"] != "ffn" or len(L["parts"]) != 1:
                continue
            g = L["parts"][0][0]["all"]
            if g is None:
                continue
            maps = [g["Win"]] + ([g["Wg"]] if g["Wg"] is not None else []) + [Ks for _, Ks in g["sinks"]]
            inl = torch.unique(torch.cat([m.lane.reshape(-1) for m in maps]))

            def remap(m):
                r = object.__new__(G2.SpLin)
                r.P, r.out, r.w, r.b, r.nnz = m.P, m.out, m.w, m.b, m.nnz
                r.lane = torch.searchsorted(inl, m.lane)
                return r
            self._compact[id(g)] = dict(inl=inl, Win=remap(g["Win"]),
                                        Wg=remap(g["Wg"]) if g["Wg"] is not None else None,
                                        sinks=[(i, remap(Ks)) for i, Ks in g["sinks"]])

    # ------------------------------------------------------------------ attention sublayer
    export_batch = None     # two-GPU: f(li, {owner: (pos, K, V)}) -- this sublayer's own support entries
    imp_batch = None        # two-GPU: f(li) -> {owner: (pos, K, V)} of the earlier rows (other GPU)

    def _attn(self, L, X, pos, pend):
        """gpu_frames2's attention sublayer, reorganised: (1) the support rows of all own heads from
        one stacked flag map and one nonzero; (2) every own head's K/V on its support rows -- all of
        them before any lookup (they read only the residual at the sublayer's input, which no head
        changes until the adds at the end), so a two-GPU split sends one message per sublayer;
        (3) the lookups and the adds exactly as v2.  The flag sums are v2's (padding terms are exact
        zeros; only the sign of a zero flag could differ, and a zero flag is 'not support' either way)."""
        if self.export is not None or self.imp is not None:
            return super()._attn(L, X, pos, pend)            # the per-head protocol (TwoGpuRunner)
        heads = L["heads"]
        sf = self._stackF.get(id(L))
        sups = {}
        if sf is not None:
            st, hs = sf
            fl = st(X)
            nz = torch.nonzero(fl != 0)
            cnt = torch.bincount(nz[:, 0], minlength=len(hs)).tolist()
            for hd, f, rows in zip(hs, fl, torch.split(nz[:, 1], cnt)):
                sups[id(hd)] = (f, rows)
        own = {}
        for hd in heads:
            if not hd["own"]:
                continue
            f, sup = sups.get(id(hd)) or G2.GpuFrameRunner2._support(self, hd, X)
            if self.check and sup.numel() and not bool((f[sup] == 1).all()):
                raise AssertionError(f"{hd['h'].name}: support flag != 1")
            own[hd["cache"].owner] = (pos[sup], hd["K"](X, sup).T.contiguous(), hd["V"](X, sup).T.contiguous())
        if self.export_batch is not None:
            self.export_batch(self._li, own)
        if self.imp_batch is not None:
            got = self.imp_batch(self._li)
            own = {k: (torch.cat([got[k][0], t[0]]), torch.cat([got[k][1], t[1]]), torch.cat([got[k][2], t[2]]))
                   for k, t in own.items()}
        stepm = None
        adds = []
        todo = {}
        for hd in heads:
            c = hd["cache"]
            if hd["own"]:
                ps, ks, vs = own[c.owner]
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            else:
                ps, ks, vs = c._chunk
                if self.check and self.imp_batch is None:
                    fl1, sup = G2.GpuFrameRunner2._support(self, hd, X)
                    if not (torch.equal(pos[sup], ps) and torch.equal(hd["K"](X, sup).T, ks)
                            and torch.equal(hd["V"](X, sup).T, vs)):
                        raise AssertionError(f"{hd['h'].name}: shared cache entry differs")
            if c.n == 0 and ps.numel() == 0:
                continue
            if self.far_skip and hd["qconst"] is not None and ps.numel() == 0:
                if self._far(c, hd, pos):
                    self.stats["far_skips"] = self.stats.get("far_skips", 0) + 1
                    continue
            if hd["step"]:
                if stepm is None:
                    sel = self._sel
                    stepm = sel[2] if (sel is not None and sel[0] is X) else \
                        torch.nonzero(X[self.step_idx] != 0).squeeze(1)
                qi = stepm
                if qi.numel() == 0:
                    continue
                q = hd["Q"](X, qi).T
                r = pos[qi]
            else:
                qi = None
                q = hd["Q"](X).T
                r = pos
            if not c.cam and hd["own"] and self.group_flag:
                gk = (c.K.shape[1], c.V.shape[1], hd["rho"], c.window, c.dcap, hd["step"])
                todo.setdefault(gk, []).append((c, hd, q, r, ps, ks, vs, qi))
                continue
            out, ok = self._lookup(c, hd, q, r, ps, ks, vs)
            if out is None:
                continue
            rows = (qi if qi is not None else torch.arange(X.shape[1], device=X.device))[ok]
            adds.append((rows, hd, out))
        for gk, specs in todo.items():
            for (hd, rows, out) in self._lookup_multi(specs, X.shape[1]):
                adds.append((rows, hd, out))
        e = G2.ext()
        for rows, hd, out in adds:
            contrib = hd["O"](out.T.contiguous())
            if e is not None:
                e.addto(X, hd["outl"], None if rows.shape[0] == X.shape[1] else rows, contrib.contiguous())
            elif rows.shape[0] == X.shape[1]:
                X[hd["outl"]] += contrib
            else:
                X.index_put_((hd["outl"].unsqueeze(1), rows.unsqueeze(0)), contrib, accumulate=True)

    # ------------------------------------------------------------------ persistent residual
    def _embed(self, toks, pos):
        """the same values as v2's  X = ET[:, toks]; X[pos] += pl,  written into a reused buffer:
        every entry the previous chunk wrote is zeroed (recorded per write), then the embedding
        lanes are overwritten.  Every other entry of the buffer is already 0 (it was 0 after the
        previous reset and nothing wrote it), i.e. equal to ET's 0 there."""
        N = toks.shape[0]
        e = G2.ext()
        X = self._xbuf
        small = X is not None and self._xdone and 4 * N < X.shape[1]
        if small:
            # a short chunk (input rows of a request): a temporary buffer; the long one and its
            # write log stay as they are for the next long chunk
            X = torch.zeros((self._xrows, N), dtype=self.ET.dtype, device=self.dev)
            X[self.elanes] = self.ETe[:, toks]
            if self.pos_lane is not None:
                pl = pos % self.pos_mod if self.pos_mod else pos
                X[self._xpos] += pl.to(X.dtype)
            if isinstance(G2._EXT, _RecordingExt):
                G2._EXT.log = None
            return X
        if e is None or X is None or X.shape[1] != N or self._xlog is None or not self._xdone:
            self._xbuf = X = None                       # release the old buffer before allocating
            X = torch.zeros((self._xrows, N), dtype=self.ET.dtype, device=self.dev)
        else:
            full, part = [], []
            for outl, rows in self._xlog:
                # a write to (nearly) every row: zero the whole lane
                (full if rows is None or 4 * rows.shape[0] > N else part).append((outl, rows))
            if full:
                X.index_fill_(0, torch.unique(torch.cat([o for o, _ in full])), 0.0)
            if part:
                mask = torch.zeros(N, dtype=torch.bool, device=self.dev)
                for _, rows in part:
                    mask.index_fill_(0, rows, True)
                ext3().zero_at(X, torch.unique(torch.cat([o for o, _ in part])), torch.nonzero(mask).squeeze(1))
        X[self.elanes] = self.ETe[:, toks]
        if self.pos_lane is not None:
            pl = pos % self.pos_mod if self.pos_mod else pos
            X[self._xpos] += pl.to(X.dtype)
        self._xdone = False
        if e is not None:
            self._xbuf = X
            self._xlog = []
            if not isinstance(G2._EXT, _RecordingExt):
                G2._EXT = _RecordingExt(e)
            G2._EXT.log = (X, self._xlog)
        return X

    _xdone = False

    # ------------------------------------------------------------------ FFN sublayers
    # ------------------------------------------------------------------ CUDA graph of the step-only FFN run
    def _graph_segment(self):
        """the longest run of consecutive FFN sublayers with no attention head between them whose
        cells all act on step rows only (non-step part empty), after the step lane is final"""
        best, cur = [], []
        for li, L in enumerate(self.L):
            if L is None:
                continue
            ok = (L["kind"] == "ffn" and li > self._step_ready and len(L["parts"]) == 1
                  and L["parts"][0][0]["ns"] is None and L["parts"][0][0]["all"] is not None)
            if ok:
                cur.append(li)
            else:
                if len(cur) > len(best):
                    best = cur
                cur = []
        if len(cur) > len(best):
            best = cur
        return best

    def _ffn(self, L, X):
        """eager per sublayer, or (NS_GRAPH=1) one CUDA-graph replay for the whole step-only FFN run:
        the same kernels with the same arguments in the same order (captured from the eager code),
        replayed when the chunk has the captured shape (same residual buffer, same number of step
        rows; the step-row indices are copied into the captured index tensor first)"""
        g = self._graph
        if g is None or self.prof is not None:
            return self._ffn_eager(L, X)
        li = self._lid.get(id(L))
        if li not in g["set"]:
            return self._ffn_eager(L, X)
        if li != g["seg"][0]:
            if self._graph_done:
                return None                      # (replayed with the first sublayer of the run)
            return self._ffn_eager(L, X)
        self._graph_done = False
        sel = self._sel
        if sel is None or sel[0] is not X or X is not self._xbuf or self.check:
            return self._ffn_eager(L, X)
        _, stepm, st, nst = sel
        if g["cg"] is not None and (g["X"] is not X or g["nst"] != nst):
            g["cg"] = None                      # buffer or step-row count changed: capture again
        if g["cg"] is None:
            if self._graph_tries > self._graph_max_tries:
                return self._ffn_eager(L, X)
            self._graph_tries += 1
            g["st"] = st.clone()
            g["X"], g["nst"] = X, nst
            self._sel = (X, stepm, g["st"], nst)
            log0 = len(self._xlog)
            torch.cuda.synchronize(self.dev)
            # capture on THIS runner's device: torch.cuda.graph captures the current device's stream,
            # so on a device other than the current one the kernels would run eagerly, uncaptured
            # (the Doom failure on cuda:1, 2026-12-20; the corpus gate ran on the current device)
            import contextlib
            import os
            dctx = contextlib.nullcontext() if os.environ.get("NS_GRAPH_NODEVICE") == "1" else torch.cuda.device(self.dev)
            with dctx:                          # (NS_GRAPH_NODEVICE=1: the old, wrong behaviour, for the gate's control)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    for lj in g["seg"]:
                        self._ffn_eager(self.L[lj], X)
            g["log"] = list(self._xlog[log0:])   # the writes the replay makes (for the next reset)
            del self._xlog[log0:]
            g["cg"] = cg
            self.stats["graph_captures"] = self.stats.get("graph_captures", 0) + 1
        else:
            g["st"].copy_(st)
            self._sel = (X, stepm, g["st"], nst)
        with torch.cuda.device(self.dev):
            g["cg"].replay()
        self._xlog.extend(g["log"])
        self._graph_done = True
        self.stats["graph_replays"] = self.stats.get("graph_replays", 0) + 1
        return None

    def _ffn_eager(self, L, X):
        """gpu_frames2._ffn with (a) the step / non-step row sets computed once per chunk once the
        step lane is final (nothing writes it after sublayer spec.ready[step lane]; re-derived and
        compared per sublayer when check=True), and (b) a non-step part that covers most rows
        evaluated on every row (contiguous lanes, no row index) and added at the non-step rows
        only (masked add).  Each row's values are computed by the same operations either way."""
        e = G2.ext()
        if e is None or (self.mixed_plan):
            return super()._ffn(L, X)
        li = self._lid.get(id(L))
        sel = self._sel
        if sel is None or sel[0] is not X or li is None or li <= self._step_ready:
            stepm = X[self.step_idx] != 0
            st = torch.nonzero(stepm).squeeze(1)
            sel = (X, stepm, st, int(st.shape[0]))
            if li is not None and li > self._step_ready:
                self._sel = sel
        elif self.check:
            if not torch.equal(X[self.step_idx] != 0, sel[1]):
                raise AssertionError("step lane changed after it was final")
        _, stepm, st, nst = sel
        N = X.shape[1]
        upd = []
        for d, C, cast in L["parts"]:
            for which in ("all", "ns"):
                g = d[which]
                if g is None:
                    continue
                if which == "all":
                    if nst == 0:
                        continue
                    rows, cols, nrows = st, (None if nst == N else st), nst
                else:
                    if nst == N:
                        continue
                    rows, cols, nrows = None, None, N - nst     # every row evaluated, masked add
                cp = self._compact.get(id(g)) if cols is not None else None
                if cp is not None:
                    # one gather of the part's input lanes at the step rows, then contiguous maps
                    Xin, ccols = X[cp["inl"].unsqueeze(1), cols.unsqueeze(0)], None
                    Win, Wg, sinks = cp["Win"], cp["Wg"], cp["sinks"]
                else:
                    Xin, ccols = X, cols
                    Win, Wg, sinks = g["Win"], g["Wg"], g["sinks"]
                pre = Win(Xin, ccols)
                h = torch.zeros_like(pre)
                if g["relu"].numel():
                    h[g["relu"]] = torch.clamp(pre[g["relu"]], min=0.0)
                if g["lin"].numel():
                    h[g["lin"]] = pre[g["lin"]]
                if g["rnd"].numel():
                    h[g["rnd"]] = (pre[g["rnd"]] + C) - C
                if g["sw"].numel():
                    gg = Wg(Xin, ccols)
                    h[g["sw"]] = (gg / (1.0 + torch.exp(-gg))) * pre[g["sw"]]
                for (i, Ks) in sinks:
                    lg = Ks(Xin, ccols)
                    m = torch.clamp(lg.max(dim=0).values, min=0.0)
                    h[i] = torch.exp(-m) / (torch.exp(-m) + torch.exp(lg - m.unsqueeze(0)).sum(dim=0))
                out = g["Wo"](h)
                upd.append((which, cols, g["outl"], out))
        for which, cols, outl, dlt in upd:
            if which == "ns" and nst:
                ext3().addto_masked(X, outl, ~stepm, dlt.contiguous())
                if self._xlog is not None and G2._EXT.log is not None and G2._EXT.log[0] is X:
                    self._xlog.append((outl, None))
            else:
                e.addto(X, outl, cols, dlt.contiguous())

    def commit_pending(self):
        """v2's merge, with the incremental eviction for content caches after their first full
        merge (a cache loaded from a checkpoint or the CPU runner gets one full v2 merge first)"""
        for cid, (c, cp, cK, cV) in self._pend.items():
            if c.cam and (c.g is not None or c.zero) and getattr(c, "_clean", None) is c.pos:
                evict_merge_fast(c, cp, cK, cV)
            else:
                c.evict_merge(cp, cK, cV)
            c._clean = c.pos
        N, adv = self._pend_n
        if adv:
            self.next_pos += N
        self.n += N
        self._pend = {}

    def feed_chunk(self, *a, **kw):
        self._sel = None
        self._graph_done = False
        r = super().feed_chunk(*a, **kw)
        self._xdone = True              # the write log of this chunk is complete
        return r

    def reset(self):
        super().reset()
        self._xbuf = None
        self._xlog = None

    # ------------------------------------------------------------------ certificate
    @staticmethod
    def _kdev(sK, gid, first, ngroups):
        """per group: the first entry's key and max_i |K_i - Kref| per dim"""
        kref = sK[first]
        dmax = torch.zeros((ngroups, sK.shape[1]), dtype=sK.dtype, device=sK.device)
        dmax.scatter_reduce_(0, gid.unsqueeze(1).expand(-1, sK.shape[1]), (sK - kref[gid]).abs(), "amax")
        return kref, dmax

    # ------------------------------------------------------------------ flag heads (grouped)
    def _lookup_multi(self, specs, N):
        """several flag heads of one layer with identical shape, rho, window, cap and scope (as
        gpu_frames2): every query's latest entry, value and certificate in one fused kernel
        (cuda/ns3.cu lookup_win); certificate failures take v2's window arithmetic"""
        dev = self.dev
        sp, sK, sV, qs, rs, qg, qrows, lens = [], [], [], [], [], [], [], []
        for j, (c, hd, q, r, ps, ks, vs, qi) in enumerate(specs):
            pj = torch.cat([c.pos, ps]); Kj = torch.cat([c.K, ks]); Vj = torch.cat([c.V, vs])
            sp.append(pj); sK.append(Kj); sV.append(Vj); lens.append(int(pj.shape[0]))
            qs.append(q); rs.append(r)
            qg.append(torch.full((r.shape[0],), j, dtype=torch.int64, device=dev))
            qrows.append(qi if qi is not None else torch.arange(N, device=dev))
        spos = torch.cat(sp); sK = torch.cat(sK).contiguous(); sV = torch.cat(sV).contiguous()
        q = torch.cat(qs).contiguous(); r = torch.cat(rs); gq = torch.cat(qg); qrow = torch.cat(qrows)
        st = np.cumsum([0] + lens)
        starts = torch.as_tensor(st[:-1], dtype=torch.int64, device=dev)
        ends = torch.as_tensor(st[1:], dtype=torch.int64, device=dev)
        gid = torch.repeat_interleave(torch.arange(len(specs), device=dev), torch.as_tensor(lens, device=dev))
        if self.check:
            same = gid[1:] == gid[:-1]
            if not bool((spos[1:][same] >= spos[:-1][same]).all()):
                raise AssertionError("group entries not position-sorted")
        c0, hd0 = specs[0][0], specs[0][1]
        rho = hd0["rho"]
        kref, dmax = self._kdev(sK, gid, starts.clamp(max=max(spos.shape[0] - 1, 0)), len(specs))
        out, last, cert = ext3().lookup_win(spos, sK, sV, starts[gq], ends[gq], q, r, kref, dmax, gq,
                                            float(rho), int(c0.dcap or 0), self.Udev, self.eps)
        ok = last >= 0
        bad = torch.nonzero(ok & (cert == 0)).squeeze(1)
        nb = int(bad.numel())
        self.stats["cert_fail"] += nb
        if nb:
            if self.prof is not None:
                for j in torch.unique(gq[bad]).tolist():
                    k = "fail." + specs[j][1]["h"].name
                    self.stats[k] = self.stats.get(k, 0) + int((gq[bad] == j).sum())
            base, sh = keyspace(spos, r[bad], len(specs), c0.window)
            comp = (gid << sh) + (spos - base)
            out[bad] = self._window_multi(c0, rho, comp, gid, spos, sK, sV, sh, base, last[bad], q[bad], r[bad])
        res = []
        for j, spec in enumerate(specs):
            sel = torch.nonzero(ok & (gq == j)).squeeze(1)
            if sel.numel():
                res.append((spec[1], qrow[sel], out[sel]))
        return res

    @staticmethod
    def _window_multi(c0, rho, comp, gid, spos, sK, sV, sh, base, last, q, r):
        """gpu_frames2.GpuFrameRunner2._lookup_multi's window arithmetic for these queries"""
        dev = q.device
        if c0.window is not None:
            lo = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c0.window - base))
            W = int((last - lo).max().item()) + 1
        else:
            W = 1
        offs = torch.arange(W - 1, -1, -1, device=dev)
        idx = last.unsqueeze(1) - offs.unsqueeze(0)
        idc = idx.clamp(min=0)
        valid = (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
        if c0.window is not None:
            valid &= spos[idc] >= (spos[last] - c0.window).unsqueeze(1)
        d = r.unsqueeze(1) - spos[idc]
        if c0.dcap:
            d = torch.clamp(d, max=c0.dcap)
        logits = torch.einsum("nwd,nd->nw", sK[idc], q) - rho * d.to(q.dtype)
        logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
        m = torch.clamp(logits.max(dim=1).values, min=0.0)
        e = torch.exp(logits - m.unsqueeze(1))
        den = torch.exp(-m) + e.sum(dim=1)
        return torch.einsum("nw,nwd->nd", e / den.unsqueeze(1), sV[idc])

    # ------------------------------------------------------------------ content heads
    def _lookup(self, c, hd, q, r, cpos, cK, cV):
        if not (c.cam and c.dcap and c.window is not None):
            return super()._lookup(c, hd, q, r, cpos, cK, cV)     # (fetch: one candidate per key)
        memo = self._memo.get(id(c))
        if memo is None:
            spos, sK, sV, shk = combined_fast(c, cpos, cK, cV)
            grp = self._groups(c, spos, shk, cpos.shape[0] == 0) if spos.shape[0] else None
            memo = self._memo[id(c)] = (spos, sK.contiguous(), sV.contiguous(), shk, grp)
        spos, sK, sV, shk, grp = memo
        if spos.shape[0] == 0:
            return None, None
        dev = q.device
        gid, ghash, _ = grp
        kk = ("kdev", id(c))
        kd = self._memo.get(kk)
        if kd is None:
            n = gid.shape[0]
            newg = torch.ones(n, dtype=torch.bool, device=dev)
            newg[1:] = gid[1:] != gid[:-1]
            gst = torch.nonzero(newg).squeeze(1)
            gen = torch.cat([gst[1:], torch.tensor([n], dtype=torch.int64, device=dev)])
            kd = self._memo[kk] = self._kdev(sK, gid, gst, ghash.shape[0]) + (gst, gen)
        kref, dmax, gst, gen = kd
        qa = q[:, hd["cam_q"]] * hd["qscale"]
        qh = _hash_cols(qa)
        gq = torch.searchsorted(ghash, qh)
        gq_c = gq.clamp(max=ghash.shape[0] - 1)
        hit = ghash[gq_c] == qh
        lo = gst[gq_c]
        hi = torch.where(hit, gen[gq_c], lo)
        rho = hd["rho"]
        out, last, cert = ext3().lookup_win(spos, sK, sV, lo, hi, q.contiguous(), r, kref, dmax, gq_c,
                                            float(rho), int(c.dcap), self.Udev, self.eps)
        ok = last >= 0
        lc = last.clamp(min=0)
        okk = ok & (sK[lc][:, c.cam_dims] == qa).all(dim=1)
        if not bool(torch.equal(okk, ok)):
            raise AssertionError("cam hash collision")
        if not bool(ok.any()):
            return None, ok
        bad = torch.nonzero(ok & (cert == 0)).squeeze(1)
        nb = int(bad.numel())
        self.stats["cert_fail"] += nb
        if nb:
            if self.prof is not None:
                k = "fail." + hd["h"].name
                self.stats[k] = self.stats.get(k, 0) + nb
            comp, base, sh = self._keys(grp, spos, r, c.window)
            out[bad] = self._window_cam(c, rho, True, comp, gid, spos, sK, sV, sh, base, last[bad], q[bad], r[bad])
        return out[ok], ok

    @staticmethod
    def _window_cam(c, rho, capped, comp, gid, spos, sK, sV, sh, base, last, q, r):
        """the v2 arithmetic (gpu_frames.lookup_capped / GpuFrameRunner._lookup) for these queries"""
        dev = q.device
        if capped:
            past = (r - spos[last]) > (c.dcap - c.window)
            lo_w = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c.window - base))
            lo_g = torch.searchsorted(comp, gid[last] << sh)
            lo = torch.where(past, lo_g, lo_w)
        elif c.window is not None:
            lo = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c.window - base))
        else:
            lo = torch.searchsorted(comp, gid[last] << sh)       # every entry of the key (rho = 0)
        W = int((last - lo).max().item()) + 1
        offs = torch.arange(W - 1, -1, -1, device=dev)
        idx = last.unsqueeze(1) - offs.unsqueeze(0)
        idc = idx.clamp(min=0)
        valid = (idx >= lo.unsqueeze(1)) & (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
        if not capped and c.window is not None:
            valid &= spos[idc] >= (spos[last] - c.window).unsqueeze(1)
        d = r.unsqueeze(1) - spos[idc]
        if c.dcap:
            d = torch.clamp(d, max=c.dcap)
        logits = torch.einsum("nwd,nd->nw", sK[idc], q) - rho * d.to(q.dtype)
        logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
        m = torch.clamp(logits.max(dim=1).values, min=0.0)
        e = torch.exp(logits - m.unsqueeze(1))
        den = torch.exp(-m) + e.sum(dim=1)
        return torch.einsum("nw,nwd->nd", e / den.unsqueeze(1), sV[idc])
