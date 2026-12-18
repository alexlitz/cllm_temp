"""GPU teacher-forced evaluator of the 35-byte frame network (torch / CUDA).
*[draft — AI-written, pending review]*  (docs/DOOM_REAL_VERIFY.md)

Same network semantics as `batch_u.EvictBatchRunner.feed_many` (itself gated bit-identical to
`core.Runner(fast, evict=True)` token by token): one long causal chunk of rows with known input
tokens (teacher forcing), every sublayer evaluated for all rows at once, every head's attention
computed with the real softmax1 + ALiBi arithmetic on a candidate set of cached support rows.

Why one long chunk is the "batch": a teacher-forced verify of N consecutive steps needs no
per-lane KV seeding -- every row's inputs are the draft's tokens, so row r's residual depends on
earlier rows only through attention, and a layer-by-layer pass over all N rows evaluates them
together.  The cache at the chunk start is the verifier's own accepted state (GPU-resident).

Candidate sets (each head attends only to its own class of rows):
  * non-support rows (key flag 0) are never cached: weight exactly 0 (proof check_heads);
  * content (cam) heads: rows whose cam key equals the query address (exact match; the head's
    content term makes every other row's weight exactly 0: check_heads);
  * rho > 0 heads: of those, only rows within `window` = 800/rho + 1 positions of the latest one
    at or before the query (older rows trail by > 800 logits: exp underflows to exactly 0;
    for cam heads they are also (D)-dominated, check_unbounded U4);
  * positions after the query are excluded (causality).
Lookup: entries sorted by (64-bit hash of the head's cam key, position); a query's latest
candidate is one searchsorted; the window is a fixed-width gather; every candidate's cam key is
compared exactly with the query's (a hash collision can only drop a candidate, which is detected
and raised, never silently accepted).
Eviction after a chunk: (D) an entry with a bit-identical key to a newer entry >= gmin positions
later is dropped; (Z) a memory entry whose value is exactly 0 and that is the only entry with its
key is dropped (both proven exact: FRAMES_UNBOUNDED_EVICTION.md).
"""
from __future__ import annotations

import numpy as np
import torch

from .batch import BatchRunner
from .batch_u import _share_key
from .evict import dominance_gap

M1 = -7046029254386353131          # 64-bit mixing constants (as signed int64)
M2 = -4658895280553007687
SHIFT = 35                         # (historical constant: the old fixed composite-key shift; see keyspace)


def keyspace(spos: torch.Tensor, r: torch.Tensor, ngroups: int, window) -> tuple:
    """(base, shift) of the composite search key (group << shift) + (position - base).

    Entries are sorted by (group, position); a query (g, r) is located by one searchsorted over
    the composite keys, which is exact iff the key is order-isomorphic to (group, position) on
    every entry and query value used, i.e. 0 <= position - base < 2^shift for all of them
    (entries, queries, and the window lower bounds position - window) and ngroups << shift
    fits in int64.  The historical fixed key (group << 35) + position broke silently once
    positions spanned >= 2^35 rows or exceeded 2^63 - ngroups * 2^35 (docs/HORIZONS.md §3).
    Positions are exact int64 throughout; the base is rounded down to a multiple of 2^20 so
    that heads sharing a cache in one chunk reuse the same keys.  Raises if no int64 key
    space exists (then the span itself exceeds what int64 positions can express here)."""
    if r.numel() == 0:
        r = spos[:1]
    v = torch.stack([spos.min(), spos.max(), r.min(), r.max()]).tolist()
    base = ((min(v[0], v[2]) - int(window or 0) - 1) >> 20) << 20
    span = max(v[1], v[3]) - base + 1
    sh = max(int(span).bit_length(), 1)
    if (int(ngroups) << sh) > 2 ** 63 - 1 or base < -2 ** 63 or max(v[1], v[3]) > 2 ** 63 - 1:
        raise RuntimeError(f"gpu frame evaluator: no int64 composite key for {ngroups} groups over "
                           f"positions [{base}, {base + span}) (span {span})")
    return base, sh


def _hash_cols(cols: torch.Tensor) -> torch.Tensor:
    """(n, k) float64 -> (n,) int64 hash of the exact values (-0.0 normalised to +0.0)."""
    c = (cols + 0.0).contiguous()
    b = c.view(torch.int64) if c.dtype == torch.float64 else c.view(torch.int32).to(torch.int64)
    h = torch.full((cols.shape[0],), 0x2545F4914F6CDD1D, dtype=torch.int64, device=cols.device)
    for j in range(b.shape[1]):
        h = (h ^ b[:, j]) * M1
        h = h ^ (h >> 29)
    return h


class Cache:
    """One (possibly shared) head cache on the GPU: positions, keys, values, cam hash, sorted
    by (hash, position)."""

    def __init__(self, h, dk, dv, dev, evict=True, dtype=torch.float64):
        self.cam = h.support == "cam"
        self.cam_dims = list(h.cam_dims)
        self.rho = float(h.rho)
        self.window = int(800.0 / self.rho) + 1 if self.rho > 0 else None
        npdt = np.float64 if dtype == torch.float64 else np.float32
        self.g = dominance_gap(h, npdt) if (evict and h.rho > 0) else None
        self.zero = evict and h.role == "memory"
        self.dcap = int(h.dcap)
        self.dev = dev
        z = torch.zeros
        self.pos = z(0, dtype=torch.int64, device=dev)
        self.K = z((0, dk), dtype=dtype, device=dev)
        self.V = z((0, dv), dtype=dtype, device=dev)
        self.hk = z(0, dtype=torch.int64, device=dev)
        self.owner = None

    @property
    def n(self):
        return int(self.pos.shape[0])

    def key_hash(self, K):
        if not self.cam:
            return torch.zeros(K.shape[0], dtype=torch.int64, device=K.device)
        return _hash_cols(K[:, self.cam_dims])

    def set_entries(self, pos, K, V):
        self._grp = None
        hk = self.key_hash(K)
        o = torch.argsort(pos, stable=True)
        pos, K, V, hk = pos[o], K[o], V[o], hk[o]
        o = torch.argsort(hk, stable=True)
        self.pos, self.K, self.V, self.hk = pos[o], K[o], V[o], hk[o]

    def load_cpu(self, hc):
        """from a batch_u.HC (CPU) cache"""
        s = hc.slab
        if hc.cam:
            slots = [x for b in hc.buckets.values() for x in b]
        else:
            slots = list(hc.lst)
        sl = np.asarray(slots, np.int64)
        d = self.dev
        self.set_entries(torch.as_tensor(s.rows[sl], device=d), torch.as_tensor(s.K[sl], device=d),
                         torch.as_tensor(s.V[sl], device=d))

    # ------------------------------------------------------------------ lookup --
    def combined(self, cpos, cK, cV):
        """base entries + this chunk's support rows, sorted by (hash, position)"""
        if cpos.shape[0] == 0:
            return self.pos, self.K, self.V, self.hk
        chk = self.key_hash(cK)
        pos = torch.cat([self.pos, cpos])
        K = torch.cat([self.K, cK])
        V = torch.cat([self.V, cV])
        hk = torch.cat([self.hk, chk])
        o = torch.argsort(pos, stable=True)
        o = o[torch.argsort(hk[o], stable=True)]
        return pos[o], K[o], V[o], hk[o]

    def evict_merge(self, cpos, cK, cV):
        """append accepted chunk support rows, then (D) and (Z)"""
        if cpos.shape[0] == 0:
            return                       # the base was already evicted when it was merged
        self._grp = None
        if not self.cam and self.g is not None and not self.zero:
            # flag cache fast path: if every key (base and chunk) is bit-identical, (D) keeps exactly
            # the entries less than g positions older than the newest one
            K0 = cK[-1]
            if bool((cK == K0).all()) and (self.K.shape[0] == 0 or bool((self.K == K0).all())):
                pos = torch.cat([self.pos, cpos]); K = torch.cat([self.K, cK]); V = torch.cat([self.V, cV])
                keep = (pos[-1] - pos) < self.g
                pos, K, V = pos[keep], K[keep], V[keep]
                self.pos, self.K, self.V = pos, K, V
                self.hk = torch.zeros(pos.shape[0], dtype=torch.int64, device=pos.device)
                return
        pos, K, V, hk = self.combined(cpos, cK, cV)
        if pos.shape[0] and (self.g is not None or self.zero):
            # subgroups of bit-identical full keys within a hash group
            kh = _hash_cols(K) ^ hk
            o = torch.argsort(pos, stable=True)
            o = o[torch.argsort(kh[o], stable=True)]
            pos, K, V, hk, kh = pos[o], K[o], V[o], hk[o], kh[o]
            n = pos.shape[0]
            last = torch.ones(n, dtype=torch.bool, device=pos.device)
            last[:-1] = kh[1:] != kh[:-1]
            # index of the subgroup's latest entry for every entry
            idx = torch.arange(n, device=pos.device)
            li = torch.where(last, idx, torch.full_like(idx, n))
            li = torch.flip(torch.cummin(torch.flip(li, [0]), 0).values, [0])
            same = (K == K[li]).all(dim=1)
            if not bool(same.all()):
                raise AssertionError("full-key hash collision")
            keep = torch.ones(n, dtype=torch.bool, device=pos.device)
            if self.g is not None:
                keep &= (pos[li] - pos) < self.g                      # (D)
            if self.zero:
                first = torch.ones(n, dtype=torch.bool, device=pos.device)
                first[1:] = kh[1:] != kh[:-1]
                fi = torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), 0).values
                # count kept entries per subgroup: alone = the latest is the only kept one
                kept_before = torch.cumsum(keep.to(torch.int64), 0)
                cnt = kept_before[li] - torch.where(fi > 0, kept_before[fi - 1], torch.zeros_like(fi))
                alone = last & (cnt == 1)
                zero_v = (V == 0).all(dim=1)
                keep &= ~(alone & zero_v)                              # (Z)
            pos, K, V, hk = pos[keep], K[keep], V[keep], hk[keep]
            o = torch.argsort(pos, stable=True)
            o = o[torch.argsort(hk[o], stable=True)]
            pos, K, V, hk = pos[o], K[o], V[o], hk[o]
        self.pos, self.K, self.V, self.hk = pos, K, V, hk


class GpuFrameRunner:
    """Teacher-forced chunks on one GPU; state = the caches (accepted rows only)."""

    def __init__(self, net, dev="cuda:1", step_lane="ROLE_END_0", evict=True, check=True):
        self.net = net
        self.dev = torch.device(dev)
        self.check = check
        cpu = BatchRunner(net, step_lane=step_lane)          # gathered matrices (CPU)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=self.dev)
        self.step_idx = cpu.step_idx
        self.C = float(net.spec.round_c)
        self.E = T(net.E)
        self.pos_lane = net.pos
        self.pos_mod = net.pos_mod
        self.L = []
        groups = {}
        self.caches = []
        for li, (kind, layer) in enumerate(net.layers):
            G = cpu.L[li]
            if kind == "attn":
                if G is None:
                    self.L.append(None)
                    self.caches.append(None)
                    continue
                heads, lc = [], []
                for hi, hd in enumerate(layer["heads"]):
                    h = hd["h"]
                    key = _share_key(layer, hd, h) if h.role == "memory" else None
                    if key is not None and key in groups:
                        c = groups[key]
                    else:
                        c = Cache(h, hd["K"].shape[0], hd["V"].shape[0], self.dev, evict)
                        c.owner = (li, hi)
                        if key is not None:
                            groups[key] = c
                    lc.append(c)
                    hg = G["heads"][hi]
                    heads.append(dict(h=h, ks=hd["ks"], vs=hd["vs"], qs=hd["qs"], rho=float(hd["rho"]),
                                      outl=T(hg["outl"]), OcT=T(hg["OcT"]),
                                      cam_q=list(h.cam_qdims), qscale=float(h.cam_qscale),
                                      flag=h.flag_dim, step=h.step, cache=c,
                                      own=(c.owner == (li, hi))))
                self.caches.append(lc)
                self.L.append(dict(kind="attn", inl=T(G["inl"]), KcT=T(G["KcT"]), VcT=T(G["VcT"]),
                                   QcT=T(G["QcT"]), kb=T(layer["kb"]), qb=T(layer["qb"]), heads=heads))
            else:
                self.caches.append(None)
                d = dict(kind="ffn", exact=G["exact"])
                for which in ("all", "ns"):
                    g = G[which]
                    if g is None:
                        d[which] = None
                        continue
                    P = layer[which]
                    d[which] = dict(inl=T(g["inl"]), outl=T(g["outl"]), WinT=T(g["WinT"]),
                                    WgT=T(g["WgT"]) if g["WgT"] is not None else None,
                                    WoutT=T(g["WoutT"]), b=T(P["b"]), bg=T(P["bg"]),
                                    relu=T(P["relu"]), sw=T(P["sw"]), rnd=T(P["rnd"]), lin=T(P["lin"]),
                                    sinks=[(i, T(Ks), T(kbs)) for (i, Ks, kbs) in P["sinks"]], H=P["H"])
                self.L.append(d)
        self.Ul = T(cpu.Ul)
        self.UT = T(cpu.UT)
        self.ub = T(net.ub)
        self.out_ids = T(net.out_ids)
        self.next_pos = 0
        self.n = 0
        self.stats = {}

    # ------------------------------------------------------------ state --
    def load_cpu_runner(self, R):
        """seed the GPU caches from a batch_u.EvictBatchRunner (e.g. a doom_run checkpoint)"""
        seen = set()
        for lc_g, lc_c in zip(self.caches, R.hc):
            if lc_g is None:
                continue
            for cg, cc in zip(lc_g, lc_c):
                if id(cg) in seen:
                    continue
                seen.add(id(cg))
                cg.load_cpu(cc)
        self.next_pos = R.next_pos
        self.n = R.n

    def cache_rows(self):
        seen, n = set(), 0
        for lc in self.caches:
            for c in lc or ():
                if id(c) not in seen:
                    seen.add(id(c))
                    n += c.n
        return n

    # ------------------------------------------------------------ evaluation --
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        """Rows `toks` (local ids) at positions next_pos.. (or explicit); returns the argmax local
        id of every row (row i predicts position i+1).  commit: append all rows' support entries
        to the caches and evict (the caller truncates by re-running on rejection)."""
        dev = self.dev
        toks = torch.as_tensor(np.asarray(toks, np.int64), device=dev)
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        X = self.E[toks].clone()
        if self.pos_lane is not None:
            pl = pos % self.pos_mod if self.pos_mod else pos
            X[:, self.pos_lane] += pl.to(torch.float64)
        pend = {}                                   # cache id -> (cache, pos, K, V) of chunk support rows
        self._memo = {}
        prof = getattr(self, "prof", None)
        for li, L in enumerate(self.L):
            if L is None:
                continue
            if prof is not None:
                torch.cuda.synchronize(self.dev)
                t0 = __import__("time").time()
            if L["kind"] == "attn":
                self._attn(L, X, pos, pend)
            else:
                self._ffn(L, X)
            if prof is not None:
                torch.cuda.synchronize(self.dev)
                prof[li] = prof.get(li, 0.0) + __import__("time").time() - t0
        self._memo = {}
        logits = X[:, self.Ul] @ self.UT + self.ub
        preds = self.out_ids[torch.argmax(logits, dim=1)]
        if commit:
            for cid, (c, cp, cK, cV) in pend.items():
                c.evict_merge(cp, cK, cV)
            if positions is None:
                self.next_pos += N
            self.n += N
        if record:
            self.last_X = X
        return preds

    def _stepmask(self, X):
        return X[:, self.step_idx] != 0

    def _attn(self, L, X, pos, pend):
        Xin = X[:, L["inl"]]
        kall = Xin @ L["KcT"] + L["kb"]
        vall = Xin @ L["VcT"]
        qall = None
        stepm = None
        adds = []
        for hd in L["heads"]:
            c = hd["cache"]
            k = kall[:, hd["ks"]]
            fl = k[:, hd["flag"]]
            supm = fl != 0
            sup = torch.nonzero(supm).squeeze(1)
            if sup.numel():
                if self.check and not bool((fl[sup] == 1).all()):
                    raise AssertionError(f"{hd['h'].name}: support flag != 1")
            ks, vs, ps = k[sup], vall[sup][:, hd["vs"]], pos[sup]
            if hd["own"]:
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            elif self.check:
                cp, cK, cV = c._chunk
                if not (torch.equal(cp, ps) and torch.equal(cK, ks) and torch.equal(cV, vs)):
                    raise AssertionError(f"{hd['h'].name}: shared cache entry differs")
            if c.n == 0 and ps.numel() == 0:
                continue
            if hd["step"]:
                if stepm is None:
                    stepm = torch.nonzero(self._stepmask(X)).squeeze(1)
                qi = stepm
                if qi.numel() == 0:
                    continue
            else:
                qi = None
            if qall is None:
                qall = Xin @ L["QcT"] + L["qb"]
            q = qall[:, hd["qs"]] if qi is None else qall[qi][:, hd["qs"]]
            r = pos if qi is None else pos[qi]
            if qi is None:
                qi = torch.arange(X.shape[0], device=X.device)
            out, ok = self._lookup(c, hd, q, r, ps, ks, vs)
            if out is None:
                continue
            adds.append((qi[ok], hd, out))
        N = X.shape[0]
        for qi, hd, out in adds:
            contrib = out @ hd["OcT"]
            if qi.shape[0] == N:
                X[:, hd["outl"]] += contrib          # (qi is then every row, in order)
            else:
                X.index_put_((qi.unsqueeze(1), hd["outl"].unsqueeze(0)), contrib, accumulate=True)

    def _groups(self, c, spos, shk, base_only):
        if base_only and getattr(c, "_grp", None) is not None:
            return c._grp
        n = spos.shape[0]
        newg = torch.ones(n, dtype=torch.bool, device=spos.device)
        newg[1:] = shk[1:] != shk[:-1]
        gid = torch.cumsum(newg.to(torch.int64), 0) - 1
        ghash = shk[newg]
        comp = {}                       # (base, shift) -> composite keys (keyspace)
        if base_only:
            c._grp = (gid, ghash, comp)
        return gid, ghash, comp

    def _keys(self, grp, spos, r, window):
        """composite keys of the grouped entries for queries r: (comp, base, shift)"""
        gid, ghash, cache = grp
        base, sh = keyspace(spos, r, ghash.shape[0], window)
        comp = cache.get((base, sh))
        if comp is None:
            cache.clear()               # keep only the current key space (one tensor per cache)
            comp = cache[(base, sh)] = (gid << sh) + (spos - base)
        return comp, base, sh

    def _lookup(self, c, hd, q, r, cpos, cK, cV):
        # the combined, grouped entries are built once per (cache, chunk): the 16 byte-memory
        # heads share one cache and reuse them
        memo = self._memo.get(id(c))
        if memo is None:
            spos, sK, sV, shk = c.combined(cpos, cK, cV)
            grp = self._groups(c, spos, shk, cpos.shape[0] == 0) if spos.shape[0] else None
            memo = self._memo[id(c)] = (spos, sK, sV, shk, grp)
        spos, sK, sV, shk, grp = memo
        n = spos.shape[0]
        if n == 0:
            return None, None
        dev = q.device
        # groups of equal hash -> composite (group, position) keys, sorted
        gid, ghash, _ = grp
        comp, base, sh = self._keys(grp, spos, r, c.window)
        if c.cam:
            qa = q[:, hd["cam_q"]] * hd["qscale"]
            qh = _hash_cols(qa)
        else:
            qa = None
            qh = torch.zeros(q.shape[0], dtype=torch.int64, device=dev)
        gq = torch.searchsorted(ghash, qh)
        gq_c = gq.clamp(max=ghash.shape[0] - 1)
        hit = ghash[gq_c] == qh
        qc = (gq_c << sh) + (r - base)
        last = torch.searchsorted(comp, qc, right=True) - 1
        lc = last.clamp(min=0)
        ok = hit & (last >= 0) & (gid[lc] == gq_c)
        if c.cam and self.check:
            # exact key equality of the latest candidate (a collision would be a different key)
            okk = ok & (sK[lc][:, c.cam_dims] == qa).all(dim=1)
            if not bool(torch.equal(okk, ok)):
                raise AssertionError("cam hash collision")
        if not bool(ok.any()):
            return None, ok
        last = lc[ok]
        q = q[ok]
        r = r[ok]
        if c.window is not None:
            # only as wide as the widest window actually present (one host sync per head)
            lo = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c.window - base))
            W = int((last - lo).max().item()) + 1
        else:
            W = 1
            if self.check:
                prev = (last - 1).clamp(min=0)
                dup = (last > 0) & (gid[prev] == gid[last])
                if bool(dup.any()):
                    W = int(torch.bincount(gid[last]).max().item()) + 1   # (not expected: unique keys)
        offs = torch.arange(W - 1, -1, -1, device=dev)
        idx = last.unsqueeze(1) - offs.unsqueeze(0)               # ascending positions
        idc = idx.clamp(min=0)
        valid = (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
        if c.window is not None:
            valid &= spos[idc] >= (spos[last] - c.window).unsqueeze(1)
        Kw = sK[idc]
        d = r.unsqueeze(1) - spos[idc]
        if c.dcap:
            d = torch.clamp(d, max=c.dcap)
        logits = torch.einsum("nwd,nd->nw", Kw, q) - hd["rho"] * d.to(q.dtype)
        logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
        m = torch.clamp(logits.max(dim=1).values, min=0.0)
        e = torch.exp(logits - m.unsqueeze(1))
        den = torch.exp(-m) + e.sum(dim=1)
        w = e / den.unsqueeze(1)
        out = torch.einsum("nw,nwd->nd", w, sV[idc])
        return out, ok

    def _ffn(self, L, X):
        stepm = self._stepmask(X)
        upd = []
        for which, rows in (("all", torch.nonzero(stepm).squeeze(1)), ("ns", torch.nonzero(~stepm).squeeze(1))):
            g = L[which]
            if g is None or rows.numel() == 0:
                continue
            Xg = X[rows][:, g["inl"]]
            pre = Xg @ g["WinT"] + g["b"]
            gg = (Xg @ g["WgT"] + g["bg"]) if g["WgT"] is not None else None
            h = torch.zeros_like(pre)
            if g["relu"].numel():
                h[:, g["relu"]] = torch.clamp(pre[:, g["relu"]], min=0.0)
            if g["lin"].numel():
                h[:, g["lin"]] = pre[:, g["lin"]]
            if g["rnd"].numel():
                h[:, g["rnd"]] = (pre[:, g["rnd"]] + self.C) - self.C
            if g["sw"].numel():
                h[:, g["sw"]] = (gg / (1.0 + torch.exp(-gg))) * pre[:, g["sw"]]
            if g["sinks"]:
                Xr = X[rows]
                for (i, Ks, kbs) in g["sinks"]:
                    lg = Xr @ Ks.T + kbs
                    m = torch.clamp(lg.max(dim=1).values, min=0.0)
                    h[:, i] = torch.exp(-m) / (torch.exp(-m) + torch.exp(lg - m.unsqueeze(1)).sum(dim=1))
            upd.append((rows, g["outl"], h @ g["WoutT"]))
        for rows, outl, d in upd:
            X[rows.unsqueeze(1), outl.unsqueeze(0)] += d


# shared by selfsim_l5b/s4_gpu.py and analysis/selfhost_levels/frames_selfhost_gpu.py (both
# previously carried a copy with the fixed (group << 35) + position key)
def lookup_capped(self, c, hd, q, r, cpos, cK, cV, SHIFT=None):
    """gpu_frames._lookup for a capped content head with the CPU evaluator's rule: past
    dcap - window from the latest candidate the window argument does not hold, so every cached
    entry with the key is used (core.Runner._window / batch.BatchRunner._attn).  Composite keys
    come from keyspace() (SHIFT is ignored; kept for the callers' signature)."""
    memo = self._memo.get(id(c))
    if memo is None:
        spos, sK, sV, shk = c.combined(cpos, cK, cV)
        grp = self._groups(c, spos, shk, cpos.shape[0] == 0) if spos.shape[0] else None
        memo = self._memo[id(c)] = (spos, sK, sV, shk, grp)
    spos, sK, sV, shk, grp = memo
    if spos.shape[0] == 0:
        return None, None
    dev = q.device
    gid, ghash, _ = grp
    comp, base, sh = GpuFrameRunner._keys(self, grp, spos, r, c.window)
    qa = q[:, hd["cam_q"]] * hd["qscale"]
    qh = _hash_cols(qa)
    gq = torch.searchsorted(ghash, qh)
    gq_c = gq.clamp(max=ghash.shape[0] - 1)
    hit = ghash[gq_c] == qh
    last = torch.searchsorted(comp, (gq_c << sh) + (r - base), right=True) - 1
    lc = last.clamp(min=0)
    ok = hit & (last >= 0) & (gid[lc] == gq_c)
    okk = ok & (sK[lc][:, c.cam_dims] == qa).all(dim=1)
    if not bool(torch.equal(okk, ok)):
        raise AssertionError("cam hash collision")
    if not bool(ok.any()):
        return None, ok
    last = lc[ok]
    q = q[ok]
    r = r[ok]
    past = (r - spos[last]) > (c.dcap - c.window)
    lo_w = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c.window - base))
    lo_g = torch.searchsorted(comp, gid[last] << sh)
    lo = torch.where(past, lo_g, lo_w)
    W = int((last - lo).max().item()) + 1
    offs = torch.arange(W - 1, -1, -1, device=dev)
    idx = last.unsqueeze(1) - offs.unsqueeze(0)
    idc = idx.clamp(min=0)
    valid = (idx >= lo.unsqueeze(1)) & (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
    d = torch.clamp(r.unsqueeze(1) - spos[idc], max=c.dcap)
    logits = torch.einsum("nwd,nd->nw", sK[idc], q) - hd["rho"] * d.to(q.dtype)
    logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
    m = torch.clamp(logits.max(dim=1).values, min=0.0)
    e = torch.exp(logits - m.unsqueeze(1))
    den = torch.exp(-m) + e.sum(dim=1)
    out = torch.einsum("nw,nwd->nd", e / den.unsqueeze(1), sV[idc])
    return out, ok
