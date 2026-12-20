"""Two-level content cache for the v5 evaluator (gpu_frames5).  *[draft — AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.13)

v3/v4 keep a content (cam) cache as ONE array sorted by (key hash, position) and, every chunk, (a)
merge the chunk's support entries into a copy of it for the lookups and (b) rebuild it at the commit
(evict_merge_fast: the touched hash groups through v2's Cache.evict_merge, then a merge back into
the untouched remainder).  For the Doom memory cache (~2.3M entries) that is two full copies, a
group table and a key-deviation table over every entry per chunk, whatever the chunk touched.

LSMCache holds the SAME entry set as two sorted parts with group tables:
  B (base): rebuilt rarely; a group of B is 'dead' once the chunk commits touched its hash;
  D (delta): every touched hash group's entries after v2's eviction rules, rebuilt per commit (small).
Invariant: the canonical cache (what v4 would hold) is sorted_by(hash, pos)(live-B ∪ D), and a hash
group's entries are all in D or all in one live B group.  The commit runs v2's Cache.evict_merge on
exactly the touched groups' entries plus the chunk's (as evict_merge_fast does: (D) and (Z) decide an
entry from entries with the same full key only), so the entry set equals v4's after every commit.
Reading c.pos / c.K / c.V / c.hk (checkpoints, safe mode, v4 code) materialises the canonical arrays;
assigning them (load, reset, a full v2 merge) makes them the new base.
"""
from __future__ import annotations

import torch

from .gpu_frames import Cache


def _sort_hp(pos, K, V, hk):
    o = torch.argsort(pos, stable=True)
    o = o[torch.argsort(hk[o], stable=True)]
    return pos[o], K[o], V[o], hk[o]


def mixed_flags(K, kref, gid, gst, gen):
    """per group: 1 in every dim if some entry's key differs from the group's first key (bitwise
    as numbers: != , so a NaN counts as differing), else 0 -- the lookup kernels of v5 only test
    dmax != 0 (identical keys: the exact certificate; otherwise the query fails over to safe mode).
    Counted with a cumulative sum over the sorted entries instead of an atomic scatter."""
    G = gst.shape[0]
    if G == 0:
        return torch.zeros((0, K.shape[1]), dtype=K.dtype, device=K.device)
    diff = (K != kref[gid]).any(dim=1).to(torch.int64)
    cs = torch.cumsum(diff, 0)
    before = torch.where(gst > 0, cs[(gst - 1).clamp(min=0)], torch.zeros_like(gst))
    cnt = cs[gen - 1] - before
    return (cnt > 0).to(K.dtype).unsqueeze(1).expand(G, K.shape[1]).contiguous()


class Part:
    """entries sorted by (hash, position) + group table"""
    __slots__ = ("pos", "K", "V", "hk", "gh", "gst", "gen", "kref", "dmax", "dead", "gid", "n", "G")

    def __init__(self, pos, K, V, hk):
        self.pos, self.K, self.V, self.hk = pos, K.contiguous(), V.contiguous(), hk
        n = int(pos.shape[0])
        self.n = n
        dev = pos.device
        if n == 0:
            z = torch.zeros(0, dtype=torch.int64, device=dev)
            self.gh, self.gst, self.gen, self.gid = z, z, z, z
            self.kref = torch.zeros((0, K.shape[1]), dtype=K.dtype, device=dev)
            self.dmax = self.kref
            self.dead = torch.zeros(0, dtype=torch.uint8, device=dev)
            self.G = 0
            return
        newg = torch.ones(n, dtype=torch.bool, device=dev)
        newg[1:] = hk[1:] != hk[:-1]
        self.gst = torch.nonzero(newg).squeeze(1)
        self.G = int(self.gst.shape[0])
        self.gen = torch.cat([self.gst[1:], torch.tensor([n], dtype=torch.int64, device=dev)])
        self.gh = hk[self.gst].contiguous()
        self.gid = torch.cumsum(newg.to(torch.int64), 0) - 1
        self.kref = self.K[self.gst].contiguous()
        self.dmax = mixed_flags(self.K, self.kref, self.gid, self.gst, self.gen)
        self.dead = torch.zeros(self.G, dtype=torch.uint8, device=dev)

    def args(self):
        return [self.pos, self.K, self.V, self.gh, self.gst, self.gen, self.kref, self.dmax, self.dead]


class LSMCache(Cache):
    """a gpu_frames.Cache whose entries are held as base + delta (see the module docstring)"""

    @classmethod
    def convert(cls, c):
        d = c.__dict__
        pos, K, V, hk = d.pop("pos"), d.pop("K"), d.pop("V"), d.pop("hk")
        c.__class__ = cls
        c._canon = None
        c._pend4 = {}
        c._set_base(pos, K, V, hk, clean=False)
        return c

    # ---- canonical view
    def _set_base(self, pos, K, V, hk, clean):
        self.B = Part(pos, K, V, hk)
        self.D = Part(pos[:0], K[:0], V[:0], hk[:0])
        self.nB = self.B.n
        self.clean = clean
        self._grp = None
        self._canon = (pos, K, V, hk)

    def _get(self, i):
        if self._canon is None:
            self._canon = self.materialize()
        return self._canon[i]

    def _set(self, i, v):
        self._pend4[i] = v
        if len(self._pend4) == 4:
            p = self._pend4
            self._pend4 = {}
            self._set_base(p[0], p[1], p[2], p[3], clean=False)

    pos = property(lambda s: s._get(0), lambda s, v: s._set(0, v))
    K = property(lambda s: s._get(1), lambda s, v: s._set(1, v))
    V = property(lambda s: s._get(2), lambda s, v: s._set(2, v))
    hk = property(lambda s: s._get(3), lambda s, v: s._set(3, v))

    @property
    def n(self):
        return int(self.nB + self.D.n)

    def materialize(self):
        B, D = self.B, self.D
        if self.nB == B.n:
            bp, bK, bV, bh = B.pos, B.K, B.V, B.hk
        else:
            keep = B.dead[B.gid] == 0
            bp, bK, bV, bh = B.pos[keep], B.K[keep], B.V[keep], B.hk[keep]
        if D.n == 0:
            return bp, bK, bV, bh
        return _sort_hp(torch.cat([bp, D.pos]), torch.cat([bK, D.K]), torch.cat([bV, D.V]), torch.cat([bh, D.hk]))

    # ---- commit
    def _plain(self, pos, K, V, hk):
        t = object.__new__(Cache)
        for k in ("cam", "cam_dims", "rho", "window", "g", "zero", "dcap", "dev", "owner"):
            setattr(t, k, getattr(self, k))
        t.pos, t.K, t.V, t.hk = pos, K, V, hk
        t._grp = None
        return t

    def commit(self, C):
        """C: the chunk's entries sorted by (hash, pos) (pos, K, V, hk).  v2's eviction merge."""
        cpos, cK, cV, chk = C
        if cpos.shape[0] == 0:
            return
        if not self.clean:
            # the first merge after a load: v2's full merge (as gpu_frames3.commit_pending)
            t = self._plain(*self.materialize())
            Cache.evict_merge(t, cpos, cK, cV)
            self._set_base(t.pos, t.K, t.V, t.hk, clean=True)
            return
        B, D = self.B, self.D
        dev = cpos.device
        uh = torch.unique(chk)
        hitD = torch.zeros(uh.shape[0], dtype=torch.bool, device=dev)
        if D.G:
            gd = torch.searchsorted(D.gh, uh).clamp(max=D.G - 1)
            hitD = D.gh[gd] == uh
            tD = torch.zeros(D.G, dtype=torch.bool, device=dev)
            tD[gd[hitD]] = True
            mD = tD[D.gid]
        parts = []
        if D.G:
            parts.append((D.pos[mD], D.K[mD], D.V[mD], D.hk[mD]))
        tot = 0
        if B.G:
            gb = torch.searchsorted(B.gh, uh).clamp(max=B.G - 1)
            hitB = (B.gh[gb] == uh) & (B.dead[gb] == 0) & ~hitD
            gsel = gb[hitB]
            lens = B.gen[gsel] - B.gst[gsel]
            tot = int(lens.sum())
            if tot:
                start = torch.repeat_interleave(B.gst[gsel], lens, output_size=tot)
                off = torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens,
                                                                               output_size=tot)
                ib = start + off
                parts.append((B.pos[ib], B.K[ib], B.V[ib], B.hk[ib]))
            B.dead[gsel] = 1
        if parts:
            old = _sort_hp(*[torch.cat([p[k] for p in parts]) for k in range(4)])
        else:
            old = (cpos[:0], cK[:0], cV[:0], chk[:0])
        t = self._plain(*old)
        Cache.evict_merge(t, cpos, cK, cV)               # v2's rules on the touched groups
        if D.G:
            keep = ~mD
            rest = (D.pos[keep], D.K[keep], D.V[keep], D.hk[keep])
            nd = _sort_hp(torch.cat([rest[0], t.pos]), torch.cat([rest[1], t.K]), torch.cat([rest[2], t.V]),
                          torch.cat([rest[3], t.hk]))
        else:
            nd = (t.pos, t.K, t.V, t.hk)
        self.nB -= tot
        self.D = Part(*nd)
        self._canon = None
        self._grp = None
        if self.D.n > max(1 << 16, self.nB // 8):
            self._set_base(*self.materialize(), clean=True)
