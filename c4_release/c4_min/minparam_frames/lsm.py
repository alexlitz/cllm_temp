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

from .gpu_frames import Cache, _hash_cols


def _os_env(k):
    import os
    return os.environ.get(k)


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


class _Plain(Cache):
    """a plain gpu_frames.Cache whose key hash takes the cam dims with a device index (the same
    values, so the same hash, without the host-to-device copy of a Python index list)"""

    def key_hash(self, K):
        if not self.cam:
            return torch.zeros(K.shape[0], dtype=torch.int64, device=K.device)
        return _hash_cols(K.index_select(1, self._camd))


def evict_merge_v2(self, cpos, cK, cV):
    """gpu_frames.Cache.evict_merge (v2's rules (D) and (Z)) for a content cache, operation for
    operation, except that the kept entries are taken with one index list instead of four boolean
    masks (one host sync instead of four; the same entries in the same order)"""
    assert self.cam
    if cpos.shape[0] == 0:
        return
    self._grp = None
    pos, K, V, hk = self.combined(cpos, cK, cV)
    if pos.shape[0] and (self.g is not None or self.zero):
        kh = _hash_cols(K) ^ hk
        o = torch.argsort(pos, stable=True)
        o = o[torch.argsort(kh[o], stable=True)]
        pos, K, V, hk, kh = pos[o], K[o], V[o], hk[o], kh[o]
        n = pos.shape[0]
        last = torch.ones(n, dtype=torch.bool, device=pos.device)
        last[:-1] = kh[1:] != kh[:-1]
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
            kept_before = torch.cumsum(keep.to(torch.int64), 0)
            cnt = kept_before[li] - torch.where(fi > 0, kept_before[fi - 1], torch.zeros_like(fi))
            alone = last & (cnt == 1)
            zero_v = (V == 0).all(dim=1)
            keep &= ~(alone & zero_v)                              # (Z)
        ik = torch.nonzero(keep).squeeze(1)
        pos, K, V, hk = pos[ik], K[ik], V[ik], hk[ik]
        o = torch.argsort(pos, stable=True)
        o = o[torch.argsort(hk[o], stable=True)]
        pos, K, V, hk = pos[o], K[o], V[o], hk[o]
    self.pos, self.K, self.V, self.hk = pos, K, V, hk


def evict_merge_v9(self, cpos, cK, cV):
    """evict_merge_v2 with the run ends / starts of the (key-hash) runs taken by a segmented max / min over the
    run ids instead of flip + cummin / cummax over the whole array (round 7, evaluator v9).  The entries are
    sorted by kh, so a run is a contiguous index range: li[i] (the smallest j >= i with last[j]) is the largest
    index of i's run and fi[i] (the largest j <= i with first[j]) its smallest -- the same integers.  Everything
    else is evict_merge_v2 operation for operation."""
    assert self.cam
    if cpos.shape[0] == 0:
        return
    self._grp = None
    pos, K, V, hk = self.combined(cpos, cK, cV)
    if pos.shape[0] and (self.g is not None or self.zero):
        kh = _hash_cols(K) ^ hk
        o = torch.argsort(pos, stable=True)
        o = o[torch.argsort(kh[o], stable=True)]
        pos, K, V, hk, kh = pos[o], K[o], V[o], hk[o], kh[o]
        n = pos.shape[0]
        last = torch.ones(n, dtype=torch.bool, device=pos.device)
        last[:-1] = kh[1:] != kh[:-1]
        first = torch.ones(n, dtype=torch.bool, device=pos.device)
        first[1:] = kh[1:] != kh[:-1]
        idx = torch.arange(n, device=pos.device)
        gid = torch.cumsum(first.to(torch.int64), 0) - 1
        gend = torch.zeros(n, dtype=torch.int64, device=pos.device).scatter_reduce_(0, gid, idx, "amax", include_self=False)
        li = gend[gid]
        same = (K == K[li]).all(dim=1)
        if not bool(same.all()):
            raise AssertionError("full-key hash collision")
        keep = torch.ones(n, dtype=torch.bool, device=pos.device)
        if self.g is not None:
            keep &= (pos[li] - pos) < self.g                      # (D)
        if self.zero:
            gsta = torch.zeros(n, dtype=torch.int64, device=pos.device).scatter_reduce_(0, gid, idx, "amin", include_self=False)
            fi = gsta[gid]
            kept_before = torch.cumsum(keep.to(torch.int64), 0)
            cnt = kept_before[li] - torch.where(fi > 0, kept_before[fi - 1], torch.zeros_like(fi))
            alone = last & (cnt == 1)
            zero_v = (V == 0).all(dim=1)
            keep &= ~(alone & zero_v)                              # (Z)
        ik = torch.nonzero(keep).squeeze(1)
        pos, K, V, hk = pos[ik], K[ik], V[ik], hk[ik]
        o = torch.argsort(pos, stable=True)
        o = o[torch.argsort(hk[o], stable=True)]
        pos, K, V, hk = pos[o], K[o], V[o], hk[o]
    self.pos, self.K, self.V, self.hk = pos, K, V, hk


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
        self.gen = torch.cat([self.gst[1:], torch.full((1,), n, dtype=torch.int64, device=dev)])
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

    def key_hash(self, K):
        """Cache.key_hash with a device index for the cam dims (same values, same hash)"""
        if not hasattr(self, "_camd"):
            self._camd = torch.as_tensor(self.cam_dims, dtype=torch.int64).to(K.device)
        return _hash_cols(K.index_select(1, self._camd))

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
        t = object.__new__(_Plain)
        t._camd = torch.as_tensor(self.cam_dims, dtype=torch.int64).to(pos.device) if not hasattr(self, "_camd") else self._camd
        self._camd = t._camd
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
        if getattr(self, "_v9c", False) and self.clean:
            import os as _os
            if _os.environ.get("NS9_COMMIT_CHECK") == "1":
                return self._commit9_checked(C)
            if self._commit9(C):
                return
        self._commit_generic(C)

    def _commit9_checked(self, C):
        """(test) _commit9 and the generic commit from the same state; every field of the results compared"""
        B, D, nB = self.B, self.D, self.nB
        dead0 = B.dead.clone()
        ok = self._commit9(C)
        if not ok:
            return self._commit_generic(C)
        got = (self.D, self.nB, B.dead.clone(), self.B)
        B.dead.copy_(dead0)
        self.B, self.D, self.nB = B, D, nB
        self._commit_generic(C)
        d1, d2 = got[0], self.D
        same = got[1] == self.nB and torch.equal(got[2], B.dead) and d1.n == d2.n
        for a in ("pos", "K", "V", "hk", "dead"):
            x, y = getattr(got[3], a), getattr(self.B, a)
            same = same and x.shape == y.shape and bool(torch.equal(x, y))
        for a in ("pos", "K", "V", "hk", "gh", "gst", "gen", "kref", "dmax", "gid"):
            x, y = getattr(d1, a), getattr(d2, a)
            same = same and x.shape == y.shape and bool(torch.equal(x, y))
        if not same:
            raise AssertionError("commit9 differs from the generic commit")
        self.checked9 = getattr(self, "checked9", 0) + 1
        if _os_env("NS9_COMMIT_CHECK_LOG"):
            print("COMMIT9 CHECK equal", self.owner, self.checked9, d1.n, flush=True)

    def _commit9(self, C):
        """(round 7, evaluator v9) the same commit with the touched groups' eviction in two kernels (cuda/ns9.cu
        commit_groups: count, write) and the new delta part merged by hash with index arithmetic instead of sorts.
        Returns False (state untouched) when a group has more than RMAX distinct keys or a full-key hash collision
        -- the generic commit then runs (and raises on a collision, as before)."""
        from .gpu_frames9 import ext9
        cpos, cK, cV, chk = C
        B, D = self.B, self.D
        dev = cpos.device
        n = cpos.shape[0]
        first = torch.ones(n, dtype=torch.bool, device=dev)
        first[1:] = chk[1:] != chk[:-1]
        cs = torch.nonzero(first).squeeze(1)
        G = int(cs.shape[0])
        ce = torch.cat([cs[1:], torch.full((1,), n, dtype=torch.int64, device=dev)])
        uh = chk[cs].contiguous()
        z = torch.zeros(G, dtype=torch.int64, device=dev)
        hitD = torch.zeros(G, dtype=torch.bool, device=dev)
        hitB = hitD
        osD = oeD = osB = oeB = z
        if D.G:
            gd = torch.searchsorted(D.gh, uh).clamp(max=D.G - 1)
            hitD = D.gh[gd] == uh
            osD, oeD = D.gst[gd], D.gen[gd]
        if B.G:
            gb = torch.searchsorted(B.gh, uh).clamp(max=B.G - 1)
            hitB = (B.gh[gb] == uh) & (B.dead[gb] == 0) & ~hitD
            osB, oeB = B.gst[gb], B.gen[gb]
        src = torch.where(hitD, 1, torch.where(hitB, 2, 0)).to(torch.int64)
        os_ = torch.where(hitD, osD, torch.where(hitB, osB, z))
        oe_ = torch.where(hitD, oeD, torch.where(hitB, oeB, z))
        # the touched groups' committed entries (each group: its D group, or its live B group), with group index
        lens = torch.where(src > 0, oe_ - os_, z)
        lensB = torch.where(hitB, oeB - osB, z)
        gidC = torch.cumsum(first.to(torch.int64), 0) - 1
        no, totB, pmax = torch.stack([lens.sum(), lensB.sum(), cpos.max()]).tolist()
        if pmax >= (1 << 40) or G >= (1 << 22):
            return False
        if no:
            gi = torch.repeat_interleave(torch.arange(G, device=dev), lens, output_size=no)
            ii = os_[gi] + torch.arange(no, device=dev) - (torch.cumsum(lens, 0) - lens)[gi]
            fromD = hitD[gi]
            iD, iB = ii.clamp(max=max(D.n - 1, 0)), ii.clamp(max=max(B.n - 1, 0))
            if D.n and B.n:
                op_ = torch.where(fromD, D.pos[iD], B.pos[iB])
                oK = torch.where(fromD.unsqueeze(1), D.K[iD], B.K[iB])
                oV = torch.where(fromD.unsqueeze(1), D.V[iD], B.V[iB])
            elif D.n:
                op_, oK, oV = D.pos[iD], D.K[iD], D.V[iD]
            else:
                op_, oK, oV = B.pos[iB], B.K[iB], B.V[iB]
            Pa = torch.cat([op_, cpos]); Ka = torch.cat([oK, cK]); Va = torch.cat([oV, cV]); ga = torch.cat([gi, gidC])
            o = torch.argsort((ga << 40) | Pa, stable=True)     # (group, position); ties: committed first
            Pa, Ka, Va, ga = Pa[o], Ka[o].contiguous(), Va[o].contiguous(), ga[o]
        else:
            Pa, Ka, Va, ga = cpos, cK.contiguous(), cV.contiguous(), gidC
        keep = torch.ones(Pa.shape[0], dtype=torch.uint8, device=dev)
        flags = torch.zeros(1, dtype=torch.int32, device=dev)
        gw = -1 if self.g is None else int(self.g)
        if self.g is not None or self.zero:
            ext9().evict_rows(Ka, Va, Pa, ga, G, gw, int(bool(self.zero)), keep, flags)
        ik = torch.nonzero(keep).squeeze(1)
        if int(flags[0]):
            return False
        Op, OK, OV, Oh = Pa[ik], Ka[ik], Va[ik], uh[ga[ik]]
        tot_new = int(Op.shape[0])
        if B.G:
            B.dead.scatter_reduce_(0, gb, hitB.to(torch.uint8), "amax")
        if D.G:
            tD = torch.zeros(D.G, dtype=torch.uint8, device=dev)
            tD.scatter_reduce_(0, gd, hitD.to(torch.uint8), "amax")
            ik = torch.nonzero(tD[D.gid] == 0).squeeze(1)
            rp, rK, rV, rh = D.pos[ik], D.K[ik], D.V[ik], D.hk[ik]
            # merge by hash (the two parts' hashes are disjoint, each part sorted by (hash, position))
            nr, nn = int(rp.shape[0]), tot_new
            dr = torch.arange(nr, device=dev) + torch.searchsorted(Oh, rh)
            dn = torch.arange(nn, device=dev) + torch.searchsorted(rh, Oh)
            P = torch.empty(nr + nn, dtype=torch.int64, device=dev)
            Kt = torch.empty((nr + nn, cK.shape[1]), dtype=cK.dtype, device=dev)
            Vt = torch.empty((nr + nn, cV.shape[1]), dtype=cV.dtype, device=dev)
            Ht = torch.empty(nr + nn, dtype=torch.int64, device=dev)
            P[dr], Kt[dr], Vt[dr], Ht[dr] = rp, rK, rV, rh
            P[dn], Kt[dn], Vt[dn], Ht[dn] = Op, OK, OV, Oh
            nd = (P, Kt, Vt, Ht)
        else:
            nd = (Op, OK, OV, Oh)
        self.nB -= totB
        self.D = Part(*nd)
        self._canon = None
        self._grp = None
        if self.D.n > max(1 << 16, self.nB // 8):
            self._set_base(*self.materialize(), clean=True)
        return True

    def _commit_generic(self, C):
        cpos, cK, cV, chk = C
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
        parts, rest = [], None
        if D.G:
            gd = torch.searchsorted(D.gh, uh).clamp(max=D.G - 1)
            hitD = D.gh[gd] == uh
            tD = torch.zeros(D.G, dtype=torch.uint8, device=dev)
            tD.scatter_reduce_(0, gd, hitD.to(torch.uint8), "amax")
            mD = tD[D.gid]
            # D's entries split into untouched / touched groups, each in its order (one sync for the count)
            o = torch.argsort(mD, stable=True)
            nt = int(mD.sum())
            ik, it = o[:D.n - nt], o[D.n - nt:]
            parts.append((D.pos[it], D.K[it], D.V[it], D.hk[it]))
            rest = (D.pos[ik], D.K[ik], D.V[ik], D.hk[ik])
        tot = 0
        if B.G:
            gb = torch.searchsorted(B.gh, uh).clamp(max=B.G - 1)
            hitB = (B.gh[gb] == uh) & (B.dead[gb] == 0) & ~hitD
            lens = torch.where(hitB, B.gen[gb] - B.gst[gb], torch.zeros_like(gb))
            tot = int(lens.sum())
            if tot:
                start = torch.repeat_interleave(B.gst[gb], lens, output_size=tot)
                off = torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens,
                                                                               output_size=tot)
                ib = start + off
                parts.append((B.pos[ib], B.K[ib], B.V[ib], B.hk[ib]))
            B.dead.scatter_reduce_(0, gb, hitB.to(torch.uint8), "amax")
        if parts:
            old = _sort_hp(*[torch.cat([p[k] for p in parts]) for k in range(4)])
        else:
            old = (cpos[:0], cK[:0], cV[:0], chk[:0])
        t = self._plain(*old)
        (evict_merge_v9 if getattr(self, "_v9", False) else evict_merge_v2)(t, cpos, cK, cV)   # v2's rules on the touched groups
        if rest is not None:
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
