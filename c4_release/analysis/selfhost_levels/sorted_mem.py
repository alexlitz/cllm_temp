"""Sorted base-table lookup for the tier-2 lane memories (verifier side).

``tier2_core.DeviceLog`` / ``tier2_fp32.HalfDeviceLog`` read the seeded base table by an
all-pairs compare over its M rows per lane: O(M*B) per read.  With the self-compile's
~70K live cells that dominates.  This module re-classes an adapter's memory so the BASE
table is sorted per lane once at seed time and read by ``torch.searchsorted``: the same
function F_base(q) = value of the row whose address == q, else miss.  It equals the
original iff the base table has no duplicate address within a lane other than the
padding value -2, which ``reset`` ASSERTS (dict-built packs never have duplicates; the
-2 padding rows carry value 0, so a query equal to -2 reads 0 either way).  The write-log
part (K rows, latest active write wins) is the original code, unchanged.
"""
import torch

import tier2_core as T

_PAD = -2


def _sorted_tables(baddr, *vals):
    """baddr (M,B) -> per-lane (B,M) sorted keys + matching value rows; asserts unique."""
    a = baddr.t().contiguous()
    sa, perm = torch.sort(a, dim=1)
    dup = (sa[:, 1:] == sa[:, :-1]) & (sa[:, 1:] != _PAD)
    if bool(dup.any()):
        raise AssertionError("sorted_mem: duplicate base addresses in a lane")
    outs = [v.t().contiguous().gather(1, perm) for v in vals]
    return sa, outs


def _lookup(sa, q):
    """sa (B,M) sorted; q (B,) -> (idx (B,), hit (B,))."""
    M = sa.shape[1]
    idx = torch.searchsorted(sa, q.unsqueeze(1).to(sa.dtype)).squeeze(1).clamp(max=M - 1)
    hit = sa.gather(1, idx.unsqueeze(1)).squeeze(1) == q.to(sa.dtype)
    return idx, hit


class SortedDeviceLog(T.DeviceLog):
    def reset(self, baddr, bval):
        super().reset(baddr, bval)
        self._sa, (self._sv,) = _sorted_tables(self.baddr, self.bval)

    def read(self, q):
        key = id(q)
        hit = self._memo.get(key)
        if hit is not None:
            return hit
        v_log, m_log = self._latest(self.addr, self.val, q, self.act)
        idx, m_base = _lookup(self._sa, q)
        v_base = self._sv.gather(1, idx.unsqueeze(1)).squeeze(1)
        out = torch.where(m_log, v_log, torch.where(m_base, v_base, torch.zeros_like(v_base)))
        self._memo[key] = out
        return out


def _half_class():
    import tier2_fp32 as T32

    class SortedHalfDeviceLog(T32.HalfDeviceLog):
        def reset(self, baddr, bvhi, bvlo):
            super().reset(baddr, bvhi, bvlo)
            self._sa, (self._shi, self._slo) = _sorted_tables(self.baddr, self.bvhi, self.bvlo)

        def read(self, qhi, qlo):
            key = (id(qhi), id(qlo))
            hit = self._memo.get(key)
            if hit is not None:
                return hit
            q = self._key(qhi, qlo)
            li, ml = self._latest(self.addr, q, self.act)
            idx, mb = _lookup(self._sa, q)
            z = torch.zeros(self.B, dtype=T32.FP, device=q.device)
            bhi = self._shi.gather(1, idx.unsqueeze(1)).squeeze(1)
            blo = self._slo.gather(1, idx.unsqueeze(1)).squeeze(1)
            hi = torch.where(ml, self.vhi.gather(0, li).squeeze(0), torch.where(mb, bhi, z))
            lo = torch.where(ml, self.vlo.gather(0, li).squeeze(0), torch.where(mb, blo, z))
            self._memo[key] = (hi, lo)
            return hi, lo
    return SortedHalfDeviceLog


def install(adapter):
    """Re-class the adapter's lane memory in place (same buffers, sorted base reads)."""
    m = adapter.mem
    if type(m) is T.DeviceLog:
        m.__class__ = SortedDeviceLog
    else:
        m.__class__ = _half_class()
    return adapter


def selftest(n=3000, M=300, B=64, K=16, seed=0):
    """Random tables: sorted reads == original reads (fp64 log), incl. padding, misses,
    log overrides and the -2 pad query."""
    g = torch.Generator().manual_seed(seed)
    base = T.DeviceLog(B, K, M, "cpu", torch.float64)
    srt = SortedDeviceLog(B, K, M, "cpu", torch.float64)
    bad = 0
    for it in range(20):
        ba = torch.full((M, B), -2.0, dtype=torch.float64)
        bv = torch.zeros(M, B, dtype=torch.float64)
        for l in range(B):
            k = int(torch.randint(0, M, (1,), generator=g))
            keys = torch.randperm(4 * M, generator=g)[:k].to(torch.float64)
            ba[:k, l] = keys
            bv[:k, l] = torch.randint(0, 1 << 32, (k,), generator=g).to(torch.float64)
        base.reset(ba, bv); srt.reset(ba, bv)
        for t in range(K):
            wa = torch.randint(0, 4 * M, (B,), generator=g).to(torch.float64)
            wv = torch.randint(0, 1 << 32, (B,), generator=g).to(torch.float64)
            act = (torch.rand(B, generator=g) < 0.5).to(torch.float64)
            base.write(wa, wv, act); srt.write(wa, wv, act)
            for _ in range(n // (20 * K) + 1):
                q = torch.randint(-3, 4 * M, (B,), generator=g).to(torch.float64)
                base.begin_step(); srt.begin_step()
                bad += int((base.read(q) != srt.read(q)).sum())
    return bad
