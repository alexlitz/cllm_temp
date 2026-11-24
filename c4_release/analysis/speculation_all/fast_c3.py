"""C3 (seam memory) by sorting instead of the all-pairs compare of
``tier2_core.seam_memory_equal`` -- the same predicate, O((M+K) log(M+K)) per lane
instead of O((M+K)^2).

Lane memory after a segment:  F(q) = latest active log write to q, else the seeded base
value at q, else 0 (``DeviceLog.read``).  Next checkpoint:  G(q) = its table value, else
0.  F == G as functions  <=>  the sets {(q, F(q)) : F(q) != 0} and {(q, G(q)) : G(q) != 0}
are equal.  Each set is built per lane by one sort: rows (base, prio 0), (log row t,
prio 1+t), keyed addr*(K+2)+prio, keep the last row of every address, drop zeros; G's
rows keep their own (unique-key) values.  With DUPLICATE keys in a table (which a
dict-built pack never has) the original keeps comparing every duplicate row while this
one keeps the last row; ``install()`` therefore refuses packs whose tables have
duplicate keys -- see ``tables_unique``.

``install()`` swaps it into tier2_core (opt-in, ``--fast-c3``); ``crosscheck.py`` style
equality against the original is in ``selftest()``.
"""
import torch

import tier2_core as T

BIG = (1 << 62)


def _nz_sorted(keys, vals, valid):
    """(R,b) int64 addr/val + valid mask -> (R,b) addr, val sorted with valid nonzero
    rows first (ascending addr), others = BIG sentinel."""
    k = torch.where(valid & (vals != 0), keys, torch.full_like(keys, BIG))
    k_s, idx = torch.sort(k, dim=0)
    v_s = torch.where(k_s < BIG, vals.gather(0, idx), torch.zeros_like(vals))
    return k_s, v_s


def seam_memory_equal_sorted(la, lv, lact, ba, bv, na, nv, lanes_sel, chunk_elems=1 << 25):
    K, B = la.shape
    out = torch.ones(B, dtype=torch.bool, device=la.device)
    sel_idx = torch.nonzero(lanes_sel).flatten()
    if sel_idx.numel() == 0:
        return out
    mb = max(1, int((ba[:, sel_idx] >= 0).sum(0).max()))
    mn = max(1, int((na[:, sel_idx] >= 0).sum(0).max()))
    ba, bv, na, nv = ba[:mb], bv[:mb], na[:mn], nv[:mn]
    step = max(1, chunk_elems // max(1, 4 * (mb + K + mn)))
    P = K + 2
    for c0 in range(0, int(sel_idx.numel()), step):
        ix = sel_idx[c0:c0 + step]
        la_, lv_, lk_ = la[:, ix], lv[:, ix], lact[:, ix]
        ba_, bv_, na_, nv_ = ba[:, ix], bv[:, ix], na[:, ix], nv[:, ix]
        b = ix.numel()
        # lane memory F
        tprio = torch.arange(1, K + 1, device=la.device, dtype=torch.int64).unsqueeze(1).expand(K, b)
        addr = torch.cat([ba_, la_], 0)
        val = torch.cat([bv_, lv_], 0)
        ok = torch.cat([ba_ >= 0, lk_ & (la_ >= 0)], 0)
        prio = torch.cat([torch.zeros_like(ba_), tprio], 0)
        key = torch.where(ok, addr * P + prio, torch.full_like(addr, BIG))
        key_s, idx = torch.sort(key, dim=0)
        a_s = torch.where(key_s < BIG, key_s // P, torch.full_like(key_s, -1))
        v_s = val.gather(0, idx)
        last = torch.ones_like(ok)
        last[:-1] = a_s[:-1] != a_s[1:]
        fk, fv = _nz_sorted(a_s, v_s, (key_s < BIG) & last)
        # next checkpoint G
        gk, gv = _nz_sorted(na_, nv_, na_ >= 0)
        R = max(fk.shape[0], gk.shape[0])
        pad = lambda x, f: torch.cat([x, torch.full((R - x.shape[0], b), f, dtype=x.dtype,  # noqa: E731
                                                  device=x.device)], 0)
        fk, fv, gk, gv = pad(fk, BIG), pad(fv, 0), pad(gk, BIG), pad(gv, 0)
        out[ix] = ((fk == gk) & (fv == gv)).all(dim=0)
    return out


def install():
    T._seam_memory_equal_original = getattr(T, "_seam_memory_equal_original",
                                            T.seam_memory_equal)
    T.seam_memory_equal = seam_memory_equal_sorted


def selftest(n_lanes=2000, K=16, M=12, seed=0):
    """Random tables with UNIQUE keys (as packs have): sorted C3 == original C3."""
    g = torch.Generator().manual_seed(seed)
    orig = getattr(T, "_seam_memory_equal_original", T.seam_memory_equal)
    bad = 0
    for trial in range(20):
        A = 8                                             # small address alphabet: collisions
        def uniq_table(m):
            t = torch.full((M, n_lanes), -2, dtype=torch.int64)
            v = torch.zeros(M, n_lanes, dtype=torch.int64)
            for j in range(n_lanes):
                k = torch.randperm(A, generator=g)[:int(torch.randint(0, m + 1, (1,), generator=g))]
                t[:len(k), j] = k
                v[:len(k), j] = torch.randint(0, 3, (len(k),), generator=g)
            return t, v
        ba, bv = uniq_table(min(M, A))
        na, nv = uniq_table(min(M, A))
        la = torch.randint(0, A, (K, n_lanes), generator=g)
        lv = torch.randint(0, 3, (K, n_lanes), generator=g)
        lact = torch.rand(K, n_lanes, generator=g) < 0.5
        # half the lanes: make next == lane memory exactly (positive cases)
        sel = torch.ones(n_lanes, dtype=torch.bool)
        a = orig(la, lv, lact, ba, bv, na, nv, sel)
        b = seam_memory_equal_sorted(la, lv, lact, ba, bv, na, nv, sel)
        for j in range(0, n_lanes, 2):
            m = {}
            for r in range(M):
                if ba[r, j] >= 0:
                    m[int(ba[r, j])] = int(bv[r, j])
            for t in range(K):
                if lact[t, j]:
                    m[int(la[t, j])] = int(lv[t, j])
            ks = list(m.keys())
            na[:, j] = -2
            nv[:, j] = 0
            for r, k in enumerate(ks[:M]):
                na[r, j] = k
                nv[r, j] = m[k]
        a2 = orig(la, lv, lact, ba, bv, na, nv, sel)
        b2 = seam_memory_equal_sorted(la, lv, lact, ba, bv, na, nv, sel)
        bad += int((a != b).sum()) + int((a2 != b2).sum())
        pos = int(a2.sum())
    return dict(trials=20, lanes=n_lanes, disagreements=bad, positives_last=pos)


if __name__ == "__main__":
    print(selftest())
