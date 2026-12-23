"""The memory cache as a device-resident store (evaluator v12, round 10).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.24

HTCache is an lsm.LSMCache (so every earlier evaluator path keeps working on it) whose committed entries can ALSO be
held as an open-addressing hash table on the device (cuda/ht12.cu): one slot per hash group, at most two entries, one
key.  Which representation is current is tracked:
  'lsm'  the LSM parts (B, D) are current, the table is stale;
  'ht'   the table is current, the LSM parts are stale (v12's commits write only the table);
  'both' both hold the same entry set.
Any reader of the LSM parts (B / D / commit, i.e. every non-v12 path) syncs them from the table first; v12 syncs the
table from the LSM parts first (ensure_table).  The CANONICAL state (pos / K / V / hk sorted by (hash, position) --
what v2's Cache holds; checkpoints and the gates read it) is the same function of either representation:
    table -> canonical: every slot's entries (Hn of them: the latest, the one before), sorted by (hash, position);
    canonical -> table: per hash group (<= 2 entries, one key -- else the table is not used) one slot.
That mapping is what the gate compares after every chunk (gpu_frames9.caches_state reads c.pos / c.K / c.V / c.hk).

v2's rules at the commit ((D) dominance gap g, (Z) a lone zero entry dropped, the full-key collision check) are applied
per touched group by ht12.cu k_commit; a group whose result the table cannot hold makes the chunk's premise fail (the
check pass runs before the chunk is accepted), and the safe-mode retry commits through the LSM path.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .lsm import LSMCache, _sort_hp

_EXT12 = None


def ext12():
    global _EXT12
    if _EXT12 is None:
        from . import gpu_frames2 as G2
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT12 = G2.load_ext("rv_ht12", os.path.join(here, "cuda", "ht12.cu"))
    return _EXT12


def _pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class HTCache(LSMCache):
    """lsm.LSMCache + the device table (see the module docstring)"""

    @classmethod
    def convert_ht(cls, c):
        assert isinstance(c, LSMCache) and c.cam and c.zero
        c.__class__ = cls
        c._mode = "lsm"
        c._ht = None
        c.stats_ht = dict(builds=0, lsm_syncs=0, grows=0, commits=0, unrepresentable=0)
        return c

    # ---- the LSM parts as properties (synced from the table on read)
    def _getB(self):
        if self.__dict__.get("_mode") == "ht":
            self._sync_lsm()
        return self.__dict__["_B"]

    def _getD(self):
        if self.__dict__.get("_mode") == "ht":
            self._sync_lsm()
        return self.__dict__["_D"]

    def _getnB(self):
        if self.__dict__.get("_mode") == "ht":
            self._sync_lsm()
        return self.__dict__["_nB"]

    B = property(_getB, lambda s, v: s.__dict__.__setitem__("_B", v))
    D = property(_getD, lambda s, v: s.__dict__.__setitem__("_D", v))
    nB = property(_getnB, lambda s, v: s.__dict__.__setitem__("_nB", v))

    def _set_base(self, pos, K, V, hk, clean):
        self.__dict__["_mode"] = "lsm"            # (first: LSMCache._set_base reads self.B, which must not sync)
        LSMCache._set_base(self, pos, K, V, hk, clean)

    def _sync_lsm(self):
        if os.environ.get("NS12_TRACE_SYNC") == "1" and self.stats_ht["lsm_syncs"] < 3:
            import traceback
            print("NS12_TRACE_SYNC", "".join(traceback.format_stack(limit=14)), flush=True)
        canon = self._ht_materialize()
        self.__dict__["_mode"] = "lsm"            # (so _set_base's property reads do not recurse)
        LSMCache._set_base(self, *canon, clean=True)
        self.__dict__["_mode"] = "both"
        self.stats_ht["lsm_syncs"] += 1

    @property
    def n(self):
        if self.__dict__.get("_mode") == "ht":
            ht = self._ht
            if ht.get("n_memo") is None:      # (one reduction per table state: commits reset it)
                ht["n_memo"] = int(ht["Hn"].sum(dtype=torch.int64))
            return ht["n_memo"]
        return LSMCache.n.fget(self)

    def materialize(self):
        if self.__dict__.get("_mode") == "ht":
            return self._ht_materialize()
        return LSMCache.materialize(self)

    def commit(self, C):
        if C[0].shape[0] == 0:
            return
        if (self.__dict__.get("_mode") in ("ht", "both") and self._ht is not None
                and os.environ.get("NS12_COMMIT_HT", "1") == "1" and self._commit_table(C)):
            return
        self._getB()                              # (sync the LSM parts)
        LSMCache.commit(self, C)
        self.__dict__["_mode"] = "lsm"
        self._canon = None

    def _commit_table(self, C):
        """(the other paths' commit: v7..v10 chunks, entries sorted by (hash, position)) v2's rules on the table with
        ht12's kernels: the representability check first (one host sync: this path is not the stream's), then the
        write.  False: refused, nothing written (the caller commits through the LSM parts)"""
        cpos, cK, cV, chk = C
        n = int(cpos.shape[0])
        if cK.dtype not in (torch.float32, torch.float64) or not self.ensure_table(extra=n) or self._mode not in ("ht", "both"):
            return False
        ht = self._ht
        dev = cpos.device
        cc = _pow2(2 * n)
        i32 = dict(dtype=torch.int32, device=dev)
        Ch = torch.full((cc,), -1, dtype=torch.int64, device=dev)
        Cmx = torch.zeros(max(cc, 4), dtype=torch.uint8, device=dev)
        sid, idx, sk, od = (torch.empty(n, **i32) for _ in range(4))
        Cst, Cen = torch.empty(cc, **i32), torch.empty(cc, **i32)
        fl = torch.zeros(1, **i32)
        camd = getattr(self, "_camd32", None)
        if camd is None:
            camd = self._camd32 = torch.as_tensor(np.asarray(self.cam_dims, np.int32), device=dev)
        K = cK.contiguous()
        V = cV.contiguous()
        P = cpos.contiguous()
        ext12().overlay(K.view(-1), torch.ones(n, dtype=torch.uint8, device=dev), n, camd, Ch, sid, idx, sk, od, Cst,
                        Cen, Cmx, fl)
        g = -1 if self.g is None else int(self.g)
        args = (sk, od, n, Ch, Cen, Cmx, P, K.view(-1), V.view(-1), int(K.shape[1]), int(V.shape[1]), ht["Hh"], ht["Hn"],
                ht["Hp"], ht["HK"], ht["HV"], g, int(bool(self.zero)), ht["occ"])
        ext12().commit(1, *args, fl, None)
        if int(fl[0]):
            self.stats_ht["refused_commits"] = self.stats_ht.get("refused_commits", 0) + 1
            return False
        ext12().commit(0, *args, ht["fail"], None)
        self.table_committed(n)
        self.stats_ht["side_commits"] = self.stats_ht.get("side_commits", 0) + 1
        return True

    # ---- the table
    def _alloc(self, cap, dk, dv, dt):
        dev = self.dev if isinstance(self.dev, torch.device) else torch.device(self.dev)
        return dict(cap=cap, Hh=torch.full((cap,), -1, dtype=torch.int64, device=dev),
                    Hn=torch.zeros(cap, dtype=torch.int8, device=dev),
                    Hp=torch.zeros(2 * cap, dtype=torch.int64, device=dev),
                    HK=torch.zeros(cap * dk, dtype=dt, device=dev), HV=torch.zeros(2 * cap * dv, dtype=dt, device=dev),
                    occ=torch.zeros(1, dtype=torch.int64, device=dev), fail=torch.zeros(1, dtype=torch.int32, device=dev),
                    dk=dk, dv=dv, occ_host=0, add_since=0, ev_add=0, occ_pin=torch.zeros(1, dtype=torch.int64).pin_memory(),
                    fail_pin=torch.zeros(1, dtype=torch.int32).pin_memory(), occ_ev=None)

    def ensure_table(self, extra=0):
        """make the table current (build it from the LSM parts if they are newer; grow it if extra more groups could
        overflow half its capacity).  False: the entry set cannot be held by the table (the caller uses the LSM path)"""
        ht = self._ht
        if self._mode == "lsm" or ht is None:
            return self._build(LSMCache.materialize(self), extra)
        if ht["occ_ev"] is not None and ht["occ_ev"].query():
            if int(ht["fail_pin"][0]):
                raise AssertionError("memory store: a commit found the table full")
            ht["occ_host"] = int(ht["occ_pin"][0])
            ht["add_since"] = ht["ev_add"]
            ht["occ_ev"] = None
        # (the host's occupancy is the value at the last resolved event; every later commit adds at most its entries)
        if ht["occ_host"] + ht["add_since"] + extra > ht["cap"] // 2:
            ht["occ_host"] = int(ht["occ"][0])
            ht["add_since"] = 0
            ht["occ_ev"] = None
            # (v13: _ht_headroom chunks of room, so that commits in flight never force this exact read; v12: 1)
            if ht["occ_host"] + extra * self.__dict__.get("_ht_headroom", 1) > ht["cap"] // 2:
                self.stats_ht["grows"] += 1
                canon = self._ht_materialize() if self._mode == "ht" else LSMCache.materialize(self)
                return self._build(canon, extra, keep_mode=True)
        return True

    def _build(self, canon, extra, keep_mode=False):
        pos, K, V, hk = canon
        dev = pos.device
        n = int(pos.shape[0])
        dk, dv = int(K.shape[1]), int(V.shape[1])
        if K.dtype not in (torch.float32, torch.float64) or dv > 8:
            self.stats_ht["unrepresentable"] += 1
            return False
        if n:
            newg = torch.ones(n, dtype=torch.bool, device=dev)
            newg[1:] = hk[1:] != hk[:-1]
            gst = torch.nonzero(newg).squeeze(1)
            gn = torch.diff(torch.cat([gst, torch.full((1,), n, dtype=torch.int64, device=dev)]))
            two = gn == 2
            a = gst[two]
            kb = K.view(torch.int64 if K.dtype == torch.float64 else torch.int32)      # (the keys' bits)
            ok = torch.stack([(gn > 2).any(), (hk == -1).any(),
                              (two.any() & ~((kb[a] == kb[a + 1]) & (K[a] == K[a])).all())
                              if bool(two.any()) else torch.zeros((), dtype=torch.bool, device=dev),
                              (K != K).any()]).any()
            if bool(ok):
                self.stats_ht["unrepresentable"] += 1
                return False
            G = int(gst.shape[0])
        else:
            gst = gn = torch.zeros(0, dtype=torch.int64, device=dev)
            G = 0
        cap = _pow2(max(2 * (G + extra * self.__dict__.get("_ht_headroom", 1)) + 1, 1 << 16))
        old = self._ht
        if old is not None and old["cap"] == cap and old["dk"] == dk and old["dv"] == dv and os.environ.get("NS12_NOREUSE") != "1":
            ht = old
            ht["Hh"].fill_(-1)
            ht["Hn"].zero_()
            ht["occ"].zero_()
            ht["fail"].zero_()
        else:
            self._ht = None
            ht = self._alloc(cap, dk, dv, K.dtype)
        if G:
            ext12().build(pos.contiguous(), K.contiguous(), V.contiguous(), hk.contiguous(), gst, gn, ht["Hh"], ht["Hn"],
                          ht["Hp"], ht["HK"], ht["HV"], ht["occ"], ht["fail"])
            if int(ht["fail"][0]):
                self.stats_ht["unrepresentable"] += 1
                self._ht = None
                return False
        ht["occ_host"] = G
        ht["n_memo"] = None
        ht["add_since"] = 0
        ht["ev_add"] = 0
        ht["occ_ev"] = None
        self._ht = ht
        self.stats_ht["builds"] += 1
        if not keep_mode or self._mode == "lsm":
            self.__dict__["_mode"] = "both"
        return True

    def _ht_materialize(self):
        self.stats_ht["materialize"] = self.stats_ht.get("materialize", 0) + 1
        if os.environ.get("NS12_TRACE_MAT") == "1" and self.stats_ht["materialize"] <= 3:
            import traceback
            print("NS12_TRACE_MAT", "".join(traceback.format_stack(limit=9)), flush=True)
        ht = self._ht
        Hn = ht["Hn"]
        i1 = torch.nonzero(Hn >= 1).squeeze(1)
        i2 = torch.nonzero(Hn == 2).squeeze(1)
        dk, dv = ht["dk"], ht["dv"]
        HK = ht["HK"].view(-1, dk)
        HV = ht["HV"].view(-1, dv)
        pos = torch.cat([ht["Hp"][2 * i1], ht["Hp"][2 * i2 + 1]])
        K = torch.cat([HK[i1], HK[i2]])
        V = torch.cat([HV[2 * i1], HV[2 * i2 + 1]])
        hk = torch.cat([ht["Hh"][i1], ht["Hh"][i2]])
        return _sort_hp(pos, K, V, hk)

    def table_committed(self, nent):
        """after a v12 commit kernel: the table is the current state"""
        ht = self._ht
        self.__dict__["_mode"] = "ht"
        self._canon = None
        self._grp = None
        self.stats_ht["commits"] += 1
        ht["n_memo"] = None
        if ht["occ_ev"] is None:
            ht["add_since"] += int(nent)
            ht["occ_pin"].copy_(ht["occ"], non_blocking=True)
            ht["fail_pin"].copy_(ht["fail"], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(ht["occ"].device))
            ht["occ_ev"] = ev
            ht["ev_add"] = 0
        else:
            ht["add_since"] += int(nent)
            ht["ev_add"] += int(nent)


def table_state(c):
    """(gate) the table's entries as canonical arrays, for comparison with v2's cache (c must be an HTCache with a
    current table)"""
    return c._ht_materialize()
