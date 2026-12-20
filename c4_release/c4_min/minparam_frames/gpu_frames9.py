"""GPU teacher-forced frame evaluator, v9 (round 7, opt-in `--ev v9`).  *[draft -- AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.18)

v8 (role-specialised rows, gpu_frames8) with the dense rows' cache bookkeeping made cheaper.  Every value that
reaches the residual, every cache entry and every prediction is v8's (= v2's) operation on the same operands:

* a head with no support rows in the chunk read its cache's key / value WIDTH through c.K.shape -- for the
  two-level memory cache (lsm.LSMCache) that materialised the whole canonical cache (~2.1M entries: a
  concatenation and two stable sorts) every chunk only to read a shape; v9 reads the width from the base part;
* the memory cache's commit runs lsm.evict_merge_v9 (the run ends / starts by a segmented max / min instead of
  flip + cummin / cummax: the same integers).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames8 import V8Runner


def _widths(c):
    from .lsm import LSMCache
    if isinstance(c, LSMCache):
        return int(c.B.K.shape[1]), int(c.B.V.shape[1])
    return int(c.K.shape[1]), int(c.V.shape[1])


class V9Runner(V8Runner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._mark_lsm()

    def _mark_lsm(self):
        from .lsm import LSMCache
        for lc in self.caches:
            for c in lc or ():
                if isinstance(c, LSMCache):
                    c._v9 = os.environ.get("NS9_LSM", "1") == "1"

    def _attn6m(self, L, X, pos, pend):
        """gpu_frames6.V6Runner._attn, fast path, with _merge_own on every own head's chunk entries"""
        from .lsm import LSMCache
        from .gpu_frames6 import ext6
        from .gpu_frames5 import ext3_gather
        heads = L["heads"]
        sf = self._stackF4.get(id(L))
        sups = {}
        N = X.shape[1]
        if sf is not None and N:
            stk, hs = sf
            m, cntd = ext6().flag_mask(X, stk.lane, stk.w, stk.b)
            cnt = cntd.tolist()
            nzr = torch.nonzero_static(m, size=int(sum(cnt)))[:, 1]
            fl = None
            if self.check:
                fl = stk(X)
                if not torch.equal(fl != 0, m) or cnt != (fl != 0).sum(dim=1).tolist():
                    raise AssertionError("flag_mask differs from the stacked flags")
            for k, (hd, rows) in enumerate(zip(sf[1], torch.split(nzr, cnt))):
                sups[id(hd)] = (None if fl is None else fl[k], rows)
        own = {}
        for hd in heads:
            if not hd["own"]:
                continue
            inj = (self._inj8 or {}).get(id(hd))
            if inj is not None and inj[0] == "replace":
                own[hd["cache"].owner] = inj[1]
                continue
            got = sups.get(id(hd))
            if got is None:
                if N:
                    f = hd["F4"](X)[0]
                    got = (f, torch.nonzero(f != 0).squeeze(1))
                else:
                    got = (None, torch.zeros(0, dtype=torch.int64, device=self.dev))
            f, sup = got
            if self._mtab is not None and not hd["cache"].cam and sup.numel():
                bad = ((sup >= self._mready) & (sup < self._mskip)).any().to(torch.int32)
                self._mviol.copy_(torch.maximum(self._mviol, bad.reshape(1)))
            if self.check and sup.numel() and f is not None and not bool((f[sup] == 1).all()):
                raise AssertionError(f"{hd['h'].name}: support flag != 1")
            if sup.numel():
                e = (pos[sup], hd["K4"](X, sup).T.contiguous(), hd["V4"](X, sup).T.contiguous())
            else:
                c = hd["cache"]
                kw, vw = _widths(c)            # (v9: the widths without materialising a two-level cache)
                e = (pos[:0], torch.zeros((0, kw), dtype=X.dtype, device=self.dev),
                     torch.zeros((0, vw), dtype=X.dtype, device=self.dev))
            own[hd["cache"].owner] = self._merge_own(hd, e)
        adds, todo, fused = [], {}, {}
        for hd in heads:
            c = hd["cache"]
            if hd["own"]:
                ps, ks, vs = own[c.owner]
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            else:
                ps, ks, vs = c._chunk
            if N == 0:
                continue
            if c.n == 0 and ps.numel() == 0:
                continue
            if self.far_skip and hd["qconst"] is not None and ps.numel() == 0:
                if self._far(c, hd, pos):
                    self.stats["far_skips"] = self.stats.get("far_skips", 0) + 1
                    continue
            if "odesc5" in hd:
                gk = (ks.shape[1], vs.shape[1], hd["rho"], c.window, c.dcap, hd["step"])
                fused.setdefault(gk, []).append((c, hd, ps, ks, vs))
                continue
            if hd["step"]:
                stepm, st, nst = self._step_rows(X)
                if nst == 0:
                    continue
                qi = st
                q = hd["Q4"](ext3_gather(X, self.Xs, hd["Qg"]["idx"], hd["Qg"]["home"], st)).T
                r = pos[qi]
            else:
                qi = None
                q = hd["Q4"](X).T
                r = pos
            if isinstance(c, LSMCache):
                got = self._lookup_lsm(c, hd, q, r, ps, ks, vs)
                if got is not None:
                    adds.append((qi, hd, got[0], got[1]))
                continue
            if not c.cam and hd["own"] and self.group_flag:
                gk = (ks.shape[1], vs.shape[1], hd["rho"], c.window, c.dcap, hd["step"])
                todo.setdefault(gk, []).append((c, hd, q, r, ps, ks, vs, qi))
                continue
            if c.cam and c.dcap and c.window is not None:
                got = self._lookup_cam_m(c, hd, q, r, ps, ks, vs)
                if got is not None:
                    adds.append((qi, hd, got[0], got[1]))
                continue
            out, ok = self._lookup(c, hd, q, r, ps, ks, vs)
            if out is None:
                continue
            rows = (qi if qi is not None else torch.arange(X.shape[1], device=X.device))[ok]
            adds.append((rows, hd, out, None))
        for gk, specs in todo.items():
            adds.extend(self._lookup_multi_m5(specs, X.shape[1]))
        for rows, hd, out, mask in adds:
            contrib = hd["O"](out.T.contiguous())
            o4 = hd["out4"]
            if not hd["step"] and (rows is None or rows.shape[0] == N):
                self._add(X, o4, None, None, contrib, all_rows=True, mask=mask)
            elif not hd["step"]:
                if self._xlog is not None and X is self._xbuf:
                    self._xlog.append((o4["outlA"], rows))
                from .gpu_frames3 import ext3
                ext3().addto_split(X, X[:0], o4["idx"], o4["home"], rows, rows, contrib.contiguous(), mask)
            else:
                self._add(X, o4, rows, self._ordall if mask is not None else self._ordmap[rows], contrib, mask=mask)
        for gk, specs in fused.items():
            self._rows_add(specs, X, pos)
