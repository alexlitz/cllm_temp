"""GPU teacher-forced frame evaluator, v14 (round 12, opt-in `--ev v14`).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.26

v13 (gpu_frames13: v11's P / M / T kernels, the device-resident memory store, lazy acceptance) plus:
  * the INPUT ROWS of a merged (request) chunk -- tool-answer bytes at their reserved positions -- through ONE generated
    kernel (gen14 / gen11.generate(in14=True): k14_in) instead of the dense path (v7..v10's per-sublayer kernels,
    ~300 launches and ~26 host syncs per feed): per row its memory entry (K, V), every role lane checked exactly 0,
    the constant-query heads of its closure looked up in their committed caches.  Static proof
    proofs/check_in14.py; any failed premise -> the caller's existing fallback (the dense path).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames13 import V13Runner


class V14Runner(V13Runner):
    _v14 = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._in14on = self._v12on and os.environ.get("NS14_IN", "1") == "1"
        self._mods14 = {}
        self.ctl14 = None            # (negative controls) gen11 ctl dict for the input kernel: in_drophead / in_w / dropcell
        self._qc14 = None
        if self._in14on and os.environ.get("NS12_PRELOAD", "1") == "1":
            self._mod14(False)
        if self._v12on:
            self.stats.update(v14=True)

    def regen(self):
        super().regen()
        self._mods14 = {}
        self._qc14 = None

    def _mod14(self, record):
        key = (bool(record), repr(sorted((self.ctl14 or {}).items())))
        got = self._mods14.get(key)
        if got is None:
            from . import gen14
            m, _ = gen14.build_in(self._p11, record=bool(record), ctl=self.ctl14)
            got = self._mods14[key] = m
        if self._qc14 is None:
            P = self._p11
            qc = [P.heads[n][1]["odesc5"][1].detach().to(torch.float32).reshape(-1).cpu().numpy() for n in P.in14["heads"]]
            for n, q in zip(P.in14["heads"], qc):
                assert len(q) == int(P.heads[n][1]["K4"].out), n
            self._qc14 = torch.as_tensor(np.concatenate(qc).astype(np.float32), device=self.dev)
        return got

    # ------------------------------------------------------------------ P / M / T with the kernel options
    def _mod12(self, record):
        from . import gen14
        opt = gen14.kopts()
        if not opt:
            return super()._mod12(record)
        key = (bool(record), repr(sorted((self.ctl11 or {}).items())), self.msplit, opt)
        got = self._mods12.get(key)
        if got is None:
            m, _ = gen14.build(self._p11, record=bool(record), ctl=self.ctl11, msplit=self.msplit, opt=opt)
            got = self._mods12[key] = m
        return got

    def _xargs12(self, NT):
        from . import gen14
        if "fcarry" not in gen14.kopts():
            return ()
        b = getattr(self, "_fc14", None)
        if b is None or b[0].shape[0] < max(NT, 1):
            n = max(int(NT * 1.25), 1)
            b = self._fc14 = (torch.empty(n, dtype=torch.int64, device=self.dev),
                              torch.empty(n, dtype=torch.float32, device=self.dev))
        if getattr(self, "poison", False):
            b[1].fill_(float("nan"))
            b[0].fill_(1)                 # (an invalid address: a read before P's write faults or differs)
        return b

    def _in_feed(self, toks, pre, record):
        """a merged chunk's input rows through k14_in: their memory entries (the only cache entries an input row has:
        check_in14 I2) into self._pend exactly as the dense feed leaves them; predictions are not computed (-1: no row
        of the stream is an input row's successor, the loop never reads them)"""
        if not self._in14on or self._safe:
            return super()._in_feed(toks, pre, record)
        P = self._p11
        mod = self._mod14(record)
        dev = self.dev
        n = len(pre)
        tok = toks if isinstance(toks, torch.Tensor) else torch.as_tensor(np.asarray(toks, np.int64))
        tok = tok.to(dev)
        if tok.dtype != torch.int16:
            tok = tok.to(torch.int16)
        tok = tok.contiguous()
        pos = self._h2d(np.asarray(pre, np.int64))
        heads = P.in14["heads"]
        fd = np.zeros((len(heads), 4), np.int64)
        keep = []
        for i, nme in enumerate(heads):
            c = P.heads[nme][1]["cache"]
            pos_, K_, V_ = c.pos, c.K, c.V
            keep += [pos_, K_, V_]
            fd[i] = [pos_.data_ptr() if pos_.numel() else 0, K_.data_ptr() if K_.numel() else 0,
                     V_.data_ptr() if V_.numel() else 0, int(pos_.shape[0])]
        FDI = self._h2d(fd.reshape(-1))
        dk, dv = P.mem_dk, P.mem_dv
        IK = torch.empty(n * dk, dtype=torch.float32, device=dev)
        IV = torch.empty(n * dv, dtype=torch.float32, device=dev)
        if getattr(self, "poison", False):
            IK.fill_(float("nan"))
            IV.fill_(float("nan"))
        fl = torch.zeros(1, dtype=torch.int32, device=dev)
        REC = torch.full((self.D, n), float("nan"), dtype=torch.float32, device=dev) if record else None
        mod.inrows(tok, pos, n, self.ETe, FDI, self._qc14, fl, IK, IV, REC)
        self._keep14 = (keep, FDI, tok, pos)
        mc = P.memcache
        self._pend = {id(mc): (mc, pos, IK.view(n, dk), IV.view(n, dv))}
        self._lsmC = {}
        self._deferred = []
        self._flag11 = None
        self._infail = fl
        if record:
            self.last_X = REC
            self.last_v11 = None
        self.stats["v14_in_feeds"] = self.stats.get("v14_in_feeds", 0) + 1
        self.stats["v14_in_rows"] = self.stats.get("v14_in_rows", 0) + n
        return torch.full((n,), -1, dtype=torch.int16, device=dev)
