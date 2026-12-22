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
        c14 = os.environ.get("NS14_IN_CTL", "")        # e.g. "in_w=instart#158" or "dropcell=IN:in_addr#161"
        if c14:
            k_, _, v_ = c14.partition("=")
            self.ctl14 = {k_: (tuple(v_.split(":", 1)) if k_ == "dropcell" else v_)}
        k14 = os.environ.get("NS14_KCTL", "")           # (negative control) a P / M / T control build, e.g. "tok_bad=2"
        if k14:
            k_, _, v_ = k14.partition("=")
            self.ctl11 = {k_: int(v_)}
        self._in_force = os.environ.get("NS14_IN_FORCEFAIL", "")   # (check) "all" / "<k>": the input kernel's premise forced to fail
        self._in_n = 0
        self._mlazy_n = 0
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

    def _ftab14(self):
        """(opt ftab) the fetch cache's base part's group-hash table on the device, rebuilt when the part changes"""
        from . import gen14
        P = self._p11
        B = P.heads[P.fetch][1]["cache"].B
        gh = B.args()[3]
        key = (gh.data_ptr() if gh.numel() else 0, int(B.G))
        got = getattr(self, "_ft14", None)
        if got is not None and got[0] == key:
            return got[1]
        tb = gen14.fetch_table(gh.detach().cpu().numpy()) if int(B.G) else None
        if tb is None:              # (no table: the kernel's binary search, FTM = -1)
            z = (torch.full((1,), -1, dtype=torch.int64, device=self.dev), torch.zeros(1, dtype=torch.int32, device=self.dev), -1)
            self.stats["v14_ftab_off"] = self.stats.get("v14_ftab_off", 0) + 1
        else:
            z = (torch.as_tensor(tb[0], device=self.dev), torch.as_tensor(tb[1], device=self.dev), int(tb[2]))
            self.stats["v14_ftab_builds"] = self.stats.get("v14_ftab_builds", 0) + 1
        self._ft14 = (key, z, gh)
        return z

    def _xargs12(self, NT):
        from . import gen14
        opt = gen14.kopts()
        if "fcarry" not in opt:
            return ()
        if "ftab" in opt:
            return self._fcbuf14(NT) + self._ftab14()
        return self._fcbuf14(NT)

    def _fcbuf14(self, NT):
        b = getattr(self, "_fc14", None)
        if b is None or b[0].shape[0] < max(NT, 1):
            n = max(int(NT * 1.25), 1)
            b = self._fc14 = (torch.empty(n, dtype=torch.int64, device=self.dev),
                              torch.empty(n, dtype=torch.float32, device=self.dev))
        if getattr(self, "poison", False):
            b[1].fill_(float("nan"))
            b[0].fill_(1)                 # (an invalid address: a read before P's write faults or differs)
        return b

    # ------------------------------------------------------------------ lazy records chunks without a prediction array
    _nopred = False

    def feed_records_lazy(self, rd, prc, nrec, halted):
        """v13's, with the kernels' prediction array omitted (NS14_NOPRED=1): a lazy records chunk is compared in the
        kernels (every row's prediction against the draft's next token, the first mismatch in MM), which is all the loop
        reads; preds is then None (a mismatch is reported by its index, the predicted token is not kept)."""
        self._nopred = os.environ.get("NS14_NOPRED", "1") == "1"
        try:
            return super().feed_records_lazy(rd, prc, nrec, halted)
        finally:
            self._nopred = False

    # ------------------------------------------------------------------ a merged chunk as a lazy records chunk
    @torch.no_grad()
    def feed_records_merged_lazy(self, rd, prc, nrec, halted, itok, ipos, reqs, n_ready):
        """a merged (request) chunk whose stream rows are whole records, as ONE lazy records chunk: v12's merged
        evaluation (_feed_merged12, NS12_ONE_DENSE: every input row evaluated first -- here by k14_in -- uncommitted,
        their memory entries ahead of the stream's in the overlay, ht12's visibility check for the requests inside the
        chunk) with the stream rows fed as records (v13's feed_records_lazy: the same kernels in record mode, the
        comparison in the kernels) and NO premise read: the input kernel's flag and the visibility flag are OR-ed into
        the chunk's premise flag on the device, which the lazy commit guards the store write with (v13) and the host
        reads later (resolve13); a failure -> the caller's rollback and v12's own eager merged path.
        itok: device int16 input tokens; ipos: host int64 positions (ready rows first); reqs: [(plo, phi, b)], b the
        boundary row in merged-row indices (len(ipos) + stream row).  Returns (preds [stream rows], mm, token) or None
        (not available: the caller's eager path; nothing was changed)."""
        import os as _os
        if not (self.lazy_ok() and self._in14on and _os.environ.get("NS12_MERGED", "1") == "1"
                and _os.environ.get("NS12_ONE_DENSE", "1") == "1"):
            return None
        ipos = np.asarray(ipos, np.int64)
        k = int(ipos.shape[0])
        if k == 0 or int(ipos.max()) >= self.next_pos or nrec < 1:
            return None
        P = self._p11
        mc = P.memcache
        if not mc.ensure_table(extra=k + 4 * (int(nrec) + 1)):
            return None
        snap = self._snap13()
        self._anchor = self.next_pos
        self._rec_args = (rd.contiguous(), prc.contiguous(), int(nrec), 2 if halted else 1)
        self._mm11 = None
        ok = False
        try:
            with self._hp:
                self._sel = None
                self._graph_done = False
                self._adv = 0
                self._mtab = None
                self._pmin = self.next_pos
                self._in_feed(itok, ipos, False)
                pend, self._pend, self._lsmC = self._pend, {}, {}
                inf, self._infail = self._infail, None
                ent = pend[id(mc)]
                o = torch.argsort(ent[1], stable=True)
                tab = self._h2d(np.asarray(reqs, np.int64).reshape(-1, 3).T.copy())
                viol = torch.zeros(1, dtype=torch.int32, device=self.dev)
                self._ov_in = dict(pos=ent[1][o].contiguous(), K=ent[2][o].contiguous(), V=ent[3][o].contiguous(), tab=tab,
                                   start=self.next_pos, nskip=k, viol=viol)
                self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
                self._nopred = os.environ.get("NS14_NOPRED", "1") == "1"
                try:
                    preds = self._feed(None, None, False)
                finally:
                    self._ov_in = None
                    self._nopred = False
                self._lazy_n += 1
                self._mlazy_n += 1
                self._fail.bitwise_or_(inf)
                self._fail.bitwise_or_(viol)
                if self._ctl13.get("fail") == self._lazy_n or self._ctl13.get("failm") == self._mlazy_n:
                    self._fail.fill_(1)                          # (check) a failed premise in this chunk
                ok = self._ht_pend is not None and self._mm11 is not None
        finally:
            self._rec_args = None
            if not ok:                     # (not the store path, or an exception: nothing of it is kept)
                self._restore13(snap)
        if not ok:
            return None
        self._xdone = True
        self._after_chunk(None, None)
        self._ctx_from_records(rd, prc, nrec, halted)
        tok = dict(snap=snap, pin=torch.zeros(2, dtype=torch.int32).pin_memory(), ev=None, i=self._lazy_n)
        self._lazy_tok = tok
        self.stats["v13_lazy_chunks"] = self.stats.get("v13_lazy_chunks", 0) + 1
        self.stats["v14_merged_lazy"] = self.stats.get("v14_merged_lazy", 0) + 1
        self.stats["v12_merged_chunks"] = self.stats.get("v12_merged_chunks", 0) + 1
        return preds, self._mm11, tok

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
        self._in_n += 1
        if self._in_force and (self._in_force == "all" or self._in_force == str(self._in_n)):
            fl.fill_(1)
            self.stats["v14_in_forced_fail"] = self.stats.get("v14_in_forced_fail", 0) + 1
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
