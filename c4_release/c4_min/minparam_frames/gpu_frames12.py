"""GPU teacher-forced frame evaluator, v12 (round 10, opt-in `--ev v12`).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.24

v11 (gpu_frames11, gen11's P / M / T kernels, one thread per VM step) with the memory cache held as a device-resident
store (htstore.HTCache, cuda/ht12.cu) instead of the two-level sorted cache:
  * P writes the chunk's store entries (4 slots per step, position order) as in v11;
  * overlay: ONE stable radix sort of the entries by their chunk-local hash slot -- each group's entries a contiguous
    run in position order -- replaces v11's sort_new + lsm.Part (no host sync);
  * M's memory lookups (gen12.ht12) probe the committed table and the chunk-local index; the same lookup and
    certificate arithmetic as lsm10, the same entries;
  * the commit's representability check runs with the chunk (a failure = the chunk's premise fails -> safe mode, as
    every run-time premise); the commit writes v2's (D) / (Z) result per touched group in place (no sort, no merge, no
    host sync).
Buffers are allocated once and grown (no per-chunk allocation).  Everything else is v11's: if the store cannot be
used for a chunk (the entry set not representable) the chunk runs v11's path on the LSM parts.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames11 import V11Runner, F35

NHT = 30


class V12Runner(V11Runner):

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._v12on = self._v11on and os.environ.get("NS12", "1") == "1"
        self._mods12 = {}
        self._ht_pend = None
        self._buf12 = None
        self.ctl12 = None           # (negative controls) dict: stale=1 (one group's commit dropped), tag=k (a wrong step tag)
        if self._v12on:
            from .htstore import HTCache
            mc = self._p11.memcache
            HTCache.convert_ht(mc)
            P = self._p11
            self._camd12 = torch.as_tensor(np.asarray(mc.cam_dims, np.int32), device=self.dev)
            self.stats.update(v12=True)
            if os.environ.get("NS12_PRELOAD", "1") == "1":     # (start-up: the production kernels loaded with the runner)
                from .htstore import ext12
                ext12()
                self._mod12(False)

    def regen(self):
        super().regen()
        self._mods12 = {}

    msplit = int(os.environ.get("NS12_MSPLIT", "0"))

    def _mod12(self, record):
        key = (bool(record), repr(sorted((self.ctl11 or {}).items())), self.msplit)
        got = self._mods12.get(key)
        if got is None:
            from . import gen12
            m, _ = gen12.build(self._p11, record=bool(record), ctl=self.ctl11, msplit=self.msplit)
            got = self._mods12[key] = m
        return got

    def _feed(self, toks, positions=None, record=False):
        self._ht_pend = None             # (a discarded fast pass: nothing of it is committed)
        return super()._feed(toks, positions, record)

    # ------------------------------------------------------------------ chunks spanning requests
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        """a merged chunk (input rows of requests + stream rows; requests possibly INSIDE the chunk) is evaluated as
        the serial feeds it stands for -- the reference semantics (merge_gate: merged == serial): the input rows that
        answer requests before the chunk, the stream rows up to each request's boundary row, that request's input
        rows at their reserved positions, ..., the remaining stream rows.  The stream parts run v12's kernels; the
        input rows the other paths (dense rows), with the store as their memory.  No visibility question arises: each
        row is evaluated after exactly the rows before it in the serial order.  Predictions are returned in the merged
        chunk's row order."""
        from .gpu_frames6 import MergedPositions
        if (isinstance(positions, MergedPositions) and self._v12on and not self._safe
                and os.environ.get("NS12_SERIAL", "1") == "1" and len(positions.pre)
                and int(positions.pre.max()) < positions.start and positions.start == self.next_pos):
            if (positions.reqs or os.environ.get("NS12_ONE_DENSE", "1") == "1") and os.environ.get("NS12_MERGED", "1") == "1":
                return self._feed_merged12(toks, positions, commit, record)
            return self._feed_serial(toks, positions, commit, record)
        return super().feed_chunk(toks, positions, commit, record)

    def _feed_merged12(self, toks, positions, commit, record):
        """a merged chunk with requests inside it, as ONE v12 stream chunk (v6's merged semantics, gpu_frames6): the
        input rows answering requests before the chunk (n_ready) are fed and committed first (serial order); the input
        rows of the requests inside the chunk are evaluated by the other paths WITHOUT a commit (they lie below every
        stream position: no stream row is among their candidates, so this is their serial value), their memory entries
        go into the stream chunk's overlay, and every stream row before a request's boundary row must have none of that
        request's input rows among its memory candidates (ht12's visibility check).  Any input-row entry of another
        cache, a visibility violation or a failed premise -> nothing of the merged evaluation is kept and the rest of
        the chunk is fed serially (_feed_serial), as the loop's own fallback does."""
        P = self._p11
        if self._ctx is None:
            return self._feed_serial(toks, positions, commit, record)
        mc = P.memcache
        pre, k, nr, n = positions.pre, len(positions.pre), positions.n_ready, positions.n
        from .gpu_frames6 import MergeViolation
        out = torch.full((n,), -1, dtype=torch.int16, device=self.dev)
        Xs = []
        one = os.environ.get("NS12_ONE_DENSE", "1") == "1"
        if nr and not one:
            out[:nr] = V11Runner.feed_chunk(self, toks[:nr], [int(x) for x in pre[:nr]], commit=True,
                                            record=record).to(torch.int16)
            if record:
                Xs.append((0, nr, self.last_X))
        # the input rows (all of them, or the requests' when the ready rows were committed above): evaluated by the other
        # paths in ONE feed, not committed (the ready rows are visible to every stream row -- v6's merged semantics --
        # the requests' rows only from their boundary rows on)
        lo = 0 if one else nr
        if one:
            nr_c = 0                          # (nothing committed before the stream chunk: every failure -> the caller)
        else:
            nr_c = nr
        MP = os.environ.get("NS12_MPROF") == "1"
        if MP:
            import time as _t
            torch.cuda.synchronize(self.dev)
            _t0 = _t.time()
        if os.environ.get("NS12_DPROF") and self.stats.get("v12_merged_chunks", 0) == 5:
            from torch.profiler import profile, ProfilerActivity
            import cProfile
            import pstats
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr_:
                cp_ = cProfile.Profile()
                cp_.enable()
                pin = V11Runner.feed_chunk(self, toks[lo:k], [int(x) for x in pre[lo:k]], commit=False, record=record)
                torch.cuda.synchronize(self.dev)
                cp_.disable()
            with open(os.environ["NS12_DPROF"], "w") as fh_:
                fh_.write(pr_.key_averages().table(sort_by="self_cpu_time_total", row_limit=30))
                pstats.Stats(cp_, stream=fh_).sort_stats("cumulative").print_stats(40)
        elif os.environ.get("NS13_SYNCDBG") and self.stats.get("v12_merged_chunks", 0) == 5:
            import traceback
            import warnings
            torch.cuda.set_sync_debug_mode(1)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                orig = warnings.showwarning
                sites = []

                def _sw(msg, *a_, **k_):
                    sites.append("".join(traceback.format_stack(limit=8)[:-1]))
                warnings.showwarning = _sw
                pin = V11Runner.feed_chunk(self, toks[lo:k], [int(x) for x in pre[lo:k]], commit=False, record=record)
                warnings.showwarning = orig
            torch.cuda.set_sync_debug_mode(0)
            with open(os.environ["NS13_SYNCDBG"], "w") as fh_:
                for s_ in sites:
                    fh_.write("== " + s_.replace("\n", " | ") + "\n")
        else:
            pin = self._in_feed(toks[lo:k], pre[lo:k], record)
        if MP:
            torch.cuda.synchronize(self.dev)
            self.stats["mprof_dense"] = round(self.stats.get("mprof_dense", 0) + _t.time() - _t0, 4)
            _t0 = _t.time()
        out[lo:k] = pin.to(torch.int16)
        if record:
            Xs.append((lo, k, self.last_X))
        pend, self._pend, self._lsmC = self._pend, {}, {}
        defer, self._deferred = self._deferred, []
        self._flag11 = None
        if defer and bool(torch.stack(defer).any()):
            raise AssertionError("cam hash collision")
        ent = None
        other = False
        for cid, (c, cp, cK, cV) in pend.items():
            if c is mc:
                ent = (cp, cK, cV)
            elif cp.shape[0]:
                other = True
        if other or ent is None or ent[0].shape[0] == 0 or not mc.ensure_table(extra=int(ent[0].shape[0])):
            self.stats["v12_merge_refused"] = self.stats.get("v12_merge_refused", 0) + 1
            if not nr_c and not positions.reqs:   # (nothing committed, no request inside: the serial feeds here)
                return self._feed_serial(toks, positions, commit, record)
            if not nr_c:                      # (nothing committed yet: the caller's own fallback, as v6)
                raise MergeViolation("input rows with other cache entries")
            return self._feed_serial(toks, positions, commit, record, ready_done=out)
        o = torch.argsort(ent[0], stable=True)
        tab = self._h2d(np.asarray(positions.reqs, np.int64).reshape(-1, 3).T.copy())
        viol = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._ov_in = dict(pos=ent[0][o].contiguous(), K=ent[1][o].contiguous(), V=ent[2][o].contiguous(), tab=tab,
                           start=positions.start, nskip=k, viol=viol)
        self._adv = 0
        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
        try:
            ps = self._feed(toks[k:], None, record)
        finally:
            self._ov_in = None
        inf, self._infail = self._infail, None    # (v14) the input-row kernel's premise flag: read with the chunk's
        fl, mv = torch.stack([self._fail[0] if inf is None else (self._fail[0] | inf[0]), viol[0]]).tolist()
        if MP:
            self.stats["mprof_stream"] = round(self.stats.get("mprof_stream", 0) + _t.time() - _t0, 4)
            self.stats["mprof_stream_rows"] = self.stats.get("mprof_stream_rows", 0) + n - k
            self.stats["mprof_dense_rows"] = self.stats.get("mprof_dense_rows", 0) + k - lo
        if fl or mv or self._ht_pend is None:
            self._pend, self._lsmC, self._deferred, self._ht_pend, self._flag11 = {}, {}, [], None, None
            self.stats["v12_merge_violations" if mv else "v12_merge_fallbacks"] = self.stats.get(
                "v12_merge_violations" if mv else "v12_merge_fallbacks", 0) + 1
            if not nr_c and not positions.reqs:
                return self._feed_serial(toks, positions, commit, record)
            if not nr_c:                      # (nothing committed yet: the caller's own fallback, as v6)
                raise MergeViolation("visibility" if mv else "certificate")
            return self._feed_serial(toks, positions, commit, record, ready_done=out)
        out[k:] = ps.to(torch.int16)
        if record:
            Xs.append((k, n, self.last_X))
            X = torch.empty((self.D, n), dtype=Xs[-1][2].dtype, device=self.dev)
            for lo, hi, x in Xs:
                X[:, lo:hi] = x
            self.last_X = X
            self.last_v11 = None
        self.stats["v12_merged_chunks"] = self.stats.get("v12_merged_chunks", 0) + 1
        self._after_chunk(toks[k:], None)
        if commit:
            self.commit_pending()
        return out

    _infail = None

    def _in_feed(self, toks, pre, record):
        """the input rows of a merged chunk (not committed): predictions; their cache entries in self._pend"""
        return V11Runner.feed_chunk(self, toks, [int(x) for x in pre], commit=False, record=record)

    def _feed_serial(self, toks, positions, commit, record, ready_done=None):
        """ready_done: the ready rows were already fed and committed (their predictions in it)"""
        pre = positions.pre
        k = len(pre)
        nr = positions.n_ready
        n = positions.n
        out = torch.full((n,), -1, dtype=torch.int16, device=self.dev) if ready_done is None else ready_done
        parts = []                       # (lo, hi, positions or None) in merged-row indices, serial order
        if nr and ready_done is None:
            parts.append((0, nr, [int(x) for x in pre[:nr]]))
        cur, a = k, nr
        for plo, phi, b in sorted(positions.reqs, key=lambda q: q[2]):
            m = phi - plo
            assert b >= cur and [int(x) for x in pre[a:a + m]] == list(range(plo, phi)), "request rows out of order"
            if b > cur:
                parts.append((cur, b, None))
            parts.append((a, a + m, [int(x) for x in pre[a:a + m]]))
            a += m
            cur = b
        assert a == k, "input rows not covered by the requests"
        if n > cur:
            parts.append((cur, n, None))
        Xs = []
        for i, (lo, hi, ps) in enumerate(parts):
            last = i == len(parts) - 1
            p = V11Runner.feed_chunk(self, toks[lo:hi], ps, commit=(commit if last else True), record=record)
            out[lo:hi] = p.to(torch.int16)
            if record:
                Xs.append((lo, hi, self.last_X))
        self.stats["v12_serial_merges"] = self.stats.get("v12_serial_merges", 0) + 1
        self.stats["v12_serial_parts"] = self.stats.get("v12_serial_parts", 0) + len(parts)
        if record:
            X = torch.empty((self.D, n), dtype=Xs[0][2].dtype, device=self.dev)
            for lo, hi, x in Xs:
                X[:, lo:hi] = x
            self.last_X = X
            self.last_v11 = None
        return out

    def feed_records(self, rd, prc, nrec, halted, commit=False):
        r = super().feed_records(rd, prc, nrec, halted, commit=commit)
        if self._v12on and nrec >= 1 and not halted:
            # the next chunk's context (token mode): the 35 inputs before next_pos = token 34 of the record before the
            # last and tokens 0..33 of the last (expanded on the device by cuda/fdx.cu, the kernels' own function)
            from .fast_verify4 import fdx, ids
            two = torch.cat([prc.view(1, 8), rd.view(-1, 8)])[-2:].contiguous()
            D = torch.empty(70, dtype=torch.int16, device=self.dev)
            fdx().expand(two, D, 0, ids())
            self._ctx = D[34:69].clone()
        return r

    # ------------------------------------------------------------------ buffers
    def _bufs(self, NT):
        P = self._p11
        NE = max(NT, 1) * 4
        b = self._buf12
        if b is not None and b["NE"] >= NE:
            return b
        NE = max(NE, int(b["NE"] * 1.25) if b else 0)
        dev, dt = self.dev, torch.float32
        if self._buf12 is not None:
            self._buf12 = None
        cc = 1
        while cc < 2 * NE:
            cc <<= 1
        i32 = dict(dtype=torch.int32, device=dev)
        b = dict(NE=NE, CC=cc,
                 OVP=torch.empty(NE, dtype=torch.int64, device=dev), OVK=torch.empty(NE * P.mem_dk, dtype=dt, device=dev),
                 OVV=torch.empty(NE * P.mem_dv, dtype=dt, device=dev), OVF=torch.empty(NE, dtype=torch.uint8, device=dev),
                 sid=torch.empty(NE, **i32), idx=torch.empty(NE, **i32), sk=torch.empty(NE, **i32), ord=torch.empty(NE, **i32),
                 Ch=torch.full((cc,), -1, dtype=torch.int64, device=dev), Cst=torch.empty(cc, **i32), Cen=torch.empty(cc, **i32),
                 Cmx=torch.zeros(cc, dtype=torch.uint8, device=dev))
        self._buf12 = b
        return b

    # ------------------------------------------------------------------ chunk
    def _run11(self, mod, N, c0, src, record, expv):
        if getattr(self, "_ov_in", None) is not None and (not self._v12on or self._safe or
                                                          os.environ.get("NS12_LSMONLY") == "1"):
            raise AssertionError("a merged chunk's input overlay outside the store path")
        if not self._v12on or self._safe or os.environ.get("NS12_LSMONLY") == "1":
            return V11Runner._run11(self, self._v11mod(record), N, c0, src, record, expv)
        NT = (N - c0 + F35 - 1) // F35
        mc = self._p11.memcache
        if not mc.ensure_table(extra=4 * max(NT, 1)):
            if getattr(self, "_ov_in", None) is not None:
                raise AssertionError("a merged chunk's input overlay outside the store path")
            self.stats["v12_lsm_chunks"] = self.stats.get("v12_lsm_chunks", 0) + 1
            return V11Runner._run11(self, self._v11mod(record), N, c0, src, record, expv)
        return self._run12(self._mod12(record), N, c0, src, record, expv)

    def _xargs12(self, NT):
        return ()

    def _v11mod(self, record):
        return V11Runner._mod11(self, record)

    def _mod11(self, record):
        return self._mod12(record) if (self._v12on and not self._safe) else V11Runner._mod11(self, record)

    def _run12(self, mod, N, c0, src, record, expv):
        P = self._p11
        dev = self.dev
        dt = torch.float32
        A = self.next_pos
        NT = (N - c0 + F35 - 1) // F35
        prof = self._prof11
        if prof is not None:
            import time as _t
            sync = os.environ.get("NS11_PROF") == "2"

            def tick(name, _s=[_t.time()]):
                if sync:
                    torch.cuda.synchronize(dev)
                if os.environ.get("NS12_DEBUG") == "1":
                    print("NS12_DEBUG", name, int(self._fail[0]), int(self._coll[0]) if self._coll is not None else None,
                          flush=True)
                now = _t.time()
                prof[name] = prof.get(name, 0.0) + now - _s[0]
                self.stats["prof12_" + name] = round(self.stats.get("prof12_" + name, 0.0) + now - _s[0], 4)
                _s[0] = now
            tick("pre12")
        else:
            def tick(name):
                pass
        tb = getattr(self, "_tokbad", None)
        self._tokbad = None
        z = getattr(self, "_z12", None)
        if z is None:
            z = self._z12 = dict(coll=torch.zeros(1, dtype=torch.int32, device=dev),
                                 viol=torch.zeros(1, dtype=torch.int32, device=dev))
        self._coll = z["coll"]
        self._coll.zero_()
        self._viol = z["viol"]
        self._deferred = [self._coll[0] != 0]
        if tb is not None:
            self._deferred.append(tb)
        fd = np.zeros((len(P.sheads), 4), np.int64)
        lr = np.full(len(P.sheads), -(1 << 62), np.int64)
        keep = []
        for i, n in enumerate(P.sheads):
            c = P.heads[n][1]["cache"]
            pos_, K_, V_ = c.pos, c.K, c.V
            keep += [pos_, K_, V_]
            fd[i] = [pos_.data_ptr() if pos_.numel() else 0, K_.data_ptr() if K_.numel() else 0,
                     V_.data_ptr() if V_.numel() else 0, int(pos_.shape[0])]
            stale = os.environ.get("NS11_CTL_STALE")
            if stale is not None:
                pv = getattr(self, "_stale11", {}).get(n)
                if not hasattr(self, "_stale11"):
                    self._stale11 = {}
                self._stale11[n] = (fd[i].copy(), (pos_, K_, V_))
                if n == stale and pv is not None:
                    fd[i] = pv[0]
                    keep += list(pv[1])
            best = None
            for L in self._suploc[n]:
                k = (N - 1 - c0 - L) // F35
                if k >= 0:
                    rr = c0 + F35 * k + L
                    if rr >= 0 and (best is None or rr > best):
                        best = rr
            if best is not None:
                lr[i] = best
        tick("host_tables")
        FD = self._h2d(fd.reshape(-1))
        LR = self._h2d(lr)
        SC = torch.empty(len(P.sheads), dtype=dt, device=dev)
        SCc = torch.empty(len(P.sheads), dtype=torch.uint8, device=dev)
        mod.scores(FD, self._qc11, self._qo11, self._dk11, SC, SCc, self._fail)
        WT = torch.empty(P.nwt, dtype=dt, device=dev)
        mod.wt(SC, SCc, WT, self._fail)
        WB = torch.empty(len(P.sheads) * self._wbw, dtype=dt, device=dev)
        ovin, self._ov_in = getattr(self, "_ov_in", None), None
        m = 0 if ovin is None else int(ovin["pos"].shape[0])
        xa = self._xargs12(NT)           # (v14: the kernel options' extra buffers; v12 / v13: none)
        b = self._bufs(NT + (m + 3) // 4 + 1)
        NE = m + NT * 4
        CLS = torch.empty(max(NT, 1), dtype=torch.uint8, device=dev)
        OVP, OVK, OVV, OVF = b["OVP"], b["OVK"], b["OVV"], b["OVF"]
        dk_, dv_ = P.mem_dk, P.mem_dv
        if m:
            # (a merged chunk) the input rows of requests inside the chunk: their memory entries (evaluated by the other
            # paths, below every stream position) first in the overlay, then the stream's; a stream row before a
            # request's boundary row must have none of that request's input rows among its candidates (ht12: viol)
            OVP[:m] = ovin["pos"]
            OVK[:m * dk_] = ovin["K"].reshape(-1)
            OVV[:m * dv_] = ovin["V"].reshape(-1)
            OVF[:m] = 1
        RECP = RECM = None
        if record:
            RECP = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
            RECM = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
        if getattr(self, "poison", False):
            for t_ in (OVK[m * dk_:], OVV[m * dv_:], WB):
                t_.fill_(float("nan"))
        cc = 1
        while cc < 2 * max(NE, 1):
            cc <<= 1
        LSP, kp = self._ls12(b, cc, ovin)
        tick("scores_alloc")
        mod.pre(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSP, LR, WB, self._wbw, WT, self._fail, self._coll, *xa,
                CLS, OVP[m:], OVK[m * dk_:], OVV[m * dv_:], OVF[m:], RECP)
        tick("P")
        from .gpu_frames8 import ext8
        ORD = ext8().partition(CLS[:NT])[0]
        if os.environ.get("NS11_CTL_DROPOV") == "1":                       # (negative control) one entry dropped
            f = torch.nonzero(OVF[:NE])[:1].squeeze(1)
            OVF[f] = 0
        ctl12 = self.ctl12 or {}
        if ctl12.get("tag"):                                                 # (negative control) a wrong step tag:
            f = torch.nonzero(OVF[:NE])[:1].squeeze(1)                        # one entry's position moved one step later
            OVP[f] += F35
        # the overlay: chunk-local index + stable sort by slot
        Ch = b["Ch"][:cc]
        Ch.fill_(-1)
        Cmx = b["Cmx"][:cc]
        Cmx.zero_()
        from .htstore import ext12
        E = ext12()
        E.overlay(OVK[:NE * P.mem_dk], OVF[:NE], NE, self._camd12, Ch, b["sid"], b["idx"], b["sk"], b["ord"], b["Cst"],
                  b["Cen"], Cmx, self._fail)
        tick("overlay12")
        LSM, km = LSP, kp
        CY = torch.empty((max(P.ncarry + (P.em_dv if self.msplit else 0), 1), max(NT, 1)), dtype=dt, device=dev)
        HV = torch.empty(max(NT, 1), dtype=dt, device=dev)
        if getattr(self, "poison", False):
            for t_ in (CY, HV):
                t_.fill_(float("nan"))
        PRED = torch.full((N,), -1, dtype=torch.int16, device=dev)
        if getattr(self, "_nopred", False) and expv and not record:
            PRED = None           # (v14, lazy records chunks) no prediction array: the kernels' own comparison (MM) only
        MM = torch.full((1,), N, dtype=torch.int64, device=dev)
        self._mm11 = MM
        expv = 1 if expv else 0
        tick("ls_alloc")
        mod.main_(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSM, LR, WB, self._wbw, WT, self._fail, self._coll, *xa,
                  CLS, ORD, CY, HV, PRED, MM, expv, RECM, 0)
        tick("M")
        if self.msplit:
            mod.main_(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSM, LR, WB, self._wbw, WT, self._fail, self._coll, *xa,
                      CLS, ORD, CY, HV, PRED, MM, expv, RECM, 2)
            tick("Mbytes")
        mod.main_(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSM, LR, WB, self._wbw, WT, self._fail, self._coll, *xa,
                  CLS, ORD, CY, HV, PRED, MM, expv, RECM, 1)
        tick("T")
        # the commit's check (representability) with the chunk: a failure is the chunk's premise failing
        ht = P.memcache._ht
        g = -1 if P.memcache.g is None else int(P.memcache.g)
        cargs = (b["sk"], b["ord"], NE, Ch, b["Cen"], Cmx, OVP, OVK, OVV, P.mem_dk, P.mem_dv, ht["Hh"], ht["Hn"], ht["Hp"],
                 ht["HK"], ht["HV"], g, int(bool(P.memcache.zero)), ht["occ"])
        E.commit(1, *cargs, self._fail, None)
        tick("commit_check")
        self._ht_pend = (cargs, NE)
        self._pend = {}
        self._lsmC = {}
        flag11 = []
        self._flag11 = flag11
        ps_dev = self._h2d(lr + A)
        for i, n in enumerate(P.sheads):
            if lr[i] < 0:
                continue
            hd = P.heads[n][1]
            c = hd["cache"]
            if not hd["own"]:
                continue
            dv = int(hd["V4"].out)
            if c.pos.shape[0] == 0:
                self._fail.fill_(1)
                continue
            Kref = c.K[-1:]
            flag11.append((c, ps_dev[i:i + 1], Kref, WB[i * self._wbw:i * self._wbw + dv].view(1, dv)))
        tick("pend")
        self._keep11 = (keep, kp, km, FD, LR, SC, SCc, src, WT)
        self._pend_n = (N, True)
        self._xdone = True
        self._memo = {}
        self.stats["v12_chunks"] = self.stats.get("v12_chunks", 0) + 1
        for k_, v_ in P.memcache.stats_ht.items():
            self.stats["store_" + k_] = v_
        self.stats["v11_chunks"] = self.stats.get("v11_chunks", 0) + 1
        self.stats["v11_steps"] = self.stats.get("v11_steps", 0) + NT
        self.stats["v11_rows"] = self.stats.get("v11_rows", 0) + N
        if os.environ.get("NS11_CLASSCOUNT") == "1":
            cnt = torch.bincount(CLS[:NT].long(), minlength=256).tolist()
            for k_, n_ in enumerate(cnt):
                if n_:
                    nm = "GENERIC" if k_ == 255 else P.classes10[k_]["name"]
                    self.stats["v11_opc_" + nm] = self.stats.get("v11_opc_" + nm, 0) + int(n_)
        if record:
            self.last_v11 = dict(recP=RECP, recM=RECM, c0=c0, NT=NT, N=N, cls=CLS[:NT].clone())
            self.last_X = torch.where(torch.isnan(RECM), RECP, RECM)
            self.last_cls = None
            self.last_dense_opc = None
        return PRED

    def _ls12(self, b, cc, ovin=None):
        """LS table: block 0 the fetch cache (lsm10: empty chunk part, D, B); block 1 the memory store (gen12.ht12)"""
        P = self._p11
        fc = P.heads[P.fetch][1]["cache"]
        row, Gs, keep = [], [], []
        for part in (self._empty_part(fc), fc.D, fc.B):
            a = part.args()
            keep += a
            row += [t.data_ptr() if t.numel() else 0 for t in a]
            Gs.append(int(part.G))
        r0 = row + Gs
        ht = P.memcache._ht
        r1 = [ht["Hh"].data_ptr(), ht["Hn"].data_ptr(), ht["Hp"].data_ptr(), ht["HK"].data_ptr(), ht["HV"].data_ptr(),
              ht["cap"] - 1, b["Ch"].data_ptr(), b["Cst"].data_ptr(), b["Cen"].data_ptr(), b["Cmx"].data_ptr(),
              b["ord"].data_ptr(), b["OVP"].data_ptr(), b["OVK"].data_ptr(), b["OVV"].data_ptr(), cc - 1]
        if ovin is not None:          # [15] visibility table (plo, phi, b: int64 x nreq each), nreq, stream start, nskip, viol
            r1 += [ovin["tab"].data_ptr(), int(ovin["tab"].shape[1]), int(ovin["start"]), int(ovin["nskip"]),
                   ovin["viol"].data_ptr()]
        else:
            r1 += [0, 0, 0, 0, 0]
        r1 += [0] * (NHT - len(r1))
        key = tuple(r0 + r1)            # (the descriptor's own values: re-uploaded only when a pointer or count changed)
        got = getattr(self, "_lsd12", None)
        if got is not None and got[0] == key:
            return got[1], keep + ([ovin["tab"], ovin["viol"]] if ovin is not None else [])
        assert len(r0) == NHT
        LS = self._h2d(np.asarray(r0 + r1, np.int64))
        self._lsd12 = (key, LS, keep)
        return LS, keep + ([ovin["tab"], ovin["viol"]] if ovin is not None else [])

    def _lookup_lsm(self, c, hd, q, r, cpos, cK, cV):
        """(the other paths' dense / safe rows: v7..v10's per-head lookup) the memory store's table as the committed
        source when it is current (no sync of the LSM parts); else the LSM lookup"""
        from .htstore import HTCache, ext12
        if not (isinstance(c, HTCache) and c._mode == "ht" and os.environ.get("NS12_DENSE_HT", "1") == "1"):
            return super()._lookup_lsm(c, hd, q, r, cpos, cK, cV)
        from .gpu_frames import _hash_cols
        from .gpu_frames3 import sort_new
        from .lsm import Part
        Cp = self._memo.get(("lsmC", id(c)))
        if Cp is None:
            C = sort_new(c, cpos, cK, cV) if cpos.shape[0] else (cpos, cK, cV, cpos[:0])
            self._lsmC[id(c)] = C
            Cp = self._memo[("lsmC", id(c))] = Part(*C)
        ht = c._ht
        if Cp.n == 0 and not bool((ht["Hn"] != 0).any()):      # (as v5: an empty cache and no chunk entries -> None)
            return None
        dev = q.device
        if "cam_q_t" not in hd:
            hd["cam_q_t"] = torch.as_tensor(hd["cam_q"], dtype=torch.int64, device=dev)
            hd["cam_d_t"] = torch.as_tensor(list(c.cam_dims), dtype=torch.int64, device=dev)
        qa = (q.index_select(1, hd["cam_q_t"]) * hd["qscale"]).contiguous()
        qh = _hash_cols(qa)
        out, okv = ext12().lookup_ht(Cp.args(), ht["Hh"], ht["Hn"], ht["Hp"], ht["HK"], ht["HV"], qh, q.contiguous(), r,
                                     qa, hd["cam_d_t"], float(hd["rho"]), int(c.dcap), self.Udev, self._fail, self._coll)
        self.stats["v12_dense_ht_lookups"] = self.stats.get("v12_dense_ht_lookups", 0) + 1
        return out, okv.bool()

    def commit_pending(self):
        hp, self._ht_pend = self._ht_pend, None
        super().commit_pending()
        if hp is not None:
            cargs, NE = hp
            from .htstore import ext12
            ctl = None
            if (self.ctl12 or {}).get("stale"):
                ctl = torch.tensor([1, 0], dtype=torch.int32, device=self.dev)
            ext12().commit(0, *cargs, self._p11.memcache._ht["fail"], ctl)
            self._p11.memcache.table_committed(NE)
