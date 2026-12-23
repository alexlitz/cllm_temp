"""GPU teacher-forced frame evaluator, v11 (round 9, opt-in `--ev v11`).  *[draft -- AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.23)

A clean-sheet evaluator for fp32 builds: one thread per VM step, the step row and its 34 byte rows end to end in
registers (gen11.py), no residual array, no token tensor beyond the chunk's int16 input, no per-sublayer launches.
Per plain stream chunk (positions None):

  scores   the committed reference key of every structural head checked uniform, its exact score (exact_dot);
  P        k11_pre: per step its fronts + checks, opcode class, BYTEF entry, the MEM rows' memory entries (overlay);
  sort     the overlay's flagged entries sorted by (hash, position) once (gpu_frames3.sort_new -> lsm.Part), the
           same chunk part v10's lookups and the commit use;
  M, T     k11_main / k11_tail over the class-sorted steps (ns8.partition): predictions of every row;
  commit   the memory cache (lsm commit, unchanged) and every flag cache through v7's commit (its fast path) from
           ONE entry per head -- the last support row in the chunk: with every key equal to the reference key (checked),
           v2's (D) keeps exactly the entries younger than g < 35 rows, i.e. that one.
Any other chunk (prompt / merged request rows / no step anchor yet) runs v10's path; any run-time premise failure
-> the chunk again in v7's safe mode (_feed_chunk6), as every earlier version.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames10 import V10Runner

F35 = 35


class V11Runner(V10Runner):
    _p11 = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # fp32: on v10's classes (as rounds 9-12).  fp64 / mixed (round 13, wide11): v10's generator does not cover
        # them (gen10.unsupported: a sink cell / two-precision parts), v11's does; the opcode classes are then built
        # here with no forced sublayer (step_classes10(noforce=True)) and every non-v11 chunk runs v9's path.
        wide = None
        if (not getattr(self, "_v10on", False) and os.environ.get("NS11_WIDE", "1") == "1"
                and os.environ.get("NS10", "1") == "1" and self._opc is not None and self._v8on
                and self.stats.get("v10_off")):
            wide = self.stats.get("v10_off")
        self._v11on = os.environ.get("NS11", "1") == "1" and (
            (getattr(self, "_v10on", False) and self.net.spec.dtype == np.float32) or wide is not None)
        self._dt11 = torch.float64 if self.net.spec.dtype == np.float64 else torch.float32
        if self._v11on and wide is not None:
            from .gpu_frames10 import step_classes10
            self._cls10, _F10, forced = step_classes10(self.net.spec, getattr(self.net, "plan", None),
                                                       split=os.environ.get("NS10_SPLIT", "1") == "1", noforce=True)
            assert not forced and int(_F10) == int(self._opc[3])
            self.stats.update(v11_wide=wide, v10_classes=len(self._cls10))
        self._mods11 = {}
        self._ctx = None             # device int16[35]: the 35 tokens before next_pos
        self._anchor = None          # absolute position of some step row (the frame structure's phase)
        self.ctl11 = None            # (negative controls) gen11 ctl dict
        if self._v11on:
            from .gen11 import Plan11
            self._p11 = Plan11(self)
            self._static11()
            self.stats.update(v11=True)

    def regen(self):
        super().regen()
        if self._p11 is not None:
            from .gen11 import Plan11
            self._p11 = Plan11(self)
            self._static11()
            self._mods11 = {}

    def reset(self):
        super().reset()
        self._ctx = None
        self._anchor = None

    def _static11(self):
        P = self._p11
        dev = self.dev
        qc, qo, dk = [], [], []
        for n in P.sheads:
            hd = P.heads[n][1]
            q = hd["odesc5"][1].detach().to(self._dt11).reshape(-1).cpu().numpy()
            qo.append(sum(len(x) for x in qc))
            qc.append(q)
            dk.append(int(hd["K4"].out))
            assert len(q) == dk[-1]
        self._qc11 = torch.as_tensor(np.concatenate(qc), dtype=self._dt11, device=dev)
        self._qo11 = torch.as_tensor(np.asarray(qo, np.int64), device=dev)
        self._dk11 = torch.as_tensor(np.asarray(dk, np.int32), device=dev)
        self._wbw = max(int(P.heads[n][1]["V4"].out) for n in P.sheads)
        # per structural head: the support locals (frame layout)
        self._suploc = {n: [L for L in range(35) if n in P.support[L]] for n in P.sheads}

    def _mod11(self, record):
        key = (bool(record), repr(sorted((self.ctl11 or {}).items())))
        got = self._mods11.get(key)
        if got is None:
            from . import gen11
            m, _ = gen11.build(self._p11, record=bool(record), ctl=self.ctl11)
            got = self._mods11[key] = m
        return got

    # ------------------------------------------------------------------ chunk
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        from .gpu_frames6 import MergedPositions
        if (isinstance(positions, MergedPositions) and not positions.reqs and self._v11on and not self._safe
                and os.environ.get("NS11_SPLITMERGE", "1") == "1" and 0 < len(positions.pre) < positions.n
                and int(positions.pre.max()) < positions.start and positions.start == self.next_pos):
            # a merged chunk with no request inside it (input rows of earlier requests at its head): the same as the
            # serial feeds -- the input rows at their positions, committed, then the stream rows (merge_gate's
            # property: merged == serial on every lane, prediction and cache) -- so the stream rows run v11
            k = len(positions.pre)
            p1 = self.feed_chunk(toks[:k], positions=[int(x) for x in positions.pre], commit=True, record=record)
            X1 = self.last_X if record else None
            p2 = self.feed_chunk(toks[k:], None, commit=commit, record=record)
            self.stats["v11_split_merges"] = self.stats.get("v11_split_merges", 0) + 1
            if record:
                self.last_X = torch.cat([X1, self.last_X], dim=1)
                self.last_v11 = None
            return torch.cat([p1.to(p2.dtype), p2])
        preds = super().feed_chunk(toks, positions, commit, record)
        self._after_chunk(toks, positions)
        return preds

    def _after_chunk(self, toks, positions):
        """keep the last 35 stream tokens (device) for the next chunk's previous-frame rows (token mode)"""
        if not self._v11on:
            return
        if toks is None:                  # a records chunk: the next chunk's context is its last record (PRC)
            self._ctx = None
            return
        from .gpu_frames6 import MergedPositions
        if isinstance(positions, MergedPositions):
            toks = toks[len(positions.pre):]
        elif positions is not None:
            return                        # input rows at their reserved positions: not stream rows
        t = toks[-F35:] if len(toks) > F35 else toks          # (only the last 35 are kept: no whole-chunk copy)
        t = t if isinstance(t, torch.Tensor) else torch.as_tensor(np.asarray(t).astype(np.int64))
        t = t.to(self.dev, non_blocking=True)
        if t.dtype != torch.int16:
            t = t.to(torch.int16)
        n = t.shape[0]
        if n >= F35:
            self._ctx = t[n - F35:].clone()
        else:
            base = self._ctx if self._ctx is not None else torch.full((F35,), -1, dtype=torch.int16, device=self.dev)
            self._ctx = torch.cat([base, t])[-F35:].clone()

    def _rec_tokens(self):
        """(fallback of a records chunk) its token tensor [prev, tokens...(, HALT)] expanded on the device by cuda/fdx.cu
        (the same function the kernels evaluate): D = expand(prc) ++ expand(rd), the chunk is D[34 : 34 + N]"""
        from .fast_verify4 import fdx, ids
        from . import codec as CC
        rd, prc, nrec, mode = self._rec_args
        N = 35 * nrec + (1 if mode == 2 else 0)
        D = torch.empty(35 * nrec + 36, dtype=torch.int16, device=self.dev)
        fdx().expand(prc.view(1, 8), D, 0, ids())
        if nrec:
            fdx().expand(rd, D, 35, ids())
        D[35 + 35 * nrec:].fill_(CC.L_HALT)
        return D[34:34 + N]

    def _feed(self, toks, positions=None, record=False):
        if self._rec_args is not None and (self._safe or not self._v11on):
            self._mm11 = None
            self._flag11 = None
            toks = self._rec_tokens()
        if self._rec_args is not None and not self._safe:
            self.last_v11 = None
            rd, prc, nrec, mode = self._rec_args
            N = 35 * nrec + (1 if mode == 2 else 0)
            if self._z16 is None:
                self._z16 = torch.zeros(1, dtype=torch.int16, device=self.dev)
            return self._run11(self._mod11(record), N, 0, (self._z16, self._z16, rd, prc, nrec, mode), record, True)
        if self._safe or not self._v11on or positions is not None or self._ctx is None:
            self.last_v11 = None
            self._mm11 = None
            self._flag11 = None
            return V10Runner._feed(self, toks, positions, record)
        if self._anchor is None:
            # the frame phase from the context: the latest step-row token (END / SEED / TOOL) among the last 35
            ctx = self._ctx.cpu().numpy().astype(np.int64)
            st = set(int(x) for x in self._p11.end["tokens"])
            idx = [i for i in range(F35) if int(ctx[i]) in st]
            if not idx:
                self.last_v11 = None
                self._mm11 = None
                return V10Runner._feed(self, toks, positions, record)
            self._anchor = self.next_pos - F35 + idx[-1]
        mod = self._mod11(record)
        tok = self._upload_tokens(toks)
        if tok.dtype != torch.int16:
            tok = tok.to(torch.int16)
        N = int(tok.shape[0])
        c0 = -((self.next_pos - self._anchor) % F35)       # thread 0's step row (chunk-relative), <= 0
        exp_next = getattr(self, "_exp_next", None)         # (device int16[1]: the draft's token after the chunk)
        TD = torch.empty(N + 1, dtype=torch.int16, device=self.dev)
        TD[:N] = tok
        if exp_next is None:
            TD[N:].fill_(-1)
        else:
            TD[N:] = exp_next
        return self._run11(mod, N, c0, (self._ctx, TD, self._z32i, self._z32i, 0, 0), record, exp_next is not None)

    def feed_records(self, rd, prc, nrec, halted, commit=False):
        """(loop v4, plain chunks) the chunk [prev, tokens of nrec records (+ HALT)] straight from the fast draft's
        records on the device (rd: int32 (nrec, 8); prc: int32 (8,), the previous chunk's last record): no token
        tensor.  Returns (preds int16 [N], mm): mm an int64 [1] device tensor -- the first row whose prediction differs
        from the draft's next token, else N -- or None when the chunk ran another path (the caller compares preds)."""
        self._anchor = self.next_pos             # a records chunk starts at a step row (its first row is `prev`)
        self._rec_args = (rd.contiguous(), prc.contiguous(), int(nrec), 2 if halted else 1)
        self._mm11 = None
        try:
            preds = self.feed_chunk(None, None, commit=commit)
        finally:
            self._rec_args = None
        return preds, self._mm11

    _z16 = None
    _rec_args = None
    _prof11 = {} if os.environ.get("NS11_PROF") else None

    _flag11 = None

    def _commit_flag11(self):
        """the structural heads' caches after a v11 chunk: each holds exactly its last support row of the chunk (every
        key == the committed reference key -- checked on the device; S3: dominance gap < support spacing, so v2's (D)
        drops every older entry).  The same entries v2's evict_merge keeps, by assignment."""
        fl, self._flag11 = self._flag11, None
        if not fl:
            return
        z = getattr(self, "_z64_1", None)
        if z is None:
            z = self._z64_1 = torch.zeros(1, dtype=torch.int64, device=self.dev)
        for c, ps, K, V in fl:
            c.pos, c.K, c.V = ps, K, V
            c._grp = None
            c.hk = z
            c._clean = c.pos

    def commit_pending(self):
        if self._prof11 is None:
            self._commit_flag11()
            return super().commit_pending()
        self._commit_flag11()
        import time as _t
        if os.environ.get("NS11_PROF") == "2":
            torch.cuda.synchronize(self.dev)
        t0 = _t.time()
        r = super().commit_pending()
        if os.environ.get("NS11_PROF") == "2":
            torch.cuda.synchronize(self.dev)
        self._prof11["commit"] = self._prof11.get("commit", 0.0) + _t.time() - t0
        return r
    _mm11 = None

    @property
    def _z32i(self):
        z = getattr(self, "_z32i_", None)
        if z is None:
            z = self._z32i_ = torch.zeros(8, dtype=torch.int32, device=self.dev)
        return z

    def _run11(self, mod, N, c0, src, record, expv):
        P = self._p11
        dev = self.dev
        dt = self._dt11
        A = self.next_pos
        NT = (N - c0 + F35 - 1) // F35
        prof = self._prof11
        if prof is not None:
            import time as _t
            sync = os.environ.get("NS11_PROF") == "2"

            def tick(name, _s=[_t.time()]):
                if sync:
                    torch.cuda.synchronize(dev)
                now = _t.time()
                prof[name] = prof.get(name, 0.0) + now - _s[0]
                _s[0] = now
        else:
            def tick(name):
                pass
        tb = getattr(self, "_tokbad", None)
        self._tokbad = None
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred = [self._coll[0] != 0]
        if tb is not None:
            self._deferred.append(tb)
        # structural heads' committed caches (descriptor rows) and the commit's last support rows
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
            if stale is not None:          # (negative control) one head's committed-cache descriptor from the chunk before
                pv = getattr(self, "_stale11", {}).get(n)
                if not hasattr(self, "_stale11"):
                    self._stale11 = {}
                self._stale11[n] = (fd[i].copy(), (pos_, K_, V_))
                if n == stale and pv is not None:
                    fd[i] = pv[0]
                    keep += list(pv[1])
            best = None
            for L in self._suploc[n]:
                # the largest rr = c0 + 35 k + L < N, k >= 0, rr >= 0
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
        LSP, kp = self._ls11(None)
        CLS = torch.empty(max(NT, 1), dtype=torch.uint8, device=dev)
        OVP = torch.empty(max(NT, 1) * 4, dtype=torch.int64, device=dev)
        OVK = torch.empty(max(NT, 1) * 4 * P.mem_dk, dtype=dt, device=dev)
        OVV = torch.empty(max(NT, 1) * 4 * P.mem_dv, dtype=dt, device=dev)
        OVF = torch.empty(max(NT, 1) * 4, dtype=torch.uint8, device=dev)
        RECP = RECM = None
        if record:
            RECP = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
            RECM = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
        if getattr(self, "poison", False):
            for t_ in (OVK, OVV, WB):
                t_.fill_(float("nan"))
        tick("scores_alloc")
        mod.pre(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSP, LR, WB, self._wbw, WT, self._fail, self._coll,
                CLS, OVP, OVK, OVV, OVF, RECP)
        tick("P")
        from .gpu_frames8 import ext8
        ORD = ext8().partition(CLS[:NT])[0]
        # the overlay: flagged memory entries, sorted by (hash, position)
        from .gpu_frames3 import sort_new
        from .lsm import Part
        idx = torch.nonzero(OVF[:NT * 4]).squeeze(1)
        mc = P.memcache
        cpos = OVP[idx]
        cK = OVK.view(-1, P.mem_dk)[idx]
        cV = OVV.view(-1, P.mem_dv)[idx]
        if os.environ.get("NS11_CTL_DROPOV") == "1" and cpos.shape[0] > 1:     # (negative control) an entry dropped
            cpos, cK, cV = cpos[1:], cK[1:], cV[1:]
        C = sort_new(mc, cpos, cK, cV) if cpos.shape[0] else (cpos, cK, cV, cpos[:0])
        Cp = Part(*C)
        tick("partition_overlay_sort")
        LSM, km = self._ls11(Cp)
        CY = torch.empty((max(P.ncarry, 1), max(NT, 1)), dtype=dt, device=dev)
        HV = torch.empty(max(NT, 1), dtype=dt, device=dev)
        if getattr(self, "poison", False):           # (NS7_POISON) every buffer a kernel writes before it reads: NaN
            for t_ in (CY, HV):
                t_.fill_(float("nan"))
        PRED = torch.full((N,), -1, dtype=torch.int16, device=dev)
        MM = torch.full((1,), N, dtype=torch.int64, device=dev)
        self._mm11 = MM
        expv = 1 if expv else 0
        tick("ls_alloc")
        mod.main_(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSM, LR, WB, self._wbw, WT, self._fail, self._coll,
                  CLS, ORD, CY, HV, PRED, MM, expv, RECM, 0)
        tick("M")
        mod.main_(*src, N, NT, c0, A, self.ETe, FD, SC, SCc, LSM, LR, WB, self._wbw, WT, self._fail, self._coll,
                  CLS, ORD, CY, HV, PRED, MM, expv, RECM, 1)
        tick("T")
        # ---- the commit's entries
        pend = {}
        self._pend = pend
        self._lsmC = {}
        if cpos.shape[0]:
            pend[id(mc)] = (mc, cpos, cK, cV)
            self._lsmC[id(mc)] = C
        flag11 = []
        self._flag11 = flag11
        psv = lr.copy()
        ps_dev = self._h2d(psv + A)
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
            ent = (c, ps_dev[i:i + 1], Kref, WB[i * self._wbw:i * self._wbw + dv].view(1, dv))
            if os.environ.get("NS11_FLAGCOMMIT", "1") == "1":
                flag11.append(ent)          # (proofs/check_v11.py S3: v2's (D) keeps exactly this entry)
            else:
                pend[id(c)] = ent
        tick("pend")
        self._keep11 = (keep, kp, km, FD, LR, SC, SCc, src, Cp, WT)
        self._pend_n = (N, True)
        self._xdone = True
        self._memo = {}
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
            full = torch.where(torch.isnan(RECM), RECP, RECM)
            self.last_X = full
            self.last_cls = None
            self.last_dense_opc = None
        return PRED

    def _ls11(self, Cp):
        """LS table: block 0 the fetch cache [empty chunk part, D, B], block 1 the memory cache [Cp, D, B]"""
        from .lsm import Part
        P = self._p11
        rows, keep = [], []
        fc = P.heads[P.fetch][1]["cache"]
        for c, C in ((fc, None), (P.memcache, Cp)):
            if C is None:
                z = torch.zeros(0, dtype=torch.int64, device=self.dev)
                C = self._empty_part(c)
            row, Gs = [], []
            for part in (C, c.D, c.B):
                a = part.args()
                keep += a
                row += [t.data_ptr() if t.numel() else 0 for t in a]
                Gs.append(int(part.G))
            rows.append(row + Gs)
        return self._h2d(np.asarray(rows, np.int64).reshape(-1)), keep

    def _empty_part(self, c):
        from .lsm import Part
        ep = getattr(self, "_eparts", None)
        if ep is None:
            ep = self._eparts = {}
        p = ep.get(id(c))
        if p is None:
            dk, dv = c.B.K.shape[1], c.B.V.shape[1]
            z = torch.zeros(0, dtype=torch.int64, device=self.dev)
            p = ep[id(c)] = Part(z, torch.zeros((0, dk), dtype=c.B.K.dtype, device=self.dev),
                                 torch.zeros((0, dv), dtype=c.B.V.dtype, device=self.dev), z)
        return p
