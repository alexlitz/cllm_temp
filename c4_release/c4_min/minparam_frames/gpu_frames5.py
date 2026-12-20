"""GPU teacher-forced frame evaluator, v5: v4 with fused per-row kernels.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.13)

v4 (gpu_frames4.CompactRunner) evaluates every map of a sublayer as its own sparse-linear kernel over
every row, writing each intermediate (an FFN's unit pre-activations, its activations, its outputs,
the 268 unembedding logits) to global memory and reading it back: on the steps-opt image ~35% of the
GPU time was such map passes and the logits alone were ~2.2 GB per 2.1M-row chunk.  v5 changes the
evaluation order only:

* the non-step part of a run of consecutive FFN sublayers (no attention sublayer between them) is one
  kernel: one thread per row executes the sublayers in order, keeping the unit activations in local
  memory and adding each output to the residual exactly as v4 does (`cuda/ns5.cu` k_ffn_run).  The
  step rows' parts of those sublayers (disjoint rows) still run v4's compact code at their own
  sublayer.  Why this is the same computation: every value is the same floating-point operation on the
  same operands in the same order as v4 (splin's sum order with its zero padding, the bias add,
  ffn_act's activation formulas, one residual addition per output), compiled with --fmad=false; a
  non-step row's values depend only on that row's own residual column; and between two attention
  sublayers no other sublayer reads a non-step row.  v4's check "no step row before the step lane is
  final" is kept (a device flag, checked at the commit before the chunk is accepted).
* the unembedding and the argmax are one kernel per row (no logits array): the same logit arithmetic,
  the first maximal index as torch.argmax.

Gate: netspeed_gate.py --ev v5 (every residual lane bit-identical to v2, every prediction == the
reference, on cuda:0 and cuda:1).
"""
from __future__ import annotations

import os
import struct

import numpy as np
import torch

from . import gpu_frames2 as G2
from .gpu_frames4 import CompactRunner

_EXT5 = None
MAXH = 128          # cuda/ns5.cu


def ext5():
    global _EXT5
    if _EXT5 is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT5 = G2.load_ext("rv_ns5", os.path.join(here, "cuda", "ns5.cu"))
    return _EXT5


class FusedRunner(CompactRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        dev = self.dev
        ext5()
        self._keep = []                  # tensors the descriptors point into
        self._use_gen = os.environ.get("NS5_NOGEN") != "1"
        runs, cur = [], []
        nfused = 0
        for li, L in enumerate(self.L):
            if L is None:
                continue
            if L["kind"] == "attn":
                if cur:
                    runs.append(cur)
                cur = []
                continue
            d = self._ns_desc(li, L)
            if d is None:
                if any(p[0]["ns"] is not None for p in L["parts"]):
                    if cur:
                        runs.append(cur)      # a non-step part v5 does not fuse: ends the run
                    cur = []
                continue
            cur.append((li, d))
            nfused += 1
        if cur:
            runs.append(cur)
        self._run_first = {}
        self._fused = set()
        for r in runs:
            desc = torch.as_tensor(np.stack([d for _, d in r]), device=dev)
            outl = torch.cat([p[0]["ns"]["out4"]["outlA"] for li, _ in r for p in self.L[li]["parts"]
                              if p[0]["ns"] is not None])
            self._run_first[r[0][0]] = (desc, outl, [li for li, _ in r])
            self._fused.update(li for li, _ in r)
        self.stats.update(fused_ffn=nfused, fused_runs=len(runs))
        # step-row parts: runs of consecutive FFN sublayers (no attention between) in one kernel
        sruns, cur = [], []
        for li, L in enumerate(self.L):
            if L is None:
                continue
            d = None
            if L["kind"] == "ffn" and (li in self._fused or all(p[0]["ns"] is None for p in L["parts"])):
                d = self._step_desc(li, L)
            if d is None:
                if L["kind"] == "attn" or (L["kind"] == "ffn" and any(p[0]["all"] is not None for p in L["parts"])):
                    if cur:
                        sruns.append(cur)
                    cur = []
                continue
            cur.append((li, d))
        if cur:
            sruns.append(cur)
        self._srun_first, self._sfused, self._srun_of = {}, set(), {}
        for r in sruns:
            desc = torch.as_tensor(np.stack([d for _, d in r]), device=dev)
            logs = [p[0]["all"]["out4"]["logA"] for li, _ in r for p in self.L[li]["parts"] if p[0]["all"] is not None]
            logs = [t for t in logs if t.numel()]
            self._srun_first[r[0][0]] = (desc, torch.cat(logs) if logs else None)
            self._sfused.update(li for li, _ in r)
            for li, _ in r:
                self._srun_of[li] = r[0][0]
        self.stats.update(fused_step_ffn=len(self._sfused), fused_step_runs=len(sruns))
        # all-row flag heads with a constant query: lookup + output map + residual add in one kernel
        nf = 0
        for li, L in enumerate(self.L):
            if L is None or L["kind"] != "attn":
                continue
            outs = [set(hd["outl"].cpu().tolist()) for hd in L["heads"]]
            for k, hd in enumerate(L["heads"]):
                od = self._head_desc(hd)
                if od is None:
                    continue
                others = set().union(*[o for j, o in enumerate(outs) if j != k])
                if outs[k] & others or len(outs[k]) != hd["outl"].numel():
                    continue                     # (an output lane shared with another head: v4 order)
                hd["odesc5"] = od
                nf += 1
        self.stats.update(fused_heads=nf)
        # straight-line kernels for the fused runs (gen5.py); NS5_NOGEN=1: the descriptor kernels
        self._gen = None
        if self._use_gen and (self._run_first or self._srun_first):
            from . import gen5
            mod, table = gen5.build(self)
            self._gen = (mod, {(k, li0): i for i, (k, li0, _) in enumerate(table)})
        self.stats.update(generated=self._gen is not None)
        U = self.U4
        assert int(self.out_ids.max()) < 2 ** 15
        self._U5 = (U.lane.contiguous(), U.w.contiguous(), None if U.b is None else U.b.contiguous())
        self._viol = None
        self._hl = {}
        e0 = torch.zeros(0, dtype=torch.int64, device=dev)
        self._ordall_e = e0
        self._noQg = dict(idx=e0, home=e0.to(torch.uint8))
        # content caches with the capped rule (the Doom memory cache): two-level entries (lsm.py)
        from .lsm import LSMCache
        nl = 0
        seen = set()
        for lc in self.caches:
            for c in lc or ():
                # the capped memory cache, and the fetch cache (rho 0, no window: v2 reads only the
                # latest candidate there, and lookup_lsm certifies that there is no other one)
                if id(c) in seen or not c.cam or not ((c.dcap and c.window is not None) or (c.rho == 0 and c.window is None)):
                    continue
                seen.add(id(c))
                LSMCache.convert(c)
                nl += 1
        self.stats.update(lsm_caches=nl)
        self._lsmC = {}

    def _ns_desc(self, li, L):
        """the descriptor row of sublayer li's non-step part, or None if v5 does not fuse it (a part
        with a float32 cast -- the mixed plan -- only through the generated kernels)"""
        if len(L["parts"]) != 1:
            ok = self._use_gen and all(p[0]["ns"] is None or (not p[0]["ns"]["sinks"] and p[0]["ns"]["out4"]["outlA"] is not None)
                                       for p in L["parts"]) and any(p[0]["ns"] is not None for p in L["parts"])
            return np.zeros(18, np.int64) if ok else None
        g, C, cast = L["parts"][0]
        g = g["ns"]
        if g is None or cast is not None or g["sinks"] or g["H"] > MAXH or g["out4"]["outlA"] is None:
            return None
        H = int(g["H"])
        Win, Wg, Wo = g["Win4"], g["Wg4"], g["Wo"]
        assert Win.out == H
        kind = torch.zeros(H, dtype=torch.int8, device=self.dev)
        swrow = torch.zeros(H, dtype=torch.int64, device=self.dev)
        for k, key in ((1, "relu"), (2, "lin"), (3, "rnd"), (4, "sw")):
            if g[key].numel():
                kind[g[key]] = k
        if g["sw"].numel():
            swrow[g["sw"]] = torch.arange(g["sw"].numel(), device=self.dev)
        assert int(Wo.lane.max()) < H
        ts = [Win.lane.contiguous(), Win.w.contiguous(), kind, swrow, Wo.lane.contiguous(), Wo.w.contiguous(),
              g["out4"]["outlA"].contiguous()]
        if Win.b is not None:
            ts.append(Win.b.contiguous())
        if Wg is not None:
            ts += [Wg.lane.contiguous(), Wg.w.contiguous()] + ([Wg.b.contiguous()] if Wg.b is not None else [])
        self._keep.extend(ts)
        p = lambda t: t.data_ptr()
        Cbits = struct.unpack("<q", struct.pack("<d", float(C)))[0]
        return np.array([p(ts[0]), p(ts[1]), p(Win.b) if Win.b is not None else 0, H, Win.P,
                         p(Wg.lane) if Wg is not None else 0, p(Wg.w) if Wg is not None else 0,
                         p(Wg.b) if (Wg is not None and Wg.b is not None) else 0, Wg.P if Wg is not None else 1,
                         p(kind), p(swrow), p(ts[4]), p(ts[5]), int(Wo.out), int(Wo.P), p(ts[6]),
                         1 if li > self._step_ready else 0, Cbits], dtype=np.int64)

    def _head_desc(self, hd):
        """(odesc row, constant query) of a flag head with a constant query that v5 evaluates in one
        kernel (all-row heads: every row; step heads: the step rows), or None"""
        c = hd["cache"]
        if not hd["own"] or c.cam or not self.group_flag or (not hd["step"] and hd["qconst"] is None):
            return None
        Q, O = hd["Q4"], hd["O"]
        if Q.P != 1 or Q.b is None or bool((Q.w != 0).any()) or O.b is not None:
            return None
        if (not hd["step"] and hd["out4"]["outlA"] is None) or c.V.shape[1] > 64:
            return None
        ql = Q.lane[:, 0]
        if not bool((ql == ql[0]).all()):
            return None
        enc = lambda home, idx: ((home.to(torch.int64) << 40) | idx).contiguous()
        if hd["step"]:
            # the query's input is v4's gather (Qg) at the step rows: lane l of it lives at Qg's home/idx
            l = int(ql[0])
            qaddr = int(enc(hd["Qg"]["home"][l:l + 1], hd["Qg"]["idx"][l:l + 1])[0])
            oaddr = enc(hd["out4"]["home"], hd["out4"]["idx"])
        else:
            qaddr = int(ql[0])
            oaddr = hd["out4"]["outlA"].contiguous()
        b = Q.b
        if bool(((b == 0) & torch.signbit(b)).any()):
            return None                          # a -0 bias: v2's q = 0*x + b would depend on x's sign
        # v2's query on a row with a finite X[qlane]: fl(fl(0*x) + b) == b (and +0 for b == +0)
        qc = torch.where(b == 0, torch.zeros_like(b), b).contiguous()
        ts = [O.lane.contiguous(), O.w.contiguous(), oaddr]
        self._keep.extend(ts + [qc])
        od = np.array([ts[0].data_ptr(), ts[1].data_ptr(), int(O.out), int(O.P), ts[2].data_ptr(), qaddr],
                      dtype=np.int64)
        return od, qc

    # ------------------------------------------------------------------ attention
    def _attn(self, L, X, pos, pend):
        """v4's attention sublayer (gpu_frames4.CompactRunner._attn) with, in fast mode,
        * the constant-query flag heads (hd['odesc5']) looked up and added by one kernel per group of
          equal shape (lookup_rows_add) after every other head's add (v4's adds all come after the
          queries; their output lanes are disjoint from every other head's, checked at start-up, so
          the order of the adds does not matter), their query maps not evaluated;
        * the content heads on two-level caches (memory, fetch) through lookup_lsm.
        Safe mode: v4's sublayer as is."""
        from .lsm import LSMCache
        if self._safe:
            return super()._attn(L, X, pos, pend)
        heads = L["heads"]
        sf = self._stackF4.get(id(L))
        sups = {}
        if sf is not None:
            stk, hs = sf
            fl = stk(X)
            m = fl != 0
            cnt = m.sum(dim=1).tolist()                      # one host sync for the sizes, then
            nz = torch.nonzero_static(m, size=int(sum(cnt)))  # v4's nonzero order without a second one
            for hd, f, rows in zip(hs, fl, torch.split(nz[:, 1], cnt)):
                sups[id(hd)] = (f, rows)
        own = {}
        for hd in heads:
            if not hd["own"]:
                continue
            got = sups.get(id(hd))
            if got is None:
                f = hd["F4"](X)[0]
                got = (f, torch.nonzero(f != 0).squeeze(1))
            f, sup = got
            if self.check and sup.numel() and not bool((f[sup] == 1).all()):
                raise AssertionError(f"{hd['h'].name}: support flag != 1")
            own[hd["cache"].owner] = (pos[sup], hd["K4"](X, sup).T.contiguous(), hd["V4"](X, sup).T.contiguous())
        adds, todo, fused = [], {}, {}
        for hd in heads:
            c = hd["cache"]
            if hd["own"]:
                ps, ks, vs = own[c.owner]
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            else:
                ps, ks, vs = c._chunk
                if self.check:
                    f = hd["F4"](X)[0]
                    sup = torch.nonzero(f != 0).squeeze(1)
                    if not (torch.equal(pos[sup], ps) and torch.equal(hd["K4"](X, sup).T, ks)
                            and torch.equal(hd["V4"](X, sup).T, vs)):
                        raise AssertionError(f"{hd['h'].name}: shared cache entry differs")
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
        N = X.shape[1]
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

    _fusedL = None

    def _lookup_multi_m(self, specs, N):
        return self._lookup_multi_m5(specs, N)

    def _rows_add(self, specs, X, pos):
        dev = self.dev
        sp, sK, sV, lens = [], [], [], []
        for c, hd, ps, ks, vs in specs:
            sp.append(torch.cat([c.pos, ps])); sK.append(torch.cat([c.K, ks])); sV.append(torch.cat([c.V, vs]))
            lens.append(int(sp[-1].shape[0]))
        spos = torch.cat(sp); sK = torch.cat(sK).contiguous(); sV = torch.cat(sV).contiguous()
        stt = np.cumsum([0] + lens)
        se = self._h2d(np.stack([stt[:-1], stt[1:]]))
        gid = torch.repeat_interleave(torch.arange(len(specs), device=dev), self._h2d(lens), output_size=int(stt[-1]))
        from .lsm import mixed_flags
        if spos.shape[0]:
            gst = se[0].clamp(max=spos.shape[0] - 1)
            kref = sK[gst].contiguous()
            dmax = mixed_flags(sK, kref, gid, se[0], se[1])
            dmax = torch.where((se[1] > se[0]).unsqueeze(1), dmax, torch.zeros_like(dmax))   # (empty groups)
        else:
            kref = dmax = torch.zeros((len(specs), sK.shape[1]), dtype=sK.dtype, device=dev)
        qc = torch.stack([hd["odesc5"][1] for _, hd, _, _, _ in specs]).contiguous()
        od = self._h2d(np.stack([hd["odesc5"][0] for _, hd, _, _, _ in specs]))
        c0, hd0 = specs[0][0], specs[0][1]
        if hd0["step"]:
            stepm, st, nst = self._step_rows(X)
            if nst == 0:
                return
            rows, Xs = st, self.Xs
        else:
            rows, Xs = None, X[:0]
        ext5().lookup_rows_add(spos, sK, sV, se[0].contiguous(), se[1].contiguous(), qc, pos, rows, kref, dmax,
                               float(hd0["rho"]), int(c0.dcap or 0), self.Udev, od, X, Xs, self._fail)
        if self._xlog is not None and X is self._xbuf:
            for _, hd, _, _, _ in specs:
                if hd0["step"]:
                    if hd["out4"]["logA"].numel():
                        self._xlog.append((hd["out4"]["logA"], rows))
                else:
                    self._xlog.append((hd["out4"]["outlA"], None))

    def _step_desc(self, li, L):
        """the descriptor row of sublayer li's step-row part (k_ffn_run_step), or None"""
        if li <= self._step_ready:
            return None
        if len(L["parts"]) != 1:
            ok = self._use_gen and all(p[0]["all"] is None or not p[0]["all"]["sinks"] for p in L["parts"]) \
                and any(p[0]["all"] is not None for p in L["parts"])
            return np.zeros(19, np.int64) if ok else None
        g, C, cast = L["parts"][0]
        g = g["all"]
        if g is None or cast is not None or g["sinks"] or g["H"] > 256:
            return None
        H = int(g["H"])
        Win, Wg, Wo = g["Win4"], g["Wg4"], g["Wo"]
        assert Win.out == H and int(Wo.lane.max()) < H
        kind = torch.zeros(H, dtype=torch.int8, device=self.dev)
        swrow = torch.zeros(H, dtype=torch.int64, device=self.dev)
        for k, key in ((1, "relu"), (2, "lin"), (3, "rnd"), (4, "sw")):
            if g[key].numel():
                kind[g[key]] = k
        if g["sw"].numel():
            swrow[g["sw"]] = torch.arange(g["sw"].numel(), device=self.dev)
        enc = lambda d: ((d["home"].to(torch.int64) << 40) | d["idx"]).contiguous()
        inad, oad = enc(g["g4"]), enc(g["out4"])
        ts = [Win.lane.contiguous(), Win.w.contiguous(), kind, swrow, Wo.lane.contiguous(), Wo.w.contiguous(), oad, inad]
        if Win.b is not None:
            ts.append(Win.b.contiguous())
        if Wg is not None:
            ts += [Wg.lane.contiguous(), Wg.w.contiguous()] + ([Wg.b.contiguous()] if Wg.b is not None else [])
        self._keep.extend(ts)
        p = lambda t: t.data_ptr()
        Cbits = struct.unpack("<q", struct.pack("<d", float(C)))[0]
        return np.array([p(ts[0]), p(ts[1]), p(Win.b) if Win.b is not None else 0, H, Win.P,
                         p(Wg.lane) if Wg is not None else 0, p(Wg.w) if Wg is not None else 0,
                         p(Wg.b) if (Wg is not None and Wg.b is not None) else 0, Wg.P if Wg is not None else 1,
                         p(kind), p(swrow), p(ts[4]), p(ts[5]), int(Wo.out), int(Wo.P), p(oad), 0, Cbits, p(inad)],
                        dtype=np.int64)

    # ------------------------------------------------------------------ FFN
    def _ffn(self, L, X):
        li = self._lid.get(id(L))
        if li in self._sfused:
            if li in self._fused:
                run = self._run_first.get(li)
                if run is not None:
                    desc, outl, lis = run
                    self._run_ns(li, X, desc)
                    if self._xlog is not None and X is self._xbuf:
                        self._xlog.append((outl, None))
            srun = self._srun_first.get(li)
            if srun is not None:
                stepm, st, nst = self._step_rows(X)
                if nst:
                    desc, logA = srun
                    if self._gen is not None:
                        self._gen[0].run(self._gen[1][("st", li)], X, self.Xs, st, self._viol)
                    else:
                        ext5().ffn_run_step(X, self.Xs, st, desc)
                    if logA is not None and self._xlog is not None and X is self._xbuf:
                        self._xlog.append((logA, st))
            return
        if li not in self._fused:
            return super()._ffn(L, X)
        run = self._run_first.get(li)
        if run is not None:
            desc, outl, lis = run
            self._run_ns(li, X, desc)
            if self._xlog is not None and X is self._xbuf:
                self._xlog.append((outl, None))
        if li <= self._step_ready or all(p[0]["all"] is None for p in L["parts"]):
            return
        stepm, st, nst = self._step_rows(X)
        if nst == 0:
            return
        from .gpu_frames3 import ext3
        upd = []
        for d, C, cast in L["parts"]:          # v4's step-row parts, every part before any add
            g = d["all"]
            if g is None:
                continue
            Xin = ext3_gather(X, self.Xs, g["g4"]["idx"], g["g4"]["home"], st)
            if cast is not None:
                Xin = Xin.to(cast)
            pre = g["Win4"](Xin)
            if "kind4" not in g:
                H = pre.shape[0]
                kind = torch.zeros(H, dtype=torch.int8, device=self.dev)
                swrow = torch.zeros(H, dtype=torch.int64, device=self.dev)
                for k, key in ((1, "relu"), (2, "lin"), (3, "rnd"), (4, "sw")):
                    if g[key].numel():
                        kind[g[key]] = k
                if g["sw"].numel():
                    swrow[g["sw"]] = torch.arange(g["sw"].numel(), device=self.dev)
                g["kind4"], g["swrow4"] = kind, swrow
            gg = g["Wg4"](Xin).contiguous() if g["sw"].numel() else None
            h = ext3().ffn_act(pre.contiguous(), gg, g["kind4"], g["swrow4"], float(C))
            for (i, Ks) in g["sinks4"]:
                lg = Ks(Xin)
                m = torch.clamp(lg.max(dim=0).values, min=0.0)
                h[i] = torch.exp(-m) / (torch.exp(-m) + torch.exp(lg - m.unsqueeze(0)).sum(dim=0))
            out = g["Wo"](h)
            if cast is not None:
                out = out.to(X.dtype)
            upd.append((g["out4"], out))
        for o4, out in upd:
            self._add(X, o4, st, self._ordall, out)

    def regen(self):
        """rebuild the generated kernels from the CURRENT weight tensors (they hold the weights as
        literals; a test that changes a weight in place must call this for the change to take effect)"""
        if self._gen is not None:
            from . import gen5
            mod, table = gen5.build(self)
            self._gen = (mod, {(k, li0): i for i, (k, li0, _) in enumerate(table)})

    def _run_ns(self, li, X, desc):
        if self._gen is not None:
            self._gen[0].run(self._gen[1][("ns", li)], X, X[:0], self._ordall_e, self._viol)
        else:
            ext5().ffn_run(X, desc, int(self.step_idx4), self._viol)

    # ------------------------------------------------------------------ embedding
    _pin = None

    def _upload_tokens(self, toks):
        """the chunk's token ids as int16 through a reused pinned buffer (asynchronous copy; the
        buffer is rewritten only after the previous chunk's predictions reached the host)"""
        a = np.asarray(toks, np.int64)
        assert a.size == 0 or (int(a.min()) >= 0 and int(a.max()) < 2 ** 15)
        n = a.shape[0]
        if self._pin is None or self._pin.shape[0] < n:
            self._pin = torch.empty(max(n, 1 << 16), dtype=torch.int16).pin_memory()
        self._pin[:n].numpy()[:] = a
        return self._pin[:n].to(self.dev, non_blocking=True)

    def _hostlanes(self, t):
        """host copy of a static lane-index tensor (memoised per tensor object)"""
        got = self._hl.get(id(t))
        if got is None or got[0] is not t:
            got = self._hl[id(t)] = (t, t.cpu().numpy())
        return got[1]

    def _embed5(self, toks, pos):
        """v4/v3's embedding into the reused buffer (same values: the logged entries zeroed, the
        embedding lanes overwritten, the positional lane added), as one kernel plus a masked zeroing
        of the partly written lanes, with the lane lists taken from host copies (no host sync)"""
        self.Xs = None
        self.st = None
        self._deferred = []
        N = toks.shape[0]
        X = self._xbuf
        if (G2.ext() is None or X is None or X.shape[1] != N or self._xlog is None or not self._xdone):
            return CompactRunner._embed(self, toks.to(torch.int64), pos)
        full, part, rows = set(), set(), []
        for outl, r in self._xlog:
            ln = self._hostlanes(outl)
            if r is None or 4 * r.shape[0] > N:
                full.update(ln.tolist())
            else:
                part.update(ln.tolist())
                rows.append(r)
        if part:
            mask = torch.zeros(N, dtype=torch.bool, device=self.dev)
            for r in rows:
                mask.index_fill_(0, r, True)
            ext5().zero_masked(X, self._h2d(sorted(part)), mask)
        ext5().embed(X, self._h2d(sorted(full)), self.elanes, self.ETe, toks, pos,
                     -1 if self.pos_lane is None else int(self._xpos), int(self.pos_mod or 0))
        self._xdone = False
        self._xlog = []
        from .gpu_frames3 import _RecordingExt
        if not isinstance(G2._EXT, _RecordingExt):
            G2._EXT = _RecordingExt(G2.ext())
        G2._EXT.log = (X, self._xlog)
        return X

    # ------------------------------------------------------------------ chunk
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        """fast mode first; if some lookup's certificate failed, the chunk is evaluated again in safe
        mode (v4: the failing queries by v2's window code) and only that result is used -- the fast
        result is discarded before anything of it is committed or returned"""
        self._pmin = self.next_pos if positions is None else int(np.min(positions))
        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
        if not self._safe:
            preds = self._feed(toks, positions, record)
            if not int(self._fail[0]) and not self.force_retry:
                return self._finish(preds, commit)
            self.stats["safe_retries"] = self.stats.get("safe_retries", 0) + 1
            self._safe = True
            try:
                preds = self._feed(toks, positions, record)
            finally:
                self._safe = False
            return self._finish(preds, commit)
        return self._finish(self._feed(toks, positions, record), commit)

    def _finish(self, preds, commit):
        import time
        if commit:
            self.commit_pending()
        self._tick("evict", time.time())
        return preds

    def _feed(self, toks, positions=None, record=False):
        import time
        self._sel = None
        self._graph_done = False
        dev = self.dev
        toks = self._upload_tokens(toks)                    # int16 on the device, no host sync
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        t0 = time.time()
        X = self._embed5(toks, pos)
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)          # (checked at the commit: v4's step-lane assertion)
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._coll[0] != 0)          # (two-level lookups: v4's deferred cam hash check)
        self._lsmC = {}
        t0 = self._tick("embed", t0)
        pend = {}
        self._pend = pend
        self._memo = {}
        for li, L in enumerate(self.L):
            if L is None:
                continue
            if L["kind"] == "attn":
                self._li = li
                self._attn(L, X, pos, pend)
                t0 = self._tick(f"attn{li}", t0)
            else:
                self._ffn(L, X)
                t0 = self._tick(f"ffn{li}", t0)
        self._memo = {}
        lane, w, b = self._U5
        preds = ext5().unembed_argmax(X, lane, w, b, self.out_ids)
        t0 = self._tick("unembed", t0)
        self._pend_n = (N, positions is None)
        self._xdone = True
        if record:
            full = torch.zeros((self.D, X.shape[1]), dtype=X.dtype, device=dev)
            full[self.A] = X
            if self.st is not None and self.st[2]:
                full[self._lanesB.unsqueeze(1), self.st[1].unsqueeze(0)] = self.Xs
            self.last_X = full
        return preds

    def commit_pending(self):
        from .lsm import LSMCache
        if not self._safe:
            if self._deferred:
                flags = torch.stack(self._deferred)
                self._deferred = []
                if bool(flags.any()):
                    if self._viol is not None and int(self._viol[0]):
                        raise AssertionError("step rows before the step lane is final")
                    raise AssertionError("cam hash collision")
            for cid in [k for k, v in self._pend.items() if isinstance(v[0], LSMCache)]:
                c, cp, cK, cV = self._pend.pop(cid)
                C = self._lsmC.get(id(c))
                if C is None:
                    from .gpu_frames3 import sort_new
                    C = sort_new(c, cp, cK, cV) if cp.shape[0] else None
                if C is not None:
                    c.commit(C)
        self._lsmC = {}
        try:
            super().commit_pending()
        except AssertionError as ex:
            if self._viol is not None and int(self._viol[0]):
                raise AssertionError("step rows before the step lane is final") from ex
            raise

    # ------------------------------------------------------------------ lookups (exact certificate)
    force_retry = os.environ.get("NS5_FORCE_RETRY") == "1"   # gate: every chunk evaluated again in safe mode
    _safe = False       # True: certificate failures are evaluated by v2's window code at once (v4)

    def _lookup_multi_m5(self, specs, N):
        """v4's grouped flag lookup with lookup_win5; in fast mode a certificate failure only sets the
        chunk's fail flag (the chunk is then evaluated again in safe mode, see feed_chunk)"""
        dev = self.dev
        sp, sK, sV, qs, rs, qg, lens = [], [], [], [], [], [], []
        for j, (c, hd, q, r, ps, ks, vs, qi) in enumerate(specs):
            pj = torch.cat([c.pos, ps]); Kj = torch.cat([c.K, ks]); Vj = torch.cat([c.V, vs])
            sp.append(pj); sK.append(Kj); sV.append(Vj); lens.append(int(pj.shape[0]))
            qs.append(q); rs.append(r)
            qg.append(torch.full((r.shape[0],), j, dtype=torch.int64, device=dev))
        spos = torch.cat(sp); sK = torch.cat(sK).contiguous(); sV = torch.cat(sV).contiguous()
        q = torch.cat(qs).contiguous(); r = torch.cat(rs); gq = torch.cat(qg)
        stt = np.cumsum([0] + lens)
        se = self._h2d(np.stack([stt[:-1], stt[1:]]))
        starts, ends = se[0], se[1]
        gid = torch.repeat_interleave(torch.arange(len(specs), device=dev), self._h2d(lens),
                                      output_size=int(stt[-1]))
        if self.check:
            same = gid[1:] == gid[:-1]
            if not bool((spos[1:][same] >= spos[:-1][same]).all()):
                raise AssertionError("group entries not position-sorted")
        c0, hd0 = specs[0][0], specs[0][1]
        rho = hd0["rho"]
        kref, dmax = self._kdev(sK, gid, starts.clamp(max=max(spos.shape[0] - 1, 0)), len(specs))
        out, last, cert = ext5().lookup_win5(spos, sK, sV, starts[gq], ends[gq], q, r, kref, dmax, gq,
                                             float(rho), int(c0.dcap or 0), self.Udev, self.eps, self._fail)
        ok = last >= 0
        if self._safe:
            bad = torch.nonzero(ok & (cert == 0)).squeeze(1)
            nb = int(bad.numel())
            self.stats["cert_fail"] += nb
            if nb:
                from .gpu_frames import keyspace
                base, sh = keyspace(spos, r[bad], len(specs), c0.window)
                comp = (gid << sh) + (spos - base)
                out[bad] = self._window_multi(c0, rho, comp, gid, spos, sK, sV, sh, base, last[bad], q[bad], r[bad])
        res, o = [], 0
        for j, (c, hd, q_, r_, ps, ks, vs, qi) in enumerate(specs):
            n = int(r_.shape[0])
            if n:
                res.append((qi, hd, out[o:o + n], ok[o:o + n]))
            o += n
        return res

    def _lookup_cam_m(self, c, hd, q, r, cpos, cK, cV):
        """v4's capped content lookup with lookup_win5 (fast mode: failures only flag the chunk);
        two-level caches in fast mode: lookup_lsm over the base, the delta and the chunk's entries"""
        from .lsm import LSMCache
        if isinstance(c, LSMCache) and not self._safe:
            return self._lookup_lsm(c, hd, q, r, cpos, cK, cV)
        from .gpu_frames3 import combined_fast
        from .gpu_frames import _hash_cols
        memo = self._memo.get(id(c))
        if memo is None:
            spos, sK, sV, shk = combined_fast(c, cpos, cK, cV)
            grp = self._groups(c, spos, shk, cpos.shape[0] == 0) if spos.shape[0] else None
            memo = self._memo[id(c)] = (spos, sK.contiguous(), sV.contiguous(), shk, grp)
        spos, sK, sV, shk, grp = memo
        if spos.shape[0] == 0:
            return None
        dev = q.device
        gid, ghash, _ = grp
        kk = ("kdev", id(c))
        kd = self._memo.get(kk)
        if kd is None:
            n = gid.shape[0]
            newg = torch.ones(n, dtype=torch.bool, device=dev)
            newg[1:] = gid[1:] != gid[:-1]
            gst = torch.nonzero(newg).squeeze(1)
            gen = torch.cat([gst[1:], torch.tensor([n], dtype=torch.int64, device=dev)])
            kd = self._memo[kk] = self._kdev(sK, gid, gst, ghash.shape[0]) + (gst, gen)
        kref, dmax, gst, gen = kd
        if "cam_q_t" not in hd:
            hd["cam_q_t"] = torch.as_tensor(hd["cam_q"], dtype=torch.int64, device=dev)
            hd["cam_d_t"] = torch.as_tensor(list(c.cam_dims), dtype=torch.int64, device=dev)
        qa = q.index_select(1, hd["cam_q_t"]) * hd["qscale"]
        qh = _hash_cols(qa)
        gq = torch.searchsorted(ghash, qh)
        gq_c = gq.clamp(max=ghash.shape[0] - 1)
        hit = ghash[gq_c] == qh
        lo = gst[gq_c]
        hi = torch.where(hit, gen[gq_c], lo)
        rho = hd["rho"]
        out, last, cert = ext5().lookup_win5(spos, sK, sV, lo, hi, q.contiguous(), r, kref, dmax, gq_c,
                                             float(rho), int(c.dcap), self.Udev, self.eps, self._fail)
        ok = last >= 0
        lc = last.clamp(min=0)
        okk = ok & (sK[lc].index_select(1, hd["cam_d_t"]) == qa).all(dim=1)
        self._deferred.append((okk != ok).any())
        if self._safe:
            bad = torch.nonzero(ok & (cert == 0)).squeeze(1)
            nb = int(bad.numel())
            self.stats["cert_fail"] += nb
            if nb:
                comp, base, sh = self._keys(grp, spos, r, c.window)
                out[bad] = self._window_cam(c, rho, True, comp, gid, spos, sK, sV, sh, base, last[bad], q[bad], r[bad])
        return out, ok

    def _lookup_lsm(self, c, hd, q, r, cpos, cK, cV):
        from .gpu_frames import _hash_cols
        from .gpu_frames3 import sort_new
        from .lsm import Part
        Cp = self._memo.get(("lsmC", id(c)))
        if Cp is None:
            C = sort_new(c, cpos, cK, cV) if cpos.shape[0] else (cpos, cK, cV, cpos[:0])
            self._lsmC[id(c)] = C
            Cp = self._memo[("lsmC", id(c))] = Part(*C)
        if c.n == 0 and Cp.n == 0:
            return None
        dev = q.device
        if "cam_q_t" not in hd:
            hd["cam_q_t"] = torch.as_tensor(hd["cam_q"], dtype=torch.int64, device=dev)
            hd["cam_d_t"] = torch.as_tensor(list(c.cam_dims), dtype=torch.int64, device=dev)
        qa = (q.index_select(1, hd["cam_q_t"]) * hd["qscale"]).contiguous()
        qh = _hash_cols(qa)
        out, okv = ext5().lookup_lsm(Cp.args(), c.D.args(), c.B.args(), qh, q.contiguous(), r, qa, hd["cam_d_t"],
                                     float(hd["rho"]), int(c.dcap), self.Udev, self._fail, self._coll)
        return out, okv.bool()

    # ------------------------------------------------------------------ far skip without syncs
    def _far(self, c, hd, pos):
        """v2's far-skip test with the cache's max K.q and max position computed once per cache
        state (one sync, memoised on the cache object while c.pos is the same tensor object) and the
        chunk's minimum position known on the host"""
        if c.n == 0:
            return True
        memo = getattr(c, "_far5", None)
        key = id(hd["qconst"])
        if memo is None or memo[0] is not c.pos:
            memo = c._far5 = (c.pos, {})
        got = memo[1].get(key)
        if got is None:
            v = torch.stack([(c.K @ hd["qconst"]).max().to(torch.float64), c.pos.max().to(torch.float64)]).tolist()
            got = memo[1][key] = (float(v[0]), int(v[1]))
        smax, pmax = got
        dmin = int(self._pmin) - pmax
        if hd["h"].dcap:
            dmin = min(dmin, int(hd["h"].dcap))
        lmax = smax - hd["rho"] * float(dmin)
        return lmax < -(self.Uflow + 1e-6 * (abs(smax) + hd["rho"] * abs(float(dmin)) + 1.0))


def ext3_gather(X, Xs, idx, home, st):
    from .gpu_frames3 import ext3
    return ext3().gather2(X, Xs, idx, home, st)


def _no_query(X, cols=None):
    """stand-in for a fused head's query map during v4's sublayer loop (the value is never used)"""
    return X[:0, :0]
