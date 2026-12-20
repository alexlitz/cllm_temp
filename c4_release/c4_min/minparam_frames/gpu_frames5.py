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
                if L["parts"][0][0]["ns"] is not None or len(L["parts"]) > 1:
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
            outl = torch.cat([self.L[li]["parts"][0][0]["ns"]["out4"]["outlA"] for li, _ in r])
            self._run_first[r[0][0]] = (desc, outl, [li for li, _ in r])
            self._fused.update(li for li, _ in r)
        self.stats.update(fused_ffn=nfused, fused_runs=len(runs))
        U = self.U4
        assert int(self.out_ids.max()) < 2 ** 15
        self._U5 = (U.lane.contiguous(), U.w.contiguous(), None if U.b is None else U.b.contiguous())
        self._viol = None

    def _ns_desc(self, li, L):
        """the descriptor row of sublayer li's non-step part, or None if v5 does not fuse it"""
        if len(L["parts"]) != 1:
            return None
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

    # ------------------------------------------------------------------ FFN
    def _ffn(self, L, X):
        li = self._lid.get(id(L))
        if li not in self._fused:
            return super()._ffn(L, X)
        run = self._run_first.get(li)
        if run is not None:
            desc, outl, lis = run
            ext5().ffn_run(X, desc, int(self.step_idx4), self._viol)
            if self._xlog is not None and X is self._xbuf:
                self._xlog.append((outl, None))
        g = L["parts"][0][0]["all"]
        if g is None or li <= self._step_ready:
            return
        stepm, st, nst = self._step_rows(X)
        if nst == 0:
            return
        C = L["parts"][0][1]
        Xin = ext3_gather(X, self.Xs, g["g4"]["idx"], g["g4"]["home"], st)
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
        from .gpu_frames3 import ext3
        h = ext3().ffn_act(pre.contiguous(), gg, g["kind4"], g["swrow4"], float(C))
        for (i, Ks) in g["sinks4"]:
            lg = Ks(Xin)
            m = torch.clamp(lg.max(dim=0).values, min=0.0)
            h[i] = torch.exp(-m) / (torch.exp(-m) + torch.exp(lg - m.unsqueeze(0)).sum(dim=0))
        out = g["Wo"](h)
        self._add(X, g["out4"], st, self._ordall, out)

    # ------------------------------------------------------------------ chunk
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        import time
        self._sel = None
        self._graph_done = False
        dev = self.dev
        toks = torch.as_tensor(np.asarray(toks, np.int64), device=dev)
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        t0 = time.time()
        X = self._embed(toks, pos)
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)          # (checked at the commit: v4's step-lane assertion)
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
        if commit:
            self.commit_pending()
        t0 = self._tick("evict", t0)
        self._xdone = True
        if record:
            full = torch.zeros((self.D, X.shape[1]), dtype=X.dtype, device=dev)
            full[self.A] = X
            if self.st is not None and self.st[2]:
                full[self._lanesB.unsqueeze(1), self.st[1].unsqueeze(0)] = self.Xs
            self.last_X = full
        return preds

    def commit_pending(self):
        try:
            super().commit_pending()
        except AssertionError as ex:
            if self._viol is not None and int(self._viol[0]):
                raise AssertionError("step rows before the step lane is final") from ex
            raise


def ext3_gather(X, Xs, idx, home, st):
    from .gpu_frames3 import ext3
    return ext3().gather2(X, Xs, idx, home, st)
