"""GPU teacher-forced frame evaluator, v7: v6 with less per-row work.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.16)

Every value that reaches the residual is computed by v6's (= v5's = v2's) operations in the same order:

* constant-query lookups (`lookup_rows_add7`, cuda/ns7.cu): the exact certificate's score of the
  latest candidate, exact_dot(K[e], q_g), depends only on the entry e and the head g, not on the query
  row; it is evaluated once per cache entry (`entry_dot`, the same device function on the same operands)
  instead of once per (row, head), and the lookup reads it.  Everything else is k_lookup_rows_add6.
* unembedding (`gen7.py`): a straight-line kernel per build -- each distinct input lane read once, every
  logit splin_row's expression term for term with literal weights, k_unembed_argmax's scan order and
  NaN rule, out_ids as literals.

Gate: netspeed_gate.py --ev v7 (every residual lane bit-identical to v2, predictions == reference, both
GPUs, forced safe retry), with the generated kernels rebuilt after every weight flip (regen).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import gpu_frames2 as G2
from .gpu_frames5 import ext5
from .gpu_frames6 import V6Runner, ext6

_EXT7 = None


def ext7():
    global _EXT7
    if _EXT7 is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT7 = G2.load_ext("rv_ns7", os.path.join(here, "cuda", "ns7.cu"))
    return _EXT7


class V7Runner(V6Runner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        ext7()
        self._build_gen7()

    _gen7u = None
    poison = os.environ.get("NS7_POISON") == "1"

    def _build_gen7(self):
        from . import gen7
        self._gen7u = None
        if os.environ.get("NS7_GENU", "1") == "1":
            self._gen7u = gen7.build_unembed(self)
        self.stats.update(gen7_unembed=self._gen7u is not None)
        # store-first lanes (gen7.first_touch): not zero-filled in fast mode
        self._gen7n, self._conv = None, {}
        el = set(int(x) for x in self.elanes.cpu().tolist())
        allz = sorted(set(range(self.nA)) - el)
        self._zl7_safe = self._h2d(allz)
        if os.environ.get("NS7_STORE", "1") == "1" and self._gen is not None:
            self._conv = gen7.first_touch(self)
            mod, table, nstore = gen7.build_ns(self, self._conv)
            self._gen7n = (mod, table)
            self.stats.update(store_first_ns=nstore)
        self._convheads = {}
        nrows = 0
        for li, L in enumerate(self.L):
            if L is None or L["kind"] != "attn":
                continue
            for hd in L["heads"]:
                hd.pop("sfl7", None)
                if "odesc5" not in hd or hd["step"]:
                    continue
                ol = [int(x) for x in hd["out4"]["outlA"].cpu().tolist()]
                fl = [1 if self._conv.get(l) == ("rows", li, hd["h"].name) else 0 for l in ol]
                if any(fl):
                    hd["sfl7"] = np.asarray(fl, np.uint8)
                    lanes = [l for l, f in zip(ol, fl) if f]
                    self._convheads.setdefault(li, []).append((hd, lanes))
                    nrows += len(lanes)
        self.stats.update(store_first_rows=nrows)
        conv_lanes = set(self._conv) if self._gen7n is not None else set()
        if self._gen7n is None:
            self._convheads = {}
            for L in self.L:
                for hd in (L or {}).get("heads", ()) if L and L["kind"] == "attn" else ():
                    hd.pop("sfl7", None)
        self._zl7_fast = self._h2d(sorted(set(allz) - conv_lanes))
        self.stats.update(zero_fill_lanes=len(allz) - len(conv_lanes))

    def _run_ns(self, li, X, desc):
        if self._gen7n is not None:
            self._gen7n[0].run(self._gen7n[1][li], X, self._viol)
        else:
            super()._run_ns(li, X, desc)

    def _attn(self, L, X, pos, pend):
        self._rows_done = set()
        super()._attn(L, X, pos, pend)
        if not self._safe:
            # a store-first lookup head that did not run this chunk (no entries, or v2's far skip): its
            # lanes get the zero the fill would have left
            for hd, lanes in self._convheads.get(self._li, ()):
                if id(hd) not in self._rows_done:
                    for l in lanes:
                        X[l].zero_()            # (a contiguous row of the lane-major residual: a memset)

    # ------------------------------------------------------------------ embedding into kept storage
    def _embed5(self, toks, pos):
        """v6's kept-storage embedding for every chunk (k_embed writes every lane of every row: 0, the
        embedding, the positional lane), except that in fast mode the store-first lanes are not filled"""
        N = toks.shape[0]
        self.Xs = None
        self.st = None
        self._deferred = []
        nA = self._xrows
        if self._store is None or self._store.numel() < nA * N:
            self._xbuf = None
            self._store = None
            if hasattr(G2._EXT, "log"):
                G2._EXT.log = None
            cap = N + N // 50 + 65536
            self._store = torch.empty(nA * cap, dtype=self.ET.dtype, device=self.dev)
        X = self._store[:nA * N].view(nA, N)
        if self.poison:
            X.fill_(float("nan"))             # gate: a lane the chunk does not write shows up as NaN
        zl = self._zl7_safe if self._safe else self._zl7_fast
        ext5().embed(X, zl, self.elanes, self.ETe, toks, pos,
                     -1 if self.pos_lane is None else int(self._xpos), int(self.pos_mod or 0))
        self._xbuf = X
        self._xdone = False
        self._xlog = []
        from .gpu_frames3 import _RecordingExt
        if not isinstance(G2._EXT, _RecordingExt):
            G2._EXT = _RecordingExt(G2.ext())
        G2._EXT.log = (X, self._xlog)
        return X

    def regen(self):
        super().regen()
        self._build_gen7()

    def _unembed(self, X):
        if self._gen7u is not None:
            return self._gen7u.run(X)
        lane, w, b = self._U5
        return ext5().unembed_argmax(X, lane, w, b, self.out_ids)

    def _rows_add(self, specs, X, pos):
        """v6's _rows_add with the per-entry certificate scores (entry_dot + lookup_rows_add7)"""
        if os.environ.get("NS7_ROWS6") == "1":
            return V6Runner._rows_add(self, specs, X, pos)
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
            dmax = torch.zeros((len(specs), sK.shape[1]), dtype=sK.dtype, device=dev)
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
        es, ec = ext7().entry_dot(sK, gid, qc)
        sfl = None
        if not hd0["step"] and any("sfl7" in hd for _, hd, _, _, _ in specs):
            mo = max(int(hd["odesc5"][0][2]) for _, hd, _, _, _ in specs)
            a = np.zeros((len(specs), mo), np.uint8)
            for j, (_, hd, _, _, _) in enumerate(specs):
                if "sfl7" in hd:
                    a[j, :len(hd["sfl7"])] = hd["sfl7"]
            sfl = torch.as_tensor(a).pin_memory().to(self.dev, non_blocking=True)
        for _, hd, _, _, _ in specs:
            self._rows_done.add(id(hd))
        ext7().lookup_rows_add7(spos, es, ec, sV, se[0].contiguous(), se[1].contiguous(), pos, rows, dmax.contiguous(),
                                int(sK.shape[1]), float(hd0["rho"]), int(c0.dcap or 0), self.Udev, od, X, Xs, self._fail,
                                sfl)
        if self._xlog is not None and X is self._xbuf:
            for _, hd, _, _, _ in specs:
                if hd0["step"]:
                    if hd["out4"]["logA"].numel():
                        self._xlog.append((hd["out4"]["logA"], rows))
                else:
                    self._xlog.append((hd["out4"]["outlA"], None))

    def _feed(self, toks, positions=None, record=False):
        """v6's _feed with the unembedding through _unembed"""
        import time
        from .gpu_frames6 import MergedPositions
        self._sel = None
        self._graph_done = False
        dev = self.dev
        toks = self._upload_tokens(toks)
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        elif isinstance(positions, MergedPositions):
            mp = positions
            parts = [self._h2d(mp.pre)] if len(mp.pre) else []
            parts.append(torch.arange(mp.start, mp.start + N - len(mp.pre), dtype=torch.int64, device=dev))
            pos = torch.cat(parts) if len(parts) > 1 else parts[0]
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        t0 = time.time()
        X = self._embed5(toks, pos)
        if getattr(self, "_tokbad", None) is not None:
            self._deferred.append(self._tokbad)
            self._tokbad = None
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._coll[0] != 0)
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
        preds = self._unembed(X)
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
