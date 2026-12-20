"""GPU teacher-forced frame evaluator, v6: v5 with fewer per-chunk costs.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.15)

v6 changes only how a chunk is set up and dispatched; every value that reaches the residual is
computed by v5's operations in v5's order:

* residual storage with a capacity: a chunk whose length differs from the previous chunk's (every
  tool request ends a chunk early) no longer frees and re-allocates the 283-lane buffer and fills it
  with zeros through torch; the storage is kept and viewed as (lanes, N), and one kernel (v5's
  k_embed) writes every lane of every row: 0 on every lane that is not an embedding lane, the
  embedding on the embedding lanes, the positional lane added -- the values of v3's
  `zeros; X[elanes] = ETe[:, toks]; X[pos] += pl` (an all-zero buffer with the same writes).
* merged positions (`MergedPositions`): a chunk may start with explicit-position rows (the input rows
  of a tool request, at their reserved positions) followed by stream rows at next_pos, next_pos+1, ...;
  the position vector is built on the device.  The verifier advances next_pos by the stream rows.

Gate: netspeed_gate.py --ev v6 (every residual lane bit-identical to v2), plus merge_gate.py (a merged
chunk == the split feeds, every residual lane).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import gpu_frames2 as G2
from .gpu_frames4 import CompactRunner
from .gpu_frames5 import FusedRunner, ext3_gather, ext5


_EXT6 = None


def ext6():
    global _EXT6
    if _EXT6 is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT6 = G2.load_ext("rv_ns6", os.path.join(here, "cuda", "ns6.cu"))
    return _EXT6


class MergedPositions:
    """positions of a chunk: `pre` (explicit, host array) then `n - len(pre)` consecutive positions
    from `start`"""
    __slots__ = ("pre", "start", "n", "reqs", "n_ready")

    def __init__(self, pre, start, n, reqs=(), n_ready=None):
        """reqs: [(plo, phi, b)] -- input rows at positions [plo, phi) that answer a request whose
        boundary row (the row whose input token is that TOOL_CALL) is chunk row b; rows before b must
        not see them (checked on the device, MergeViolation otherwise).  n_ready: the leading rows of
        `pre` that answer requests before the chunk (visible to every row)."""
        self.pre = np.asarray(pre, np.int64)
        self.start = int(start)
        self.n = int(n)
        self.reqs = [tuple(int(x) for x in q) for q in reqs]
        self.n_ready = len(self.pre) if n_ready is None else int(n_ready)
        assert self.n >= len(self.pre)
        if self.reqs:
            assert int(self.pre.max()) < self.start, "input rows must lie below the stream positions"

    def __len__(self):
        return self.n

    def min(self):
        m = self.start if self.n > len(self.pre) else None
        if len(self.pre):
            m = int(self.pre.min()) if m is None else min(m, int(self.pre.min()))
        return m

    def array(self):
        return np.concatenate([self.pre, np.arange(self.start, self.start + self.n - len(self.pre), dtype=np.int64)])


class _HashPatch:
    """while a v6 chunk is evaluated / committed, gpu_frames._hash_cols (and the names other modules
    imported) is ns6's one-kernel hash_cols -- the same int64 values (hash_check.py); check mode compares
    every call with the torch version"""
    def __init__(self, runner):
        from . import gpu_frames as GF, gpu_frames2 as GF2, gpu_frames3 as GF3, lsm as LS
        self.mods = [GF, GF2, GF3, LS]
        self.orig = GF._hash_cols
        self.runner = runner
        orig, r = self.orig, runner

        def fast(cols):
            if cols.dim() != 2 or not cols.is_cuda or cols.dtype not in (torch.float32, torch.float64) \
                    or os.environ.get("NS6_TORCHHASH") == "1":
                return orig(cols)
            h = ext6().hash_cols(cols)
            if r.check and not torch.equal(h, orig(cols)):
                raise AssertionError("hash_cols differs from gpu_frames._hash_cols")
            return h
        self.fast = fast
        self.depth = 0

    def __enter__(self):
        if self.depth == 0:
            for m in self.mods:
                m._hash_cols = self.fast
        self.depth += 1

    def __exit__(self, *a):
        self.depth -= 1
        if self.depth == 0:
            for m in self.mods:
                m._hash_cols = self.orig


class MergeViolation(Exception):
    """a merged chunk's row could see the input rows of a later request: evaluate it split instead"""


class V6Runner(FusedRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._hp = _HashPatch(self)
        self._build_gen6()

    _store = None
    _zl_all = None
    _adv = 0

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
        if sf is not None and os.environ.get("NS6_NOFLAGMASK") == "1":
            stk, hs = sf
            fl = stk(X)
            m = fl != 0
            cnt = m.sum(dim=1).tolist()                      # one host sync for the sizes, then
            nz = torch.nonzero_static(m, size=int(sum(cnt)))  # v4's nonzero order without a second one
            for hd, f, rows in zip(hs, fl, torch.split(nz[:, 1], cnt)):
                sups[id(hd)] = (f, rows)
        elif sf is not None:
            # v6: the flags' support test in one kernel (splin arithmetic, != 0), no H x N float array;
            # the flag values are only read by the check mode, which also compares the mask with v5's
            stk, hs = sf
            m, cntd = ext6().flag_mask(X, stk.lane, stk.w, stk.b)
            cnt = cntd.tolist()                               # one host sync for the sizes
            nzr = torch.nonzero_static(m, size=int(sum(cnt)))[:, 1]   # v4's order: (head, row) ascending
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
            got = sups.get(id(hd))
            if got is None:
                f = hd["F4"](X)[0]
                got = (f, torch.nonzero(f != 0).squeeze(1))
            f, sup = got
            if self._mtab is not None and not hd["cache"].cam and sup.numel():
                # a later request's input rows (chunk rows [n_ready, nskip)) must not be a flag support
                bad = ((sup >= self._mready) & (sup < self._mskip)).any().to(torch.int32)
                self._mviol.copy_(torch.maximum(self._mviol, bad.reshape(1)))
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

    def _rows_add(self, specs, X, pos):
        """v5's _rows_add through ns6's lookup_rows_add6 (no local value array; the same products)"""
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
        (ext6().lookup_rows_add6 if os.environ.get("NS6_OLDROWS") != "1" else ext5().lookup_rows_add)(spos, sK, sV, se[0].contiguous(), se[1].contiguous(), qc, pos, rows, kref, dmax,
                               float(hd0["rho"]), int(c0.dcap or 0), self.Udev, od, X, Xs, self._fail)
        if self._xlog is not None and X is self._xbuf:
            for _, hd, _, _, _ in specs:
                if hd0["step"]:
                    if hd["out4"]["logA"].numel():
                        self._xlog.append((hd["out4"]["logA"], rows))
                else:
                    self._xlog.append((hd["out4"]["outlA"], None))

    def _ffn(self, L, X):
        """v5's _ffn; the step runs through gen6's warp-split kernels where generated"""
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
                    g6 = self._gen6
                    if g6 is not None and ("st", li) in g6[1]:
                        g6[0].run(g6[1][("st", li)], X, self.Xs, st)
                    elif self._gen is not None:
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
        """v5's regen, and gen6's kernels (they hold the weights as literals too)"""
        super().regen()
        self._build_gen6()

    _gen6 = None

    def _build_gen6(self):
        self._gen6 = None
        if self._gen is not None and os.environ.get("NS6_GEN6", "1") == "1":
            from . import gen6
            mod, table = gen6.build(self)
            if mod is not None:
                self._gen6 = (mod, {(k, li0): i for i, (k, li0, _) in enumerate(table)})
        self.stats.update(gen6_runs=0 if self._gen6 is None else len(self._gen6[1]))

    # ------------------------------------------------------------------ embedding into kept storage
    def _embed5(self, toks, pos):
        N = toks.shape[0]
        X = self._xbuf
        if os.environ.get("NS6_NOSTORE") == "1":
            return FusedRunner._embed5(self, toks, pos)
        if X is not None and self._xdone and self._xlog is not None and (X.shape[1] == N or 4 * N < X.shape[1]):
            return FusedRunner._embed5(self, toks, pos)     # same length (v5's reuse) or a short chunk (temporary)
        if G2.ext() is None:
            return FusedRunner._embed5(self, toks, pos)
        self.Xs = None
        self.st = None
        self._deferred = []
        nA = self._xrows
        if self._store is None or self._store.numel() < nA * N:
            self._xbuf = None
            self._store = None
            if hasattr(G2._EXT, "log"):
                G2._EXT.log = None                       # (it references the old buffer)
            cap = N + N // 50 + 65536                   # room for a request's input rows at the head
            self._store = torch.empty(nA * cap, dtype=self.ET.dtype, device=self.dev)
        X = self._store[:nA * N].view(nA, N)
        if self._zl_all is None:
            el = set(self.elanes.cpu().tolist())
            self._zl_all = self._h2d(sorted(set(range(nA)) - el))
        ext5().embed(X, self._zl_all, self.elanes, self.ETe, toks, pos,
                     -1 if self.pos_lane is None else int(self._xpos), int(self.pos_mod or 0))
        self._xbuf = X
        self._xdone = False
        self._xlog = []
        from .gpu_frames3 import _RecordingExt
        if not isinstance(G2._EXT, _RecordingExt):
            G2._EXT = _RecordingExt(G2.ext())
        G2._EXT.log = (X, self._xlog)
        return X

    def reset(self):
        super().reset()
        self._store = None

    _pins6 = None

    def _upload_tokens(self, toks):
        """v5's upload through pinned memory, with two buffers that are reused only after their previous
        copy completed (an event), so the verify loop may upload a chunk while the previous one runs; a
        uint16 / int16 host array is copied as is (local ids < 2^15, checked) instead of through int64"""
        dev_check = False
        if isinstance(toks, np.ndarray) and toks.dtype in (np.uint16, np.int16):
            a = toks.view(np.int16)                      # (ids >= 2^15 become negative: checked on the device)
            dev_check = True
        else:
            a = np.asarray(toks, np.int64)
            assert a.shape[0] == 0 or (int(a.min()) >= 0 and int(a.max()) < 2 ** 15)
        n = a.shape[0]
        if self._pins6 is None:
            self._pins6 = [[None, None], [None, None]]
            self._pin_k = 0
        self._pin_k ^= 1
        slot = self._pins6[self._pin_k]
        if slot[1] is not None:
            slot[1].synchronize()
        if slot[0] is None or slot[0].shape[0] < n:
            slot[0] = torch.empty(max(n, 1 << 16), dtype=torch.int16).pin_memory()
        slot[0][:n].numpy()[:] = a
        with torch.cuda.device(self.dev):
            t = slot[0][:n].to(self.dev, non_blocking=True)
            slot[1] = torch.cuda.Event()
            slot[1].record(torch.cuda.current_stream(self.dev))
        self._tokbad = ((t < 0) | (t >= self.ETe.shape[1])).any() if (dev_check and n) else None
        return t

    # ------------------------------------------------------------------ chunk with merged positions
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        with self._hp:
            return self._feed_chunk6(toks, positions, commit, record)

    def _feed_chunk6(self, toks, positions=None, commit=True, record=False):
        """v5's feed_chunk (fast, then safe retry if a certificate failed), accepting MergedPositions"""
        self._adv = 0
        self._mtab = None
        if isinstance(positions, MergedPositions):
            assert len(positions) == len(toks)
            self._adv = positions.n - len(positions.pre)
            self._pmin = positions.min()
            if positions.reqs:
                from .lsm import LSMCache
                if not all(isinstance(c, LSMCache) for lc in self.caches for c in (lc or ()) if c.cam):
                    raise MergeViolation("a content cache without the visibility check")
                self._mtab = self._h2d(np.asarray(positions.reqs, np.int64).T.copy())
                self._mstart, self._mskip, self._mready = positions.start, len(positions.pre), positions.n_ready
                self._mviol = torch.zeros(1, dtype=torch.int32, device=self.dev)
        else:
            self._pmin = self.next_pos if positions is None else int(np.min(positions))
        self._fail = torch.zeros(1, dtype=torch.int32, device=self.dev)
        if self._mtab is not None:
            # a chunk with later requests' input rows: fast mode only; a visibility violation or a
            # certificate failure (whose safe pass has no visibility check) -> MergeViolation, nothing kept
            preds = self._feed(toks, positions, record)
            fl, mv = torch.stack([self._fail[0], self._mviol[0]]).tolist()
            if fl or mv or self.force_retry:
                self._pend, self._lsmC, self._deferred, self._adv = {}, {}, [], 0
                self._mtab = None
                self.stats["merge_violations" if mv else "merge_fallbacks"] = self.stats.get(
                    "merge_violations" if mv else "merge_fallbacks", 0) + 1
                raise MergeViolation("visibility" if mv else "certificate")
            self._mtab = None
            return self._finish(preds, commit)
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

    def _feed(self, toks, positions=None, record=False):
        """v5's _feed; positions: None (next_pos, ...), an array, or MergedPositions (built on the device)"""
        import time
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
            self._deferred.append(self._tokbad)            # (checked at the commit: a token id outside the vocabulary)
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

    def _lookup_lsm(self, c, hd, q, r, cpos, cK, cV):
        got = FusedRunner._lookup_lsm(self, c, hd, q, r, cpos, cK, cV)
        if self._mtab is not None:
            from .gpu_frames import _hash_cols
            Cp = self._memo.get(("lsmC", id(c)))
            if Cp is not None and Cp.n:
                qa = (q.index_select(1, hd["cam_q_t"]) * hd["qscale"]).contiguous()
                ext6().merge_vis(Cp.pos, Cp.gh, Cp.gst, Cp.gen, _hash_cols(qa), r.contiguous(), self._mtab,
                                 self._mstart, self._mskip, self._mviol)
        return got

    _mtab = None

    def commit_pending(self):
        with self._hp:
            super().commit_pending()
        if self._adv:
            self.next_pos += self._adv          # the stream rows of a merged chunk (v2 advances only implicit positions)
            self._adv = 0
