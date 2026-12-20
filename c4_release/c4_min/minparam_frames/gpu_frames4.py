"""GPU teacher-forced frame evaluator, v4: v3 with the residual compacted by row role.
*[draft — AI-written, pending review]*  (docs/FRAMES_DOOM_FAITHFUL.md §3.12)

v2/v3 keep the residual as one (D, N) array: every lane on every row.  But a lane is read or written
on a NON-step row only if some non-step cell, some head with an all-row query, the embedding, the
positional lane, a key/value/flag projection or the unembedding touches it; every other lane is
touched only by step cells and step-query heads, i.e. only on step rows (one row in 35).  v4 keeps

  Xa: (|A|, N)   the lanes of A (computed from the spec at start-up, ~283 of 1,261 for fp32) on every row
  Xs: (|B|, Ns)  the other lanes, on the Ns step rows only (column k = the k-th step row)

and evaluates every all-row map on Xa (its lanes are all in A -- asserted at start-up), every
step-row map on a compact gather of its input lanes from Xa (at the step rows) and Xs, and adds every
output to its lane's home.  A B lane on a non-step row is never written (by the definition of B)
and so stays at its initial 0 -- exactly what v2's full array holds there; every computed value is
the same operation on the same operands as in v3/v2, so the residual is the same, bit for bit
(record mode rebuilds the full (D, N) array for the gate).  The point is memory: the residual of a
2.1M-row chunk shrinks from 10.6 GB to ~2.6 GB (fp32), so chunks can be several times longer and
the per-chunk fixed cost (kernel launches, host syncs) is spread over more rows.

The mixed plan's two-precision FFN sublayers get the v3 treatment here as well (masked full-row
non-step parts, compact step-row gathers; the float32 part's input lanes cast once, as v2 does).
"""
from __future__ import annotations

import numpy as np
import torch

from . import gpu_frames2 as G2
from .core import Head
from .gpu_frames3 import FastRunner, ext3


def live_lanes(spec, step_lane_ready_cells=True):
    """A: every lane read or written on some non-step row (see the module docstring)"""
    A = set(l for lin in spec.embed.values() for l, _ in lin)
    if spec.pos_lane:
        A.add(spec.pos_lane)
    if spec.step_lane:
        A.add(spec.step_lane)
    for L in spec.sub:
        for c in L:
            if isinstance(c, Head):
                for lin, _ in c.k:
                    A.update(l for l, _ in lin)
                for lin in c.v:
                    A.update(l for l, _ in lin)
                if not c.step:
                    for lin, _ in c.q:
                        A.update(l for l, _ in lin)
                    for od in c.o:
                        A.update(l for l, _ in od)
            elif not c.step:
                A.update(l for l, _ in c.w)
                A.update(l for l, _ in c.gw)
                for kw, _ in c.keys:
                    A.update(l for l, _ in kw)
                A.update(l for l, _ in c.out)
    for t, (lin, b) in spec.unembed.items():
        A.update(l for l, _ in lin)
    return A


class CompactRunner(FastRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        dev = self.dev
        sp = self.net.spec
        D = self.D
        A = sorted(sp.lanes[l] for l in live_lanes(sp))
        self.A = torch.as_tensor(A, dtype=torch.int64, device=dev)
        isA = np.zeros(D, bool)
        isA[A] = True
        B = np.nonzero(~isA)[0]
        idx = np.zeros(D, np.int64)
        idx[A] = np.arange(len(A))
        idx[B] = np.arange(len(B))
        self.nA, self.nB = len(A), len(B)
        self._isA, self._idx = isA, idx
        self._home = torch.as_tensor((~isA).astype(np.uint8), device=dev)    # 1 = Xs (step-only lane)
        self._idx_t = torch.as_tensor(idx, device=dev)
        self._lanesB = torch.as_tensor(B, dtype=torch.int64, device=dev)
        self.stats.update(lanes_A=len(A), lanes_B=len(B))
        self._graph = None                       # (v4: no CUDA graph path)
        self.mixed_plan = False                  # v4 handles the two-part sublayers itself

        def remapA(m, what):
            lanes = m.lane.cpu().numpy()
            used = lanes[m.w.cpu().numpy() != 0]
            assert isA[used].all(), f"{what}: an all-row map reads a step-only lane"
            r = object.__new__(G2.SpLin)
            r.P, r.out, r.w, r.b, r.nnz = m.P, m.out, m.w, m.b, m.nnz
            r.lane = torch.as_tensor(np.where(isA[lanes], idx[lanes], 0), device=dev)
            return r

        def stepmap(maps):
            """gather spec for a step-row map family + the maps re-indexed onto the gathered input"""
            inl = torch.unique(torch.cat([m.lane.reshape(-1) for m in maps])).cpu().numpy()
            out = []
            for m in maps:
                r = object.__new__(G2.SpLin)
                r.P, r.out, r.w, r.b, r.nnz = m.P, m.out, m.w, m.b, m.nnz
                r.lane = torch.searchsorted(torch.as_tensor(inl, device=dev), m.lane)
                out.append(r)
            g = dict(idx=torch.as_tensor(idx[inl], device=dev),
                     home=torch.as_tensor((~isA[inl]).astype(np.uint8), device=dev))
            return g, out

        def outsplit(outl, what, all_rows):
            o = outl.cpu().numpy()
            if all_rows:
                assert isA[o].all(), f"{what}: an all-row output lane is step-only"
            return dict(idx=torch.as_tensor(idx[o], device=dev),
                        home=torch.as_tensor((~isA[o]).astype(np.uint8), device=dev),
                        outlA=torch.as_tensor(idx[o], device=dev) if isA[o].all() else None,
                        logA=torch.as_tensor(idx[o[isA[o]]], device=dev))

        for li, L in enumerate(self.L):
            if L is None:
                continue
            if L["kind"] == "attn":
                for hd in L["heads"]:
                    nm = hd["h"].name
                    hd["F4"] = remapA(hd["F"], nm + " flag")
                    hd["K4"] = remapA(hd["K"], nm + " K")
                    hd["V4"] = remapA(hd["V"], nm + " V")
                    if hd["step"]:
                        hd["Qg"], (hd["Q4"],) = stepmap([hd["Q"]])
                    else:
                        hd["Q4"] = remapA(hd["Q"], nm + " Q")
                    hd["out4"] = outsplit(hd["outl"], nm, not hd["step"])
            else:
                for d, C, cast in L["parts"]:
                    for which in ("all", "ns"):
                        g = d[which]
                        if g is None:
                            continue
                        if cast is not None:
                            # float32 part: SpLins index the part's own gathered lanes g["inl"]
                            lanes = g["inl"].cpu().numpy()
                            if which == "ns":
                                assert isA[lanes].all()
                                g["inl4"] = torch.as_tensor(idx[lanes], device=dev)
                            else:
                                g["g4"] = dict(idx=torch.as_tensor(idx[lanes], device=dev),
                                               home=torch.as_tensor((~isA[lanes]).astype(np.uint8), device=dev))
                            g["Win4"], g["Wg4"], g["sinks4"] = g["Win"], g["Wg"], g["sinks"]
                        elif which == "ns":
                            g["Win4"] = remapA(g["Win"], "ffn ns")
                            g["Wg4"] = remapA(g["Wg"], "ffn ns gate") if g["Wg"] is not None else None
                            g["sinks4"] = [(i, remapA(Ks, "ffn ns sink")) for i, Ks in g["sinks"]]
                        else:
                            maps = [g["Win"]] + ([g["Wg"]] if g["Wg"] is not None else []) + [Ks for _, Ks in g["sinks"]]
                            g4, rm = stepmap(maps)
                            g["g4"] = g4
                            g["Win4"] = rm[0]
                            g["Wg4"] = rm[1] if g["Wg"] is not None else None
                            g["sinks4"] = [(i, r) for (i, _), r in zip(g["sinks"], rm[1 + (g["Wg"] is not None):])]
                        g["out4"] = outsplit(g["outl"], "ffn", which == "ns")
        self._stackF4 = {k: (remapA(st, "stacked flags"), hs) for k, (st, hs) in self._stackF.items()}
        self.U4 = remapA(self.U, "unembed")
        self.step_idx4 = int(idx[self.step_idx])
        self.elanes = torch.as_tensor(idx[self.elanes.cpu().numpy()], device=dev)   # ETe rows unchanged
        self._xrows = self.nA
        self._xpos = int(idx[self.pos_lane]) if self.pos_lane is not None else None
        self.Xs = None
        self.st = None

    # ------------------------------------------------------------------ residual
    def _embed(self, toks, pos):
        """Xa only (every embedding lane and the positional lane are in A); written as v3 writes its
        buffer, with the reused-buffer / short-chunk temporary logic of v3 on Xa"""
        self.Xs = None
        self.st = None
        self._deferred = []
        return super()._embed(toks, pos)

    def _step_rows(self, X):
        """(stepm, st, ord) once the step lane is final; Xs allocated on first use in the chunk"""
        if self.st is None:
            stepm = X[self.step_idx4] != 0
            st = torch.nonzero(stepm).squeeze(1)
            self.st = (stepm, st, int(st.shape[0]))
            self.Xs = torch.zeros((self.nB, self.st[2]), dtype=X.dtype, device=self.dev)
            self._ordall = torch.arange(self.st[2], device=self.dev)
            ordmap = torch.full((X.shape[1],), -1, dtype=torch.int64, device=self.dev)
            ordmap[st] = self._ordall
            self._ordmap = ordmap
        return self.st

    def _add(self, X, o4, rows, ords, Y, all_rows=False, mask=None):
        """residual add of Y (outputs × columns) at the given rows (None: every row of Xa); mask:
        only the columns where it is true"""
        Y = Y.contiguous()
        if all_rows or rows is None:
            if mask is not None:
                ext3().addto_masked(X, o4["outlA"], mask, Y)
                if self._xlog is not None and X is self._xbuf:
                    self._xlog.append((o4["outlA"], None))
            else:
                G2.ext().addto(X, o4["outlA"], None, Y)      # (logged by the recording wrapper)
            return
        if o4["logA"].numel() and self._xlog is not None and X is self._xbuf:
            self._xlog.append((o4["logA"], rows))
        ext3().addto_split(X, self.Xs if self.Xs is not None else X[:0], o4["idx"], o4["home"], rows, ords, Y, mask)

    # ------------------------------------------------------------------ FFN
    def _ffn(self, L, X):
        li = self._lid.get(id(L))
        if li is not None and li <= self._step_ready:
            stepm = X[self.step_idx4] != 0
            if bool(stepm.any()):
                raise AssertionError("step rows before the step lane is final")
            st = None
        else:
            stepm, st, nst = self._step_rows(X)
        N = X.shape[1]
        upd = []
        for d, C, cast in L["parts"]:
            for which in ("all", "ns"):
                g = d[which]
                if g is None:
                    continue
                if which == "all":
                    if st is None or nst == 0:
                        continue
                    Xin = ext3().gather2(X, self.Xs, g["g4"]["idx"], g["g4"]["home"], st)
                else:
                    Xin = X if cast is None else X.index_select(0, g["inl4"])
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
                upd.append((which, g["out4"], out))
        for which, o4, dlt in upd:
            if which == "ns":
                if st is not None and nst:
                    ext3().addto_masked(X, o4["outlA"], ~stepm, dlt.contiguous())
                    if self._xlog is not None and X is self._xbuf:
                        self._xlog.append((o4["outlA"], None))
                else:
                    self._add(X, o4, None, None, dlt, all_rows=True)
            else:
                self._add(X, o4, st, self._ordall, dlt)

    # ------------------------------------------------------------------ attention
    def _attn(self, L, X, pos, pend):
        """v3's attention sublayer on the compact residual (see the module docstring)"""
        heads = L["heads"]
        sf = self._stackF4.get(id(L))
        sups = {}
        if sf is not None:
            stk, hs = sf
            fl = stk(X)
            nz = torch.nonzero(fl != 0)
            cnt = torch.bincount(nz[:, 0], minlength=len(hs)).tolist()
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
        if self.export_batch is not None:
            self.export_batch(self._li, own)
        if self.imp_batch is not None:
            got = self.imp_batch(self._li)
            own = {k: (torch.cat([got[k][0], t[0]]), torch.cat([got[k][1], t[1]]), torch.cat([got[k][2], t[2]]))
                   for k, t in own.items()}
        adds = []
        todo = {}
        for hd in heads:
            c = hd["cache"]
            if hd["own"]:
                ps, ks, vs = own[c.owner]
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            else:
                ps, ks, vs = c._chunk
                if self.check and self.imp_batch is None:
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
            if hd["step"]:
                stepm, st, nst = self._step_rows(X)
                if nst == 0:
                    continue
                qi = st
                q = hd["Q4"](ext3().gather2(X, self.Xs, hd["Qg"]["idx"], hd["Qg"]["home"], st)).T
                r = pos[qi]
            else:
                qi = None
                q = hd["Q4"](X).T
                r = pos
            if not c.cam and hd["own"] and self.group_flag:
                gk = (c.K.shape[1], c.V.shape[1], hd["rho"], c.window, c.dcap, hd["step"])
                todo.setdefault(gk, []).append((c, hd, q, r, ps, ks, vs, qi))
                continue
            if c.cam and c.dcap and c.window is not None:
                got = self._lookup_cam_m(c, hd, q, r, ps, ks, vs)
                if got is not None:
                    adds.append((qi, hd, got[0], got[1]))         # every query row, ok as a mask
                continue
            out, ok = self._lookup(c, hd, q, r, ps, ks, vs)       # (code fetch: v2's lookup)
            if out is None:
                continue
            rows = (qi if qi is not None else torch.arange(X.shape[1], device=X.device))[ok]
            adds.append((rows, hd, out, None))
        for gk, specs in todo.items():
            adds.extend(self._lookup_multi_m(specs, X.shape[1]))
        N = X.shape[1]
        for rows, hd, out, mask in adds:
            contrib = hd["O"](out.T.contiguous())
            o4 = hd["out4"]
            if not hd["step"] and (rows is None or rows.shape[0] == N):
                self._add(X, o4, None, None, contrib, all_rows=True, mask=mask)
            elif not hd["step"]:
                if self._xlog is not None and X is self._xbuf:
                    self._xlog.append((o4["outlA"], rows))
                ext3().addto_split(X, X[:0], o4["idx"], o4["home"], rows, rows, contrib.contiguous(), mask)
            else:
                self._add(X, o4, rows, self._ordall if mask is not None else self._ordmap[rows], contrib, mask=mask)

    # ------------------------------------------------------------------ lookups with fewer host syncs
    def _h2d(self, a):
        return torch.as_tensor(np.asarray(a, np.int64)).pin_memory().to(self.dev, non_blocking=True)

    def _lookup_multi_m(self, specs, N):
        """v3's grouped flag lookup, returning per head its whole query range with ok as a mask (no
        per-head nonzero); host-side lengths go up through pinned memory without a sync"""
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
        out, last, cert = ext3().lookup_win(spos, sK, sV, starts[gq], ends[gq], q, r, kref, dmax, gq,
                                            float(rho), int(c0.dcap or 0), self.Udev, self.eps)
        ok = last >= 0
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
        """v3's capped content lookup returning (out for every query, ok mask); the hash-collision
        check is deferred to the commit (one sync per chunk for all heads), so a collision still
        stops the run before the chunk is accepted"""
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
        out, last, cert = ext3().lookup_win(spos, sK, sV, lo, hi, q.contiguous(), r, kref, dmax, gq_c,
                                            float(rho), int(c.dcap), self.Udev, self.eps)
        ok = last >= 0
        lc = last.clamp(min=0)
        okk = ok & (sK[lc].index_select(1, hd["cam_d_t"]) == qa).all(dim=1)
        self._deferred.append((okk != ok).any())
        bad = torch.nonzero(ok & (cert == 0)).squeeze(1)
        nb = int(bad.numel())
        self.stats["cert_fail"] += nb
        if nb:
            comp, base, sh = self._keys(grp, spos, r, c.window)
            out[bad] = self._window_cam(c, rho, True, comp, gid, spos, sK, sV, sh, base, last[bad], q[bad], r[bad])
        return out, ok

    _deferred = []

    def commit_pending(self):
        """the deferred hash-collision checks, then v3's merge with the flag caches' fast path
        batched over all of them (one host sync instead of five per cache)"""
        if self._deferred:
            flags = torch.stack(self._deferred)
            self._deferred = []
            if bool(flags.any()):
                raise AssertionError("cam hash collision")
        fast, rest = [], {}
        for cid, (c, cp, cK, cV) in self._pend.items():
            if not c.cam and c.g is not None and not c.zero and cp.shape[0]:
                pos = torch.cat([c.pos, cp]); K = torch.cat([c.K, cK]); V = torch.cat([c.V, cV])
                K0 = cK[-1]
                ident = (cK == K0).all()
                if c.K.shape[0]:
                    ident = ident & (c.K == K0).all()
                if pos.shape[0] > 1:
                    ident = ident & (pos[1:] >= pos[:-1]).all()
                start = torch.searchsorted(pos, (pos[-1] - c.g).reshape(1), right=True)[0]
                fast.append((cid, c, cp, cK, cV, pos, K, V, ident, start))
            else:
                rest[cid] = (c, cp, cK, cV)
        if fast:
            vals = torch.stack([torch.stack([f[8].to(torch.int64), f[9]]) for f in fast]).tolist()
            for (cid, c, cp, cK, cV, pos, K, V, _, _), (ident, start) in zip(fast, vals):
                if ident:
                    # (D) on bit-identical keys keeps the entries < g positions older than the newest;
                    # positions ascending, that is the suffix from `start` (== v2's boolean mask)
                    c._grp = None
                    c.pos, c.K, c.V = pos[start:], K[start:], V[start:]
                    c.hk = torch.zeros(c.pos.shape[0], dtype=torch.int64, device=pos.device)
                    c._clean = c.pos
                else:
                    rest[cid] = (c, cp, cK, cV)
        self._pend = rest
        super().commit_pending()

    def reset(self):
        super().reset()
        self._deferred = []
        self.Xs = None
        self.st = None

    def _support(self, hd, X):
        f = hd["F4"](X)[0]
        return f, torch.nonzero(f != 0).squeeze(1)

    # ------------------------------------------------------------------ unembedding / record
    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        U, self.U = self.U, self.U4
        try:
            preds = super().feed_chunk(toks, positions=positions, commit=commit, record=record)
        finally:
            self.U = U
        if record:
            Xa = self.last_X
            full = torch.zeros((self.D, Xa.shape[1]), dtype=Xa.dtype, device=self.dev)
            full[self.A] = Xa
            if self.st is not None and self.st[2]:
                full[self._lanesB.unsqueeze(1), self.st[1].unsqueeze(0)] = self.Xs
            self.last_X = full
        return preds.to(torch.int16)         # local ids < 2^15: a quarter of the bytes to the host
