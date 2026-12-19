"""Batched causal evaluator for the framed min-param machines (chunked verify).

`BatchRunner.feed_many(tokens)` runs a whole chunk of rows through the network in one
pass: sublayer by sublayer, every row of the chunk together.  Causality is kept the usual
way -- at an attention sublayer the keys/values of ALL chunk rows are appended to the cache
first, then each query row attends only to cached rows at positions <= its own.  The
result per row is the same network evaluated by `core.Runner(mode="fast")` one token at a
time, with the same weights, the same support/window rule and the same per-row skips
(step-scoped cells only on step rows).  Equality is not assumed: `spec_gate` checks the
emitted tokens on the corpora and `residual_check` compares every residual lane against the
per-token evaluator.

What differs from `Runner.feed` is only the grouping of floating-point work: a matrix
product over a chunk instead of a matrix-vector product per row, and a padded softmax over
each query's (small) window instead of an unpadded one.  The sink cells (the fp64 log-sink
reciprocal, the one deliberately inexact path) are evaluated row by row with exactly the
per-token code, so their rounding is identical.

Cache eviction (`prune`): a support row older than (latest committed support row of the
same head [and, for content heads, the same key]) - 800/rho - 1 is never inside any later
query's window, so the fast evaluator never reads it again; prune drops such rows.  This is
the host evicting cache entries the network gives weight exactly 0 (and the fast evaluator
already skips); it computes no value.
"""
from __future__ import annotations

import bisect
from typing import Dict, List, Optional, Sequence

import numpy as np

from .core import Compiled, silu


class _HeadCache:
    __slots__ = ("rows", "K", "V", "n", "cam", "log", "window", "g")

    def __init__(self, dk, dv, dt, rho, cam, g=None):
        self.rows = np.zeros(256, np.int64)
        self.K = np.zeros((256, dk), dt)
        self.V = np.zeros((256, dv), dt)
        self.n = 0
        self.cam: Optional[Dict[tuple, List[int]]] = {} if cam else None
        self.log: List[tuple] = []          # (key) per appended cam row, in order
        self.window = int(800.0 / float(rho)) + 1 if rho > 0 else None
        self.g = g      # capped heads (dcap): prune by dominance (D) instead of the window

    def append(self, rows, K, V):
        m = len(rows)
        if self.n + m > len(self.rows):
            cap = max(2 * len(self.rows), self.n + m)
            for name in ("rows", "K", "V"):
                a = getattr(self, name)
                b = np.zeros((cap,) + a.shape[1:], a.dtype)
                b[:self.n] = a[:self.n]
                setattr(self, name, b)
        self.rows[self.n:self.n + m] = rows
        self.K[self.n:self.n + m] = K
        self.V[self.n:self.n + m] = V
        self.n += m

    def truncate(self, pos):
        k = int(np.searchsorted(self.rows[:self.n], pos, side="left"))
        if self.cam is not None:
            while len(self.log) > k:
                key = self.log.pop()
                lst = self.cam[key]
                lst.pop()
                if not lst:
                    del self.cam[key]
        self.n = k

    def prune(self):
        """Drop rows no later query can select (see module docstring)."""
        if self.window is None or self.n < 2:
            return 0
        rows = self.rows[:self.n]
        if self.cam is None:
            lim = rows[self.n - 1] - self.window
            k = int(np.searchsorted(rows, lim, side="left"))
            keep = np.arange(k, self.n)
        elif getattr(self, "g", None) is not None:
            # (D) of FRAMES_UNBOUNDED_EVICTION section 3: drop i when a newer entry with a
            # bit-identical key vector is >= g rows newer (weight exactly 0 at ANY query
            # distance, also past the cap, where the window argument fails)
            keepm = np.zeros(self.n, bool)
            for key, lst in self.cam.items():
                newest = {}
                for i in reversed(lst):
                    kb = self.K[i].tobytes()
                    r0 = newest.setdefault(kb, rows[i])
                    if r0 - rows[i] < self.g:
                        keepm[i] = True
            keep = np.nonzero(keepm)[0]
        else:
            keepm = np.zeros(self.n, bool)
            for key, lst in self.cam.items():
                lim = rows[lst[-1]] - self.window
                for i in reversed(lst):
                    if rows[i] < lim:
                        break
                    keepm[i] = True
            keep = np.nonzero(keepm)[0]
        if len(keep) == self.n:
            return 0
        dropped = self.n - len(keep)
        self.rows[:len(keep)] = rows[keep]
        self.K[:len(keep)] = self.K[keep]
        self.V[:len(keep)] = self.V[keep]
        if self.cam is not None:
            remap = -np.ones(self.n, np.int64)
            remap[keep] = np.arange(len(keep))
            log = [self.log[i] for i in keep]
            self.log = log
            cam: Dict[tuple, List[int]] = {}
            for i, key in enumerate(log):
                cam.setdefault(key, []).append(i)
            self.cam = cam
        self.n = len(keep)
        return dropped


def _dyadic(w, kmax=40):
    w = float(w)
    return w == 0.0 or ((w * 2.0 ** kmax).is_integer() and abs(w) < 2.0 ** 60)


def _cols(*mats):
    m = None
    for a in mats:
        nz = np.any(a != 0, axis=0)
        m = nz if m is None else (m | nz)
    return np.nonzero(m)[0]


def _gather_ffn(P, cells):
    """gathered packs of one dtype part of a mixed-precision FFN sublayer (see BatchRunner)"""
    def exact_of(units):
        return all(_dyadic(v) for u in units for v in
                   [w for _, w in u.w] + [u.b] + [w for _, w in u.gw] + [u.gb] +
                   [w for _, w in u.out] + [w for kw, kb in u.keys for _, w in kw] +
                   [kb for kw, kb in u.keys])
    g = dict(exact={"all": exact_of(cells), "ns": exact_of([u for u in cells if not u.step])})
    for which in ("all", "ns"):
        P_ = P[which]
        if P_["H"] == 0:
            g[which] = None
            continue
        inl = _cols(P_["Win"], P_["Wg"]) if len(P_["Wg"]) else _cols(P_["Win"])
        outl = np.nonzero(np.any(P_["Wout"] != 0, axis=1))[0]
        g[which] = dict(inl=inl, outl=outl,
                        WinT=np.ascontiguousarray(P_["Win"][:, inl].T),
                        WgT=np.ascontiguousarray(P_["Wg"][:, inl].T) if len(P_["Wg"]) else None,
                        WoutT=np.ascontiguousarray(P_["Wout"][outl].T))
    return g


def _units_mat(L, Xfull, pre, g, C):
    """unit activations for rows (pre: (n, H)) in the pack's dtype"""
    h = np.zeros_like(pre)
    if len(L["relu"]):
        h[:, L["relu"]] = np.maximum(pre[:, L["relu"]], 0)
    if len(L["lin"]):
        h[:, L["lin"]] = pre[:, L["lin"]]
    if len(L["rnd"]):
        h[:, L["rnd"]] = (pre[:, L["rnd"]] + C) - C
    if len(L["sw"]):
        h[:, L["sw"]] = silu(g) * pre[:, L["sw"]]
    for (i, Ks, kbs) in L["sinks"]:
        for j in range(len(h)):
            x = Xfull[j]
            lg = Ks @ x + kbs
            m = max(x.dtype.type(0.0), lg.max())
            h[j, i] = np.exp(-m) / (np.exp(-m) + np.exp(lg - m).sum())
    return h


def _units_row(L, x, C, mask=None):
    """the per-token code (core._units_vec): Wout @ h for one row, full matrices"""
    from .core import _units_vec
    return _units_vec(L, x, C, mask)


class BatchRunner:
    """Chunked causal evaluation (fast-evaluator semantics) with a per-head support cache.

    Weight matrices are used in gathered form: each sublayer reads only the residual lanes
    its cells read and writes only the lanes they write (the dense lane width is never
    multiplied through).  Sublayers holding a cell with a non-dyadic weight (fp64: the
    log-sink reciprocal's PWL-ln layer and the sink layer) are evaluated row by row with the
    per-token code itself (full matrix-vector products), so their rounding is identical to
    `core.Runner`; every other product is exact in any summation order (integer/dyadic
    operands, proven bounds -- MINPARAM_35BYTE_FRAMES.md section 3)."""

    def __init__(self, net: Compiled, step_lane: str = "ROLE_END_0", record: bool = False,
                 start_pos: int = 0):
        self.net = net
        self.start = int(start_pos)     # row of the first fed token (as core.Runner)
        spec = net.spec
        self.dt = spec.dtype
        self.C = self.dt(spec.round_c)
        self.step_idx = spec.lanes.get(step_lane)
        self.n = 0
        self.record = record
        self.residuals: List[np.ndarray] = []
        self.cache = []
        self.pruned = 0
        self.L = []
        from .core import Head
        for s, ((kind, layer), cells) in enumerate(zip(net.layers, spec.sub)):
            if kind == "attn":
                lc = []
                for hd in layer["heads"]:
                    h = hd["h"]
                    assert h.support in ("flag", "cam"), h.support
                    g = None
                    if getattr(h, "dcap", 0) and h.rho > 0:
                        assert h.support == "cam", h.name
                        from .evict import dominance_gap
                        g = dominance_gap(h, self.dt)
                    lc.append(_HeadCache(hd["K"].shape[0], hd["V"].shape[0], self.dt, h.rho,
                                         h.support == "cam", g))
                self.cache.append(lc)
                if not layer["heads"]:
                    self.L.append(None)
                    continue
                inl = _cols(layer["K"], layer["V"], layer["Q"])
                heads = []
                for hd in layer["heads"]:
                    outl = np.nonzero(np.any(hd["O"] != 0, axis=1))[0]
                    heads.append(dict(outl=outl, OcT=np.ascontiguousarray(hd["O"][outl].T)))
                self.L.append(dict(inl=inl, KcT=np.ascontiguousarray(layer["K"][:, inl].T),
                                   VcT=np.ascontiguousarray(layer["V"][:, inl].T),
                                   QcT=np.ascontiguousarray(layer["Q"][:, inl].T), heads=heads))
            elif "p64" in layer:            # mixed-precision plan (core.Compiled(plan=...))
                self.cache.append(None)
                self.L.append(dict(plan=True, p64=_gather_ffn(layer["p64"], layer["cells"]),
                                   p32=_gather_ffn(layer["p32"], layer["cells32"])))
            else:
                self.cache.append(None)
                def exact_of(units):
                    return all(_dyadic(v) for u in units for v in
                               [w for _, w in u.w] + [u.b] + [w for _, w in u.gw] + [u.gb] +
                               [w for _, w in u.out] + [w for kw, kb in u.keys for _, w in kw] +
                               [kb for kw, kb in u.keys])
                exact = {"all": exact_of(cells), "ns": exact_of([u for u in cells if not u.step])}
                g = {}
                for which in ("all", "ns"):
                    P_ = layer[which]
                    if P_["H"] == 0:
                        g[which] = None
                        continue
                    inl = _cols(P_["Win"], P_["Wg"]) if len(P_["Wg"]) else _cols(P_["Win"])
                    outl = np.nonzero(np.any(P_["Wout"] != 0, axis=1))[0]
                    g[which] = dict(inl=inl, outl=outl,
                                    WinT=np.ascontiguousarray(P_["Win"][:, inl].T),
                                    WgT=np.ascontiguousarray(P_["Wg"][:, inl].T) if len(P_["Wg"]) else None,
                                    WoutT=np.ascontiguousarray(P_["Wout"][outl].T))
                g["exact"] = exact
                if "route" in layer:
                    # MoE layer (moe.py): per route, the gathered pack of the routed units only
                    # (non-step, shared step, the route's expert) -- exact layers; inexact layers
                    # are evaluated row by row with the full matrices and the other experts' unit
                    # outputs set to 0 (identical rounding to core.Runner's routed mode)
                    R_ = layer["route"]
                    A = layer["all"]
                    packs = []
                    for e, m in zip(R_["experts"], R_["masks"]):
                        units = [u for u, keep in zip(cells, m) if keep]
                        idxs = np.nonzero(m)[0]
                        ex = exact_of(units)
                        Win, b_ = A["Win"][idxs], A["b"][idxs]
                        swm = np.isin(A["sw"], idxs)
                        pk = dict(idx=idxs, exact=ex, H=len(idxs))
                        if ex and len(idxs):
                            inl = _cols(Win, A["Wg"][swm]) if swm.any() else _cols(Win)
                            Wout = A["Wout"][:, idxs]
                            outl = np.nonzero(np.any(Wout != 0, axis=1))[0]
                            loc = {int(k): j for j, k in enumerate(idxs)}
                            sub = dict(H=len(idxs), b=b_, bg=A["bg"][swm],
                                       relu=np.array([loc[int(k)] for k in A["relu"] if int(k) in loc], np.int64),
                                       lin=np.array([loc[int(k)] for k in A["lin"] if int(k) in loc], np.int64),
                                       rnd=np.array([loc[int(k)] for k in A["rnd"] if int(k) in loc], np.int64),
                                       sw=np.array([loc[int(k)] for k in A["sw"] if int(k) in loc], np.int64),
                                       sinks=[(loc[i], Ks, kbs) for (i, Ks, kbs) in A["sinks"] if i in loc])
                            pk.update(sub=sub, inl=inl, outl=outl,
                                      WinT=np.ascontiguousarray(Win[:, inl].T),
                                      WgT=np.ascontiguousarray(A["Wg"][swm][:, inl].T) if swm.any() else None,
                                      WoutT=np.ascontiguousarray(Wout[outl].T))
                        else:
                            pk["mask"] = m
                        packs.append(pk)
                    g["route"] = dict(Wr=R_["Wr"], br=R_["br"], experts=R_["experts"], packs=packs)
                self.L.append(g)
        self.Ul = _cols(net.U)
        self.UT = np.ascontiguousarray(net.U[:, self.Ul].T)

    # ---------------------------------------------------------------- main --
    def feed_many(self, toks: Sequence[int]) -> np.ndarray:
        """Process len(toks) rows (local ids) at positions n .. n+N-1; returns the argmax local
        id at every row (row i's prediction for position n+i+1)."""
        net, dt = self.net, self.dt
        N = len(toks)
        base = self.n
        toks = np.asarray(toks, np.int64)
        # persistent row buffer (a fresh multi-MB array per chunk costs page faults)
        if getattr(self, "_buf", None) is None or len(self._buf) < N:
            self._buf = np.zeros((max(N, 64), net.D), dt)
        X = self._buf[:N]
        assert toks.min() >= 0 and toks.max() < len(net.E)
        np.take(net.E, toks, axis=0, out=X, mode="clip")   # (mode="raise" would buffer)
        pos = np.arange(self.start + base, self.start + base + N, dtype=np.int64)
        if net.pos is not None:
            X[:, net.pos] += (pos % net.pos_mod if net.pos_mod else pos).astype(dt)
        for li, (kind, layer) in enumerate(net.layers):
            if self.L[li] is None and kind == "attn":
                continue
            if kind == "attn":
                self._attn(li, layer, X, pos)
            else:
                self._ffn(li, layer, X)
        if self.record:
            self.residuals.extend(list(X.copy()))
        self.last_x = X[-1].copy()
        logits = X[:, self.Ul] @ self.UT + net.ub
        self.n += N
        return net.out_ids[np.argmax(logits, axis=1)]

    def _stepmask(self, X):
        if self.step_idx is None:
            return np.zeros(len(X), bool)
        return X[:, self.step_idx] != 0

    def _attn(self, li, layer, X, pos):
        dt = self.dt
        N = len(X)
        G = self.L[li]
        Xin = X[:, G["inl"]]
        kall = Xin @ G["KcT"] + layer["kb"]
        vall = Xin @ G["VcT"]
        qall = None
        stepm = None
        adds = []
        for hi, hd in enumerate(layer["heads"]):
            h = hd["h"]
            c = self.cache[li][hi]
            k = kall[:, hd["ks"]]
            fl = k[:, h.flag_dim]
            sup = np.nonzero(fl != 0)[0]
            if len(sup):
                if not np.all(fl[sup] == 1):
                    raise AssertionError(f"{h.name}: support flag != 1")
                c.append(pos[sup], k[sup], vall[sup, hd["vs"]])
                if c.cam is not None:
                    kc = k[np.ix_(sup, list(h.cam_dims))]
                    start = c.n - len(sup)
                    for j, key in enumerate(map(tuple, kc.tolist())):
                        c.cam.setdefault(key, []).append(start + j)
                        c.log.append(key)
            if c.n == 0:
                continue
            if h.step:
                if stepm is None:
                    stepm = np.nonzero(self._stepmask(X))[0]
                qi = stepm
            else:
                qi = None                     # all rows
            if qi is not None and not len(qi):
                continue
            if qall is None:
                qall = Xin @ G["QcT"] + layer["qb"]
            q = qall[:, hd["qs"]] if qi is None else qall[qi, hd["qs"]]
            if qi is None:
                qi = np.arange(N)
            rows = c.rows[:c.n]
            r = pos[qi]
            if c.cam is None:
                last = np.searchsorted(rows, r, side="right") - 1
                ok = last >= 0
                if not ok.any():
                    continue
                if not ok.all():
                    qi, q, r, last = qi[ok], q[ok], r[ok], last[ok]
                if c.window is not None:
                    lo = np.searchsorted(rows, rows[last] - c.window, side="left")
                else:
                    lo = np.zeros_like(last)
                W = int((last - lo).max()) + 1
                if W == 1:
                    idx = last[:, None]
                    valid = None
                else:
                    idx = lo[:, None] + np.arange(W)[None, :]
                    valid = idx <= last[:, None]
            else:
                qa = q[:, list(h.cam_qdims)] * dt(h.cam_qscale)
                sels, keep = [], []
                for j, key in enumerate(map(tuple, qa.tolist())):
                    lst = c.cam.get(key)
                    if not lst:
                        continue
                    hi_ = len(lst)
                    rr = r[j]
                    while hi_ > 0 and rows[lst[hi_ - 1]] > rr:
                        hi_ -= 1
                    if hi_ == 0:
                        continue
                    sel = lst[:hi_] if hi_ < len(lst) else lst
                    if (c.window is not None and len(sel) > 1 and not
                            (h.dcap and rr - rows[sel[-1]] > h.dcap - c.window)):
                        # (core.Runner._window: past the cap the window argument does not
                        # hold; then every entry is used -- (D) pruning keeps one per key)
                        lim = rows[sel[-1]] - c.window
                        lo_ = len(sel) - 1
                        while lo_ > 0 and rows[sel[lo_ - 1]] >= lim:
                            lo_ -= 1
                        sel = sel[lo_:]
                    sels.append(sel)
                    keep.append(j)
                if not keep:
                    continue
                keep = np.array(keep)
                qi, q, r = qi[keep], q[keep], r[keep]
                W = max(len(s) for s in sels)
                idx = np.zeros((len(sels), W), np.int64)
                valid = np.zeros((len(sels), W), bool)
                for j, s in enumerate(sels):
                    idx[j, :len(s)] = s
                    valid[j, :len(s)] = True
                if valid.all():
                    valid = None
            idxc = idx if valid is None else np.where(valid, idx, 0)
            Kw = c.K[idxc]                                  # (Nq, W, dk)
            # distance as an exact integer, clipped to the head's cap, then converted (as
            # core.Runner; bit-identical to dt(r) - dt(r_i) wherever both are exact)
            d = r[:, None] - rows[idxc]
            if h.dcap:
                d = np.minimum(d, h.dcap)
            logits = np.einsum("nwd,nd->nw", Kw, q) - hd["rho"] * d.astype(dt)
            if valid is not None:
                logits = np.where(valid, logits, -np.inf)
            m = np.maximum(dt(0.0), logits.max(axis=1))
            e = np.exp(logits - m[:, None])
            den = np.exp(-m) + e.sum(axis=1)
            w = e / den[:, None]
            out = np.einsum("nw,nwd->nd", w, c.V[idxc])
            hg = G["heads"][hi]
            adds.append((qi, hg["outl"], out @ hg["OcT"]))
        # all heads read the sublayer input; apply their writes afterwards (x = x + delta)
        for qi, outl, contrib in adds:
            X[np.ix_(qi, outl)] += contrib

    def _ffn(self, li, layer, X):
        G = self.L[li]
        stepm = self._stepmask(X)
        if G.get("plan"):
            # mixed-precision plan: both parts read the sublayer input X; the fp32 part reads it
            # cast to float32, evaluates in float32 and its float32 output is added to X
            upd = []
            route = None
            srows = np.nonzero(stepm)[0]
            if "route" in layer and getattr(self, "moe", "routed") == "routed" and len(srows):
                # MoE under the plan: top-1 route per step row from the float64 residual; every
                # unit of the "all" packs is evaluated and the other experts' outputs are x 0
                # (core.Runner's routed semantics; exact layers: any summation order)
                Rt = layer["route"]
                route = np.argmax(X[srows] @ Rt["Wr"].T + Rt["br"], axis=1)
                if getattr(self, "route_log", None) is not None:
                    self.route_log.append((li, np.bincount(route, minlength=len(Rt["experts"]))))
            for tag, C in (("p64", self.C), ("p32", self.net.C32)):
                Gp, Lp = G[tag], layer[tag]
                for which, rows in (("all", srows), ("ns", np.nonzero(~stepm)[0])):
                    if Gp[which] is None or not len(rows):
                        continue
                    L, g = Lp[which], Gp[which]
                    pdt = L["Win"].dtype
                    masks = None
                    if route is not None and which == "all":
                        masks = np.stack(layer["route"]["masks_" + tag])[route]     # (rows, H)
                    if not Gp["exact"][which]:
                        for j, r_ in enumerate(rows):
                            x = X[r_].astype(pdt)
                            upd.append((r_, None, _units_row(L, x, C, None if masks is None else masks[j])))
                        continue
                    Xg = X[np.ix_(rows, g["inl"])].astype(pdt)
                    pre = Xg @ g["WinT"] + L["b"]
                    gg = (Xg @ g["WgT"] + L["bg"]) if g["WgT"] is not None else None
                    Xf = X[rows].astype(pdt) if L["sinks"] else None
                    h = _units_mat(L, Xf, pre, gg, C)
                    if masks is not None:
                        h = np.where(masks, h, pdt.type(0.0))
                    upd.append((rows, g["outl"], h @ g["WoutT"]))
            for rows, outl, d in upd:
                if outl is None:
                    X[rows] += d.astype(X.dtype)
                else:
                    X[np.ix_(rows, outl)] += d.astype(X.dtype)
            return
        groups = []
        for which, rows in (("all", np.nonzero(stepm)[0]), ("ns", np.nonzero(~stepm)[0])):
            if G[which] is None or not len(rows):
                continue
            groups.append((which, rows))
        if "route" in G and getattr(self, "moe", "routed") == "routed" and groups and \
                groups[0][0] == "all":
            return self._ffn_routed(li, layer, X, groups)
        upd = []
        for which, rows in groups:
            L = layer[which]
            g = G[which]
            if not G["exact"][which]:
                # the per-token code, row by row (identical rounding on the inexact cells)
                for r_ in rows:
                    x = X[r_]
                    h = self._units(L, x[None, :], L["Win"] @ x + L["b"],
                                    (L["Wg"] @ x + L["bg"]) if len(L["sw"]) else None, rowwise=True)
                    upd.append((r_, None, x + L["Wout"] @ h))
                continue
            Xg = X[np.ix_(rows, g["inl"])]
            pre = Xg @ g["WinT"] + L["b"]
            gg = (Xg @ g["WgT"] + L["bg"]) if g["WgT"] is not None else None
            h = self._units(L, X[rows] if L["sinks"] else None, pre, gg)
            upd.append((rows, g["outl"], h @ g["WoutT"]))
        for rows, outl, d in upd:
            if outl is None:
                X[rows] = d
            else:
                X[np.ix_(rows, outl)] += d

    def _ffn_routed(self, li, layer, X, groups):
        """MoE layer, routed: step rows are grouped by the router's top-1 expert (the router reads
        the residual's opcode lanes: logits = Wr x + br); each group evaluates only its pack."""
        G = self.L[li]
        Rt = G["route"]
        A = layer["all"]
        upd = []
        rows_all = groups[0][1]
        Xs = X[rows_all]
        route = np.argmax(Xs @ Rt["Wr"].T + Rt["br"], axis=1)
        if getattr(self, "route_log", None) is not None:
            self.route_log.append((li, np.bincount(route, minlength=len(Rt["experts"]))))
        for e in np.unique(route):
            rows = rows_all[route == e]
            pk = Rt["packs"][e]
            if pk["H"] == 0:
                continue
            if "mask" in pk:            # inexact layer: per-token code, other experts' units = 0
                m = pk["mask"]
                for r_ in rows:
                    x = X[r_]
                    h = self._units(A, x[None, :], A["Win"] @ x + A["b"],
                                    (A["Wg"] @ x + A["bg"]) if len(A["sw"]) else None, rowwise=True,
                                    mask=m)
                    upd.append((r_, None, x + A["Wout"] @ np.where(m, h, self.dt(0.0))))
                continue
            Xg = X[np.ix_(rows, pk["inl"])]
            pre = Xg @ pk["WinT"] + pk["sub"]["b"]
            gg = (Xg @ pk["WgT"] + pk["sub"]["bg"]) if pk["WgT"] is not None else None
            h = self._units(pk["sub"], X[rows] if pk["sub"]["sinks"] else None, pre, gg)
            upd.append((rows, pk["outl"], h @ pk["WoutT"]))
        for which, rows in groups[1:]:
            L = layer[which]
            g = G[which]
            if not G["exact"][which]:
                for r_ in rows:
                    x = X[r_]
                    h = self._units(L, x[None, :], L["Win"] @ x + L["b"],
                                    (L["Wg"] @ x + L["bg"]) if len(L["sw"]) else None, rowwise=True)
                    upd.append((r_, None, x + L["Wout"] @ h))
                continue
            Xg = X[np.ix_(rows, g["inl"])]
            pre = Xg @ g["WinT"] + L["b"]
            gg = (Xg @ g["WgT"] + L["bg"]) if g["WgT"] is not None else None
            h = self._units(L, X[rows] if L["sinks"] else None, pre, gg)
            upd.append((rows, g["outl"], h @ g["WoutT"]))
        for rows, outl, d in upd:
            if outl is None:
                X[rows] = d
            else:
                X[np.ix_(rows, outl)] += d

    def _units(self, L, Xfull, pre, g, rowwise=False, mask=None):
        if rowwise:
            pre = pre[None, :]
            if g is not None:
                g = g[None, :]
        h = np.zeros_like(pre)
        if len(L["relu"]):
            h[:, L["relu"]] = np.maximum(pre[:, L["relu"]], 0)
        if len(L["lin"]):
            h[:, L["lin"]] = pre[:, L["lin"]]
        if len(L["rnd"]):
            h[:, L["rnd"]] = (pre[:, L["rnd"]] + self.C) - self.C
        if len(L["sw"]):
            h[:, L["sw"]] = silu(g) * pre[:, L["sw"]]
        for (i, Ks, kbs) in L["sinks"]:
            if mask is not None and not mask[i]:
                continue
            for j in range(len(h)):
                x = Xfull[j]
                lg = Ks @ x + kbs
                m = max(self.dt(0.0), lg.max())
                h[j, i] = np.exp(-m) / (np.exp(-m) + np.exp(lg - m).sum())
        return h[0] if rowwise else h

    # ------------------------------------------------------------ rollback --
    def truncate(self, n: int):
        assert 0 <= n <= self.n
        for lc in self.cache:
            if lc is None:
                continue
            for c in lc:
                c.truncate(self.start + n)
        if self.record:
            del self.residuals[n:]
        self.n = n

    def prune(self):
        d = 0
        for lc in self.cache:
            if lc is None:
                continue
            for c in lc:
                d += c.prune()
        self.pruned += d
        return d

    def cache_rows(self):
        return sum(c.n for lc in self.cache if lc is not None for c in lc)


# ---------------------------------------------------------------- drafting --
class ListDrafter:
    """Draft = a fixed token list (ids, VBASE offset), indexed by emitted position."""

    def __init__(self, ids):
        self.ids = list(ids)

    def __call__(self, pos, n):
        return self.ids[pos:pos + n]


def speculate(runner: BatchRunner, prompt_local: Sequence[int], drafter, stop_local=(),
              max_tokens: int = 10 ** 9, chunk: int = 35 * 32, min_chunk: int = 2,
              prefill_chunk: int = 4096, prune_every: int = 1 << 16, emitted_base: int = 0,
              stats: Optional[dict] = None, on_tokens=None):
    """Greedy chunked verify.  prompt_local: local ids already decided (prompt / context); the
    last one is fed together with the first draft chunk.  drafter(pos, n) -> up to n local ids
    predicted for emitted positions emitted_base+pos ... (any list; wrong drafts only cost time).

    Each round feeds [last] + d (S rows) in ONE batched pass, accepts the longest prefix j with
    argmax_i == d_i, appends the network's own argmax at the first mismatch (or after the
    chunk), rolls the cache back to the accepted rows.  Every emitted token is the network's
    argmax at its position given the emitted prefix -- the plain greedy stream for any draft.
    Returns (emitted local ids, replay argmaxes of the context rows).  With on_tokens, emitted
    tokens are handed to on_tokens(list) as they are decided and not kept (long runs); the
    returned list then holds only the last token."""
    st = stats if stats is not None else {}
    st.setdefault("rounds", 0); st.setdefault("accepted_draft", 0); st.setdefault("fed_rows", 0)
    st.setdefault("rejected_rows", 0)
    ctx = list(prompt_local)
    replay = []
    for i in range(0, len(ctx) - 1, prefill_chunk):
        seg = ctx[i:min(i + prefill_chunk, len(ctx) - 1)]
        replay.extend(runner.feed_many(seg).tolist())
        st["fed_rows"] += len(seg)
    last = ctx[-1]
    emitted: List[int] = []
    n_em = 0
    S = chunk
    stops = set(stop_local)
    emittable = set(int(t) for t in runner.net.out_ids)
    next_prune = runner.n + prune_every
    while n_em < max_tokens:
        base = runner.n
        want = min(S - 1, max_tokens - n_em - 1)
        d = list(drafter(emitted_base + n_em, max(0, want))) if want > 0 else []
        # never verify past a stop token (the stream ends there) or past a token the network
        # cannot emit (argmax ranges over out_ids only, so it could never be accepted)
        for i, t in enumerate(d):
            if t not in emittable:
                d = d[:i]
                break
            if t in stops:
                d = d[:i + 1]
                break
        preds = runner.feed_many([last] + d).tolist()
        st["fed_rows"] += 1 + len(d)
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        st["accepted_draft"] += j
        st["rejected_rows"] += len(d) - j
        runner.truncate(base + j + 1)
        st["rounds"] += 1
        S = min(2 * S, chunk) if j == len(d) else max(min_chunk, min(S, 2 * j + 2) // 2)
        stop = False
        took = []
        for t in new:
            took.append(t)
            n_em += 1
            if t in stops or n_em >= max_tokens:
                stop = True
                break
        if on_tokens is None:
            emitted.extend(took)
        else:
            on_tokens(took)
            emitted = took[-1:]
        if stop:
            break
        last = new[-1]
        if runner.n >= next_prune:
            runner.prune()
            next_prune = runner.n + prune_every
    # rows fed = context + emitted[:-1] (the last emitted token is never an input)
    runner.truncate(len(ctx) + n_em - 1)
    st["emitted"] = n_em
    # replay[i] = argmax at context row i (prediction for row i+1); the last context row's
    # prediction is emitted[0]
    return emitted, replay
