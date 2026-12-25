"""GPU teacher-forced frame evaluator, v2: lane-major residual and sparse (gathered) weights.
*[draft — AI-written, pending review]*  (docs/DOOM_REAL_VERIFY.md)

Same semantics and candidate lookup as gpu_frames.GpuFrameRunner (whose caches it reuses).
Differences, all evaluation-order only:
  * the residual is stored lane-major, X[lane, row], so a weight's input lane is one contiguous
    row of X;
  * every weight matrix is applied through its non-zero entries only (3,202 non-zeros against
    159,912 dense entries in the gathered matrices of the Doom fp64 build): output j =
    sum over its non-zeros w_jp * X[lane_jp] (padded with exact zero weights);
  * K and V are formed only for a head's support rows (flag lane computed for every row first),
    Q only for its query rows.
The summation order of a dot product therefore differs from numpy's.  On every sublayer whose
cells have dyadic weights and proven integer/dyadic bounds that is exact in any order
(MINPARAM_35BYTE_FRAMES.md §3, check_alu.py); the two fp64 sublayers that are not (the log-sink
reciprocal's PWL-ln and sink cells, lanes LOGK_*, RECIP, QY) are covered for any order by
fdoom-fp64-recip-bound (check_recip.py: gamma_n bounds, any order) and the +-1 corrector.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .batch import BatchRunner
from .batch_u import _share_key
from .gpu_frames import Cache, _hash_cols, keyspace


_EXT = None

# the host compiler nvcc is told to use (-ccbin).  RV_HOSTCXX overrides it (gcc 16 headers are not accepted by nvcc 13.2 here, hence
# 15); the default is this box's.  load_ext's other machine-specific defaults (CUDA_HOME, TORCH_CUDA_ARCH_LIST, CC) are environment
# overrides as well; docs/TRY_ON_ANOTHER_MACHINE.md lists them.
HOSTCXX = os.environ.get("RV_HOSTCXX", "g++-15")
EXT_CUDA_FLAGS = ["--fmad=false", "-ccbin", HOSTCXX, "-O3"]
EXT_C_FLAGS = ["-O2"]


def load_ext(stem, src):
    """a CUDA extension built once per (source text, flags, torch/python version), from a
    content-addressed copy of the source: every worktree building the same text shares one build
    directory with the same build.ninja, so torch never rebuilds it because another checkout built a
    same-named extension from another path (round 2: ~97 s of every process start-up, §3.12.3).
    A finished build is imported directly (no ninja / compiler check)."""
    import hashlib
    import importlib.util
    import os
    import sys
    import torch
    os.environ.setdefault("CUDA_HOME", "/opt/cuda")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
    os.environ.setdefault("CXX", HOSTCXX)
    os.environ.setdefault("CC", os.environ.get("RV_HOSTCC", "gcc-15"))
    os.environ.setdefault("MAX_JOBS", "4")
    text = open(src, "rb").read()
    flags = EXT_CUDA_FLAGS
    backend = (torch.version.cuda, sys.version_info[:2], os.environ["TORCH_CUDA_ARCH_LIST"])
    if torch.version.hip:
        from .rocm_build import hip_source
        flags = ["-ffp-contract=off", "-fno-fast-math", "-O3"] + EXT_CUDA_FLAGS[4:]
        text = hip_source(text)
        arch = os.getenv("PYTORCH_ROCM_ARCH") or torch.cuda.get_device_properties(0).gcnArchName
        backend = ("hip", torch.version.hip, sys.version_info[:2], arch)
    key = repr((flags, EXT_C_FLAGS, torch.__version__, *backend)).encode()
    tag = hashlib.sha256(text + b"\0" + key).hexdigest()[:12]
    name = f"{stem}_{tag}"
    root = os.path.join(os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca")), name)
    so = os.path.join(root, name + ".so")
    if os.path.exists(so):
        spec = importlib.util.spec_from_file_location(name, so)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    os.makedirs(root, exist_ok=True)
    csrc = os.path.join(root, os.path.basename(src))
    if not os.path.exists(csrc):
        tmp = csrc + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(text)
        os.replace(tmp, csrc)
    from torch.utils.cpp_extension import load
    from contextlib import nullcontext
    context = nullcontext()
    if torch.version.hip:
        from .rocm_build import native_launches
        context = native_launches()
    with context:
        return load(name=name, sources=[csrc], build_directory=root,
                    extra_cuda_cflags=flags, extra_cflags=EXT_C_FLAGS)


def ext():
    """the fused CUDA kernels (cuda/splin.cu), compiled once; RV_NO_EXT=1 keeps the torch path"""
    global _EXT
    import os
    if os.environ.get("RV_NO_EXT") == "1":
        return None
    if _EXT is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT = load_ext("rv_splin", os.path.join(here, "cuda", "splin.cu"))
    return _EXT


class SpLin:
    """y[j, :] = b[j] + sum_p w[j, p] * X[lane[j, p], cols]  (X lane-major)"""

    def __init__(self, WT, inl, dev, bias=None):
        dt = np.asarray(WT).dtype
        WT = np.asarray(WT)
        inl = np.asarray(inl, np.int64)
        out = WT.shape[1]
        cols = [np.nonzero(WT[:, j])[0] for j in range(out)]
        P = max([len(c) for c in cols] + [1])
        lane = np.zeros((out, P), np.int64)
        w = np.zeros((out, P), dt)
        for j, c in enumerate(cols):
            lane[j, :len(c)] = inl[c]
            w[j, :len(c)] = WT[c, j]
        self.P = P
        self.out = out
        self.lane = torch.as_tensor(lane, device=dev)
        self.w = torch.as_tensor(w, device=dev)
        self.b = None if bias is None else torch.as_tensor(np.asarray(bias, dt), device=dev)
        self.nnz = int(sum(len(c) for c in cols))

    def __call__(self, X, cols=None):
        """X: (D, N) lane-major; cols: optional row subset (index tensor)"""
        e = ext()
        if e is not None:
            return e.splin(X, self.lane, self.w, self.b, cols)
        acc = None
        for p in range(self.P):
            if cols is None:
                g = X[self.lane[:, p]]              # (out, N)
            else:
                g = X[self.lane[:, p].unsqueeze(1), cols.unsqueeze(0)]   # only the needed elements
            t = g * self.w[:, p].unsqueeze(1)
            acc = t if acc is None else acc + t
        if self.b is not None:
            acc = acc + self.b.unsqueeze(1)
        return acc


class SpOut:
    """X[outl] += Wout^T h  for h (H, n) lane-major, restricted to row subset cols"""

    def __init__(self, WoutT, outl, dev):
        # WoutT: (H, len(outl)); as a SpLin over the unit index
        self.lin = SpLin(WoutT, np.arange(np.asarray(WoutT).shape[0]), dev)
        self.outl = torch.as_tensor(np.asarray(outl, np.int64), device=dev)


class GpuFrameRunner2:
    def __init__(self, net, dev="cuda:1", step_lane="ROLE_END_0", evict=True, check=True, block=1 << 16):
        self.net = net
        self.dev = torch.device(dev)
        self.check = check
        self.block = block
        cpu = BatchRunner(net, step_lane=step_lane)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=self.dev)
        self.step_idx = cpu.step_idx
        self.C = float(net.spec.round_c)
        self.ET = T(net.E.T.copy())                  # (D, vocab)
        self.D = net.D
        self.pos_lane = net.pos
        self.pos_mod = net.pos_mod
        self.L = []
        self.caches = []
        groups = {}
        nnz = 0
        for li, (kind, layer) in enumerate(net.layers):
            G = cpu.L[li]
            if kind == "attn":
                if G is None:
                    self.L.append(None)
                    self.caches.append(None)
                    continue
                heads, lc = [], []
                for hi, hd in enumerate(layer["heads"]):
                    h = hd["h"]
                    key = _share_key(layer, hd, h) if h.role == "memory" else None
                    if key is not None and key in groups:
                        c = groups[key]
                    else:
                        c = Cache(h, hd["K"].shape[0], hd["V"].shape[0], self.dev, evict,
                                  dtype=torch.float64 if net.spec.dtype == np.float64 else torch.float32)
                        c.owner = (li, hi)
                        if key is not None:
                            groups[key] = c
                    lc.append(c)
                    hg = G["heads"][hi]
                    ks, vs, qs = hd["ks"], hd["vs"], hd["qs"]
                    KT = G["KcT"][:, ks]
                    Kl = SpLin(KT, G["inl"], self.dev, layer["kb"][ks])
                    Fl = SpLin(KT[:, [h.flag_dim]], G["inl"], self.dev, layer["kb"][ks][[h.flag_dim]])
                    Vl = SpLin(G["VcT"][:, vs], G["inl"], self.dev)
                    Ql = SpLin(G["QcT"][:, qs], G["inl"], self.dev, layer["qb"][qs])
                    Ol = SpLin(hg["OcT"], np.arange(hg["OcT"].shape[0]), self.dev)
                    nnz += Kl.nnz + Vl.nnz + Ql.nnz + Ol.nnz
                    qconst = None
                    if not h.step and not np.any(G["QcT"][:, qs] != 0):
                        qconst = torch.as_tensor(np.asarray(layer["qb"][qs]), device=self.dev)
                    heads.append(dict(h=h, K=Kl, F=Fl, V=Vl, Q=Ql, O=Ol, outl=T(hg["outl"]), qconst=qconst,
                                      rho=float(hd["rho"]), cam_q=list(h.cam_qdims),
                                      qscale=float(h.cam_qscale), step=h.step, cache=c,
                                      own=(c.owner == (li, hi))))
                self.caches.append(lc)
                self.L.append(dict(kind="attn", heads=heads))
            else:
                self.caches.append(None)

                def part(Gp, Lp, x32=False):
                    nonlocal nnz
                    d = {}
                    for which in ("all", "ns"):
                        g = Gp[which]
                        if g is None:
                            d[which] = None
                            continue
                        P = Lp[which]
                        # fp32 part: its input lanes are gathered and cast once (X32 = X[inl]),
                        # so its weights index X32 rows
                        inl = np.arange(len(g["inl"])) if x32 else g["inl"]
                        Win = SpLin(g["WinT"], inl, self.dev, P["b"])
                        Wg = SpLin(g["WgT"], inl, self.dev, P["bg"]) if g["WgT"] is not None else None
                        Wo = SpLin(g["WoutT"], np.arange(g["WoutT"].shape[0]), self.dev)
                        nnz += Win.nnz + (Wg.nnz if Wg else 0) + Wo.nnz
                        sinks = []
                        for (i, Ks, kbs) in P["sinks"]:
                            assert not x32, "sink cell in the fp32 part"
                            lanes = np.nonzero(np.any(Ks != 0, axis=0))[0]
                            sinks.append((i, SpLin(Ks[:, lanes].T, lanes, self.dev, kbs)))
                        d[which] = dict(Win=Win, Wg=Wg, Wo=Wo, outl=T(g["outl"]), H=P["H"],
                                        relu=T(P["relu"]), sw=T(P["sw"]), rnd=T(P["rnd"]), lin=T(P["lin"]),
                                        sinks=sinks, inl=T(g["inl"]) if x32 else None)
                    return d
                if G.get("plan"):           # mixed-precision plan (core.Compiled(plan=...))
                    self.L.append(dict(kind="ffn", parts=[
                        (part(G["p64"], layer["p64"]), self.C, None),
                        (part(G["p32"], layer["p32"], x32=True), float(net.C32), torch.float32)]))
                else:
                    self.L.append(dict(kind="ffn", parts=[(part(G, layer), self.C, None)]))
        self.U = SpLin(cpu.UT, cpu.Ul, self.dev, net.ub)
        self.out_ids = T(net.out_ids)
        self.nnz = nnz
        from .evict import underflow
        self.Uflow = underflow(net.spec.dtype)
        self._smax = {}
        self.stats = {}
        self.export = None
        self.imp = None
        self.next_pos = 0
        self.n = 0
        self.prof = None

    load_cpu_runner = None  # set below (shared with GpuFrameRunner)

    def reset(self):
        """empty every cache; positions from 0 (a fresh context, same weights)"""
        seen = set()
        for lc in self.caches:
            for c in lc or ():
                if id(c) in seen:
                    continue
                seen.add(id(c))
                c.pos, c.K, c.V, c.hk = c.pos[:0], c.K[:0], c.V[:0], c.hk[:0]
                c._grp = None
        self._smax = {}
        self.next_pos = 0
        self.n = 0

    def cache_rows(self):
        seen, n = set(), 0
        for lc in self.caches:
            for c in lc or ():
                if id(c) not in seen:
                    seen.add(id(c))
                    n += c.n
        return n

    def _tick(self, name, t0):
        if self.prof is not None:
            torch.cuda.synchronize(self.dev)
            t = time.time()
            self.prof[name] = self.prof.get(name, 0.0) + t - t0
            return t
        return t0

    @torch.no_grad()
    def feed_chunk(self, toks, positions=None, commit=True, record=False):
        dev = self.dev
        toks = torch.as_tensor(np.asarray(toks, np.int64), device=dev)
        N = toks.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        t0 = time.time()
        X = self._embed(toks, pos)                      # (D, N)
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
        preds = torch.empty(N, dtype=torch.int64, device=dev)
        for a in range(0, N, self.block):
            cols = torch.arange(a, min(N, a + self.block), device=dev)
            lg = self.U(X, cols)                        # (n_out, b)
            preds[a:a + cols.shape[0]] = self.out_ids[torch.argmax(lg, dim=0)]
        t0 = self._tick("unembed", t0)
        self._pend_n = (N, positions is None)
        if commit:
            self.commit_pending()
        t0 = self._tick("evict", t0)
        if record:
            self.last_X = X
        return preds

    def _embed(self, toks, pos):
        X = self.ET[:, toks].contiguous()               # (D, N)
        if self.pos_lane is not None:
            pl = pos % self.pos_mod if self.pos_mod else pos
            X[self.pos_lane] += pl.to(X.dtype)
        return X

    group_flag = True
    far_skip = True

    def _far(self, c, hd, pos):
        if c.n == 0:
            return True
        key = (id(c), c.n, int(c.pos[-1]) if c.n else -1)
        smax = self._smax.get(key)
        if smax is None:
            smax = float((c.K @ hd["qconst"]).max().item())
            self._smax[key] = smax
        dmin = int(pos.min().item()) - int(c.pos.max().item())
        if hd["h"].dcap:
            dmin = min(dmin, int(hd["h"].dcap))
        lmax = smax - hd["rho"] * float(dmin)
        return lmax < -(self.Uflow + 1e-6 * (abs(smax) + hd["rho"] * abs(float(dmin)) + 1.0))

    def commit_pending(self):
        """merge the last chunk's support rows into the caches (with eviction)"""
        for cid, (c, cp, cK, cV) in self._pend.items():
            c.evict_merge(cp, cK, cV)
        N, adv = self._pend_n
        if adv:
            self.next_pos += N
        self.n += N
        self._pend = {}

    def _attn(self, L, X, pos, pend):
        stepm = None
        adds = []
        todo = {}
        tp = time.time()
        for hd in L["heads"]:
            c = hd["cache"]
            role = hd["h"].role
            if hd["own"]:
                fl, sup = self._support(hd, X)
                if self.check and sup.numel() and not bool((fl[sup] == 1).all()):
                    raise AssertionError(f"{hd['h'].name}: support flag != 1")
                ps = pos[sup]
                ks = hd["K"](X, sup).T.contiguous()         # (n_sup, dk)
                vs = hd["V"](X, sup).T.contiguous()
                if self.export is not None:                 # multi-GPU: later rows' devices need these
                    self.export(self._li, c.owner, (ps, ks, vs))
                if self.imp is not None:                    # multi-GPU: earlier rows' support entries first
                    ap, aK, aV = self.imp(self._li, c.owner)
                    ps, ks, vs = torch.cat([ap, ps]), torch.cat([aK, ks]), torch.cat([aV, vs])
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
                tp = self._tick(f"attn.kv.{role}", tp)
            else:
                ps, ks, vs = c._chunk                       # shared cache (bit-identical projections)
                if self.check and self.imp is None:
                    fl = hd["F"](X)[0]
                    sup = torch.nonzero(fl != 0).squeeze(1)
                    if not (torch.equal(pos[sup], ps) and torch.equal(hd["K"](X, sup).T, ks)
                            and torch.equal(hd["V"](X, sup).T, vs)):
                        raise AssertionError(f"{hd['h'].name}: shared cache entry differs")
            if c.n == 0 and ps.numel() == 0:
                continue
            if self.far_skip and hd["qconst"] is not None and ps.numel() == 0:
                # Recency head with a constant query: logit = K.q - rho*d.  If even the best
                # candidate (largest K.q, nearest support row) is below -U, every weight is exactly
                # 0 (exp underflows; softmax1's m >= 0) and the head adds exactly 0 to every row.
                if self._far(c, hd, pos):
                    self.stats["far_skips"] = self.stats.get("far_skips", 0) + 1
                    continue
            if hd["step"]:
                if stepm is None:
                    stepm = torch.nonzero(X[self.step_idx] != 0).squeeze(1)
                qi = stepm
                if qi.numel() == 0:
                    continue
                q = hd["Q"](X, qi).T                         # (nq, dq)
                r = pos[qi]
            else:
                qi = None
                q = hd["Q"](X).T
                r = pos
            tp = self._tick(f"attn.q.{role}", tp)
            if not c.cam and hd["own"] and self.group_flag:
                # flag heads of this layer with the same shape are looked up together (below)
                gk = (c.K.shape[1], c.V.shape[1], hd["rho"], c.window, c.dcap, hd["step"])
                todo.setdefault(gk, []).append((c, hd, q, r, ps, ks, vs, qi))
                continue
            out, ok = self._lookup(c, hd, q, r, ps, ks, vs)
            tp = self._tick(f"attn.lookup.{role}", tp)
            if out is None:
                continue
            rows = (qi if qi is not None else torch.arange(X.shape[1], device=X.device))[ok]
            adds.append((rows, hd, out))
        for gk, specs in todo.items():
            for (hd, rows, out) in self._lookup_multi(specs, X.shape[1]):
                adds.append((rows, hd, out))
            tp = self._tick(f"attn.lookup.{specs[0][1]['h'].role}(grouped)", tp)
        for rows, hd, out in adds:
            contrib = hd["O"](out.T.contiguous())            # (len(outl), n)
            e = ext()
            if e is not None:
                e.addto(X, hd["outl"], None if rows.shape[0] == X.shape[1] else rows, contrib.contiguous())
            elif rows.shape[0] == X.shape[1]:
                X[hd["outl"]] += contrib
            else:
                X.index_put_((hd["outl"].unsqueeze(1), rows.unsqueeze(0)), contrib, accumulate=True)
        self._tick("attn.out", tp)

    def _support(self, hd, X):
        """a head's key-flag lane on every row and its support rows (flag != 0)"""
        fl = hd["F"](X)[0]
        return fl, torch.nonzero(fl != 0).squeeze(1)

    def _lookup_multi(self, specs, N):
        """several flag heads of one layer with identical shape, rho, window, cap and scope: one
        concatenated entry array keyed (head j, position), one searchsorted for every query of
        every head; the same arithmetic as _lookup per (head, query)."""
        dev = self.dev
        sp, sK, sV, sg, qs, rs, qg, qrows = [], [], [], [], [], [], [], []
        for j, (c, hd, q, r, ps, ks, vs, qi) in enumerate(specs):
            pj = torch.cat([c.pos, ps]); Kj = torch.cat([c.K, ks]); Vj = torch.cat([c.V, vs])
            sp.append(pj); sK.append(Kj); sV.append(Vj)
            sg.append(torch.full((pj.shape[0],), j, dtype=torch.int64, device=dev))
            qs.append(q); rs.append(r)
            qg.append(torch.full((r.shape[0],), j, dtype=torch.int64, device=dev))
            qrows.append(qi if qi is not None else torch.arange(N, device=dev))
        spos = torch.cat(sp); sK = torch.cat(sK); sV = torch.cat(sV); gid = torch.cat(sg)
        q = torch.cat(qs); r = torch.cat(rs); gq = torch.cat(qg); qrow = torch.cat(qrows)
        if self.check:
            # each head's entries are in position order (base positions precede chunk positions)
            same = gid[1:] == gid[:-1]
            if not bool((spos[1:][same] >= spos[:-1][same]).all()):
                raise AssertionError("group entries not position-sorted")
        c0, hd0 = specs[0][0], specs[0][1]
        base, sh = keyspace(spos, r, len(specs), c0.window)
        comp = (gid << sh) + (spos - base)
        last = torch.searchsorted(comp, (gq << sh) + (r - base), right=True) - 1
        lc = last.clamp(min=0)
        ok = (last >= 0) & (gid[lc] == gq)
        if not bool(ok.any()):
            return []
        last = lc[ok]; q = q[ok]; r = r[ok]; gq_ok = gq[ok]; qrow = qrow[ok]
        if c0.window is not None:
            lo = torch.searchsorted(comp, (gid[last] << sh) + (spos[last] - c0.window - base))
            W = int((last - lo).max().item()) + 1
        else:
            W = 1
        offs = torch.arange(W - 1, -1, -1, device=dev)
        idx = last.unsqueeze(1) - offs.unsqueeze(0)
        idc = idx.clamp(min=0)
        valid = (idx >= 0) & (gid[idc] == gid[last].unsqueeze(1))
        if c0.window is not None:
            valid &= spos[idc] >= (spos[last] - c0.window).unsqueeze(1)
        d = r.unsqueeze(1) - spos[idc]
        if c0.dcap:
            d = torch.clamp(d, max=c0.dcap)
        logits = torch.einsum("nwd,nd->nw", sK[idc], q) - hd0["rho"] * d.to(q.dtype)
        logits = torch.where(valid, logits, torch.full_like(logits, float("-inf")))
        m = torch.clamp(logits.max(dim=1).values, min=0.0)
        e = torch.exp(logits - m.unsqueeze(1))
        den = torch.exp(-m) + e.sum(dim=1)
        out = torch.einsum("nw,nwd->nd", e / den.unsqueeze(1), sV[idc])
        res = []
        for j, spec in enumerate(specs):
            sel = torch.nonzero(gq_ok == j).squeeze(1)
            if sel.numel():
                res.append((spec[1], qrow[sel], out[sel]))
        return res

    def _ffn(self, L, X):
        tq = time.time()
        stepm = X[self.step_idx] != 0
        sel = (("all", torch.nonzero(stepm).squeeze(1)), ("ns", torch.nonzero(~stepm).squeeze(1)))
        tq = self._tick("ffn.select", tq)
        upd = []
        for d, C, cast in L["parts"]:
            for which, rows in sel:
                g = d[which]
                if g is None or rows.numel() == 0:
                    continue
                tq = self._tick(f"ffn.{which}", tq) if self.prof is not None else tq
                allrows = rows.shape[0] == X.shape[1]
                cols = None if allrows else rows
                if cast is not None:
                    # mixed-precision plan, fp32 part: the cells' input lanes cast to float32,
                    # evaluated in float32, float32 output cast back and added to the residual
                    Xp = (X[g["inl"]] if allrows else X[g["inl"].unsqueeze(1), rows.unsqueeze(0)]).to(cast)
                    Xp = Xp.contiguous()
                    pcols = None
                else:
                    Xp, pcols = X, cols
                pre = g["Win"](Xp, pcols)                    # (H, n)
                h = torch.zeros_like(pre)
                if g["relu"].numel():
                    h[g["relu"]] = torch.clamp(pre[g["relu"]], min=0.0)
                if g["lin"].numel():
                    h[g["lin"]] = pre[g["lin"]]
                if g["rnd"].numel():
                    h[g["rnd"]] = (pre[g["rnd"]] + C) - C
                if g["sw"].numel():
                    gg = g["Wg"](Xp, pcols)
                    h[g["sw"]] = (gg / (1.0 + torch.exp(-gg))) * pre[g["sw"]]
                for (i, Ks) in g["sinks"]:
                    lg = Ks(Xp, pcols)                       # (nkeys, n)
                    m = torch.clamp(lg.max(dim=0).values, min=0.0)
                    h[i] = torch.exp(-m) / (torch.exp(-m) + torch.exp(lg - m.unsqueeze(0)).sum(dim=0))
                out = g["Wo"](h)
                if cast is not None:
                    out = out.to(X.dtype)
                upd.append((rows, allrows, g["outl"], out))
                tq = self._tick(f"ffn.{which}", tq)
        for rows, allrows, outl, d in upd:
            e = ext()
            if e is not None:
                e.addto(X, outl, None if allrows else rows, d.contiguous())
            elif allrows:
                X[outl] += d
            else:
                X.index_put_((outl.unsqueeze(1), rows.unsqueeze(0)), d, accumulate=True)
        self._tick("ffn.add", tq)


def _install():
    from .gpu_frames import GpuFrameRunner
    GpuFrameRunner2.load_cpu_runner = GpuFrameRunner.load_cpu_runner
    GpuFrameRunner2._lookup = GpuFrameRunner._lookup
    GpuFrameRunner2._groups = GpuFrameRunner._groups
    GpuFrameRunner2._keys = GpuFrameRunner._keys


_install()


def _xdev(x, dev):
    """device-to-device copy through host memory: on this box the direct peer copy between the two
    A5000s returns zeros (torch reports peer access available; measured 2026-12-17)"""
    return x.cpu().to(dev)


class TwoGpuRunner:
    """One causal chunk split in two halves: rows [0, N/2) on GPU a, [N/2, N) on GPU b, in lock step
    per attention layer.  Rows on b attend to a's support rows: at every attention sublayer a
    exports each cache's chunk support entries (positions, K, V), b prepends them to its own.
    Both GPUs keep identical caches (each merges every accepted support row of the chunk).
    *[draft -- AI-written, pending review]*"""

    def __init__(self, net, devs=("cuda:0", "cuda:1"), **kw):
        import threading, queue
        self.A = GpuFrameRunner2(net, dev=devs[0], **kw)
        self.B = GpuFrameRunner2(net, dev=devs[1], **kw)
        self.q = {}
        self.lock = threading.Lock()
        self.threading = threading
        self.queue = queue

    def _chan(self, key):
        with self.lock:
            if key not in self.q:
                self.q[key] = self.queue.Queue()
            return self.q[key]

    def load_cpu_runner(self, R):
        self.A.load_cpu_runner(R)
        self.B.load_cpu_runner(R)

    def cache_rows(self):
        return self.A.cache_rows()

    @property
    def next_pos(self):
        return self.A.next_pos

    @torch.no_grad()
    def feed_chunk(self, toks, commit=True):
        toks = np.asarray(toks, np.int64)
        N = len(toks)
        h = N // 2
        base = self.A.next_pos
        pa = np.arange(base, base + h)
        pb = np.arange(base + h, base + N)
        self.q = {}
        devb = self.B.dev
        deva = self.A.dev
        # a -> b during the pass; b -> a for the merge at the end
        def export_ab(li, own, t):
            torch.cuda.synchronize(deva)            # the source tensors are complete
            self._chan(("ab", li, own)).put(tuple(_xdev(x, devb) for x in t))
        self.A.export = export_ab
        self.A.imp = None
        self.B.imp = lambda li, own: self._chan(("ab", li, own)).get(timeout=300)   # (a failure on a: no deadlock)
        btail = {}
        self.B.export = lambda li, own, t: btail.__setitem__((li, own), t)
        out = {}

        def run(R, tk, pos, key):
            try:
                torch.cuda.set_device(R.dev)
                out[key] = R.feed_chunk(tk, positions=pos, commit=False)
                torch.cuda.synchronize(R.dev)
            except Exception as e:          # pragma: no cover
                out[key] = e
                raise
        ta = self.threading.Thread(target=run, args=(self.A, toks[:h], pa, "a"))
        tb = self.threading.Thread(target=run, args=(self.B, toks[h:], pb, "b"))
        ta.start(); tb.start(); ta.join(); tb.join()
        for k in ("a", "b"):
            if isinstance(out[k], Exception):
                raise out[k]
        if commit:
            # b's pend holds (a ++ b) entries; a needs b's own entries appended
            for R, other in ((self.A, None), (self.B, None)):
                pass
            self._merge(self.B, None)
            self._merge(self.A, {k: tuple(_xdev(x, deva) for x in v) for k, v in btail.items()})
            for R in (self.A, self.B):
                R.next_pos = base + N
                R.n += N
        return torch.cat([out["a"].cpu(), out["b"].cpu()])

    def _merge(self, R, extra):
        for cid, (c, cp, cK, cV) in R._pend.items():
            if extra is not None:
                for (li, own), (bp, bK, bV) in extra.items():
                    if own == c.owner:
                        cp, cK, cV = torch.cat([cp, bp]), torch.cat([cK, bK]), torch.cat([cV, bV])
            c.evict_merge(cp, cK, cV)
