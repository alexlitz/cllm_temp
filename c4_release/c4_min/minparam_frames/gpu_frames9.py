"""GPU teacher-forced frame evaluator, v9 (round 7, opt-in `--ev v9`).  *[draft -- AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.20)

v8 (role-specialised rows, gpu_frames8) with the dense rows' cache bookkeeping made cheaper.  Every value that
reaches the residual, every cache entry and every prediction is v8's (= v2's) operation on the same operands:

* a head with no support rows in the chunk read its cache's key / value WIDTH through c.K.shape -- for the
  two-level memory cache (lsm.LSMCache) that materialised the whole canonical cache (~2.1M entries: a
  concatenation and two stable sorts) every chunk only to read a shape; v9 reads the width from the base part;
* the memory cache's commit runs lsm.evict_merge_v9 (the run ends / starts by a segmented max / min instead of
  flip + cummin / cummax: the same integers).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames8 import V8Runner

gen9_GENERIC = 255
_EXT9 = None


def ext9():
    global _EXT9
    if _EXT9 is None:
        from . import gpu_frames2 as G2
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT9 = G2.load_ext("rv_ns9", os.path.join(here, "cuda", "ns9.cu"))
    return _EXT9


def _widths(c):
    from .lsm import LSMCache
    if getattr(c, "_ht", None) is not None and c.__dict__.get("_mode") == "ht":     # (v12's store: no sync of its parts)
        return int(c._ht["dk"]), int(c._ht["dv"])
    if isinstance(c, LSMCache):
        return int(c.B.K.shape[1]), int(c.B.V.shape[1])
    return int(c.K.shape[1]), int(c.V.shape[1])


_SC = {}


def step_classes(spec, plan):
    """check_steps' opcode-family classes for this build (the same analysis as the proof; memoised per build)"""
    key = (spec.fingerprint(), plan is not None)
    got = _SC.get(key)
    if got is not None:
        return got
    from .proofs import check_premise_h as PH
    from .proofs import check_roles as CR
    from .proofs import check_steps as CS
    skip, _ = PH.skip_fn(spec)
    fails = []
    hb, _, _ = CR.head_bounds(spec, plan, skip, fails)
    toks = CR.token_sets(spec)[("END", 0)]
    ol = CS.opc_lanes(spec)
    F = CS.fetch_sublayer(spec, ol)
    per, snaps = {}, {}
    for o in ol:
        r, sn = CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails)
        per[o], snaps[o] = r, sn
    forced = CS.forced_sublayers(spec, plan, F)
    cm = [CS.class_mask(spec, F, c, per, forced) for c in CS.family_classes(ol)]
    bad = [b for m in cm for b in CS.verify_class(spec, plan, F, m, per, snaps, forced)]
    assert not fails and not bad, (fails[:2], bad[:2])
    for k, m in enumerate(cm):
        m["id"] = k
    got = _SC[key] = (cm, F, forced)
    return got


class V9Runner(V8Runner):
    _opc = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._mark_lsm()
        if os.environ.get("NS9_OPC", "1") == "1":
            self._build_opc()

    # ------------------------------------------------------------------ opcode-class step runs (gen9)
    def _build_opc(self):
        from . import gen9
        spec = self.net.spec
        plan = getattr(self.net, "plan", None)
        cm, F, forced = step_classes(spec, plan)
        # every step FFN sublayer after F is a generated step run or a forced (generic, every cell) sublayer
        for li, L in enumerate(self.L):
            if L is None or L["kind"] != "ffn" or li <= F:
                continue
            has_step = any(p[0]["all"] is not None and any(not isinstance(u, gen9.Head) and u.step for u in spec.sub[li])
                           for p in L["parts"])
            if has_step and not ((li in self._sfused) ^ (li in forced)):
                self.stats.update(opc_classes=0, opc_off=f"sublayer {li}")
                return
        ctl = os.environ.get("NS9_CTL_DROPCELL")
        if ctl:                      # (negative control) one computed cell removed from the CTRL class's kernels
            import copy
            cm = copy.deepcopy(cm)
            cm[[m["name"] for m in cm].index("CTRL")]["computed"].remove(ctl)
        mod, table = gen9.build(self, cm, F)
        self._opc = (mod, table, cm, F)
        self._opc_rows_n = {}
        self.stats.update(opc_classes=len(cm))

    def regen(self):
        super().regen()
        if self._opc is not None:
            self._build_opc()

    def _feed_dense(self, toks, pos, record):
        self._dtok = toks
        self._opcm = None
        self.last_opc = None
        try:
            out = V8Runner._feed_dense(self, toks, pos, record)
            if record:                       # per dense row: its opcode class (255: every cell / not a step row)
                oc = torch.full((int(toks.shape[0]),), gen9_GENERIC, dtype=torch.uint8, device=self.dev)
                if self.last_opc is not None:
                    st, cls = self.last_opc
                    oc[st] = cls
                self.last_dense_opc = oc
            return out
        finally:
            self._dtok = None

    def _opc_rows(self, st):
        """per class (id, ordinals of its step rows) -- the run-time class check on the network's own lanes"""
        if self._opcm is None:
            from .gpu_frames8 import ext8
            mod = self._opc[0]
            n = int(st.shape[0])
            cls = torch.empty(n, dtype=torch.uint8, device=self.dev)
            mod.classify(self._xbuf, self.Xs, st, self._dtok, cls)
            order, _, tot, cstart = ext8().partition(cls)
            cnt = tot.tolist()
            offs = cstart.tolist()
            ids = [c["id"] for c in self._opc[2]] + [gen9_GENERIC]
            self._opcm = [(k, order[offs[k]:offs[k + 1]]) for k in ids if cnt[k]]
            for k in ids:
                if cnt[k]:
                    nm = "opc_rows_" + (self._opc[2][k]["name"] if k != gen9_GENERIC else "generic")
                    self.stats[nm] = self.stats.get(nm, 0) + int(cnt[k])
            self.last_opc = (st, cls)
        return self._opcm

    _record_cls = False
    _dtok = None

    def _ffn(self, L, X):
        li = self._lid.get(id(L))
        if (self._opc is None or self._safe or self._dtok is None or li is None or li <= self._opc[3]
                or li not in self._sfused or X is not self._xbuf):
            return V8Runner._ffn(self, L, X)
        if li in self._fused:
            run = self._run_first.get(li)
            if run is not None:
                desc, outl, lis = run
                self._run_ns(li, X, desc)
                if self._xlog is not None:
                    self._xlog.append((outl, None))
        srun = self._srun_first.get(li)
        if srun is None:
            return
        stepm, st, nst = self._step_rows(X)
        if not nst:
            return
        mod, table = self._opc[0], self._opc[1]
        for k, rows in self._opc_rows(st):
            mod.run(table[(li, k)][0], X, self.Xs, st, rows)
        desc, logA = srun
        if logA is not None and self._xlog is not None:
            self._xlog.append((logA, st))

    def _mark_lsm(self):
        from .lsm import LSMCache
        for lc in self.caches:
            for c in lc or ():
                if isinstance(c, LSMCache):
                    c._v9 = os.environ.get("NS9_LSM", "1") == "1"
                    c._v9c = os.environ.get("NS9_COMMIT", "1") == "1"

    def _attn6m(self, L, X, pos, pend):
        """gpu_frames6.V6Runner._attn, fast path, with _merge_own on every own head's chunk entries"""
        from .lsm import LSMCache
        from .gpu_frames6 import ext6
        from .gpu_frames5 import ext3_gather
        heads = L["heads"]
        sf = self._stackF4.get(id(L))
        sups = {}
        N = X.shape[1]
        if sf is not None and N:
            stk, hs = sf
            m, cntd = ext6().flag_mask(X, stk.lane, stk.w, stk.b)
            cnt = cntd.tolist()
            nzr = torch.nonzero_static(m, size=int(sum(cnt)))[:, 1]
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
            inj = (self._inj8 or {}).get(id(hd))
            if inj is not None and inj[0] == "replace":
                own[hd["cache"].owner] = inj[1]
                continue
            got = sups.get(id(hd))
            if got is None:
                if N:
                    f = hd["F4"](X)[0]
                    got = (f, torch.nonzero(f != 0).squeeze(1))
                else:
                    got = (None, torch.zeros(0, dtype=torch.int64, device=self.dev))
            f, sup = got
            if self._mtab is not None and not hd["cache"].cam and sup.numel():
                bad = ((sup >= self._mready) & (sup < self._mskip)).any().to(torch.int32)
                self._mviol.copy_(torch.maximum(self._mviol, bad.reshape(1)))
            if self.check and sup.numel() and f is not None and not bool((f[sup] == 1).all()):
                raise AssertionError(f"{hd['h'].name}: support flag != 1")
            if sup.numel():
                e = (pos[sup], hd["K4"](X, sup).T.contiguous(), hd["V4"](X, sup).T.contiguous())
            else:
                c = hd["cache"]
                kw, vw = _widths(c)            # (v9: the widths without materialising a two-level cache)
                e = (pos[:0], torch.zeros((0, kw), dtype=X.dtype, device=self.dev),
                     torch.zeros((0, vw), dtype=X.dtype, device=self.dev))
            own[hd["cache"].owner] = self._merge_own(hd, e)
        adds, todo, fused = [], {}, {}
        for hd in heads:
            c = hd["cache"]
            if hd["own"]:
                ps, ks, vs = own[c.owner]
                pend[id(c)] = (c, ps, ks, vs)
                c._chunk = (ps, ks, vs)
            else:
                ps, ks, vs = c._chunk
            if N == 0:
                continue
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
