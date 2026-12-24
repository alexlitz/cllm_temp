"""GPU teacher-forced frame evaluator, v10 (round 8, opt-in `--ev v10`).  *[draft -- AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.22)

v9 with the step rows (the dense rows of a plain chunk) evaluated by gen10's four generated kernels instead of v7's
per-sublayer torch pipeline.  Per chunk (positions None, i.e. not a chunk with merged request rows -- those go to v9):

  v8 prologue   pre-pass (marker entries of every row), front (role classes of every row), partition;
  boundary 0/4/6 v8's own boundary bookkeeping (the classes' entries merged per head; c._chunk, pend) driven through
                 V8Runner._attn with an EMPTY dense chunk (no column: no flag maps, no lookups), then the lookup
                 descriptors of the heads the step rows need (cache + merged chunk entries, entry_dot);
  K1            step rows, sublayers 0..F; class id per step row; ns8.partition -> class-sorted order;
  K2            sublayers F+1..Bm-1; the step rows' BYTEF entries (sublayer 8);
  boundary 8    the step rows' entries injected where v7's dense entries were (_merge_own), v8's segments run;
  boundary 20/22 the memory store entries of the byte rows (v8's segment), merged; the chunk part of the two-level
                 memory cache sorted once (sort_new -> lsm.Part), as v5's _lookup_lsm does (and kept for the commit);
  K3            sublayers Bm..Be-1 (memory lookups); the step rows' emission entries;
  boundary 218/220 the emission entries injected, v8's premise check on them, v8's segments; the HALT gather entries;
  K4            sublayers Be..end, the step rows' unembedding into the chunk's prediction array;
  v8            the remaining byte-row segments.
The commit (v7 / v9) is unchanged: it reads the same pend entries and LSM chunk parts as v9 produces.

Fallbacks: a chunk with merged positions -> v9; any runtime premise (role check, certificates, q lanes, entry flags,
v8's premises) -> the chunk's fail flag -> v7's safe mode for the whole chunk (_feed_chunk6).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .gpu_frames9 import V9Runner

# v10's opcode classes: v9's families (moe.FAMILIES: BIT, CMP, ADDSUB, MUL, DIVMOD) with v9's CTRL family (83% of
# Doom's steps) split -- the frequent control / memory opcodes each their own class, the rest CTRL_O.  A class mask is
# check_steps.class_mask over the class's opcodes (verified by check_steps.verify_class), as for v9's families; a
# smaller class computes fewer cells and its rows look up only the heads with a lane live on the class (an LI step
# reads 8 of the 16 memory heads, a PSH / IMM / LEA step 4).
CTRL_SPLIT = {0: "LEA", 1: "IMM", 8: "LEV", 9: "LI", 10: "LC", 11: "SI", 13: "PSH"}


def classes10(ol):
    from c4_min.minparam_frames import moe as MO
    out = {}
    for l in ol:
        o = int(l.split("_")[1])
        f = MO.family(o)
        if f == "CTRL":
            f = CTRL_SPLIT.get(o, "CTRL_O")
        out.setdefault(f, []).append(l)
    return [dict(name=f, ops=v) for f, v in out.items()]


_SC10 = {}


def step_classes10(spec, plan, split=True, noforce=False):
    """v10's opcode classes for this build: gpu_frames9.step_classes with the CTRL family split (classes10); the
    same per-opcode analysis (check_steps.analyse_op), class masks (class_mask) and independent check (verify_class).
    noforce (evaluator v11+ on fp64 / mixed builds): no sublayer is "forced" -- check_steps.forced_sublayers lists the
    sublayers v9's generator cannot emit (a sink cell, a pack of more than 256 units) and class_mask then computes
    every cell of such a sublayer on every class; gen11 emits every cell kind (sink cells included) at any pack size,
    so each cell follows the general rule (computed iff it is not provably +-0 on the class and writes a live lane; a
    sink cell is never provably 0: check_roles.cell_zero), and verify_class checks the masks with the same empty list"""
    key = (spec.fingerprint(), plan is not None, split, bool(noforce))
    got = _SC10.get(key)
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
    forced = [] if noforce else CS.forced_sublayers(spec, plan, F)
    parts = classes10(ol) if split else CS.family_classes(ol)
    cm = [CS.class_mask(spec, F, c, per, forced) for c in parts]
    bad = [b for m in cm for b in CS.verify_class(spec, plan, F, m, per, snaps, forced)]
    assert not fails and not bad, (fails[:2], bad[:2])
    for k, m in enumerate(cm):
        m["id"] = k
    got = _SC10[key] = (cm, F, forced)
    return got


class V10Runner(V9Runner):
    _p10 = None
    _evs10 = []

    def kernel_ms10(self):
        """(diagnostics, NS10_EVENTS=1) per step kernel: total ms over the recorded chunks"""
        torch.cuda.synchronize(self.dev)
        out = {}
        for k, a, b in self._evs10:
            out[k] = out.get(k, 0.0) + a.elapsed_time(b)
        self._evs10.clear()
        return out

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._v10on = os.environ.get("NS10", "1") == "1" and self._opc is not None and self._v8on
        self._mods10 = {}
        if self._v10on:
            from .gen10 import Plan10, unsupported
            why = unsupported(self)
            if why:                         # (fp64: a sink cell in a step sublayer; mixed: two-precision parts) -> v9
                self._v10on = False
                self.stats.update(v10=False, v10_off=why)
                return
            self._cls10 = step_classes10(self.net.spec, getattr(self.net, "plan", None),
                                         split=os.environ.get("NS10_SPLIT", "1") == "1")[0]
            self._p10 = Plan10(self)
            self._P8.window = os.environ.get("NS10_WINDOW", "1") == "1"
            self.stats.update(v10=True, v10_classes=len(self._cls10))

    def regen(self):
        super().regen()
        if self._p10 is not None:
            from .gen10 import Plan10
            self._p10 = Plan10(self)
            self._P8.window = os.environ.get("NS10_WINDOW", "1") == "1"
            self._mods10 = {}

    def _mod10(self, record):
        got = self._mods10.get(bool(record))
        if got is None:
            from . import gen10
            m, _ = gen10.build(self._p10, record=bool(record))
            got = self._mods10[bool(record)] = m
            self.stats.update(v10_carry=str(self._p10.ncarry))
        return got

    # ------------------------------------------------------------------ chunk
    def _feed(self, toks, positions=None, record=False):
        if self._safe or not self._v10on or positions is not None:
            if self._safe:              # (record mode: a chunk evaluated again in safe mode is compared on every lane,
                self.last_cls = None    #  not on the row classes of the discarded fast pass)
                self.last_dense_opc = None
            return V9Runner._feed(self, toks, positions, record)
        return self._feed10(toks, record)

    def _feed10(self, toks, record):
        P = self._P8
        Q = self._p10
        dev = self.dev
        dt = self.ET.dtype
        tok = self._upload_tokens(toks)
        tb = self._tokbad if getattr(self, "_tokbad", None) is not None else None
        self._tokbad = None
        N = tok.shape[0]
        pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        if tok.dtype != torch.int16:
            tok = tok.to(torch.int16)
        got = self._mods8.get(bool(record))
        if got is None:
            from . import gen8
            m_, _ = gen8.build(P, record=bool(record))
            got = self._mods8[bool(record)] = (m_, list(P.kern), dict(P.seg_classes))
        mod, kern8, segc8 = got
        mod10 = self._mod10(record)
        # ---- v8 prologue (V8Runner._feed, unchanged)
        flg = torch.empty(N, dtype=torch.uint8, device=dev)
        mod.pre(tok, pos, self.ETe, flg)
        sup = torch.nonzero(flg).squeeze(1)
        Km = torch.empty((sup.shape[0], P.mk_dk), dtype=dt, device=dev)
        Vm = torch.empty((sup.shape[0], P.mk_dv), dtype=dt, device=dev)
        mod.preb(sup, tok, pos, self.ETe, Km, Vm)
        mk = (pos[sup], Km, Vm)
        bad = (flg == 2).any()
        ld0, keep0 = self._ld([(self._mk_hd, mk)])
        cls = torch.empty(N, dtype=torch.uint8, device=dev)
        Y = torch.empty((P.ny, N), dtype=dt, device=dev)
        EB = [torch.empty((P.eslots[P.b1][1] if P.b1 in P.eslots else 0, N), dtype=dt, device=dev)]
        pred = torch.empty(N, dtype=torch.int16, device=dev)
        rec = None
        if record:
            rec = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
        if self.poison:
            Y.fill_(float("nan"))
            for e in EB:
                e.fill_(float("nan"))
        self._fail8 = self._fail
        self._fold(bad)
        EB += [torch.empty(0, dtype=dt, device=dev) for _ in P.bounds[1:]]
        rk0 = torch.empty(0, dtype=torch.int32, device=dev)
        ebs0 = torch.zeros(len(P.bounds), dtype=torch.int64, device=dev)
        mod.run(0, tok, pos, self.ETe, ld0, cls, Y, EB, rk0, ebs0, self._fail8, pred, rec, rk0.long())
        order, rk, tot, cstart = __import__("c4_min.minparam_frames.gpu_frames8", fromlist=["ext8"]).ext8().partition(cls)
        cnt = tot.tolist()
        offs = cstart.tolist()
        rows = {k: order[offs[k]:offs[k + 1]] for k in range(len(P.classes)) if cnt[k]}
        st = order[offs[255]:offs[256]]                     # the dense rows: the step rows (checked by K1)
        ns = int(st.shape[0])
        ebs = [0]
        for i, b in enumerate(P.bounds[1:], 1):
            offs_b, width = P.eslots.get(b, ({}, 0))
            m = max([cnt[cid] for (cid, n) in offs_b] + [0])
            ebs.append(m)
            EB[i] = torch.empty((width, m), dtype=dt, device=dev) if width and m else torch.empty(0, dtype=dt, device=dev)
            if self.poison and EB[i].numel():
                EB[i].fill_(float("nan"))
        ebs = self._h2d(np.asarray(ebs, np.int64))
        rls = {}
        for k in kern8:
            ids = [i for i in segc8[k] if cnt[i]]
            if not ids:
                rls[k] = order[:0]
            elif ids == list(range(ids[0], ids[-1] + 1)):
                rls[k] = order[offs[ids[0]]:offs[ids[-1] + 1]]
            else:
                rls[k] = torch.cat([rows[i] for i in ids])
        self._v8 = dict(tok=tok, pos=pos, cls=cls, Y=Y, EB=EB, pred=pred, rec=rec, rows=rows, mk=mk, mod=mod, rk=rk, ebs=ebs,
                        kern=kern8, rls=rls, LD={}, keep=[keep0], done=0, N=N)
        self.stats["v8_dense_rows"] = self.stats.get("v8_dense_rows", 0) + ns
        self.stats["v8_rows"] = self.stats.get("v8_rows", 0) + N
        self.stats["v10_step_rows"] = self.stats.get("v10_step_rows", 0) + ns
        # ---- v7's per-chunk state the commit reads (V8Runner._feed_dense)
        self._sel = None
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._coll[0] != 0)
        self._lsmC = {}
        pend = {}
        self._pend = pend
        self._memo = {}
        self.st = None
        self.Xs = None
        X0 = torch.empty((self.nA, 0), dtype=dt, device=dev)
        p0 = pos[:0]
        stp = pos[st]
        self._inj10 = {}
        keep = []
        # step rows' buffers
        cls10 = torch.empty(max(ns, 1), dtype=torch.uint8, device=dev)
        nc = Q.ncarry if hasattr(Q, "ncarry") else None
        CY = {k: torch.empty((nc[k], max(ns, 1)), dtype=dt, device=dev) if nc[k] else torch.empty(0, dtype=dt, device=dev)
              for k in (1, 2, 3)}
        if self.poison:
            for t_ in CY.values():
                t_.fill_(float("nan"))
        EK, EV = [], []
        for n, li, hd, k in Q.ent:
            EK.append(torch.empty((max(ns, 1), int(hd["K4"].out)), dtype=dt, device=dev))
            EV.append(torch.empty((max(ns, 1), int(hd["V4"].out)), dtype=dt, device=dev))
        rec10 = torch.full((self.D, max(ns, 1)), float("nan"), dtype=dt, device=dev) if record else None
        ents = [x for pair in zip(EK, EV) for x in pair]
        ordl = st[:0]
        z64 = torch.zeros(1, dtype=torch.int64, device=dev)

        evs = self._evs10 if os.environ.get("NS10_EVENTS") == "1" else None

        def run(k, LD, LS, CYa, CYb, ordl_):
            if evs is not None:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(torch.cuda.current_stream(self.dev))
            mod10.run(k, tok, pos, st, ordl_, self.ETe, LD, LS, self._fail, self._coll, cls10, CYa, CYb, pred, rec10, *ents)
            if evs is not None:
                e1.record(torch.cuda.current_stream(self.dev))
                evs.append((k, e0, e1))

        def attn(li):
            self._li = li
            self._attn(self.L[li], X0, p0, pend)

        # ---- boundaries up to F, then K1
        for li in range(0, Q.F + 1):
            if self.L[li] is not None and self.L[li]["kind"] == "attn":
                attn(li)
        ld1, kp = self._ld10(0)
        keep.append(kp)
        ls1, kp = self._ls10(0)
        keep.append(kp)
        if ns:
            run(1, ld1, ls1, CY[1][:0], CY[1], st)
            order2, _, tot2, _ = __import__("c4_min.minparam_frames.gpu_frames8", fromlist=["ext8"]).ext8().partition(cls10[:ns])
            ordl = order2
            if os.environ.get("NS10_CLASSCOUNT") == "1":      # (diagnostics: step rows per v10 class; one sync)
                for k_, n_ in enumerate(tot2.tolist()):
                    if n_:
                        nm = "GENERIC" if k_ == 255 else self._cls10[k_]["name"]
                        self.stats["v10_rows_" + nm] = self.stats.get("v10_rows_" + nm, 0) + int(n_)
        # ---- K2 (F+1 .. Bm-1); the step rows' entries for the heads in that range
        if ns:
            run(2, z64, z64, CY[1], CY[2], ordl)
        for i, (n, li, hd, k) in enumerate(Q.ent):
            if k == 1:
                self._inj10[id(hd)] = (stp, EK[i][:ns], EV[i][:ns])
        for li in range(Q.F + 1, Q.Bm + 1):
            if self.L[li] is not None and self.L[li]["kind"] == "attn":
                attn(li)
        for li in range(Q.Bm + 1, Q.Be):
            if self.L[li] is not None and self.L[li]["kind"] == "attn":
                attn(li)
        # ---- K3 (memory lookups)
        ls3, kp = self._ls10(2)
        keep.append(kp)
        if ns:
            run(3, z64, ls3, CY[2], CY[3], ordl)
        for i, (n, li, hd, k) in enumerate(Q.ent):
            if k == 2:
                self._inj10[id(hd)] = (stp, EK[i][:ns], EV[i][:ns])
        for li in range(Q.Be, len(self.L)):
            if self.L[li] is not None and self.L[li]["kind"] == "attn":
                attn(li)
        ld4, kp = self._ld10(3)
        keep.append(kp)
        if ns:
            run(4, ld4, z64, CY[3], CY[3][:0], ordl)
        self._inj10 = {}
        # ---- remaining byte-row segments
        v = self._v8
        for k in range(v["done"] + 1, len(P.segs)):
            self._seg(k)
        if tb is not None:
            self._deferred.append(tb)
        self._pend_n = (N, True)
        self._xdone = True
        self._memo = {}
        self._keep10 = keep
        if record:
            full = rec
            if ns:
                full[:, st] = rec10[:, :ns]
            self.last_X = full
            self.last_cls = cls
            # per dense row (= the step rows, ascending -- v9's convention): its v10 class id; GENERIC -> 253
            c_ = cls10[:ns]
            self.last_dense_opc = torch.where(c_ == 255, torch.full_like(c_, 253), c_)
        self._v8 = None
        return pred

    # ------------------------------------------------------------------ helpers
    def _merge_own(self, hd, got):
        inj = getattr(self, "_inj10", None)
        if inj and id(hd) in inj:
            assert got[0].numel() == 0
            got = inj[id(hd)]
        return V9Runner._merge_own(self, hd, got)

    def _ld10(self, k):
        """lk10 descriptors of the constant-query heads kernel k looks up (cache + merged chunk entries)"""
        Q = self._p10
        names = Q.cq[k]
        if not names:
            return torch.zeros((1, 6), dtype=torch.int64, device=self.dev), []
        items = []
        for n in names:
            hd = Q.heads[n][1]
            items.append((hd, hd["cache"]._chunk))
        return self._ld(items)

    def _ls10(self, k):
        """the content caches kernel k looks up: per cache [C (chunk, sorted by (hash, pos)), D, B] pointers + counts"""
        from .gpu_frames3 import sort_new
        from .lsm import Part
        Q = self._p10
        caches = sorted(Q.lsm[k].values(), key=lambda x: x[0])
        if not caches:
            return torch.zeros(30, dtype=torch.int64, device=self.dev), []
        rows, keep = [], []
        for blk, c in caches:
            Cp = self._memo.get(("lsmC", id(c)))
            if Cp is None:
                cpos, cK, cV = c._chunk
                C = sort_new(c, cpos, cK, cV) if cpos.shape[0] else (cpos, cK, cV, cpos[:0])
                self._lsmC[id(c)] = C
                Cp = self._memo[("lsmC", id(c))] = Part(*C)
            row = []
            Gs = []
            for part in (Cp, c.D, c.B):
                a = part.args()
                keep += a
                row += [t.data_ptr() if t.numel() else 0 for t in a]
                Gs.append(int(part.G))
            rows.append(row + Gs)
        return self._h2d(np.asarray(rows, np.int64).reshape(-1)), keep
