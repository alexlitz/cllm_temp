"""GPU teacher-forced frame evaluator, v8: role-specialised rows.  *[draft -- AI-written, pending review]*
(docs/FRAMES_DOOM_FAITHFUL.md §3.17)

Every row of a chunk is first run through the class-independent front (gen8.front8: embedding, the marker lookup,
every non-step cell before the first boundary) and CLASSIFIED: its role lanes are exactly the one-hot of one of the
34 non-step frame roles and its token is in that role's set (proofs/check_roles.py), or it is a DENSE row (step
rows, prompt / input rows, anything unclassified).  Dense rows are evaluated by v7, unchanged, on a compacted chunk
(their own positions).  Classified rows are evaluated by gen8's per-class kernels: only the cells check_roles
proves needed, in registers, with v2's arithmetic term for term.  The two paths meet only through attention
entries: at every boundary sublayer (an attention sublayer where a class needs a head or is a support row of a
head) the head's chunk entries are the union of both paths' support rows, merged in position order, before any row
looks the head up; the marker head's entries come from a pre-pass over every row (its key / value read only the
token's embedding and the position).  Predictions of classified rows come from the class's restricted unembedding.

Exactness argument: v7 == v2 on dense rows (rounds 3-5 gates) given the same cache entries; the classified rows'
needed lanes equal v2's (check_roles: every writer of a needed lane that can be non-zero is evaluated, with the
same expressions); their entries therefore equal v2's; the runtime-checked premises (the class check, the emission
head's entry values in [0, 255] / {0, 1}, every lookup's certificate, the marker flag in {0, 1}) fall back to v7 in
safe mode for the whole chunk.  Gate: netspeed_gate8.py (every lane a class needs bit-identical to v2, every lane
proven zero exactly 0 in v2, dense rows bit-identical on every lane, predictions == reference).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import gpu_frames2 as G2
from .gpu_frames6 import MergedPositions
from .gpu_frames7 import V7Runner, ext7

_EXT8 = None


def ext8():
    global _EXT8
    if _EXT8 is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _EXT8 = G2.load_ext("rv_ns8", os.path.join(here, "cuda", "ns8.cu"))
    return _EXT8


def role_classes(spec, plan):
    """check_roles' per-class records for this build (the same analysis as the proof)"""
    from .proofs import check_roles as CR
    from .proofs import check_premise_h as PH
    skip, _ = PH.skip_fn(spec)
    fails = []
    hb, checks, _ = CR.head_bounds(spec, plan, skip, fails)
    ts = CR.token_sets(spec)
    cl = [CR.analyse_class(spec, plan, k, ts[k], hb, fails) for k in CR.FRAME_ROLES]
    assert not fails, fails
    bad = CR.verify(spec, dict(classes=cl))
    assert not bad, bad[:3]
    return cl, checks


class V8Runner(V7Runner):
    _v8 = None
    _memo8 = {}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._v8on = os.environ.get("NS8", "1") == "1"
        if self._v8on:
            self._build_gen8()

    def _build_gen8(self):
        from . import gen8
        plan = getattr(self.net, "plan", None)
        if getattr(self, "_v8cls", None) is None:
            self._v8cls, self._v8checks = role_classes(self.net.spec, plan)
        self._P8 = gen8.Plan8(self, [dict(c) for c in self._v8cls])
        self._mods8 = {}                   # record -> (module, kernels, classes per kernel); built on first use
        self._memo8 = {}
        P = self._P8
        self._mk_hd = P.heads[P.marker][1]
        self.stats.update(v8_classes=len(P.classes), v8_bounds=len(P.bounds), v8_ny=P.ny)
        # runtime-checked entry premises (check_roles.entry_checks): head -> [(v dim, lo, hi)]
        self._v8prem = {}
        for ch in self._v8checks:
            self._v8prem.setdefault(ch["head"], []).append((ch["vdim"], ch["lo"], ch["hi"]))

    def regen(self):
        super().regen()
        if self._v8on:
            self._build_gen8()

    # ------------------------------------------------------------------ chunk
    def _feed(self, toks, positions=None, record=False):
        if self._safe or not self._v8on:
            self._v8 = None
            return V7Runner._feed(self, toks, positions, record)
        import time
        P = self._P8
        dev = self.dev
        dt = self.ET.dtype
        tok = self._upload_tokens(toks)
        if getattr(self, "_tokbad", None) is not None:
            tb = self._tokbad
            self._tokbad = None
        else:
            tb = None
        N = tok.shape[0]
        if positions is None:
            pos = torch.arange(self.next_pos, self.next_pos + N, dtype=torch.int64, device=dev)
        elif isinstance(positions, MergedPositions):
            mp = positions
            parts = [self._h2d(mp.pre)] if len(mp.pre) else []
            parts.append(torch.arange(mp.start, mp.start + N - len(mp.pre), dtype=torch.int64, device=dev))
            pos = torch.cat(parts) if len(parts) > 1 else parts[0]
        else:
            pos = torch.as_tensor(np.asarray(positions, np.int64), device=dev)
        if tok.dtype != torch.int16:
            tok = tok.to(torch.int16)
        t0 = time.time()
        got = self._mods8.get(bool(record))
        if got is None:
            from . import gen8
            m_, _ = gen8.build(P, record=bool(record))
            got = self._mods8[bool(record)] = (m_, list(P.kern), dict(P.seg_classes))
        mod, kern8, segc8 = got
        # ---- pre-pass: the marker head's entries of every row
        flg = torch.empty(N, dtype=torch.uint8, device=dev)
        mod.pre(tok, pos, self.ETe, flg)
        sup = torch.nonzero(flg).squeeze(1)
        Km = torch.empty((sup.shape[0], P.mk_dk), dtype=dt, device=dev)
        Vm = torch.empty((sup.shape[0], P.mk_dv), dtype=dt, device=dev)
        mod.preb(sup, tok, pos, self.ETe, Km, Vm)
        mk = (pos[sup], Km, Vm)
        bad = (flg == 2).any()
        # ---- front: every row
        ld0, keep0 = self._ld([(self._mk_hd, mk)])
        cls = torch.empty(N, dtype=torch.uint8, device=dev)
        Y = torch.empty((P.ny, N), dtype=dt, device=dev)
        # entries of the first boundary by row (the front writes them before the rows are classified); later
        # boundaries by the row's rank in its class (EBS: per boundary, the largest support class)
        EB = [torch.empty((P.eslots[P.b1][1] if P.b1 in P.eslots else 0, N), dtype=dt, device=dev)]
        pred = torch.empty(N, dtype=torch.int16, device=dev)
        rec = None
        if record:
            rec = torch.full((self.D, N), float("nan"), dtype=dt, device=dev)
        if self.poison:
            Y.fill_(float("nan"))
            for e in EB:
                e.fill_(float("nan"))
        self._fail8 = self._fail                     # (_feed_chunk6's: a failure -> the chunk again in safe mode)
        self._fold(bad)
        EB += [torch.empty(0, dtype=dt, device=dev) for _ in P.bounds[1:]]
        rk0 = torch.empty(0, dtype=torch.int32, device=dev)
        ebs0 = torch.zeros(len(P.bounds), dtype=torch.int64, device=dev)
        mod.run(0, tok, pos, self.ETe, ld0, cls, Y, EB, rk0, ebs0, self._fail8, pred, rec, rk0.long())
        # ---- partition: rows per class (ascending), dense rows (ascending)
        order, rk, tot, cstart = ext8().partition(cls)        # (stable: every class's rows ascending)
        cnt = tot.tolist()
        offs = cstart.tolist()
        rows = {k: order[offs[k]:offs[k + 1]] for k in range(len(P.classes)) if cnt[k]}
        dense = order[offs[255]:offs[256]]
        ebs = [0]
        for i, b in enumerate(P.bounds[1:], 1):
            offs_b, width = P.eslots.get(b, ({}, 0))
            m = max([cnt[cid] for (cid, n) in offs_b] + [0])
            ebs.append(m)
            EB[i] = torch.empty((width, m), dtype=dt, device=dev) if width and m else torch.empty(0, dtype=dt, device=dev)
            if self.poison and EB[i].numel():
                EB[i].fill_(float("nan"))
        ebs = self._h2d(np.asarray(ebs, np.int64))
        # per segment: the rows of the classes with work there, class-sorted (one slice of `order` when the class ids
        # are consecutive)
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
                        kern=kern8,
                        rls=rls,
                        LD={}, keep=[keep0], done=0, N=N)
        self.stats["v8_dense_rows"] = self.stats.get("v8_dense_rows", 0) + int(cnt[255])
        self.stats["v8_rows"] = self.stats.get("v8_rows", 0) + N
        t0 = self._tick("v8front", t0)
        # ---- the dense rows through v7 (their own positions); boundaries hook in _attn
        nd = int(dense.shape[0])
        if isinstance(positions, MergedPositions) and len(positions.pre):
            npre = len(positions.pre)
            if nd < npre:
                self._fail8.fill_(1)
            else:                       # (the input rows must stay the dense chunk's first rows: v6's row checks)
                self._fold(~(dense[:npre] == torch.arange(npre, device=dev)).all())
        preds_d = self._feed_dense(tok[dense].contiguous(), pos[dense].contiguous(), record)
        # ---- remaining specialised segments (the last one: the unembedding)
        for k in range(self._v8["done"] + 1, len(P.segs)):
            self._seg(k)
        if tb is not None:
            self._deferred.append(tb)
        out = pred
        if nd:
            out[dense] = preds_d.to(torch.int16)
        self._pend_n = (N, positions is None)
        if record:
            full = rec
            if nd:
                full[:, dense] = self._last_X_dense
            self.last_X = full
            self.last_cls = cls
        self._v8 = None
        if os.environ.get("NS8_SHADOW") == "1":      # (diagnostics) v7 on the same chunk; its entries are committed
            se = getattr(self, "_shadow_e", {})
            self._shadow_e = {}
            p7 = V7Runner._feed(self, toks, positions, False)
            for L in self.L:
                if L is None or L["kind"] != "attn":
                    continue
                for hd in L["heads"]:
                    if not hd["own"] or hd["h"].name not in se:
                        continue
                    a8, b7 = se[hd["h"].name], hd["cache"]._chunk
                    same = all(x.shape == y.shape and bool(torch.equal(x, y)) for x, y in zip(a8, b7))
                    if not same:
                        info = dict(head=hd["h"].name, n8=int(a8[0].shape[0]), n7=int(b7[0].shape[0]))
                        if a8[0].shape == b7[0].shape:
                            d = torch.nonzero((a8[1] != b7[1]).any(1) | (a8[2] != b7[2]).any(1) | (a8[0] != b7[0])).squeeze(1)
                            if d.numel():
                                j = int(d[0])
                                info.update(first=j, pos=int(a8[0][j]), K8=a8[1][j].tolist(), K7=b7[1][j].tolist(),
                                            V8=a8[2][j].tolist(), V7=b7[2][j].tolist(), ndiff=int(d.numel()))
                        else:
                            p8s, p7s = set(a8[0].tolist()), set(b7[0].tolist())
                            info.update(only8=sorted(p8s - p7s)[:5], only7=sorted(p7s - p8s)[:5])
                        print("V8 SHADOW ENTRIES", info, flush=True)
            bad = torch.nonzero(p7.to(torch.int64) != out.to(torch.int64)).squeeze(1)
            if bad.numel():
                b = bad[:8]
                print("V8 SHADOW MISMATCH", dict(n=int(bad.numel()), rows=b.tolist(), cls=cls[b].tolist(),
                                                 pos=pos[b].tolist(), tok=tok[b].tolist(), v8=out[b].tolist(),
                                                 v7=p7[b].tolist(), N=N,
                                                 merged=isinstance(positions, MergedPositions),
                                                 pre=len(positions.pre) if isinstance(positions, MergedPositions) else 0,
                                                 fail=int(self._fail[0])), flush=True)
                raise AssertionError("v8 != v7")
        return out

    def _fold(self, b):
        """a runtime premise that failed on the device -> the chunk's certificate failure (safe retry)"""
        self._fail.copy_(torch.maximum(self._fail, b.to(torch.int32).reshape(1)))

    def _seg(self, k):
        v = self._v8
        P = self._P8
        a0 = P.segs[k][0]
        ld = v["LD"].get(a0)
        if ld is None:
            ld = torch.zeros((1, 6), dtype=torch.int64, device=self.dev)
        if k in v["kern"]:
            v["mod"].run(k, v["tok"], v["pos"], self.ETe, ld, v["cls"], v["Y"], v["EB"], v["rk"], v["ebs"], self._fail8,
                         v["pred"], v["rec"], v["rls"][k])
        v["done"] = k

    def _ld(self, items):
        """lookup descriptors [spos, es, ec, V, n, mx] per head from (cache + chunk entries); same arrays and
        entry_dot as v7's lookup_rows_add7 path"""
        rows, keep = [], []
        for hd, (ps, ks, vs) in items:
            c = hd["cache"]
            if c.n:
                sp = torch.cat([c.pos, ps]); K = torch.cat([c.K, ks]).contiguous(); V = torch.cat([c.V, vs]).contiguous()
            else:
                sp, K, V = ps.contiguous(), ks.contiguous(), vs.contiguous()
            n = int(sp.shape[0])
            qc = hd["odesc5"][1].reshape(1, -1).contiguous()
            se = self._h2d(np.array([0], np.int64)), self._h2d(np.array([n], np.int64))
            es, ec, mx = ext7().entry_dot(K, se[0], se[1], qc)
            keep += [sp, K, V, es, ec, mx]
            rows.append([sp.data_ptr(), es.data_ptr(), ec.data_ptr(), V.data_ptr(), n, mx.data_ptr()])
        return self._h2d(np.asarray(rows, np.int64).reshape(-1, 6)), keep

    # ------------------------------------------------------------------ the dense path (v7's _feed on a sub-chunk)
    def _feed_dense(self, toks, pos, record):
        import time
        dev = self.dev
        self._sel = None
        self._graph_done = False
        N = toks.shape[0]
        X = self._embed5(toks, pos)
        self._viol = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._viol[0] != 0)
        self._coll = torch.zeros(1, dtype=torch.int32, device=dev)
        self._deferred.append(self._coll[0] != 0)
        self._lsmC = {}
        t0 = time.time()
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
                if N:
                    self._ffn(L, X)
                t0 = self._tick(f"ffn{li}", t0)
        self._memo = {}
        preds = self._unembed(X) if N else torch.zeros(0, dtype=torch.int16, device=dev)
        self._xdone = True
        if record:
            full = torch.zeros((self.D, X.shape[1]), dtype=X.dtype, device=dev)
            full[self.A] = X
            if self.st is not None and self.st[2]:
                full[self._lanesB.unsqueeze(1), self.st[1].unsqueeze(0)] = self.Xs
            self._last_X_dense = full
        return preds

    # ------------------------------------------------------------------ attention: entries of both paths
    def _attn(self, L, X, pos, pend):
        v = self._v8
        if v is None:
            return V7Runner._attn(self, L, X, pos, pend)
        P = self._P8
        li = self._li
        inj = {}
        if li == 0:
            inj[id(self._mk_hd)] = ("replace", v["mk"])
        elif li in P.bounds:
            # the specialised segment that ends here produced this boundary's entries
            k = [j for j, (a, b) in enumerate(P.segs) if b == li][0]
            if k > v["done"]:
                for j in range(v["done"] + 1, k + 1):
                    self._seg(j)
            offs, width = P.eslots.get(li, ({}, 0))
            EB = v["EB"][P.bounds.index(li)]
            per = {}
            gd = []
            for (cid, n), o in offs.items():
                hd = P.heads[n][1]
                if not hd["own"] or cid not in v["rows"]:
                    continue
                r = v["rows"][cid]
                dk, dv = int(hd["K4"].out), int(hd["V4"].out)
                if li == P.b1 and P.flag1[(cid, n)]:
                    # (by row) one gather kernel for every (class, head) of the boundary, below
                    Kc = torch.empty((r.shape[0], dk), dtype=EB.dtype, device=self.dev)
                    Vc = torch.empty((r.shape[0], dv), dtype=EB.dtype, device=self.dev)
                    Pc = torch.empty(r.shape[0], dtype=torch.int64, device=self.dev)
                    gd.append([r.data_ptr(), int(r.shape[0]), o, dk, dv, Kc.data_ptr(), Vc.data_ptr(), Pc.data_ptr()])
                    per.setdefault(id(hd), []).append((Pc, Kc, Vc, None))
                    continue
                cols = r if li == P.b1 else slice(0, int(r.shape[0]))    # (by row / by rank in the class)
                pr, Kc, Vc = v["pos"][r], EB[o:o + dk][:, cols].T, EB[o + dk:o + dk + dv][:, cols].T
                # (not provably 1 on the class: support rows are the rows whose flag is 1 -- the kernel checked
                # flag in {0, 1}; selected in _merge_own with one compaction per head)
                m_ = None if P.flag1[(cid, n)] else (Kc[:, hd["h"].flag_dim] != 0)
                per.setdefault(id(hd), []).append((pr, Kc, Vc, m_))
            if gd:
                ext8().gather_entries(EB, self._h2d(np.asarray(gd, np.int64)), max(x[1] for x in gd), v["pos"])
            for hid, lst in per.items():
                inj[hid] = ("add", lst)
        self._inj8 = inj
        try:
            self._attn7(L, X, pos, pend)
        finally:
            self._inj8 = None
        if os.environ.get("NS8_SHADOW") == "1":
            self._shadow_e = getattr(self, "_shadow_e", {})
            for hd in L["heads"]:
                if hd["own"]:
                    self._shadow_e[hd["h"].name] = tuple(x.clone() for x in hd["cache"]._chunk)
        # runtime premises on the new entries of the emission head(s)
        for hd in L["heads"]:
            pr = self._v8prem.get(hd["h"].name)
            if pr and hd["own"]:
                ps, ks, vs = hd["cache"]._chunk
                if vs.shape[0]:
                    key = ("prem", hd["h"].name)
                    got = self._memo8.get(key)
                    if got is None:
                        got = self._memo8[key] = (self._h2d(np.asarray([j for j, _, _ in pr], np.int64)),
                                                  torch.as_tensor([lo for _, lo, _ in pr], dtype=vs.dtype).to(self.dev),
                                                  torch.as_tensor([hi for _, _, hi in pr], dtype=vs.dtype).to(self.dev))
                    jj, lo, hi = got
                    x = vs.index_select(1, jj)
                    self._fold(((x != torch.floor(x)) | (x < lo) | (x > hi)).any())
        if li in P.look:
            items = []
            for n in P.look[li]:
                hd = P.heads[n][1]
                items.append((hd, hd["cache"]._chunk))
            v["LD"][li], kp = self._ld(items)
            v["keep"].append(kp)

    def _merge_own(self, hd, got):
        """v7's own entries of this head (dense rows) merged with the injected entries, in position order"""
        inj = (self._inj8 or {}).get(id(hd))
        if inj is None:
            return got
        if inj[0] == "replace":
            return inj[1]
        parts = ([tuple(got) + (None,)] if got[0].numel() else []) + [e for e in inj[1] if e[0].numel()]
        if not parts:
            return got
        if len(parts) == 1 and parts[0][3] is None:
            p, k, vv, _ = parts[0]
            return p.contiguous(), k.contiguous(), vv.contiguous()
        p = torch.cat([x[0] for x in parts]); k = torch.cat([x[1] for x in parts]); vv = torch.cat([x[2] for x in parts])
        if any(x[3] is not None for x in parts):
            m = torch.cat([x[3] if x[3] is not None else torch.ones(x[0].shape[0], dtype=torch.bool, device=self.dev)
                           for x in parts])
            s_ = torch.nonzero(m).squeeze(1)
            p, k, vv = p[s_], k[s_], vv[s_]
        if len(parts) > 1:
            o = torch.argsort(p, stable=True)
            p, k, vv = p[o], k[o], vv[o]
        return p.contiguous(), k.contiguous(), vv.contiguous()

    def _attn7(self, L, X, pos, pend):
        """V7Runner._attn (= V6Runner._attn's fast path + v7's store-first zeroing) with the own entries merged"""
        self._rows_done = set()
        self._attn6m(L, X, pos, pend)
        if not self._safe:
            for hd, lanes in self._convheads.get(self._li, ()):
                if id(hd) not in self._rows_done:
                    for l in lanes:
                        X[l].zero_()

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
                e = (pos[:0], torch.zeros((0, c.K.shape[1]), dtype=X.dtype, device=self.dev),
                     torch.zeros((0, c.V.shape[1]), dtype=X.dtype, device=self.dev))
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
