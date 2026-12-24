"""Streaming (segmented) certified interval forward: the same rules as cif05b.CIF.forward, evaluated a
segment of rows at a time, holding per (layer, kv group) only the key/value boxes of rows that a later
row can still see (wave14-05b-certifier).

Why: cif05b.certify holds every [T, 896] box of the whole stream and evaluates T x T scores per head, so
memory grows with T (corpus88 programs over ~5,000 tokens were KILLED_MEMORY at 8 GB) and time with T^2.
Here memory is O(segment + cached rows) and time O(T x cached rows), with the cache bounded by the v5
eviction policy (cif05b.VIS), exactly as the model's own bounded KV cache.

Why it certifies the same statement (theorem CIF(tau) of docs/PROOF_COMPLETE_ALL.md §2.1):
  * Every rule other than attention is row-local (embedding, RMSNorm, the linear maps, RoPE of the row's
    own position, SwiGLU, residual adds, lemma CLR, the head): row t's box is a function of row t's input
    box only.  The same functions of cif05b are called on the segment's rows.
  * Attention (cif05b.CIF.attn_head, shared with the whole-stream path): row t's box is a function of
    its query box and of the key/value boxes of the rows t can see, {j <= t : VIS[L][g][j] >= t}; a key
    that t does not see is masked for t and enters no bound of t (weight exactly 0, A8).  When segment
    [s, e) is evaluated the cache of (L, g) holds every row j < s with VIS[L][g][j] >= s plus the segment's
    rows, a superset of what any t in [s, e) sees; the per-row masks are computed from the absolute row
    indices and VIS as in the whole-stream path.
  * Lemma HULL uses the hull of the value boxes over ALL rows <= t (evicted or not).  It is carried
    across segments as a running (lo, hi) per (L, g): identical to the whole-stream accumulate.
  * Lemma RDO (cif05b.rdo_override) is restated per segment below (rdo_rows) with the same per-row
    preconditions; the one difference is the non-anchor value-radius term, taken over the rows cached
    while the segment is evaluated (a superset of the rows t sees) instead of over every row of the
    stream.  Only rows t sees enter t's softmax, so this is sound, and it is <= the whole-stream term.
  So each row's box here is the box of the whole-stream certifier up to the float64 evaluation of the
  centers (matrix products over a different key count), which the rules already cover with fp32-sized
  slacks; `cif_v5_run.py --stream S --compare` checks the per-position margins against cif05b.certify.

State can be checkpointed between segments (pickle; resumed runs continue from the saved segment).
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import time

import numpy as np

import cif05b as C

PM = C.PM
NL, NH, NKV, HD = C.NL, C.NH, C.NKV, C.HD
BIG = np.iinfo(np.int64).max


class Stream:
    def __init__(self, cif, ids, npr, seg=256):
        self.cif, self.ids, self.npr, self.seg = cif, list(ids), int(npr), int(seg)
        self.T = len(self.ids)
        assert self.seg >= 33 or self.T <= self.seg, "the first segment must hold the 32 anchor rows (lemma RDO)"
        self.red = np.array([PM.to_reduced(t) for t in self.ids])
        self.s = 0
        self.cache = [[None] * NKV for _ in range(NL)]       # dict(rows, kC, kR, vC, vR): post-RoPE keys
        self.hull = [[None] * NKV for _ in range(NL)]        # running prefix hull (lo, hi) [HD]
        self.rdo = {}
        self.stats = {}
        self.margin = np.full(max(0, self.T - self.npr), np.nan)
        self.max_head_radius = 0.0
        self.max_keys = 0
        self.seconds = 0.0

    # ---- identity of a run (a checkpoint is only resumed by the same run) ----
    def digest(self, extra=""):
        h = hashlib.sha256()
        h.update(np.asarray(self.ids, np.int64).tobytes())
        h.update(f"{PM.SHA}|{self.npr}|{self.seg}|{extra}".encode())
        if C.VIS is not None:
            for L in sorted(C.VIS):
                h.update(np.ascontiguousarray(C.VIS[L]).tobytes())
        return h.hexdigest()

    def save(self, path, extra=""):
        st = dict(digest=self.digest(extra), s=self.s, cache=self.cache, hull=self.hull, rdo=self.rdo, stats=self.stats,
                  margin=self.margin, max_head_radius=self.max_head_radius, max_keys=self.max_keys, seconds=self.seconds)
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump(st, f, protocol=4)
        os.replace(tmp, path)

    def load(self, path, extra=""):
        with open(path, "rb") as f:
            st = pickle.load(f)
        if st["digest"] != self.digest(extra):
            return False
        for k in ("s", "cache", "hull", "rdo", "stats", "margin", "max_head_radius", "max_keys", "seconds"):
            setattr(self, k, st[k])
        return True

    # ---- lemma RDO for the rows of one segment (cif05b.rdo_override, row for row) ----
    def rdo_rows(self, sp, L, s, e, pre, oC, oR):
        qC, qR, kC, kR, vC, vR = pre
        h, g, sup, vd, out = sp["head"], sp["g"], sp["sup"], sp["vd"], sp["out"]
        T, stats = self.T, self.stats
        if T <= 33 or list(self.ids[1:33]) != list(sp["anchor_ids"]):
            return
        st = self.rdo.setdefault(L, {})
        if "ok" not in st:
            assert s == 0 and e >= 33
            A = np.arange(1, 33)
            st["akr"], st["avr"] = float(kR[A][:, g, sup].max()), float(vR[A][:, g, vd].max())
            st["ok"] = bool(np.array_equal(kC[A][:, g, sup], sp["K"][:, sup]) and st["akr"] <= 1e-20
                            and np.array_equal(vC[A][:, g, vd], sp["V"][:, vd]) and st["avr"] <= 1e-20)
            st["bad_na"] = np.zeros(0, np.int64)
            if not st["ok"]:
                stats["rdo_anchor_mismatch"] = stats.get("rdo_anchor_mismatch", 0) + 1
        if not st["ok"]:
            return
        akr, avr = st["akr"], st["avr"]
        rows = np.arange(s, e)
        na_v = (vC[:, g, vd] == 0).all(1) & (vR[:, g, vd] <= 1e-20).all(1)
        dk = (np.abs(kC[:, g, sup] - sp["Kna"][sup][None, :]) + kR[:, g, sup]).max(1)
        na_ok = na_v & (sp["q1"] * 2 * dk / 8 <= 1.0)
        na_ok[(rows >= 1) & (rows <= 32)] = True
        vis = C.VIS[L][g] if (C.VIS is not None and L in C.VIS) else np.full(T, BIG)
        bad_na = np.concatenate([st["bad_na"], rows[~na_ok]])
        bad_na = bad_na[vis[bad_na] >= s]                        # rows no later query can see are dropped
        st["bad_na"] = bad_na
        dq = (np.abs(qC[:, h, :] - sp["q"][None, :]) + qR[:, h, :])
        ds_q = (dq @ sp["kabs"].T).max(1) / 8
        ds = ds_q + sp["ds_a6"] + sp["k_online"] * C.EPS_EXP + sp["q1"] * 2 * akr / 8
        E = sp["eps"] + sp["lip"][None, :] * ds[:, None] * (1 + 1e-6) + sp["oabs"][None, :] * avr + 1e-30
        # value radius of the rows cached while this segment is evaluated (superset of what any t in [s, e) sees)
        vrmax = float(self.cache[L][g]["vR"][:, vd].max())
        anchors_until = int(vis[1:33].min())
        n_done = 0
        for t in range(max(s, 33, sp["nlo"]), min(e, sp["nhi"])):
            i = t - s
            if anchors_until < t or ds[i] > 1e-3:
                continue
            if len(bad_na) and ((bad_na <= t) & (vis[bad_na] >= t)).any():
                continue
            Nf = np.float32(t)
            ang = (Nf * sp["inv"]).astype(np.float32).astype(np.float64)
            tgt = np.empty(16)
            tgt[0::2], tgt[1::2] = np.cos(ang), np.sin(ang)
            oC[i, out] = tgt
            oR[i, out] = C.up64(E[i] + T * (np.exp(-100.0) + sp["oabs"] * vrmax))
            n_done += 1
        stats[f"rdo{L}"] = stats.get(f"rdo{L}", 0) + n_done

    # ---- one segment ----
    def step(self, log=None):
        cif, T = self.cif, self.T
        s, e = self.s, min(self.T, self.s + self.seg)
        n = e - s
        rows = np.arange(s, e)
        stats = self.stats
        san = C.san
        Cc = cif.E[self.red[s:e]].copy()
        R = np.zeros_like(Cc)
        cos, sin = cif.rope_tables(e, start=s)
        cC, sC = cos[:, None, :], sin[:, None, :]
        FR = (1 + C.EPS_EXP) ** (math.ceil(T / 16) + 1)
        for L, d in enumerate(cif.layers):
            hC, hR = san(*C.rmsnorm(Cc, R, d["n1"]))
            if d["heads"]:
                qC, qR = d["q_proj"](hC, hR, stats)
                kC, kR = d["k_proj"](hC, hR, stats)
                vC, vR = d["v_proj"](hC, hR, stats)
                qC, qR = qC.reshape(n, NH, HD), qR.reshape(n, NH, HD)
                kC, kR = kC.reshape(n, NKV, HD), kR.reshape(n, NKV, HD)
                vC, vR = vC.reshape(n, NKV, HD), vR.reshape(n, NKV, HD)
                pre = (qC, qR, kC, kR, vC, vR)
                qC, qR = san(*C.rope_iv(qC, qR, cC, sC))
                kC, kR = san(*C.rope_iv(kC, kR, cC, sC))
                # same clipping of unbounded boxes as CIF.attention (masked unbounded keys must give 0, not NaN)
                cl = lambda a: np.clip(np.nan_to_num(a, nan=1e300, posinf=1e300, neginf=-1e300), -1e300, 1e300)
                qCc, qRc = cl(qC), cl(qR)
                kCc, kRc, vCc, vRc = cl(kC), cl(kR), cl(vC), cl(vR)
                aC = np.zeros((n, NH * HD))
                aR = np.zeros((n, NH * HD))
                info = stats.setdefault(f"attn{L}", dict(hard=0, soft=0, min_gap=np.inf))
                visL = C.VIS[L] if (C.VIS is not None and L in C.VIS) else None
                for g in range(NKV):
                    heads = [h for h in d["heads"] if h // (NH // NKV) == g]
                    if not heads:
                        continue
                    c = self.cache[L][g]
                    new = dict(rows=rows, kC=kCc[:, g], kR=kRc[:, g], vC=vCc[:, g], vR=vRc[:, g])
                    if c is None:
                        c = {k: np.array(v) for k, v in new.items()}
                    else:
                        keep = slice(None) if visL is None else (visL[g][c["rows"]] >= s)
                        c = {k: np.concatenate([c[k][keep], new[k]]) for k in new}
                    self.cache[L][g] = c
                    self.max_keys = max(self.max_keys, len(c["rows"]))
                    hull = None
                    if not os.environ.get("CIF_NO_HULL"):
                        lo = np.minimum.accumulate(new["vC"] - new["vR"], axis=0)
                        hi = np.maximum.accumulate(new["vC"] + new["vR"], axis=0)
                        if self.hull[L][g] is not None:
                            lo = np.minimum(lo, self.hull[L][g][0][None, :])
                            hi = np.maximum(hi, self.hull[L][g][1][None, :])
                        self.hull[L][g] = (lo[-1].copy(), hi[-1].copy())
                        hull = (lo, hi)
                    kvis = None if visL is None else visL[g][c["rows"]]
                    for h in heads:
                        oc, orr = cif.attn_head(L, h, qCc[:, h], qRc[:, h], c["kC"], c["kR"], c["vC"], c["vR"],
                                                rows, c["rows"], kvis, hull, FR, T, info)
                        aC[:, h * HD:(h + 1) * HD] = oc
                        aR[:, h * HD:(h + 1) * HD] = orr
                aC, aR = san(aC, aR)
                oC, oR = d["o_proj"](aC, aR, stats)
                if C.RDO is not None and L in C.RDO:
                    self.rdo_rows(C.RDO[L], L, s, e, pre, oC, oR)
                Cc, R = san(*C.iv_add(Cc, R, oC, oR))
            Cc, R, dR, gC, gR = cif.ffn_block(d, Cc, R, stats)
        hC, hR = san(*C.rmsnorm(Cc, R, cif.nf))
        lC, lR = san(*cif.head(hC, hR, stats))
        # prediction rows npr-1 .. T-2 in this segment
        a, b = max(s, self.npr - 1), min(e, T - 1)
        if b > a:
            pr = np.arange(a, b)
            tgt = self.red[pr + 1]
            li = pr - s
            lo = lC[li, tgt] - lR[li, tgt]
            up = lC[li] + lR[li]
            up[np.arange(len(pr)), tgt] = -np.inf
            self.margin[pr - (self.npr - 1)] = lo - up.max(1)
            self.max_head_radius = max(self.max_head_radius, float(lR[li].max()))
        self.s = e
        if log is not None:
            m = self.margin[:max(0, e - (self.npr - 1))]
            log(f"rows [{s}, {e}) of {T}: keys max {self.max_keys}, uncertified so far {int((~(m > 0)).sum())}, "
                f"min margin {float(np.nanmin(m)) if len(m) else None}")

    def result(self):
        m = self.margin[:self.T - self.npr]
        assert self.s == self.T and not np.isnan(m).any()
        bad = np.nonzero(~(m > 0))[0]
        return dict(positions=len(m), bad=bad.tolist(), n_bad=int(len(bad)),
                    min_margin=float(m.min()) if len(m) else None, max_head_radius=self.max_head_radius,
                    stats=self.stats, margins=m, max_keys=self.max_keys)


def certify_stream(cif, ids, npr, seg=256, log=None, ckpt=None, ckpt_every=600.0, extra="", budget_s=None):
    """As cif05b.certify (same result dict, plus `margins`, `max_keys`, `resumed_from`, `complete`), streamed.
    ckpt: path of a checkpoint file (resumed if it belongs to this run; removed on completion).
    budget_s: stop (after saving the checkpoint) once this many seconds were spent in this call."""
    S = Stream(cif, ids, npr, seg)
    resumed = 0
    if ckpt and os.path.exists(ckpt):
        if S.load(ckpt, extra):
            resumed = S.s
            if log:
                log(f"resumed at row {S.s} from {ckpt}")
        elif log:
            log(f"checkpoint {ckpt} belongs to another run: ignored")
    t0 = last = time.time()
    base = S.seconds
    while S.s < S.T:
        S.step(log)
        now = time.time()
        S.seconds = base + (now - t0)
        over = budget_s is not None and now - t0 > budget_s
        if ckpt and S.s < S.T and (now - last > ckpt_every or over):
            S.save(ckpt, extra)
            last = time.time()
        if over and S.s < S.T:
            return dict(complete=False, rows_done=S.s, resumed_from=resumed, seconds=S.seconds)
    r = S.result()
    r.update(complete=True, resumed_from=resumed, seconds=S.seconds)
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return r
