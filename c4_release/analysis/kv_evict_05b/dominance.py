"""Dominance criterion for KV eviction on llmvm-qwen2.5-0.5b (docs/KV_EVICTION_05B.md).

An entry e of kv group (L, g) may be dropped at time t if, for every later query q of every
head of the group that writes output, its fp32 score is at least T_EXP nats below the
score of some entry that is present whenever q is evaluated.  Then torch.softmax gives e
weight exactly +0.0 (softmax_underflow.py checks this for every float32), so masking e
changes no bit of any head output; dropping it changes only the reduction length.

Everything is computed from
  * the real weights, through real forwards (capture.py) that tabulate, per kv group, the
    pre-RoPE key of every generated frame row and, per head, the pre-RoPE query of every
    generated frame row (bit-exact classes: frame-row keys/queries of these weights take a
    finite set of float32 vectors, except the CAM content lanes, which are bounded by norm);
  * the fp32 inverse frequencies the runner uses;
  * float64 evaluation of the score as a function of the relative distance delta, plus an
    explicit fp32 slack (RoPE table error, rotation/scale rounding, dot product in any
    order of the cached lanes).

Rules produced (all for frame rows; prompt rows and BOS are never dropped):
  TAIL  (L,g,class kappa): bad[d] = True if some query class could score kappa at relative
        distance d within T of the lower bound of the best entry of its own tail (the
        current frame up to the query and the whole previous frame, never dropped).
        An entry at position pk may be dropped at time t iff no bad d in [t-pk, HMAX-pk].
  PAIR  (L22 g1 sinks and store keys): an older entry of class a is dominated by a newer
        entry of class b of the same address (content lanes within the runtime-checked
        difference) at gap G iff ok[a,b][G]; needs the newer entry present.
"""
from __future__ import annotations
import json, math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HD, HALF, HMAX = 64, 32, 32767
SF2 = 1.0 / 8.0                       # (HD**-0.25)**2: q and k are both scaled by sqrt(HD**-0.5)
U = 2.0 ** -24
CONTENT_PAIRS = tuple(range(24, 32))
T_EXP = 104.0                         # softmax_underflow.py: every x <= -104 -> weight exactly 0
T_REQ = 104.5                         # required (upper score) <= (lower dominator score) - T_REQ
A_MIN = 70                            # entries younger than this are never dropped (tail <= 69)
FRAME = 35


def is_content_lane(l):
    return (l % HALF) in CONTENT_PAIRS


def inv_freq_f32():
    """exactly the runner's inverse frequencies (fast_qwen05b.LeanVM.inv_freq)"""
    return (1.0 / (1e6 ** (torch.arange(0, HD, 2, dtype=torch.int64).to(torch.float) / HD))).double().numpy()


def table_error(theta):
    """per pair: max |fp32 cos/sin table - exact cos/sin(p * theta_f32)| over p <= HMAX, the larger of
    (a) the CPU torch table measured exhaustively and (b) an analytic device-independent bound
    (argument rounding ulp(p*theta)/2 + 4 ulp of the cos/sin result)."""
    p = torch.arange(0, HMAX + 1, dtype=torch.float32)
    fr = p[:, None] * torch.from_numpy(theta.astype(np.float32))[None, :]
    c, s = fr.cos().double().numpy(), fr.sin().double().numpy()
    ang = np.arange(HMAX + 1, dtype=np.float64)[:, None] * theta[None, :]
    meas = np.maximum(np.abs(c - np.cos(ang)).max(0), np.abs(s - np.sin(ang)).max(0))
    top = HMAX * theta
    ulp_arg = np.array([np.spacing(np.float32(x)) for x in top], dtype=np.float64)
    analytic = ulp_arg / 2 + 4 * 2.0 ** -24
    return np.maximum(meas, analytic) + 1e-12


def pair_norms(v):
    v = np.asarray(v, dtype=np.float64)
    return np.hypot(v[..., :HALF], v[..., HALF:])


_TRIG = {}


def _trig(theta, deltas):
    key = (theta.tobytes(), len(deltas), float(deltas[0]), float(deltas[-1]))
    if key not in _TRIG:
        if len(_TRIG) > 8:
            _TRIG.clear()
        ang = np.outer(theta, deltas)
        _TRIG[key] = (np.cos(ang), np.sin(ang))
    return _TRIG[key]


def score_curve(q, k, theta, deltas):
    """float64 score/8 of query q (pre-RoPE) against key k (pre-RoPE) at relative distances
    delta = pq - pk (q rotated by pq, k by pk, stock rotate_half convention)."""
    qr, qi, kr, ki = q[:HALF], q[HALF:], k[:HALF], k[HALF:]
    A = qr * kr + qi * ki
    B = qi * kr - qr * ki
    if len(deltas) > 64:
        c, s = _trig(theta, deltas)
    else:
        ang = np.outer(theta, deltas)
        c, s = np.cos(ang), np.sin(ang)
    return SF2 * (A @ c - B @ s)


EPS_REL = 0.0     # runtime class match: every pre-RoPE lane within EPS_REL*|class lane| + EPS_ABS
EPS_ABS = 0.0     # (0, 0 = bit-exact classes, the lean CPU runner; > 0 for other kernels / devices)


def slack(qn, kn, etab, nlanes):
    """upper bound on |fp32 score - float64 score_curve| in nats, any summation order.
    qn, kn: per-pair norms (bounds) of q and k; etab: per-pair table error.  Includes the deviation the
    runtime class match admits (EPS_REL, EPS_ABS per lane, both sides)."""
    rot = 4.0 * etab + 12 * U                              # both sides' table + rope/scale rounding
    dot = 1.01 * nlanes * U                                # gamma_n of the cached-lane dot product
    dq = EPS_REL * qn + math.sqrt(2) * EPS_ABS             # per-pair deviation of q / k from the class
    dk = EPS_REL * kn + math.sqrt(2) * EPS_ABS
    qn2, kn2 = qn + dq, kn + dk
    base = np.sum(qn2 * kn2 * (rot + dot + rot * dot))
    dev = np.sum(dq * kn + qn * dk + dq * dk)
    return SF2 * (base + dev)


# ----------------------------------------------------------------------------- tables
@dataclass
class GroupTable:
    L: int
    g: int
    heads: list                 # member heads with output
    klanes: list                # lanes of the cached key (non-zero k_proj rows, rope partners)
    kclasses: list = field(default_factory=list)   # list of 64-float vectors (content lanes zeroed)
    kcontent_norm: list = field(default_factory=list)  # per class: per-pair max content norm (32)
    koff: dict = field(default_factory=dict)        # frame offset -> set of class ids
    kseed: dict = field(default_factory=dict)       # seed-frame offset -> set of class ids
    qclasses: dict = field(default_factory=dict)    # head -> list of vectors (content zeroed)
    qcontent_norm: dict = field(default_factory=dict)  # head -> list of per-pair norms per class
    qoff: dict = field(default_factory=dict)        # head -> offset -> set of class ids


def _key(v):
    return np.asarray(v, dtype=np.float32).tobytes()


def split_content(v):
    v = np.array(v, dtype=np.float32) + np.float32(0.0)      # -0.0 -> +0.0 (classes by value)
    c = v.copy()
    nc = v.copy()
    for l in range(HD):
        if is_content_lane(l):
            nc[l] = 0.0
        else:
            c[l] = 0.0
    return nc, c


def build_tables(vm, captures):
    """captures: list of (capture dict, plen).  Returns {(L,g): GroupTable}."""
    tabs = {}
    for L, ly in enumerate(vm.layers):
        heads = [int(h) for h in ly['heads']]
        for g in range(2):
            mem = [h for h in heads if h // 7 == g]
            if not mem:
                continue
            kd = ly['kd'][g].cpu().numpy().tolist()
            tabs[(L, g)] = GroupTable(L, g, mem, kd)
    for cap, plen in captures:
        T = cap['K'][0].shape[1]
        for (L, g), tb in tabs.items():
            K = cap['K'][L][g]
            idx = {}
            for i, v in enumerate(tb.kclasses):
                idx[_key(v)] = i
            for p in range(plen - FRAME, T):
                nc, c = split_content(K[p])
                kk = _key(nc)
                if kk not in idx:
                    idx[kk] = len(tb.kclasses)
                    tb.kclasses.append(nc)
                    tb.kcontent_norm.append(np.zeros(HALF))
                ci = idx[kk]
                tb.kcontent_norm[ci] = np.maximum(tb.kcontent_norm[ci], pair_norms(c))
                if p >= plen:
                    tb.koff.setdefault((p - plen) % FRAME, set()).add(ci)
                else:
                    tb.kseed.setdefault(p - (plen - FRAME), set()).add(ci)
            hl = cap['heads'][L]
            for h in tb.heads:
                Q = cap['Q'][L][hl.index(h)]
                qs = tb.qclasses.setdefault(h, [])
                qn = tb.qcontent_norm.setdefault(h, [])
                qo = tb.qoff.setdefault(h, {})
                qidx = {_key(v): i for i, v in enumerate(qs)}
                for p in range(plen, T):
                    nc, c = split_content(Q[p])
                    kk = _key(nc)
                    if kk not in qidx:
                        qidx[kk] = len(qs)
                        qs.append(nc)
                        qn.append(np.zeros(HALF))
                    ci = qidx[kk]
                    qn[ci] = np.maximum(qn[ci], pair_norms(c))
                    qo.setdefault((p - plen) % FRAME, set()).add(ci)
    return tabs


CN_REL, CN_ABS = 2.0 ** -16, 1e-6   # stored content-norm bounds = observed max * (1 + CN_REL) + CN_ABS


def inflate_norms(tabs):
    """Content-lane norms vary with the address phasor (rounding); the tables store the observed maximum
    inflated by CN_REL/CN_ABS.  The analysis uses the stored bound and the runtime monitor enforces
    exactly the stored bound."""
    for tb in tabs.values():
        tb.kcontent_norm = [np.where(np.asarray(v) > 0, np.asarray(v) * (1 + CN_REL) + CN_ABS, 0.0)
                            for v in tb.kcontent_norm]
        tb.qcontent_norm = {h: [np.where(np.asarray(v) > 0, np.asarray(v) * (1 + CN_REL) + CN_ABS, 0.0)
                                for v in vs] for h, vs in tb.qcontent_norm.items()}
    return tabs


def tables_to_json(tabs):
    out = {}
    for (L, g), tb in tabs.items():
        out[f'{L},{g}'] = dict(
            L=L, g=g, heads=tb.heads, klanes=tb.klanes,
            kclasses=[np.asarray(v, np.float32).tolist() for v in tb.kclasses],
            kcontent_norm=[np.asarray(v).tolist() for v in tb.kcontent_norm],
            koff={str(o): sorted(s) for o, s in tb.koff.items()},
            kseed={str(o): sorted(s) for o, s in tb.kseed.items()},
            qclasses={str(h): [np.asarray(v, np.float32).tolist() for v in vs] for h, vs in tb.qclasses.items()},
            qcontent_norm={str(h): [np.asarray(v).tolist() for v in vs] for h, vs in tb.qcontent_norm.items()},
            qoff={str(h): {str(o): sorted(s) for o, s in d.items()} for h, d in tb.qoff.items()})
    return out


# ----------------------------------------------------------------------------- rules
def _content_bound(qcn, kcn):
    """max over rotations of the content pairs' contribution (|Re(q conj k e^{i phi})| <= |q||k|)"""
    return SF2 * float(np.sum(np.asarray(qcn) * np.asarray(kcn)))


PROMPT_LB = 1000.0     # nats; runtime-monitored lower bound of the best prompt (instruction-key) score
                       # of a fetch head (measured 4,110 / 8,220 on every generated row)


def prompt_heads(tb):
    """heads whose query has content lanes while no generated row of the group has key content:
    content CAMs over the prompt (instruction fetch).  Their best entry is a prompt row, never dropped."""
    if any(np.any(np.asarray(c) > 0) for c in tb.kcontent_norm):
        return []
    return [h for h in tb.heads if any(np.any(np.asarray(c) > 0) for c in tb.qcontent_norm[h])]


def tail_rule(tb, theta, etab, slack_margin=0.0):
    """For every key class: boolean bad[d] for d in [0, HMAX] (True = not provably zero-weight).
    Also returns the per-query-class tail lower bound used."""
    deltas = np.arange(HMAX + 1, dtype=np.float64)
    nl = len(tb.klanes)
    nk = len(tb.kclasses)
    bad = np.zeros((nk, HMAX + 1), dtype=bool)
    worst = np.full((nk, HMAX + 1), -np.inf)          # max over queries of (ub - (mlb - T_REQ))
    tails = {}
    qbad = {}
    phs = prompt_heads(tb)
    Kc = [np.asarray(v, np.float64) for v in tb.kclasses]
    Kn = [pair_norms(v) for v in tb.kclasses]
    for h in tb.heads:
        for o in range(FRAME):
            qids = tb.qoff[h].get(o, set())
            for qi in qids:
                q = np.asarray(tb.qclasses[h][qi], np.float64)
                qn = pair_norms(q)
                qcn = np.asarray(tb.qcontent_norm[h][qi])
                # lower bound of the best tail entry: for each tail distance, the min over the
                # classes that can sit there (variants at that frame offset), then the max over
                # distances.  An entry is dropped only at age >= A_MIN = 70 and only generated-frame
                # rows (pk >= plen) are dropped, so a query that can see a dropped entry sits at
                # pq >= plen + 70, i.e. in the third generated frame or later: its previous frame
                # is a generated frame (never the seed frame).
                best = -np.inf
                for d in range(0, o + FRAME + 1):
                    off = (o - d) % FRAME
                    cls = tb.koff.get(off, set())
                    if not cls:
                        continue
                    vals = []
                    for ci in cls:
                        s_ = score_curve(q, Kc[ci], theta, np.array([float(d)]))[0]
                        cb = _content_bound(qcn, tb.kcontent_norm[ci])
                        sl = slack(qn + qcn, Kn[ci] + np.asarray(tb.kcontent_norm[ci]), etab, nl)
                        vals.append(s_ - cb - sl)
                    best = max(best, min(vals))
                if h in phs:
                    best = max(best, PROMPT_LB)      # hypothesis H_P, checked by the runtime monitor
                tails[(h, o, qi)] = best
                for ci in range(nk):
                    s = score_curve(q, Kc[ci], theta, deltas)
                    cb = _content_bound(qcn, tb.kcontent_norm[ci])
                    sl = slack(qn + qcn, Kn[ci] + np.asarray(tb.kcontent_norm[ci]), etab, nl)
                    ub = s + cb + sl + slack_margin
                    w = ub - (best - T_REQ)
                    worst[ci] = np.maximum(worst[ci], w)
                    qbad[(h, qi, ci)] = qbad.get((h, qi, ci), np.zeros(HMAX + 1, bool)) | (w > 0)
    bad = worst > 0
    return bad, worst, tails, qbad


def min_age_table(bad):
    """For each class and entry position pk in [0, HMAX]: the smallest age a >= A_MIN such that no
    bad distance lies in [a, HMAX - pk]  (HMAX+1 = never)."""
    nk = bad.shape[0]
    out = np.full((nk, HMAX + 1), HMAX + 1, dtype=np.int64)
    pk = np.arange(HMAX + 1)
    hi = HMAX - pk
    for ci in range(nk):
        idx = np.where(bad[ci], np.arange(HMAX + 1), -1)
        lastbad = np.maximum.accumulate(idx)           # last bad distance <= x
        a = np.maximum(A_MIN, lastbad[hi] + 1)
        out[ci] = np.minimum(a, hi + 1)                # an age > HMAX - pk is never reached
    return out


def pair_rule(tb, theta, etab, a, b, qbad, gmax):
    """Memory-CAM pair rule.  margin[G] for G in [1, gmax] (nats): for every query class of every
    head and every distance delta_b in [0, HMAX - G] of the newer class-b entry, either the older
    class-a entry (at delta_b + G) is already tail-dominated for that query class at that distance
    (qbad False), or  s_b - s_a - slack >= margin[G].  The content lanes of the two keys (same
    address) cancel up to their cached difference, which the runtime charges separately.
    For G > gmax the older entry is tail-dominated at every distance >= gmax (checked: returns
    covered=True), so no pair margin is needed there."""
    nl = len(tb.klanes)
    ka = np.asarray(tb.kclasses[a], np.float64)
    kb = np.asarray(tb.kclasses[b], np.float64)
    kan, kbn = pair_norms(ka), pair_norms(kb)
    deltas = np.arange(HMAX + 1, dtype=np.float64)
    margin = np.full(gmax + 1, np.inf)
    covered = True
    for h in tb.heads:
        for qi, q in enumerate(tb.qclasses[h]):
            need = qbad.get((h, qi, a))
            if need is None or not need.any():
                continue
            if need[gmax:].any():
                covered = False
            q = np.asarray(q, np.float64)
            qn = pair_norms(q) + np.asarray(tb.qcontent_norm[h][qi])
            fa = score_curve(q, ka, theta, deltas)
            fb = score_curve(q, kb, theta, deltas)
            sl = slack(qn, kan + np.asarray(tb.kcontent_norm[a]), etab, nl) + \
                slack(qn, kbn + np.asarray(tb.kcontent_norm[b]), etab, nl)
            for G in range(1, gmax + 1):
                nd = need[G:]
                if not nd.any():
                    continue
                diff = (fb[:HMAX + 1 - G] - fa[G:])[nd]
                margin[G] = min(margin[G], float(diff.min()) - sl)
    return margin, covered
