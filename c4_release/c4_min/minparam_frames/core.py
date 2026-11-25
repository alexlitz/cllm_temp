"""Designed-cell transformer for the framed min-param machines.

A network is a token embedding table, a positional lane, a list of sublayers
(attention sublayer, then FFN sublayer, alternating) and an unembedding table.
Every weight is an explicit number held in a spec object; the census counts
them and the evaluators read them.  Nothing outside the weights computes
machine state: the host feeds token ids, the network returns logits, the host
takes the argmax and feeds it back.

Unit kinds (all elementwise after an affine read of the residual):
  relu    h = max(0, w.x + b)
  swiglu  h = silu(wg.x + bg) * (wu.x + bu)
  round   h = R(w.x + b), R(z) = (z + C) - C, the magic-constant rounding unit
          (section 555 of BLOG_SPEC; C = 1.5*2^52 in float64, 1.5*2^23 in float32)
  lin     h = w.x + b (a linear map; foldable into its consumers, kept explicit)
  sink    h = 1 / (1 + sum_j exp(w_j.x + b_j)), the softmax1 sink weight of a set
          of internal keys (the log-sink reciprocal of section 653)
Attention heads: logits_i = q.k_i - rho * (pos_q - pos_i), softmax1 (implicit zero
logit), output sum_i w_i v_i written through O.

Two evaluators share the same weights:
  dense  - every unit at every row, every head over every cached row.
  fast   - (a) step-scoped units are skipped on rows that are not step rows,
           (b) a head only sums over rows whose weight can be non-zero (its
           support index).  Both are claimed bit-identical to dense; the claim is
           checked by tests (identical emitted tokens and identical residuals).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import bisect

import numpy as np

Lin = List[Tuple[str, float]]          # [(lane, weight)]


@dataclass
class Unit:
    kind: str                           # relu | swiglu | round | lin | sink
    name: str
    w: Lin                              # affine read (relu/round/lin/swiglu-up)
    b: float = 0.0
    out: Lin = field(default_factory=list)
    gw: Lin = field(default_factory=list)   # swiglu gate read
    gb: float = 0.0
    keys: List[Tuple[Lin, float]] = field(default_factory=list)  # sink: [(w_j, b_j)]
    step: bool = False                  # scoped to step rows (fast evaluator may skip)
    role: str = ""


@dataclass
class Head:
    name: str
    q: List[Tuple[Lin, float]]          # per q/k dim: (read, bias)
    k: List[Tuple[Lin, float]]
    v: List[Lin]                        # per v dim: read
    o: List[Lin]                        # per v dim: [(out lane, weight)]
    rho: float = 0.0                    # ALiBi slope
    step: bool = False                  # query scoped to step rows
    support: str = "flag"               # flag | cam | dense  (fast evaluator index)
    flag_dim: int = -1                  # k dim whose non-zero marks support rows
    cam_dims: Tuple[int, ...] = ()      # k dims that must equal the query's for support
    cam_qdims: Tuple[int, ...] = ()     # q dims carrying the query address
    cam_qscale: float = 1.0
    role: str = ""


class Spec:
    def __init__(self, dtype, vocab: int, round_c: float):
        self.dtype = dtype
        self.vocab = vocab
        self.round_c = round_c
        self.lanes: Dict[str, int] = {}
        self.ready: Dict[str, int] = {}     # lane -> sublayer index after which it is valid
        self.embed: Dict[int, Lin] = {}     # local token id -> lane writes
        self.pos_lane: Optional[str] = None
        self.sub: List[list] = []           # sublayer list: even = attn heads, odd = ffn units
        self.unembed: Dict[int, Tuple[Lin, float]] = {}
        self.out_ids: List[int] = []        # local ids covered by the unembedding
        self.read_at: Dict[str, int] = {}   # lane -> earliest sublayer that reads it
        self.step_lane: Optional[str] = None  # step-scoped cells are scheduled after it

    # ------------------------------------------------------------ building --
    def lane(self, name: str, ready: int = -1) -> str:
        assert name not in self.lanes, name
        self.lanes[name] = len(self.lanes)
        self.ready[name] = ready
        return name

    def _slot(self, reads: Sequence[str], attn: bool) -> int:
        lvl = max([self.ready[r] for r in reads] + [-1])
        s = lvl + 1
        if attn and s % 2 == 1:
            s += 1
        if not attn and s % 2 == 0:
            s += 1
        while len(self.sub) <= s:
            self.sub.append([])
        return s

    def add_unit(self, u: Unit, out_lanes: Sequence[str]):
        reads = [l for l, _ in u.w] + [l for l, _ in u.gw] + \
                [l for kw, _ in u.keys for l, _ in kw]
        for r in reads:
            assert r in self.lanes, (u.name, r)
        dep = reads + ([self.step_lane] if u.step and self.step_lane else [])
        s = self._slot(dep, attn=False)
        self.sub[s].append(u)
        self._note(reads, out_lanes, s, u.name)
        for ol in out_lanes:
            if ol not in self.lanes:
                self.lane(ol)
            self.ready[ol] = max(self.ready[ol], s)
        return s

    def add_head(self, h: Head, out_lanes: Sequence[str]):
        reads = [l for d in h.q for l, _ in d[0]] + [l for d in h.k for l, _ in d[0]] + \
                [l for d in h.v for l, _ in d]
        for r in reads:
            assert r in self.lanes, (h.name, r)
        dep = reads + ([self.step_lane] if h.step and self.step_lane else [])
        s = self._slot(dep, attn=True)
        self.sub[s].append(h)
        self._note(reads, out_lanes, s, h.name)
        for ol in out_lanes:
            if ol not in self.lanes:
                self.lane(ol)
            self.ready[ol] = max(self.ready[ol], s)
        return s

    def _note(self, reads, outs, s, name):
        for ol in outs:
            r = self.read_at.get(ol)
            assert r is None or r > s, f"{name} writes {ol} at sublayer {s} after a reader at {r}"
        for rl in reads:
            self.read_at[rl] = min(self.read_at.get(rl, 10 ** 9), s)

    # -------------------------------------------------------------- census --
    def census(self) -> dict:
        """Non-zero weights.  unrolled = every physical position; stored = the
        same, but cells with an identical weight-value signature (same kind, same
        numbers, different lanes) counted once (weight tying across replicas)."""
        groups: Dict[str, int] = {}
        sigs: Dict[str, set] = {}
        distinct = set()

        def add(group: str, sig: tuple, values: List[float]):
            vals = [float(v) for v in values if v != 0.0]
            groups[group] = groups.get(group, 0) + len(vals)
            sigs.setdefault(group, set())
            key = (sig[0], tuple(vals))
            if key not in sigs[group]:
                sigs[group].add(key)
            for v in vals:
                distinct.add(round(v, 12))

        for tok, wr in self.embed.items():
            add("embed", ("emb", tok), [w for _, w in wr])
        if self.pos_lane:
            add("embed", ("pos",), [1.0])
        for i, layer in enumerate(self.sub):
            for c in layer:
                if isinstance(c, Head):
                    vals = []
                    for rd, bias in c.q + c.k:
                        vals += [w for _, w in rd] + [bias]
                    for rd in c.v:
                        vals += [w for _, w in rd]
                    for od in c.o:
                        vals += [w for _, w in od]
                    vals.append(c.rho)
                    add(c.role or c.name, ("head",), vals)
                else:
                    vals = [w for _, w in c.w] + [c.b] + [w for _, w in c.out]
                    if c.kind == "swiglu":
                        vals += [w for _, w in c.gw] + [c.gb]
                    if c.kind == "sink":
                        for kw, kb in c.keys:
                            vals += [w for _, w in kw] + [kb]
                    if c.kind == "round":
                        vals.append(self.round_c)
                    add(c.role or c.name, (c.kind,), vals)
        for tok, (wr, b) in self.unembed.items():
            add("unembed", ("une", tok), [w for _, w in wr] + [b])
        unrolled = sum(groups.values())
        stored = 0
        stored_groups = {}
        for g, ss in sigs.items():
            n = sum(len(v) for _, v in ss)
            stored_groups[g] = n
            stored += n
        n_heads = sum(isinstance(c, Head) for L in self.sub for c in L)
        n_units = sum(not isinstance(c, Head) for L in self.sub for c in L)
        return dict(unrolled=unrolled, stored=stored, distinct=len(distinct),
                    lanes=len(self.lanes), sublayers=len(self.sub),
                    layers=(len(self.sub) + 1) // 2, heads=n_heads, ffn_units=n_units,
                    groups=dict(sorted(groups.items())),
                    stored_groups=dict(sorted(stored_groups.items())))

    def fingerprint(self) -> str:
        """sha256 over every weight, lane name, sublayer placement and constant."""
        import hashlib, json
        def ser(c):
            d = dict(c.__dict__)
            return json.dumps(d, sort_keys=True, default=str)
        h = hashlib.sha256()
        h.update(json.dumps([str(self.dtype), self.vocab, self.round_c, self.lanes,
                             sorted(self.embed.items()), self.pos_lane,
                             sorted(self.unembed.items()), self.out_ids],
                            sort_keys=True, default=str).encode())
        for i, L in enumerate(self.sub):
            for c in L:
                h.update(f"{i}:".encode() + ser(c).encode())
        return h.hexdigest()

    # -------------------------------------------------------------- compile --
    def compile(self):
        return Compiled(self)


def _vec(D, rd: Lin, idx: Dict[str, int], dtype):
    v = np.zeros(D, dtype=dtype)
    for l, w in rd:
        v[idx[l]] += w
    return v


class Compiled:
    """Dense matrices for evaluation (built from the spec's sparse weights)."""

    def __init__(self, spec: Spec):
        self.spec = spec
        dt = spec.dtype
        idx = spec.lanes
        D = len(idx)
        self.D = D
        self.E = np.zeros((spec.vocab, D), dtype=dt)
        for tok, wr in spec.embed.items():
            for l, w in wr:
                self.E[tok, idx[l]] += w
        self.pos = idx[spec.pos_lane] if spec.pos_lane else None
        self.layers = []
        for s, layer in enumerate(spec.sub):
            if s % 2 == 0:
                heads = []
                for h in layer:
                    Q = np.stack([_vec(D, rd, idx, dt) for rd, _ in h.q])
                    qb = np.array([b for _, b in h.q], dtype=dt)
                    K = np.stack([_vec(D, rd, idx, dt) for rd, _ in h.k])
                    kb = np.array([b for _, b in h.k], dtype=dt)
                    V = np.stack([_vec(D, rd, idx, dt) for rd in h.v])
                    O = np.zeros((D, len(h.o)), dtype=dt)
                    for j, od in enumerate(h.o):
                        for l, w in od:
                            O[idx[l], j] += w
                    heads.append(dict(h=h, Q=Q, qb=qb, K=K, kb=kb, V=V, O=O,
                                      rho=dt(h.rho)))
                if heads:
                    qo = np.cumsum([0] + [hd["Q"].shape[0] for hd in heads])
                    ko = np.cumsum([0] + [hd["K"].shape[0] for hd in heads])
                    vo = np.cumsum([0] + [hd["V"].shape[0] for hd in heads])
                    for i, hd in enumerate(heads):
                        hd["qs"], hd["ks"], hd["vs"] = (slice(qo[i], qo[i + 1]),
                                                        slice(ko[i], ko[i + 1]),
                                                        slice(vo[i], vo[i + 1]))
                    heads = dict(heads=heads, Q=np.concatenate([hd["Q"] for hd in heads]),
                                 qb=np.concatenate([hd["qb"] for hd in heads]),
                                 K=np.concatenate([hd["K"] for hd in heads]),
                                 kb=np.concatenate([hd["kb"] for hd in heads]),
                                 V=np.concatenate([hd["V"] for hd in heads]))
                else:
                    heads = dict(heads=[])
                self.layers.append(("attn", heads))
            else:
                ns = [u for u in layer if not u.step]
                self.layers.append(("ffn", dict(all=_pack(layer, D, idx, dt),
                                                ns=_pack(ns, D, idx, dt))))
        U = np.zeros((len(spec.out_ids), D), dtype=dt)
        ub = np.zeros(len(spec.out_ids), dtype=dt)
        for j, tok in enumerate(spec.out_ids):
            wr, b = spec.unembed[tok]
            for l, w in wr:
                U[j, idx[l]] += w
            ub[j] = b
        self.U, self.ub = U, ub
        self.out_ids = np.array(spec.out_ids)


def _pack(units, D, idx, dt):
    H = len(units)
    Win = np.zeros((H, D), dtype=dt)
    bin_ = np.zeros(H, dtype=dt)
    Wg = np.zeros((H, D), dtype=dt)
    bg = np.zeros(H, dtype=dt)
    Wout = np.zeros((D, H), dtype=dt)
    kinds = []
    sinks = []
    for i, u in enumerate(units):
        for l, w in u.w:
            Win[i, idx[l]] += w
        bin_[i] = u.b
        for l, w in u.gw:
            Wg[i, idx[l]] += w
        bg[i] = u.gb
        for l, w in u.out:
            Wout[idx[l], i] += w
        kinds.append(u.kind)
        if u.kind == "sink":
            Ks = np.stack([_vec(D, kw, idx, dt) for kw, _ in u.keys])
            kbs = np.array([kb for _, kb in u.keys], dtype=dt)
            sinks.append((i, Ks, kbs))
    kinds = np.array(kinds, dtype=object)
    sw = kinds == "swiglu"
    return dict(H=H, Win=Win, b=bin_, Wg=Wg[sw], bg=bg[sw], Wout=Wout,
                relu=np.nonzero(kinds == "relu")[0], sw=np.nonzero(sw)[0],
                rnd=np.nonzero(kinds == "round")[0], lin=np.nonzero(kinds == "lin")[0],
                sinks=sinks)


def silu(z):
    with np.errstate(over="ignore"):
        return z / (1.0 + np.exp(-z))


class Runner:
    """Token-by-token causal evaluation with a per-head key/value cache.

    feed(token) processes ONE token (one forward) and returns the argmax local id.
    """

    def __init__(self, net: Compiled, mode: str = "fast", step_lane: str = "IS_STEP",
                 cap: int = 4096, record: bool = False):
        assert mode in ("dense", "fast")
        self.net = net
        self.mode = mode
        self.dt = net.spec.dtype
        self.C = self.dt(net.spec.round_c)
        self.step_idx = net.spec.lanes.get(step_lane)
        self.n = 0
        self.cap = cap
        self.record = record
        self.residuals = []
        self.cache = []
        for kind, layer in net.layers:
            if kind == "attn":
                lc = []
                for hd in layer["heads"]:
                    dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                    if mode == "dense":
                        lc.append(dict(K=np.zeros((cap, dk), self.dt),
                                       V=np.zeros((cap, dv), self.dt)))
                    else:   # fast: only support rows are kept (others weigh exactly 0)
                        lc.append(dict(rows=[], Ks=[], Vs=[], cam={}))
                self.cache.append(lc)
            else:
                self.cache.append(None)
        self.pos = np.zeros(cap, self.dt)

    def _grow(self):
        new = self.cap * 2
        for lc in self.cache:
            if lc is None:
                continue
            for c in lc:
                if "K" not in c:
                    continue
                K = np.zeros((new, c["K"].shape[1]), self.dt); K[:self.cap] = c["K"]; c["K"] = K
                V = np.zeros((new, c["V"].shape[1]), self.dt); V[:self.cap] = c["V"]; c["V"] = V
        p = np.zeros(new, self.dt); p[:self.cap] = self.pos; self.pos = p
        self.cap = new

    def feed(self, tok: int) -> int:
        net, dt = self.net, self.dt
        fast = self.mode == "fast"
        if self.n >= self.cap:
            self._grow()
        r = self.n
        x = net.E[tok].copy()
        if net.pos is not None:
            x[net.pos] += dt(r)
        self.pos[r] = r
        for li, (kind, layer) in enumerate(net.layers):
            if kind == "attn":
                delta = None
                step_row = None
                if not layer["heads"]:
                    continue
                kall = layer["K"] @ x + layer["kb"]
                vall = layer["V"] @ x
                qall = None
                for hi, hd in enumerate(layer["heads"]):
                    c = self.cache[li][hi]
                    h = hd["h"]
                    k = kall[hd["ks"]]
                    v = vall[hd["vs"]]
                    if not fast:
                        c["K"][r] = k
                        c["V"][r] = v
                    elif k[h.flag_dim] != 0:
                        if k[h.flag_dim] != 1:
                            raise AssertionError(f"{h.name}: support flag {k[h.flag_dim]} != 1")
                        c["rows"].append(r); c["Ks"].append(k.copy()); c["Vs"].append(v.copy())
                        if h.support == "cam":
                            key = tuple(k[list(h.cam_dims)].tolist())
                            c["cam"].setdefault(key, []).append(len(c["rows"]) - 1)
                    if h.step and fast:
                        if step_row is None:
                            step_row = self._is_step(x)
                        if not step_row:
                            continue
                    if qall is None:
                        qall = layer["Q"] @ x + layer["qb"]
                    q = qall[hd["qs"]]
                    if not fast:
                        K = c["K"][:r + 1]; V = c["V"][:r + 1]; P = self.pos[:r + 1]
                    else:
                        if h.support == "flag":
                            sel = range(len(c["rows"]))
                        else:
                            qa = q[list(h.cam_qdims)] * dt(h.cam_qscale)
                            sel = c["cam"].get(tuple(qa.tolist()), [])
                        if not len(sel):
                            continue          # softmax1: only the sink -> output exactly 0
                        sel = self._window(sel, h, c)
                        K = np.stack([c["Ks"][i] for i in sel])
                        V = np.stack([c["Vs"][i] for i in sel])
                        P = np.array([c["rows"][i] for i in sel], dtype=dt)
                    logits = K @ q - hd["rho"] * (dt(r) - P)
                    m = max(dt(0.0), logits.max())
                    e = np.exp(logits - m)
                    den = np.exp(-m) + e.sum()
                    out = (e / den) @ V
                    if delta is None:
                        delta = hd["O"] @ out
                    else:
                        delta += hd["O"] @ out
                if delta is not None:
                    x = x + delta
            else:
                L = layer["all"]
                if fast and not self._is_step(x):
                    L = layer["ns"]
                if L["H"] == 0:
                    continue
                pre = L["Win"] @ x + L["b"]
                h = np.zeros_like(pre)
                if len(L["relu"]):
                    h[L["relu"]] = np.maximum(pre[L["relu"]], 0)
                if len(L["lin"]):
                    h[L["lin"]] = pre[L["lin"]]
                if len(L["rnd"]):
                    h[L["rnd"]] = (pre[L["rnd"]] + self.C) - self.C
                if len(L["sw"]):
                    g = L["Wg"] @ x + L["bg"]
                    h[L["sw"]] = silu(g) * pre[L["sw"]]
                for (i, Ks, kbs) in L["sinks"]:
                    lg = Ks @ x + kbs
                    m = max(dt(0.0), lg.max())
                    h[i] = np.exp(-m) / (np.exp(-m) + np.exp(lg - m).sum())
                x = x + L["Wout"] @ h
        if self.record:
            self.residuals.append(x.copy())
        self.last_x = x
        logits = net.U @ x + net.ub
        self.n += 1
        return int(net.out_ids[int(np.argmax(logits))])

    def _window(self, idx, h, c):
        """Support rows whose weight can be non-zero.  Every support row has flag
        value exactly 1 (asserted), so its logit is T/2 - rho*dist (+ an exact-match
        content term that is 0 on the support); a row more than WINDOW/rho positions
        behind the latest support row trails it by > 800 logits and its exp()
        underflows to exactly 0.0 in both float64 and float32."""
        rows = c["rows"]
        if h.rho > 0 and len(idx) > 1:
            lim = rows[idx[-1]] - int(800.0 / float(h.rho)) - 1
            lo = len(idx) - 1
            while lo > 0 and rows[idx[lo - 1]] >= lim:
                lo -= 1
            return list(idx[lo:])
        return list(idx)

    def truncate(self, n: int):
        """Drop rows >= n from the cache (speculation rollback)."""
        assert 0 <= n <= self.n
        if self.mode == "fast":
            for lc in self.cache:
                if lc is None:
                    continue
                for c in lc:
                    k = bisect.bisect_left(c["rows"], n)
                    del c["rows"][k:], c["Ks"][k:], c["Vs"][k:]
                    if c["cam"]:
                        for key in list(c["cam"]):
                            c["cam"][key] = [i for i in c["cam"][key] if i < k]
                            if not c["cam"][key]:
                                del c["cam"][key]
        if self.record:
            del self.residuals[n:]
        self.n = n

    def _is_step(self, x) -> bool:
        return self.step_idx is not None and x[self.step_idx] != 0
