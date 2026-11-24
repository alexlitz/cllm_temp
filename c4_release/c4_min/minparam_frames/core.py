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
        s = self._slot(reads, attn=False)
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
        s = self._slot(reads, attn=True)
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
                self.layers.append(("attn", heads))
            else:
                units = layer
                H = len(units)
                Win = np.zeros((H, D), dtype=dt)
                bin_ = np.zeros(H, dtype=dt)
                Wg = np.zeros((H, D), dtype=dt)
                bg = np.zeros(H, dtype=dt)
                Wout = np.zeros((D, H), dtype=dt)
                kinds = []
                step = np.array([u.step for u in units], dtype=bool)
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
                kinds = np.array(kinds)
                self.layers.append(("ffn", dict(Win=Win, b=bin_, Wg=Wg, bg=bg, Wout=Wout,
                                                relu=kinds == "relu", sw=kinds == "swiglu",
                                                rnd=kinds == "round", lin=kinds == "lin",
                                                sinks=sinks, step=step,
                                                nonstep=~step)))
        U = np.zeros((len(spec.out_ids), D), dtype=dt)
        ub = np.zeros(len(spec.out_ids), dtype=dt)
        for j, tok in enumerate(spec.out_ids):
            wr, b = spec.unembed[tok]
            for l, w in wr:
                U[j, idx[l]] += w
            ub[j] = b
        self.U, self.ub = U, ub
        self.out_ids = np.array(spec.out_ids)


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
                for hd in layer:
                    dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                    lc.append(dict(K=np.zeros((cap, dk), self.dt), V=np.zeros((cap, dv), self.dt),
                                   flag_rows=[], cam={}))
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
                K = np.zeros((new, c["K"].shape[1]), self.dt); K[:self.cap] = c["K"]; c["K"] = K
                V = np.zeros((new, c["V"].shape[1]), self.dt); V[:self.cap] = c["V"]; c["V"] = V
        p = np.zeros(new, self.dt); p[:self.cap] = self.pos; self.pos = p
        self.cap = new

    def feed(self, tok: int) -> int:
        net, dt = self.net, self.dt
        if self.n >= self.cap:
            self._grow()
        r = self.n
        x = net.E[tok].copy()
        if net.pos is not None:
            x[net.pos] += dt(r)
        self.pos[r] = r
        is_step = None
        for li, (kind, layer) in enumerate(net.layers):
            if kind == "attn":
                if is_step is None and self.step_idx is not None:
                    pass
                delta = np.zeros_like(x)
                for hi, hd in enumerate(layer):
                    c = self.cache[li][hi]
                    h = hd["h"]
                    k = hd["K"] @ x + hd["kb"]
                    v = hd["V"] @ x
                    c["K"][r] = k
                    c["V"][r] = v
                    if self.mode == "fast":
                        if h.support in ("flag", "cam") and k[h.flag_dim] != 0:
                            if h.support == "flag":
                                c["flag_rows"].append(r)
                            else:
                                key = tuple(k[list(h.cam_dims)].tolist())
                                c["cam"].setdefault(key, []).append(r)
                    if h.step and self.mode == "fast" and not self._is_step(x):
                        continue
                    q = hd["Q"] @ x + hd["qb"]
                    if self.mode == "dense" or h.support == "dense":
                        rows = slice(0, r + 1)
                        K = c["K"][rows]; V = c["V"][rows]; P = self.pos[rows]
                    else:
                        if h.support == "flag":
                            idx = c["flag_rows"]
                        else:
                            qa = q[list(h.cam_qdims)] * dt(h.cam_qscale)
                            idx = c["cam"].get(tuple(qa.tolist()), [])
                        if not idx:
                            continue          # softmax1: only the sink -> output exactly 0
                        idx = np.asarray(idx)
                        K = c["K"][idx]; V = c["V"][idx]; P = self.pos[idx]
                    logits = K @ q - hd["rho"] * (dt(r) - P)
                    m = max(dt(0.0), logits.max())
                    e = np.exp(logits - m)
                    den = np.exp(-m) + e.sum()
                    out = (e / den) @ V
                    delta += hd["O"] @ out
                x = x + delta
            else:
                L = layer
                if self.mode == "fast" and not self._is_step(x):
                    rows = L["nonstep"]
                else:
                    rows = None
                pre = L["Win"] @ x + L["b"]
                h = np.zeros_like(pre)
                h[L["relu"]] = np.maximum(pre[L["relu"]], 0)
                h[L["lin"]] = pre[L["lin"]]
                if L["rnd"].any():
                    h[L["rnd"]] = (pre[L["rnd"]] + self.C) - self.C
                if L["sw"].any():
                    g = L["Wg"][L["sw"]] @ x + L["bg"][L["sw"]]
                    h[L["sw"]] = silu(g) * pre[L["sw"]]
                for (i, Ks, kbs) in L["sinks"]:
                    lg = Ks @ x + kbs
                    m = max(dt(0.0), lg.max())
                    h[i] = np.exp(-m) / (np.exp(-m) + np.exp(lg - m).sum())
                if rows is not None:
                    h = np.where(rows, h, 0)
                x = x + L["Wout"] @ h
        if self.record:
            self.residuals.append(x.copy())
        self.last_x = x
        logits = net.U @ x + net.ub
        self.n += 1
        return int(net.out_ids[int(np.argmax(logits))])

    def _is_step(self, x) -> bool:
        return self.step_idx is not None and x[self.step_idx] != 0
