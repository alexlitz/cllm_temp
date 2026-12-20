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
    dcap: int = 0                       # >0: ALiBi distance clipped to min(d, dcap) (T5-style cap)


class Spec:
    def __init__(self, dtype, vocab: int, round_c: float):
        self.dtype = dtype
        self.vocab = vocab
        self.round_c = round_c
        self.lanes: Dict[str, int] = {}
        self.ready: Dict[str, int] = {}     # lane -> sublayer index after which it is valid
        self.embed: Dict[int, Lin] = {}     # local token id -> lane writes
        self.pos_lane: Optional[str] = None
        self.pos_mod: Optional[int] = None  # positional lane = row mod pos_mod (None: = row)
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
        extra = {}
        if getattr(self, "moe", None):
            from .moe import census_moe
            extra["moe"] = census_moe(self)
            rw = extra["moe"]["router_weights"]
            groups["router"] = rw
            unrolled += rw
            stored += rw
        return dict(**extra, unrolled=unrolled, stored=stored, distinct=len(distinct),
                    lanes=len(self.lanes), sublayers=len(self.sub),
                    layers=(len(self.sub) + 1) // 2, heads=n_heads, ffn_units=n_units,
                    groups=dict(sorted(groups.items())),
                    stored_groups=dict(sorted(stored_groups.items())))

    def fingerprint(self) -> str:
        """sha256 over every weight, lane name, sublayer placement and constant."""
        import hashlib, json
        def ser(c):
            d = dict(c.__dict__)
            if isinstance(c, Head) and not d.get("dcap"):
                d.pop("dcap", None)         # pre-unbounded builds keep their fingerprints
            return json.dumps(d, sort_keys=True, default=str)
        h = hashlib.sha256()
        hdr = [str(self.dtype), self.vocab, self.round_c, self.lanes,
               sorted(self.embed.items()), self.pos_lane,
               sorted(self.unembed.items()), self.out_ids]
        if self.pos_mod:
            hdr.append(["pos_mod", self.pos_mod])
        moe = getattr(self, "moe", None)
        if moe:                         # MoE organisation (moe.py, opt-in; absent by default)
            hdr.append(["moe", sorted(moe["assign"].items(), key=lambda kv: kv[0]),
                        moe["families"], sorted((k, v) for k, v in moe["routers"].items())])
        h.update(json.dumps(hdr, sort_keys=True, default=str).encode())
        for i, L in enumerate(self.sub):
            for c in L:
                h.update(f"{i}:".encode() + ser(c).encode())
        return h.hexdigest()

    # -------------------------------------------------------------- compile --
    def compile(self, plan=None):
        """plan: None (every cell in the spec dtype) or {FFN unit name: 'fp32'|'fp64'} -- a
        mixed-precision evaluation (llmvm-mixed, docs/LLMVM_MIXED.md section 5.2): the 'fp32'
        cells of every FFN sublayer read the residual cast to float32, evaluate in float32
        (round cells with 1.5*2^23) and their float32 output is added to the residual."""
        return Compiled(self, plan=plan)


def _vec(D, rd: Lin, idx: Dict[str, int], dtype):
    v = np.zeros(D, dtype=dtype)
    for l, w in rd:
        v[idx[l]] += w
    return v


class Compiled:
    """Dense matrices for evaluation (built from the spec's sparse weights)."""

    def __init__(self, spec: Spec, plan=None):
        self.spec = spec
        dt = spec.dtype
        self.plan = plan
        if plan is not None:
            assert dt == np.float64, "mixed-precision plan needs a float64 spec"
            self.C32 = np.float32(1.5 * 2 ** 23)
        idx = spec.lanes
        D = len(idx)
        self.D = D
        self.E = np.zeros((spec.vocab, D), dtype=dt)
        for tok, wr in spec.embed.items():
            for l, w in wr:
                self.E[tok, idx[l]] += w
        self.pos = idx[spec.pos_lane] if spec.pos_lane else None
        self.pos_mod = spec.pos_mod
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
            elif plan is not None:
                # mixed-precision plan: separate packs, so an evaluator that does not know the
                # plan fails (KeyError on "all") instead of silently dropping cells
                d = dict(cells=[], cells32=[])
                for tag, pdt in (("p64", dt), ("p32", np.float32)):
                    units = [u for u in layer if (plan[u.name] == "fp32") == (tag == "p32")]
                    d["cells" if tag == "p64" else "cells32"] = units
                    d[tag] = dict(all=_pack(units, D, idx, pdt),
                                  ns=_pack([u for u in units if not u.step], D, idx, pdt))
                moe = getattr(spec, "moe", None)
                if moe and s in moe["routers"]:
                    # MoE under the plan: the router is evaluated on the float64 residual; per route
                    # one mask per pack, over that pack's units ("all" order of the pack)
                    R_ = _router(moe, s, layer, D, idx, dt)
                    asg = moe["assign"]
                    for tag, key in (("p64", "cells"), ("p32", "cells32")):
                        R_["masks_" + tag] = [np.array([(not u.step) or asg.get(u.name) is None
                                                        or asg.get(u.name) == e for u in d[key]], bool)
                                              for e in R_["experts"]]
                    d["route"] = R_
                self.layers.append(("ffn", d))
            else:
                ns = [u for u in layer if not u.step]
                d = dict(all=_pack(layer, D, idx, dt), ns=_pack(ns, D, idx, dt))
                moe = getattr(spec, "moe", None)
                if moe and s in moe["routers"]:
                    d["route"] = _router(moe, s, layer, D, idx, dt)
                self.layers.append(("ffn", d))
        U = np.zeros((len(spec.out_ids), D), dtype=dt)
        ub = np.zeros(len(spec.out_ids), dtype=dt)
        for j, tok in enumerate(spec.out_ids):
            wr, b = spec.unembed[tok]
            for l, w in wr:
                U[j, idx[l]] += w
            ub[j] = b
        self.U, self.ub = U, ub
        self.out_ids = np.array(spec.out_ids)


def _router(moe, s, layer, D, idx, dt):
    """MoE layer s: router matrix (routes x D) + bias, and per route the mask over the layer's
    units ("all" pack order): non-step units, shared step units, and the route's expert."""
    r = moe["routers"][s]
    ex = r["experts"]
    Wr = np.stack([_vec(D, r["W"].get(e, []), idx, dt) for e in ex])
    br = np.array([r["b"][e] for e in ex], dtype=dt)
    asg = moe["assign"]
    masks = []
    for e in ex:
        masks.append(np.array([(not u.step) or asg.get(u.name) is None or asg.get(u.name) == e
                               for u in layer], bool))
    return dict(experts=ex, Wr=Wr, br=br, masks=masks)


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


def _units_vec(L, x, C, mask=None):
    """one row through a pack in the pack's dtype (x already in that dtype): Wout @ h
    (mask: MoE top-1 gate over the pack's units -- the other experts' outputs x 0)"""
    pre = L["Win"] @ x + L["b"]
    h = np.zeros_like(pre)
    if len(L["relu"]):
        h[L["relu"]] = np.maximum(pre[L["relu"]], 0)
    if len(L["lin"]):
        h[L["lin"]] = pre[L["lin"]]
    if len(L["rnd"]):
        h[L["rnd"]] = (pre[L["rnd"]] + C) - C
    if len(L["sw"]):
        g = L["Wg"] @ x + L["bg"]
        h[L["sw"]] = silu(g) * pre[L["sw"]]
    for (i, Ks, kbs) in L["sinks"]:
        lg = Ks @ x + kbs
        m = max(x.dtype.type(0.0), lg.max())
        h[i] = np.exp(-m) / (np.exp(-m) + np.exp(lg - m).sum())
    if mask is not None:
        h = np.where(mask, h, x.dtype.type(0.0))
    return L["Wout"] @ h


def silu(z):
    with np.errstate(over="ignore"):
        return z / (1.0 + np.exp(-z))


class Runner:
    """Token-by-token causal evaluation with a per-head key/value cache.

    feed(token) processes ONE token (one forward) and returns the argmax local id.

    Positions.  The row index r = start_pos + (number of tokens fed so far) is an unbounded
    Python integer.  It enters the network in exactly two ways: the positional lane
    (x[P] = r, or r mod pos_mod for the unbounded builds) and each head's ALiBi distance
    d = r - r_i, computed as an exact integer and clipped to dcap where the head has one,
    then converted to the network dtype.  (Before the unbounded builds the distance was
    formed as dtype(r) - dtype(r_i); the two agree bit for bit while both rows are exactly
    representable, i.e. always in float64 and below 2^24 in float32.)

    evict (fast mode only): proven-exact KV eviction (docs/FRAMES_UNBOUNDED_EVICTION.md):
      (D) dominance: when a support row j is appended to a head with rho > 0, every cached
          entry i with a bit-identical key and j - r_i >= gmin(head) is dropped; its softmax
          weight is exactly 0 for every later query (proofs/check_unbounded.py);
      (Z) zero words: a memory-head entry whose value is exactly 0 and that is the only entry
          with its key is not kept: reading it gives exactly 0, the same as a miss.
    Non-support rows (flag 0) are never cached in fast mode (weight exactly 0, check_heads).
    evict_log keeps what (D) dropped so truncate() (speculation rollback) can restore it.
    """

    def __init__(self, net: Compiled, mode: str = "fast", step_lane: str = "IS_STEP",
                 cap: int = 4096, record: bool = False, evict: bool = False,
                 start_pos: int = 0, evict_log: bool = False, moe: str = "routed"):
        assert mode in ("dense", "fast")
        assert moe in ("routed", "ungated")
        self.moe = moe                  # MoE nets: "routed" (top-1 expert; others give 0) or
        self.routes = []                # "ungated" (every cell, = the non-MoE network)
        assert not (evict and mode != "fast"), "eviction is implemented on the fast cache"
        self.net = net
        self.mode = mode
        self.dt = net.spec.dtype
        self.C = self.dt(net.spec.round_c)
        self.step_idx = net.spec.lanes.get(step_lane)
        self.start = int(start_pos)
        self.n = 0
        self.cap = cap
        self.record = record
        self.residuals = []
        self.cache = []
        self.evict = evict
        self.evict_log = evict_log
        self.log = []                   # (row j that evicted, li, hi, bucket key, entry)
        self.n_dom = 0                  # entries dropped by (D)
        self.n_zero = 0                 # entries not kept by (Z)
        self.gmin = {}
        if evict:
            from .evict import dominance_gap
        for li, (kind, layer) in enumerate(net.layers):
            if kind == "attn":
                lc = []
                for hi, hd in enumerate(layer["heads"]):
                    dk, dv = hd["K"].shape[0], hd["V"].shape[0]
                    if mode == "dense":
                        lc.append(dict(K=np.zeros((cap, dk), self.dt),
                                       V=np.zeros((cap, dv), self.dt)))
                    else:   # fast: only support rows are kept (others weigh exactly 0)
                        lc.append(dict(ents=[], cam={}, n=0))
                    if evict and hd["h"].rho > 0:
                        self.gmin[(li, hi)] = dominance_gap(hd["h"], self.dt)
                self.cache.append(lc)
            else:
                self.cache.append(None)
        if mode == "dense":
            self.rowpos = np.zeros(cap, np.int64)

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
        p = np.zeros(new, np.int64); p[:self.cap] = self.rowpos; self.rowpos = p
        self.cap = new

    # ------------------------------------------------------------ fast cache --
    def _bucket(self, h, c, k):
        if h.support == "cam":
            key = tuple(k[list(h.cam_dims)].tolist())
            return key, c["cam"].setdefault(key, [])
        return None, c["ents"]

    def _insert(self, li, hi, h, c, r, k, v):
        key, bucket = self._bucket(h, c, k)
        if self.evict and h.rho > 0:
            g = self.gmin[(li, hi)]
            kb = k.tobytes()
            keep = []
            for e in bucket:
                if r - e[0] >= g and e[1].tobytes() == kb:          # (D)
                    self.n_dom += 1
                    c["n"] -= 1
                    if self.evict_log:
                        self.log.append((r, li, hi, key, e))
                else:
                    keep.append(e)
            if len(keep) != len(bucket):
                bucket[:] = keep
            if h.role == "memory" and not np.any(v) and \
                    not any(e[1].tobytes() == kb for e in bucket):   # (Z)
                self.n_zero += 1
                if key is not None and not bucket:
                    del c["cam"][key]
                return
        bucket.append((r, k, v))
        c["n"] += 1

    def _select(self, h, c, q, r):
        dt = self.dt
        if h.support == "flag":
            ents = c["ents"]
        else:
            qa = q[list(h.cam_qdims)] * dt(h.cam_qscale)
            ents = c["cam"].get(tuple(qa.tolist()), ())
        if not ents:
            return None
        if not self.evict:
            ents = self._window(ents, h, r)
        return ents

    def feed(self, tok: int) -> int:
        net, dt = self.net, self.dt
        fast = self.mode == "fast"
        if not fast and self.n >= self.cap:
            self._grow()
        n = self.n
        r = self.start + n
        x = net.E[tok].copy()
        if net.pos is not None:
            x[net.pos] += dt(r % net.pos_mod if net.pos_mod else r)
        if not fast:
            self.rowpos[n] = r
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
                        c["K"][n] = k
                        c["V"][n] = v
                    elif k[h.flag_dim] != 0:
                        if k[h.flag_dim] != 1:
                            raise AssertionError(f"{h.name}: support flag {k[h.flag_dim]} != 1")
                        self._insert(li, hi, h, c, r, k.copy(), v.copy())
                    if h.step and fast:
                        if step_row is None:
                            step_row = self._is_step(x)
                        if not step_row:
                            continue
                    if qall is None:
                        qall = layer["Q"] @ x + layer["qb"]
                    q = qall[hd["qs"]]
                    if not fast:
                        K = c["K"][:n + 1]; V = c["V"][:n + 1]
                        d = r - self.rowpos[:n + 1]
                    else:
                        ents = self._select(h, c, q, r)
                        if ents is None:
                            continue          # softmax1: only the sink -> output exactly 0
                        if len(ents) == 1:
                            K = ents[0][1][None, :]; V = ents[0][2][None, :]
                            d = np.array([r - ents[0][0]], dtype=np.int64)
                        else:
                            K = np.stack([e[1] for e in ents])
                            V = np.stack([e[2] for e in ents])
                            d = np.array([r - e[0] for e in ents], dtype=np.int64)
                    if h.dcap:
                        d = np.minimum(d, h.dcap)
                    logits = K @ q - hd["rho"] * d.astype(dt)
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
            elif "p64" in layer:            # mixed-precision plan (Compiled(plan=...))
                which = "ns" if (fast and not self._is_step(x)) else "all"
                L, L32 = layer["p64"][which], layer["p32"][which]
                m64 = m32 = None
                if "route" in layer and which == "all" and self._is_step(x) and self.moe == "routed":
                    R = layer["route"]        # MoE under the plan: router on the float64 residual
                    e = int(np.argmax(R["Wr"] @ x + R["br"]))
                    m64, m32 = R["masks_p64"][e], R["masks_p32"][e]
                    if self.record:
                        self.routes.append((self.n, li, R["experts"][e]))
                d64 = _units_vec(L, x, self.C, m64) if L["H"] else None
                d32 = _units_vec(L32, x.astype(np.float32), net.C32, m32) if L32["H"] else None
                if d64 is not None:
                    x = x + d64
                if d32 is not None:
                    x = x + d32.astype(dt)
            else:
                L = layer["all"]
                if fast and not self._is_step(x):
                    L = layer["ns"]
                if L["H"] == 0:
                    continue
                pre = L["Win"] @ x + L["b"]
                h = np.zeros_like(pre)
                mask = None
                if "route" in layer and L is layer["all"] and self._is_step(x) and \
                        self.moe == "routed":
                    R = layer["route"]
                    e = int(np.argmax(R["Wr"] @ x + R["br"]))
                    mask = R["masks"][e]
                    if self.record:
                        self.routes.append((self.n, li, R["experts"][e]))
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
                if mask is not None:
                    h = np.where(mask, h, self.dt(0.0))    # top-1 gate: other experts x 0
                x = x + L["Wout"] @ h
        if self.record:
            self.residuals.append(x.copy())
        self.last_x = x
        logits = net.U @ x + net.ub
        self.n += 1
        return int(net.out_ids[int(np.argmax(logits))])

    def _window(self, ents, h, r):
        """Support rows whose weight can be non-zero (no-eviction fast mode).  Every support
        row has flag value exactly 1 (asserted), so its logit is T/2 - rho*dist (+ an
        exact-match content term that is 0 on the support); a row more than WINDOW/rho
        positions behind the latest support row trails it by > 800 logits and its exp()
        underflows to exactly 0.0 in both float64 and float32.  With a distance cap the
        argument needs the latest row to be at least WINDOW/rho rows inside the cap."""
        if h.rho > 0 and len(ents) > 1:
            w = int(800.0 / float(h.rho))
            latest = ents[-1][0]
            if h.dcap and r - latest > h.dcap - w - 1:
                return ents
            lim = latest - w - 1
            lo = len(ents) - 1
            while lo > 0 and ents[lo - 1][0] >= lim:
                lo -= 1
            return ents[lo:]
        return ents

    def truncate(self, n: int):
        """Drop rows >= n (count of fed tokens) from the cache (speculation rollback);
        with eviction, entries that rows >= n evicted are restored (needs evict_log)."""
        assert 0 <= n <= self.n
        cut = self.start + n
        if self.mode == "fast":
            for lc in self.cache:
                if lc is None:
                    continue
                for c in lc:
                    for b in [c["ents"]] + list(c["cam"].values()):
                        k = len(b)
                        while k and b[k - 1][0] >= cut:
                            k -= 1
                        c["n"] -= len(b) - k
                        del b[k:]
                    for key in [kk for kk, b in c["cam"].items() if not b]:
                        del c["cam"][key]
            if self.evict:
                assert self.evict_log or n == self.n, "rollback with eviction needs evict_log"
                while self.log and self.log[-1][0] >= cut:
                    j, li, hi, key, e = self.log.pop()
                    if e[0] >= cut:
                        continue                  # the evicted row itself is rolled back
                    c = self.cache[li][hi]
                    b = c["ents"] if key is None else c["cam"].setdefault(key, [])
                    pos = bisect.bisect_left([x[0] for x in b], e[0])
                    b.insert(pos, e)
                    c["n"] += 1
        if self.record:
            del self.residuals[n:]
        self.n = n

    def commit(self, n: int):
        """Rows < n will never be rolled back: forget their eviction log."""
        cut = self.start + n
        k = 0
        while k < len(self.log) and self.log[k][0] < cut:
            k += 1
        del self.log[:k]

    def cache_stats(self) -> dict:
        """Cached KV entries (fast mode), total and per head role."""
        per = {}
        for li, lc in enumerate(self.cache):
            if lc is None:
                continue
            for hi, c in enumerate(lc):
                role = self.net.layers[li][1]["heads"][hi]["h"].role
                per[role] = per.get(role, 0) + (c["n"] if "n" in c else self.n)
        return dict(total=sum(per.values()), per_role=per, dominated=self.n_dom,
                    zero=self.n_zero, rows=self.n)

    def _is_step(self, x) -> bool:
        return self.step_idx is not None and x[self.step_idx] != 0
