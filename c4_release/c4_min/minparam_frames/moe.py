"""MoE-expert organisation of the frame networks' step cells (opt-in).  *[draft — AI-written,
pending review]*  docs/FRAMES_E1M1_MOE.md.

The frame builds evaluate every step cell (the whole ALU: bit explosion, comparator, adders,
multiplier, log-sink divider, shifter, ...) on every step row; the fetched opcode only selects
results through the dispatch gates.  `moe_spec(spec)` reorganises the SAME cells as a standard
top-1 mixture-of-experts layer in every FFN sublayer that holds step cells:

  y = x + FFN_shared(x) + sum_e g_e(x) * FFN_e(x),   g = onehot(argmax_e (W_r x + b_r))

* experts = opcode families (FAMILIES): a step cell belongs to expert e iff the set of opcodes for
  which it can influence the network's output (its LIVE SET, computed on the built weights by
  `liveness`) is non-empty and inside e's opcodes; every other step cell is shared (always
  evaluated on step rows); non-step cells are untouched;
* the router reads only the fetched opcode's one-hot lanes OPC_k (the network computes them with
  its exact-match fetch head): logit_e = sum_{k in e} OPC_k, plus a NULL expert (no cells) with
  bias 1/2 -- the route for opcodes of no family and for rows whose fetch matched nothing;
* expert cells are scheduled after the OPC lanes are ready (the router's input); the network keeps
  its sublayer count (checked) and every cell its weights.

Because a cell outside the routed expert is dead for the fetched opcode (it writes only lanes no
live consumer reads, or its own output is exactly 0 for that opcode), evaluating only the routed
expert gives the same values on every live lane, hence the same tokens.  proofs/check_moe.py
checks this, exhaustively over the opcodes, on the built weights; the gates check it on corpora.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Dict, List, Optional, Set

from .core import Head, Spec, Unit

FAMILIES = {
    "BIT": [14, 15, 16, 23, 24],                   # OR XOR AND SHL SHR
    "CMP": [17, 18, 19, 20, 21, 22],               # EQ NE LT GT LE GE
    "ADDSUB": [25, 26],
    "MUL": [27],
    "DIVMOD": [28, 29],
}
CTRL = "CTRL"                                      # every other opcode
NULL = "NULL"
NONE_OP = None                                     # a step row whose fetch matched nothing


def family(op) -> str:
    if op is None:
        return NULL
    for f, ops in FAMILIES.items():
        if op in ops:
            return f
    return CTRL


def experts_of(ops) -> List[str]:
    fams = [f for f in FAMILIES if any(o in ops for o in FAMILIES[f])]
    return fams + [CTRL]


# --------------------------------------------------------------------------- spec walking --
_NUM = re.compile(r"#(\d+)$")


def cells_in_order(spec: Spec):
    """(build counter, sublayer, cell) for every head and unit, in build order (the Cells name
    counter)."""
    out = []
    for s, L in enumerate(spec.sub):
        for c in L:
            m = _NUM.search(c.name)
            assert m, c.name
            out.append((int(m.group(1)), s, c))
    out.sort(key=lambda t: t[0])
    assert len({n for n, _, _ in out}) == len(out)
    return out


def unit_reads(u: Unit) -> List[str]:
    return [l for l, _ in u.w] + [l for l, _ in u.gw] + [l for kw, _ in u.keys for l, _ in kw]


def head_reads(h: Head) -> List[str]:
    return [l for d in h.q for l, _ in d[0]] + [l for d in h.k for l, _ in d[0]] + \
        [l for d in h.v for l, _ in d]


def opc_lane(o: int) -> str:
    return f"OPC_{o}"


def _affine_at(rd, b, ops_lanes, o) -> Optional[Fraction]:
    """exact value of rd.x + b at an exact one-hot OPC = e_o (o None: all zero) when rd reads
    only OPC lanes, else None."""
    if any(l not in ops_lanes for l, _ in rd):
        return None
    v = Fraction(b)
    for l, w in rd:
        if o is not None and l == opc_lane(o):
            v += Fraction(w)
    return v


def zero_at(u: Unit, ops_lanes: Set[str], o) -> bool:
    """the unit's output is exactly 0 at a step row whose fetched opcode is o, whatever (finite)
    values its other inputs hold."""
    if u.kind == "swiglu":
        g = _affine_at(u.gw, u.gb, ops_lanes, o)
        if g is not None and g == 0:
            return True                     # silu(0) = 0, times a finite value
        v = _affine_at(u.w, u.b, ops_lanes, o)
        return v is not None and v == 0     # silu(finite) * 0
    if u.kind in ("lin", "round"):
        v = _affine_at(u.w, u.b, ops_lanes, o)
        return v is not None and v == 0
    if u.kind == "relu":
        v = _affine_at(u.w, u.b, ops_lanes, o)
        return v is not None and v <= 0
    return False


def liveness(spec: Spec, ops=None):
    """{unit name: set of opcodes (None = no opcode) at which the step unit is live}.

    Roots (live for every opcode): lanes read by any head (q, k or v), by the unembedding, or by
    any non-step unit.  Backward over sublayers: a step unit is live at o iff it writes a lane
    live at o and is not zero_at(o); its read lanes are then live at o (a swiglu gate that is
    zero at o reads nothing; it is not live)."""
    ops = list(ops if ops is not None else spec.oplist)
    ops_lanes = {opc_lane(o) for o in ops}
    cases = ops + [None]
    roots: Set[str] = set()
    for L in spec.sub:
        for c in L:
            if isinstance(c, Head):
                roots.update(head_reads(c))
            elif not c.step:
                roots.update(unit_reads(c))
    for tok, (rd, b) in spec.unembed.items():
        roots.update(l for l, _ in rd)
    live = {o: set(roots) for o in cases}
    res: Dict[str, Set] = {}
    for s in range(len(spec.sub) - 1, -1, -1):
        for u in spec.sub[s]:
            if isinstance(u, Head) or not u.step:
                continue
            outs = [l for l, _ in u.out]
            ls = set()
            for o in cases:
                if any(l in live[o] for l in outs) and not zero_at(u, ops_lanes, o):
                    ls.add(o)
            res[u.name] = ls
            for o in ls:
                live[o].update(unit_reads(u))
    return res, live


def assign(spec: Spec):
    """unit name -> expert family (or None: shared), from the live sets."""
    ls, _ = liveness(spec)
    out = {}
    for name, s in ls.items():
        fams = {family(o) for o in s}
        if len(fams) == 1 and NULL not in fams:
            out[name] = fams.pop()
        else:
            out[name] = None
    return out, ls


# ------------------------------------------------------------------------------ rebuild --
def rebuild(spec: Spec, extra_dep: Dict[str, List[str]]) -> Spec:
    """A new Spec with the same lanes, embedding, unembedding and cells, re-placed by the same
    scheduler in build order; cells named in extra_dep also wait for the given lanes.  With an
    empty extra_dep the result equals the input (fingerprint checked by the callers)."""
    n = Spec(spec.dtype, spec.vocab, spec.round_c)
    n.lanes = dict(spec.lanes)
    n.ready = {l: -1 for l in spec.lanes}
    n.embed = spec.embed
    n.pos_lane, n.pos_mod = spec.pos_lane, spec.pos_mod
    n.unembed, n.out_ids = spec.unembed, spec.out_ids
    for k in ("oplist", "fetch24"):
        if hasattr(spec, k):
            setattr(n, k, getattr(spec, k))
    n.step_lane = spec.step_lane            # (only step cells depend on it)
    for _, s, c in cells_in_order(spec):
        dep = extra_dep.get(c.name)
        if isinstance(c, Head):
            outs = [l for od in c.o for l, _ in od]
            _add(n, c, outs, dep, head=True)
        else:
            _add(n, c, [l for l, _ in c.out], dep, head=False)
    return n


def _add(n: Spec, c, outs, dep, head):
    if not dep:
        return n.add_head(c, outs) if head else n.add_unit(c, outs)
    reads = head_reads(c) if head else unit_reads(c)
    d = reads + list(dep) + ([n.step_lane] if c.step and n.step_lane else [])
    s = n._slot(d, attn=head)
    n.sub[s].append(c)
    n._note(reads, outs, s, c.name)
    for ol in outs:
        n.ready[ol] = max(n.ready[ol], s)
    return s


def moe_spec(spec: Spec) -> Spec:
    """The MoE organisation of a built frame spec (module docstring)."""
    ops = list(spec.oplist)
    asg, ls = assign(spec)
    opc = [opc_lane(o) for o in ops]
    m = rebuild(spec, {name: opc for name, e in asg.items() if e is not None})
    demoted = []
    if len(m.sub) != len(spec.sub):
        # Fallback, used only when routing every expert cell would deepen the network (llmvm-mixed:
        # 44 -> 46 sublayers; the fp64 / fp32 builds never reach this, so their MoE builds are
        # unchanged): expert cells that the base build schedules no later than the sublayer where the
        # router's input (the OPC lanes) becomes ready stay SHARED (always evaluated on step rows).
        opc_ready = max(spec.ready[l] for l in opc)
        pos = {c.name: s for s, L in enumerate(spec.sub) for c in L}
        demoted = sorted(n for n, e in asg.items() if e is not None and pos[n] <= opc_ready)
        for n in demoted:
            asg[n] = None
        m = rebuild(spec, {name: opc for name, e in asg.items() if e is not None})
    assert len(m.sub) == len(spec.sub), ("MoE scheduling changed the depth", len(m.sub), len(spec.sub))
    fams = experts_of(ops)
    routers = {}
    for s, L in enumerate(m.sub):
        if s % 2 == 0:
            continue
        ex = sorted({asg[u.name] for u in L if u.step and asg.get(u.name)}, key=fams.index)
        if not ex:
            continue
        W = {}
        for f in fams:
            members = FAMILIES.get(f) if f != CTRL else [o for o in ops if family(o) == CTRL]
            W[f] = [(opc_lane(o), 1.0) for o in members if o in ops]
        routers[s] = dict(experts=fams + [NULL], W=W, b={**{f: 0.0 for f in fams}, NULL: 0.5})
    m.moe = dict(assign={k: v for k, v in asg.items()}, families=fams, routers=routers, demoted=demoted,
                 family_ops={f: (FAMILIES.get(f) if f != CTRL else
                                 [o for o in ops if family(o) == CTRL]) for f in fams})
    return m


def router_logits(router, lane_val) -> Dict[str, float]:
    """exact (Fraction) router logits for lane values lane_val(lane) -> number."""
    out = {}
    for e in router["experts"]:
        v = Fraction(router["b"][e])
        for l, w in router["W"].get(e, []):
            v += Fraction(w) * Fraction(lane_val(l))
        out[e] = v
    return out


def census_moe(spec: Spec) -> dict:
    """router weights, per-expert / shared step-cell counts and non-zero weights."""
    asg = spec.moe["assign"]

    def nz(u):
        vals = [w for _, w in u.w] + [u.b] + [w for _, w in u.out]
        if u.kind == "swiglu":
            vals += [w for _, w in u.gw] + [u.gb]
        if u.kind == "sink":
            for kw, kb in u.keys:
                vals += [w for _, w in kw] + [kb]
        return sum(1 for v in vals if v != 0.0)

    per = {}
    for L in spec.sub:
        for u in L:
            if isinstance(u, Head):
                continue
            k = "nonstep" if not u.step else (asg.get(u.name) or "shared")
            d = per.setdefault(k, dict(units=0, weights=0))
            d["units"] += 1
            d["weights"] += nz(u)
    rw = sum(sum(1 for _, w in r["W"][e] if w) for r in spec.moe["routers"].values()
             for e in r["W"]) + sum(1 for r in spec.moe["routers"].values()
                                     for e, b in r["b"].items() if b)
    return dict(per_expert=per, router_weights=rw, moe_layers=len(spec.moe["routers"]))
