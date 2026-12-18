"""Symbolic evaluation of the framed machine's step-core cells (for Z3 proofs) and a
float-exactness certificate (interval + granularity) on the REAL built weights.

slice(spec, targets): the FFN units that the target lanes depend on, in schedule
order; every lane they read that no FFN unit writes is an attention output (or an
embedding lane) and becomes a free input.

Certificate (exact_fp): every lane value v satisfies v in g*Z and lo <= v <= hi; a
unit is float-exact if every weight*input product and every partial sum of its
dot products (bounded by the sum of absolute terms) stays below 2^mant * g, and a
round unit's argument stays below the magic-constant range.  If every unit in the
slice passes, the float evaluation equals exact rational evaluation, so a Z3 proof
over rationals/integers is a proof about the float machine.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from typing import Dict, List, Tuple

import z3

from c4_min.minparam_frames.core import Head, Unit


def writers(spec):
    w: Dict[str, List[Tuple[int, Unit]]] = {}
    for s, L in enumerate(spec.sub):
        for c in L:
            if isinstance(c, Head):
                for od in c.o:
                    for l, _ in od:
                        w.setdefault(l, []).append((s, c))
            else:
                for l, _ in c.out:
                    w.setdefault(l, []).append((s, c))
    return w


def unit_reads(u: Unit):
    return [l for l, _ in u.w] + [l for l, _ in u.gw] + [l for kw, _ in u.keys for l, _ in kw]


def slice_units(spec, targets, stop=()):
    """FFN units feeding targets; recursion stops at attention outputs and `stop` lanes."""
    W = writers(spec)
    need, seen, units = list(targets), set(), {}
    inputs = set()
    while need:
        l = need.pop()
        if l in seen:
            continue
        seen.add(l)
        if l in stop:
            inputs.add(l)
            continue
        ws = W.get(l, [])
        if not ws or any(isinstance(c, Head) for _, c in ws):
            assert all(isinstance(c, Head) for _, c in ws), l
            inputs.add(l)
            continue
        for s, u in ws:
            units[u.name] = (s, u)
            need += unit_reads(u)
    order = sorted(units.values(), key=lambda t: t[0])
    return [u for _, u in order], inputs


def v2(x: Fr) -> Fr:
    """largest power of two dividing a dyadic rational."""
    x = abs(Fr(x))
    if x == 0:
        return None
    n, d = x.numerator, x.denominator
    assert d & (d - 1) == 0, f"non-dyadic {x}"
    e = 0
    while n % 2 == 0:
        n //= 2
        e += 1
    return Fr(2) ** e / d


def mant_bits(x: Fr) -> int:
    x = abs(Fr(x))
    if x == 0:
        return 0
    m = x / v2(x)
    assert m.denominator == 1
    return int(m.numerator).bit_length()


class Interval:
    def __init__(self, lo, hi, g):
        self.lo, self.hi, self.g = Fr(lo), Fr(hi), (Fr(g) if g is not None else None)

    def absmax(self):
        return max(abs(self.lo), abs(self.hi))

    def __repr__(self):
        return f"[{float(self.lo)},{float(self.hi)}]/{self.g}"


def _f(x):
    try:
        return float(x)
    except OverflowError:
        return float("inf")


def exact_fp(spec, units, inputs: Dict[str, Interval], mant: int, round_lim: Fr,
             special: Dict[str, Interval] = None, zero_units=(), mant_of=None):
    """Propagate intervals; return list of violations (empty == certificate holds).

    mant_of(u) -> (mant, round_lim) or None: a per-unit precision (a mixed-precision plan,
    docs/LLMVM_MIXED.md); a lane's accumulation is checked at the smallest mant of its writers."""
    mant0, rlim0 = mant, round_lim
    lane_mant: Dict[str, int] = {}
    env: Dict[str, Interval] = dict(inputs)
    acc: Dict[str, List] = {}
    bad = []
    W = writers(spec)
    special = special or {}

    def get(l):
        if l in env:
            return env[l]
        if l in special:
            env[l] = special[l]
            return env[l]
        # finalize accumulated lane
        parts = acc.get(l)
        assert parts is not None, f"lane {l} read before written"
        lo = sum(p[0] for p in parts); hi = sum(p[1] for p in parts)
        gs = [p[2] for p in parts if p[2] is not None]
        g = min(gs) if gs else None
        tot = sum(max(abs(p[0]), abs(p[1])) for p in parts)
        if g is not None and tot / g >= Fr(2) ** lane_mant.get(l, mant0):
            bad.append(("accumulate " + l, "accumulate", _f(tot), g))
        env[l] = Interval(lo, hi, g)
        return env[l]

    def affine(terms, b, tag=""):
        lo = hi = Fr(b)
        tot = abs(Fr(b))
        gs = [v2(b)] if b else []
        for l, w in terms:
            w = Fr(w)
            x = get(l)
            a, c = w * x.lo, w * x.hi
            lo += min(a, c); hi += max(a, c)
            tot += abs(w) * x.absmax()
            if x.absmax() != 0 and x.g is not None:
                gs.append(v2(w) * x.g)
                if mant_bits(w) + int((x.absmax() / x.g)).bit_length() > mant:
                    bad.append((tag, "product", l, _f(w)))
        g = min(gs) if gs else None
        if g is not None and tot / g >= Fr(2) ** mant:
            bad.append((tag, "affine", _f(tot), g))
        return Interval(lo, hi, g)

    for u in units:
        mant, round_lim = (mant_of(u) or (mant0, rlim0)) if mant_of else (mant0, rlim0)
        for l, _ in u.out:
            lane_mant[l] = min(lane_mant.get(l, mant0), mant)
        if u.kind == "sink":
            continue
        if u.name in zero_units:          # gate is the constant 0: output exactly 0
            for l, w in u.out:
                acc.setdefault(l, []).append((Fr(0), Fr(0), None))
            continue
        if any(l in special for l, _ in u.out):
            # output range supplied by a separate argument (e.g. C1 = Q0*b <= a + b)
            sp = [special[l] for l, _ in u.out if l in special][0]
            if sp.g is not None and sp.absmax() / sp.g >= Fr(2) ** mant:
                bad.append((u.name, "special range", sp))
            continue
        z = affine(u.w, u.b, u.name)
        if u.kind == "lin":
            h = z
        elif u.kind == "relu":
            h = Interval(max(z.lo, 0), max(z.hi, 0), z.g)
        elif u.kind == "round":
            if z.absmax() >= round_lim:
                bad.append((u.name, "round range", _f(z.absmax())))
            import math
            h = Interval(math.floor(z.lo), math.ceil(z.hi), 1)
        elif u.kind == "swiglu":
            g = affine(u.gw, u.gb, u.name)
            G = Interval(g.lo / 64, g.hi / 64, g.g / 64 if g.g else None)
            if G.lo < 0 or (G.g is not None and G.g < 1 and G.hi != 0):
                bad.append((u.name, "gate not a non-negative integer", G))
            uu = Interval(z.lo * 64, z.hi * 64, z.g * 64 if z.g else None)   # u.w carry 1/64
            cands = [G.lo * uu.lo, G.lo * uu.hi, G.hi * uu.lo, G.hi * uu.hi, Fr(0)]
            hg = uu.g
            if hg is not None and G.lo == G.hi and G.lo != 0:
                hg = hg * v2(G.lo)                 # constant gate scales the grid
            h = Interval(min(cands), max(cands), hg)
            if h.g is not None and h.absmax() / h.g >= Fr(2) ** mant:
                bad.append((u.name, "gate product", _f(h.absmax())))
            if uu.g is not None and z.g is not None and z.absmax() / z.g >= Fr(2) ** mant:
                bad.append((u.name, "gate up", _f(z.absmax())))
        else:
            raise NotImplementedError(u.kind)
        for l, w in u.out:
            w = Fr(w)
            a, c = w * h.lo, w * h.hi
            gg = v2(w) * h.g if (h.g is not None and h.absmax() != 0) else None
            acc.setdefault(l, []).append((min(a, c), max(a, c), gg))
            if h.g is not None and h.absmax() != 0 and \
                    mant_bits(w) + int(h.absmax() / h.g).bit_length() > mant:
                bad.append((u.name, "out product", _f(w)))
    for l in list(acc):
        get(l)
    return bad, env


INT_PRODUCTS = {"mul_half", "mul_byte", "div_qb", "square", "shl_scale"}


def zabs(e):
    return z3.If(e >= 0, e, -e)


def live_units(model, targets):
    """Units that can influence the target lanes: backward over the schedule, a SwiGLU
    gate whose value is the constant 0 does not propagate liveness to its value input
    (its output is exactly 0 whatever that input is, as long as it is finite)."""
    live = set(targets)
    out, dead = set(), set()
    for u in reversed(model.units):
        if not any(l in live for l, _ in u.out):
            continue
        out.add(u.name)
        G = model.gate_val.get(u.name)
        dead_up = G is not None and z3.is_rational_value(G) and G.as_fraction() == 0
        live |= {l for l, _ in u.gw} | {l for kw, _ in u.keys for l, _ in kw}
        if dead_up:
            dead.add(u.name)
        else:
            live |= {l for l, _ in u.w}
    return out, dead


class Z3Model:
    """Exact rational semantics of a unit slice (Real sort), plus the float-exactness
    obligations: by induction in schedule order, if every product and every partial
    sum of every unit stays below 2^mant times its granularity (and round arguments
    stay in the magic-constant range), the float evaluation equals this model.

    gran: static lower bound g with value in g*Z (dyadic weights, integer inputs)."""

    def __init__(self, spec, units, inputs: Dict[str, z3.ExprRef], abstract_prod=False,
                 gran: Dict[str, Fr] = None, mant: int = 53, round_lim: Fr = Fr(2) ** 51,
                 exactness: bool = False, mant_of=None):
        self.env = dict(inputs)
        self.mant_of = mant_of             # per-unit (mant, round_lim): mixed-precision plan
        self.lane_mant: Dict[str, int] = {}
        self.acc: Dict[str, list] = {}
        self.obligations = []          # (description, formula that must be valid)
        self.exact_obl = []            # float-exactness obligations
        self.products = []             # (var, a_expr, b_expr) when abstracted
        self.prod_roles = {}
        self.abstract_prod = abstract_prod
        self.spec = spec
        self.gran = dict(gran or {})
        self.gacc: Dict[str, list] = {}
        self.mant, self.rlim, self.exactness = mant, round_lim, exactness
        self.gate_val = {}
        self.static_ties = 0
        self.units = list(units)
        m0 = (self.mant, self.rlim)
        for u in units:
            if mant_of is not None:
                self.mant, self.rlim = mant_of(u) or m0
            for l, _ in u.out:
                self.lane_mant[l] = min(self.lane_mant.get(l, m0[0]), self.mant)
            self._unit(u)
        self.mant, self.rlim = m0
        for l in list(self.acc):
            self.get(l)

    def get(self, l):
        if l in self.env:
            return self.env[l]
        parts = self.acc[l]
        e = parts[0][0]
        for p in parts[1:]:
            e = e + p[0]
        self.env[l] = z3.simplify(e)
        gs = [g for _, g, _ in parts if g is not None]
        self.gran[l] = min(gs) if gs else None
        if z3.is_rational_value(self.env[l]):         # a constant lane: its exact grid
            cv = Fr(str(self.env[l].as_fraction()))
            self.gran[l] = v2(cv) if cv != 0 else None
        if self.exactness and self.gran[l] is not None:
            tot = sum(zabs(m) for _, _, m in parts)
            self.exact_obl.append((f"accumulate {l}",
                                   tot < z3.RealVal(str(Fr(2) ** self.lane_mant.get(l, self.mant) * self.gran[l]))))
        return self.env[l]

    def g(self, l):
        self.get(l)
        return self.gran.get(l)

    def aff(self, terms, b, tag=""):
        e = z3.RealVal(str(Fr(b)))
        tot = z3.RealVal(str(abs(Fr(b))))
        gs = [v2(Fr(b))] if b else []
        for l, w in terms:
            x = self.get(l)
            w = Fr(w)
            e = e + z3.RealVal(str(w)) * x
            tot = tot + z3.RealVal(str(abs(w))) * zabs(x)
            gx = self.g(l)
            if gx is not None:
                gs.append(v2(w) * gx)
                if self.exactness:
                    lim = Fr(2) ** (self.mant - mant_bits(w)) * gx
                    self.exact_obl.append((f"{tag} product {l}*{float(w)}", zabs(x) < z3.RealVal(str(lim))))
        g = min(gs) if gs else None
        if self.exactness and g is not None:
            self.exact_obl.append((f"{tag} dot", tot < z3.RealVal(str(Fr(2) ** self.mant * g))))
        return z3.simplify(e), g

    def _unit(self, u: Unit):
        gh = None
        if u.kind == "sink":
            h = z3.Real(f"sink_{u.name}")
        else:
            z, gz = self.aff(u.w, u.b, u.name)
            if u.kind == "lin":
                h, gh = z, gz
            elif u.kind == "relu":
                h, gh = z3.If(z > 0, z, 0), gz
            elif u.kind == "round":
                # static no-tie: the terms are multiples of g (granularity), so z = g*k + b
                # with k integer; if 2(b - 1/2)/g is an odd integer, z - 1/2 is never an
                # integer.  Otherwise leave the obligation to Z3.
                gt = [v2(Fr(w)) * self.gran[l] for l, w in u.w if self.gran.get(l) is not None]
                static = False
                if gt and len(gt) == len(u.w):
                    g_ = min(gt)
                    q = 2 * (Fr(u.b) - Fr(1, 2)) / g_
                    static = q.denominator == 1 and q.numerator % 2 == 1
                if not static:
                    self.obligations.append((f"{u.name}: no tie",
                                             (z - z3.ToReal(z3.ToInt(z))) != Fr(1, 2)))
                else:
                    self.static_ties += 1
                if self.exactness:
                    self.exact_obl.append((f"{u.name}: round range", zabs(z) < z3.RealVal(str(self.rlim))))
                h, gh = z3.ToReal(z3.ToInt(z + Fr(1, 2))), Fr(1)
            elif u.kind == "swiglu":
                G0, gg = self.aff(u.gw, u.gb, u.name + ".gate")
                G = z3.simplify(G0 / 64)
                self.gate_val[u.name] = G
                up = z3.simplify(z * 64)
                gh = gz * 64 if gz is not None else None
                if gh is not None and z3.is_rational_value(G) and G.as_fraction() != 0:
                    gh = gh * v2(Fr(str(G.as_fraction())))     # constant gate scales the grid
                if z3.is_rational_value(G):
                    gv = Fr(str(G.as_fraction()))
                    assert gv == 0 or gv.denominator == 1, (u.name, gv)
                    h = up * z3.RealVal(str(gv)) if gv != 0 else z3.RealVal(0)
                else:
                    self.obligations.append((f"{u.name}: gate integer >= 0",
                                             z3.And(G >= 0, G == z3.ToReal(z3.ToInt(G)))))
                    if self.abstract_prod and not z3.is_rational_value(up):
                        # integer products get an Int-sorted variable (helps LIA)
                        v = (z3.ToReal(z3.Int(f"prod_{u.name}")) if u.role in INT_PRODUCTS
                             else z3.Real(f"prod_{u.name}"))
                        self.products.append((v, G, up))
                        self.prod_roles[str(v)] = u.role
                        h = v
                    else:
                        h = G * up
                if self.exactness and gh is not None:
                    self.exact_obl.append((f"{u.name}: gate product",
                                           zabs(h) < z3.RealVal(str(Fr(2) ** self.mant * gh))))
            else:
                raise NotImplementedError(u.kind)
        for l, w in u.out:
            w = Fr(w)
            gl = v2(w) * gh if gh is not None else None
            if self.exactness and gh is not None:
                lim = Fr(2) ** (self.mant - mant_bits(w)) * gh
                self.exact_obl.append((f"{u.name}: out product", zabs(h) < z3.RealVal(str(lim))))
            self.acc.setdefault(l, []).append((z3.RealVal(str(w)) * h, gl, z3.RealVal(str(abs(w))) * zabs(h)))
