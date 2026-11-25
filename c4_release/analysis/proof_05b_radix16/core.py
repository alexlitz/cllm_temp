"""Shared machinery for the 0.5B radix-16 DIV/MOD proof.

Two semantics over the SAME unit lists (extracted from the built model's
gate_proj/up_proj/down_proj rows by extract.py -> units.json):

SES  (saturated-exact semantics): exact arithmetic, SiLU replaced by
     sat(g) = g if g >= 16, 0 if g <= -16 or g == 0, UNDEFINED otherwise.
     A proof under SES must also show no gate is ever UNDEFINED (unless the
     unit's up value is identically 0).
SEQ32 (fp32, fixed evaluation order): float32, every dot product accumulated
     left-to-right in ascending index (channel index for gate/up, unit index
     for down), products rounded individually (no FMA), activation =
     torch.nn.functional.silu on float32, hidden = fl(act*up), residual add
     x + delta last.  RMSNorm is the identity (see doc, lemma N).
"""
import json, os
from fractions import Fraction as Fr
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS_FILE = os.environ.get("RADIX16_UNITS", os.path.join(HERE, "units.json"))  # v4: units_v4.json
U = json.load(open(UNITS_FILE))
LAY, FLG = U["layout"], U["flags"]
ONE = U["one"]; OD, OM = U["od"], U["om"]
S = Fr(1, 1 << 20); F = Fr(1, 16)
BL, BH, UL, UH, A = LAY["BL"], LAY["BH"], LAY["UL"], LAY["UH"], LAY["A"]
BOR, NLO, NHI, VAL = LAY["BORROW"], LAY["NEXT_LOW"], LAY["NEXT_HIGH"], LAY["VALID"]
QB = U["ARITH_BITS"]; VBIT = U["VBIT"]
BIG, SMALL, EN = FLG["big"], FLG["small"], FLG["enable"]
MB, MS, M2 = FLG["mod_big"], FLG["mod_small"], FLG["mod_byte2"]
SCRATCH = list(range(BOR, BOR + 32)) + list(range(NHI, NHI + 31))


def units(L):
    return [tuple({int(k): v for k, v in d.items()} for d in u) for u in U["units"][str(L)]]


def big_layer(digit, stage):      # stage 0,1,2
    return 3 + 3 * (digit - 2) + stage


def small_layer(digit, stage):    # stage 0,1
    return 3 + 2 * digit + stage


# ------------------------------------------------------------------ SES/Z3 --
class Lin:
    """Linear expression over named integer variables with Fraction coefficients."""
    __slots__ = ("c", "t")

    def __init__(self, c=0, t=None):
        self.c = Fr(c); self.t = dict(t or {})

    @staticmethod
    def var(name, coef=1):
        return Lin(0, {name: Fr(coef)})

    def __add__(self, o):
        o = o if isinstance(o, Lin) else Lin(o)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, 0) + v
            if t[k] == 0:
                del t[k]
        return Lin(self.c + o.c, t)
    __radd__ = __add__

    def __mul__(self, k):
        k = Fr(k)
        return Lin(self.c * k, {n: v * k for n, v in self.t.items() if v * k != 0})
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, o):
        return self + (o if isinstance(o, Lin) else Lin(o)) * -1

    def const(self):
        return not self.t


def sat_const(g):
    if g >= 16:
        return g
    if g <= -16 or g == 0:
        return Fr(0)
    raise AssertionError(f"SES gate in undefined zone: {float(g)}")


def ses_symbolic(unit_list, env, bool01=()):
    """Evaluate units under SES.  env: channel -> Lin (missing = 0).
    bool01: names of variables known to be 0/1 (gates linear in exactly one of
    them and nothing else are case-split, keeping everything linear).
    Returns (out: channel -> list of terms, reads).  A term is
      ('lin', Lin) | ('step', gateLin, coefFraction)  [= coef*sat(gate)]
      | ('sel', var, Lin_if1, Lin_if0)."""
    out, reads = {}, set()
    def dot(w):
        e = Lin(0)
        for ch, v in w.items():
            reads.add(ch)
            if ch in env:
                e = e + env[ch] * Fr(v)
        return e
    for gate, up, down in unit_list:
        g, u = dot(gate), dot(up)
        if u.const() and u.c == 0:
            continue
        if g.const():
            a = sat_const(g.c)
            if a == 0:
                continue
            for ch, w in down.items():
                out.setdefault(ch, []).append(("lin", u * (a * Fr(w))))
        elif u.const():
            for ch, w in down.items():
                out.setdefault(ch, []).append(("step", g, u.c * Fr(w)))
        else:
            assert len(g.t) == 1 and next(iter(g.t)) in bool01, ("nonlinear unit", g.t, u.t)
            (v, cv), = g.t.items()
            a1, a0 = sat_const(g.c + cv), sat_const(g.c)
            for ch, w in down.items():
                out.setdefault(ch, []).append(("sel", v, u * (a1 * Fr(w)), u * (a0 * Fr(w))))
    return out, reads


def to_z3(terms, zv, bad):
    """Sum of terms as a z3 Real expression; appends undefined-zone conditions to bad."""
    import z3
    def lin(e):
        r = z3.RealVal(str(e.c)) if True else None
        r = z3.Q(e.c.numerator, e.c.denominator)
        for n, c in e.t.items():
            r = r + z3.Q(c.numerator, c.denominator) * z3.ToReal(zv[n])
        return r
    tot = z3.RealVal(0)
    for t in terms:
        if t[0] == "lin":
            tot = tot + lin(t[1])
        elif t[0] == "step":
            g = lin(t[1])
            bad.append(z3.And(g > -16, g < 16, g != 0))
            tot = tot + z3.If(g >= 16, g, 0) * z3.Q(t[2].numerator, t[2].denominator)
        else:
            tot = tot + z3.If(zv[t[1]] == 1, lin(t[2]), lin(t[3]))
    return tot


def q(fr):
    import z3
    fr = Fr(fr)
    return z3.Q(fr.numerator, fr.denominator)


# ---------------------------------------------------------- SES numeric (f64) --
def ses_numeric(unit_list, x, check=True):
    """Vectorised SES in float64 (exact for the dyadic values used; callers
    assert results against integer specs).  x: [N, D] float64.  Returns delta."""
    d = np.zeros_like(x)
    worst = np.inf
    for gate, up, down in unit_list:
        g = sum(x[:, ch] * w for ch, w in gate.items())
        u = sum(x[:, ch] * w for ch, w in up.items())
        g = np.asarray(g, dtype=np.float64) + np.zeros(len(x))
        u = np.asarray(u, dtype=np.float64) + np.zeros(len(x))
        live = u != 0
        zone = (np.abs(g) < 16) & (g != 0) & live
        if check and zone.any():
            raise AssertionError(f"SES undefined zone, gate={g[zone][:3]}")
        nz = np.abs(g[live & (g != 0)])
        if nz.size:
            worst = min(worst, nz.min())
        a = np.where(g >= 16, g, 0.0)
        h = a * u
        for ch, w in down.items():
            d[:, ch] += h * w
    return d, worst


# --------------------------------------------------------------- SEQ32 (fp32) --
def silu32(g):
    import torch
    return torch.nn.functional.silu(torch.from_numpy(np.ascontiguousarray(g, dtype=np.float32))).numpy()


class State(dict):
    """Sparse residual: channel -> float32 vector of length N (missing = exact 0)."""
    def __init__(self, N, dtype=np.float32):
        super().__init__(); self.N = N; self.dtype = dtype

    def col(self, ch):
        v = self.get(ch)
        return np.zeros(self.N, self.dtype) if v is None else v

    def __getitem__(self, key):          # x[:, ch] / x[:, a:b] compatibility
        if isinstance(key, tuple):
            rows, ch = key
            if isinstance(ch, slice):
                return np.stack([self.col(c) for c in range(ch.start, ch.stop)], 1)[rows]
            return self.col(ch)[rows]
        return dict.__getitem__(self, key)

    def __setitem__(self, key, val):
        if isinstance(key, tuple):
            _, ch = key
            dict.__setitem__(self, ch, np.broadcast_to(np.asarray(val, self.dtype), (self.N,)).copy())
        else:
            dict.__setitem__(self, key, val)

    def copy(self):
        y = State(self.N, self.dtype); y.update(self); return y


def seq32(unit_list, x, fma=False):
    """fp32 sequential evaluation on a State.  Returns the new State x + delta.
    fma=True fuses each multiply-add (computed in float64 then rounded: products of
    two float32 are exact in float64; the add is rounded to 53 bits and then to
    24 -- an approximation of true FMA, flagged as such in the doc)."""
    f32 = np.float32
    N = x.N
    acc = {}
    def dot(w):
        a = np.zeros(N, f32)
        for ch in sorted(w):
            if ch not in x:
                continue                      # exact zero input: +0 term
            if fma:
                a = (a.astype(np.float64) + x[ch].astype(np.float64) * np.float64(f32(w[ch]))).astype(f32)
            else:
                a = a + x[ch] * f32(w[ch])
        return a
    for gate, up, down in unit_list:
        g, u = dot(gate), dot(up)
        h = silu32(g) * u
        for ch, w in down.items():
            a = acc.get(ch)
            if a is None:
                a = np.zeros(N, f32)
            if fma:
                acc[ch] = (a.astype(np.float64) + h.astype(np.float64) * np.float64(f32(w))).astype(f32)
            else:
                acc[ch] = a + h * f32(w)
    y = x.copy()
    for ch, a in acc.items():
        y[ch] = x.col(ch) + a
    return y


def blank(N, dtype=np.float32, flags=()):
    x = State(N, dtype)
    x[:, ONE] = 1
    for f in flags:
        x[:, f] = 1
    return x


FLAGCH = (EN, BIG, SMALL, MB, MS, M2)


def l2_flags(b, od, f32=np.float32):
    """Flag channel values exactly as the real L2 div units produce them in SEQ32
    for divisors b (uint array), on the op's AX row (MID[AX]=1), operand a = 0
    (flag units read no a channel -- asserted).  Returns {channel: float32 vec}."""
    b = np.asarray(b, dtype=np.uint64)
    for g_, u_, d_ in units(2):
        if set(d_) & set(FLAGCH):
            assert not (set(g_) | set(u_)) & set(range(U["CMP_STK"], U["CMP_STK"] + 32))
    y = State(len(b), f32); y[:, ONE] = 1; y[:, OD if od else OM] = 1; y[:, U["mid_ax"]] = 1
    for j in range(32):
        y[:, U["AZB"] + j] = np.where((b >> np.uint64(j)) & np.uint64(1), f32(1.5), f32(-1.5))
        y[:, U["CMP_STK"] + j] = f32(-1.5)
    y = seq32(units(2), y)
    return {ch: y.col(ch) for ch in FLAGCH}
