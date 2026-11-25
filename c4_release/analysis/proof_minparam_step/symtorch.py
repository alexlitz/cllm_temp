#!/usr/bin/env python3
r"""symtorch.py — a symbolic stand-in for the handful of ``torch`` operations the
min-param machines' step functions use, so the SHIPPED step code itself (not a
transcription of it) can be executed on symbolic machine states.

Every tensor on the datapath is a per-lane scalar (``(B,)``, B = 1 here) or a
``(B, K)`` stack.  A scalar is modelled as

        value  =  base * 2**j          base : Z3 Int term,  j : Python int

i.e. an exact dyadic rational.  Each floating-point operation is given its
EXACT real result, and an OBLIGATION is discharged that this exact result is
representable in the datapath's float type:

    IEEE-754 binary{32,64}: an operation returns the exact real result whenever
    that result is representable (correct rounding).  A value base*2**j is
    representable when |base| <= 2**p (p = 24 / 53) and the exponent is in range
    (all exponents here are in [-64, 80], far inside both formats).

So "every obligation discharged" == "no floating-point operation on the path
rounds", for EVERY state satisfying the stated assumptions.  The obligation is
checked by Z3 (validity by unsat of the negation) under the current assumption
set.  Nothing is sampled.

Comparisons never round (they are exact on representable operands), ``floor``
of a representable value is representable, ``where`` selects.

This module knows nothing about the machines; ``proof_step.py`` drives it.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import List, Optional

import torch as _real_torch
import z3


# --------------------------------------------------------------------------- #
# proof context
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, pbits: int, name: str = ""):
        self.pbits = pbits                # 53 (binary64) or 24 (binary32)
        self.name = name
        self.solver = z3.Solver()
        self.solver.set("timeout", 120000)
        self.n_oblig = 0                  # exactness obligations discharged
        self.n_checks = 0                 # solver validity queries
        self.failures: List[dict] = []
        self.max_abs_bits = 0             # largest proven |base| bound (bits) needed
        self._fresh = 0
        self.path: List[z3.BoolRef] = []  # path condition of the reference fork
        self.lemma_uses: dict = {}        # lemma name -> use count

    def assume(self, *phis):
        for p in phis:
            self.solver.add(p)

    def fresh(self, stem="t"):
        self._fresh += 1
        return z3.Int(f"{stem}!{self._fresh}")

    def memo_fresh(self, key, make):
        """Fresh symbol(s) for a value that is a FUNCTION of ``key`` (e.g. floor(base/d),
        the 16-bit halves of a 32-bit term): re-executing the same producer on another
        explored path reuses the symbol and its defining assumptions instead of adding
        a new copy to the shared solver (sound: equal keys denote equal values)."""
        memo = self.__dict__.setdefault("_memo", {})
        if key not in memo:
            memo[key] = make()
        return memo[key]

    def valid(self, phi) -> bool:
        """phi holds in every model of the assumptions (+ path condition)."""
        phi = z3.simplify(phi)
        if z3.is_true(phi):
            return True
        if z3.is_false(phi) and not self.path:
            pass
        self.n_checks += 1
        self.solver.push()
        for p in self.path:
            self.solver.add(p)
        self.solver.add(z3.Not(phi))
        r = self.solver.check()
        self.solver.pop()
        if r == z3.unknown:
            raise RuntimeError(f"Z3 unknown on {str(phi)[:300]}")
        return r == z3.unsat

    def satisfiable(self) -> bool:
        """The assumptions (+ path condition) have a model — the vacuity guard."""
        self.solver.push()
        for p in self.path:
            self.solver.add(p)
        r = self.solver.check()
        self.solver.pop()
        return r == z3.sat

    def counterexample(self, phi):
        self.solver.push()
        for p in self.path:
            self.solver.add(p)
        self.solver.add(z3.Not(phi))
        r = self.solver.check()
        m = self.solver.model() if r == z3.sat else None
        self.solver.pop()
        return m

    def use(self, lemma: str):
        self.lemma_uses[lemma] = self.lemma_uses.get(lemma, 0) + 1


CTX: Optional[Ctx] = None


def set_ctx(c: Optional[Ctx]):
    global CTX
    CTX = c


def _is_const(e) -> bool:
    return z3.is_int_value(e)


def _const(e) -> int:
    return e.as_long()


def _dyadic(c) -> tuple:
    """A Python number that is a dyadic rational -> (odd_or_zero_int, j)."""
    fr = Fraction(c)
    if fr == 0:
        return 0, 0
    num, den = fr.numerator, fr.denominator
    if den & (den - 1):
        raise ValueError(f"non-dyadic constant {c!r} on the symbolic datapath")
    j = -(den.bit_length() - 1)
    while num % 2 == 0:
        num //= 2
        j += 1
    return num, j


# --------------------------------------------------------------------------- #
# booleans
# --------------------------------------------------------------------------- #
class SymB:
    """A (B,) bool tensor."""

    def __init__(self, e):
        self.e = z3.simplify(e) if not isinstance(e, bool) else z3.BoolVal(e)

    def concrete(self):
        if z3.is_true(self.e):
            return True
        if z3.is_false(self.e):
            return False
        return None

    def __and__(self, o):
        return SymB(z3.And(self.e, _b(o).e))

    __rand__ = __and__

    def __or__(self, o):
        return SymB(z3.Or(self.e, _b(o).e))

    __ror__ = __or__

    def __xor__(self, o):
        return SymB(z3.Xor(self.e, _b(o).e))

    def __invert__(self):
        return SymB(z3.Not(self.e))

    def to(self, dtype):
        if dtype in (_real_torch.float32, _real_torch.float64):
            return SymT(z3.If(self.e, z3.IntVal(1), z3.IntVal(0)), 0, checked=True)
        if dtype is _real_torch.bool:
            return self
        raise NotImplementedError(f"SymB.to({dtype})")

    def all(self):
        return self

    def any(self):
        return self

    def __getitem__(self, i):
        return self

    def clone(self):
        return self

    def __bool__(self):
        c = self.concrete()
        if c is None:
            # decide by the solver if the assumptions fix it
            if CTX.valid(self.e):
                return True
            if CTX.valid(z3.Not(self.e)):
                return False
            raise RuntimeError(f"symbolic bool forced to concrete: {self.e}")
        return c


def _b(x) -> SymB:
    if isinstance(x, SymB):
        return x
    if isinstance(x, bool):
        return SymB(z3.BoolVal(x))
    raise TypeError(type(x))


# --------------------------------------------------------------------------- #
# float scalars
# --------------------------------------------------------------------------- #
class SymT:
    """A (B,) float tensor with exact value base * 2**j."""
    __array_priority__ = 1000

    def __init__(self, base, j: int = 0, checked: bool = False, what: str = ""):
        if isinstance(base, int):
            base = z3.IntVal(base)
        base = z3.simplify(base)
        # normalise concrete values
        if _is_const(base):
            v = _const(base)
            if v == 0:
                j = 0
            else:
                while v % 2 == 0:
                    v //= 2
                    j += 1
                base = z3.IntVal(v)
        self.base, self.j = base, j
        if not checked:
            self._oblige(what)

    # ---- the exactness obligation ---------------------------------------- #
    def _oblige(self, what=""):
        c = CTX
        c.n_oblig += 1
        lim = 1 << c.pbits
        if _is_const(self.base):
            ok = abs(_const(self.base)) <= lim and -1000 < self.j < 900
            if not ok:
                c.failures.append({"kind": "repr", "what": what,
                                   "value": f"{_const(self.base)}*2^{self.j}"})
            return
        if c.valid(z3.And(self.base <= lim, self.base >= -lim)):
            return
        if self.j > 0:
            whole = self.base * (1 << self.j)
            if c.valid(z3.And(whole <= lim, whole >= -lim)):
                return
        m = c.counterexample(z3.And(self.base <= lim, self.base >= -lim))
        c.failures.append({"kind": "repr", "what": what, "j": self.j,
                           "expr": str(self.base)[:400],
                           "model": str(m)[:600] if m is not None else None})

    # ---- helpers ---------------------------------------------------------- #
    def is_concrete(self):
        return _is_const(self.base)

    def as_fraction(self) -> Fraction:
        return Fraction(_const(self.base)) * (Fraction(2) ** self.j)

    def int_expr(self):
        """The value as a Z3 Int (obligation: it is an integer)."""
        if self.j >= 0:
            return z3.simplify(self.base * (1 << self.j))
        d = 1 << (-self.j)
        if not CTX.valid(self.base % d == 0):
            raise RuntimeError(f"non-integer value used as integer: {self.base}*2^{self.j}")
        return z3.simplify(self.base / d)

    @staticmethod
    def _align(a: "SymT", b: "SymT"):
        j = min(a.j, b.j)
        return a.base * (1 << (a.j - j)), b.base * (1 << (b.j - j)), j

    # ---- arithmetic ------------------------------------------------------- #
    def __add__(self, o):
        o = _t(o)
        x, y, j = SymT._align(self, o)
        return SymT(x + y, j, what="add")

    __radd__ = __add__

    def __sub__(self, o):
        o = _t(o)
        x, y, j = SymT._align(self, o)
        return SymT(x - y, j, what="sub")

    def __rsub__(self, o):
        return _t(o).__sub__(self)

    def __neg__(self):
        return SymT(-self.base, self.j, checked=True)

    def __mul__(self, o):
        o = _t(o)
        if self.is_concrete() or o.is_concrete():
            return SymT(self.base * o.base, self.j + o.j, what="mul-const")
        # symbolic * symbolic: allowed when one side is provably a {0,1} gate
        for g, x in ((self, o), (o, self)):
            if g.j == 0 and CTX.valid(z3.Or(g.base == 0, g.base == 1)):
                return SymT(z3.If(g.base == 1, x.base, z3.IntVal(0)), x.j, what="mul-gate")
        return SymT(self.base * o.base, self.j + o.j, what="mul-sym")

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _t(o)
        if not o.is_concrete() or abs(_const(o.base)) != 1:
            raise NotImplementedError("division by a non-power-of-two on the symbolic datapath")
        return SymT(self.base * _const(o.base), self.j - o.j, what="div-pow2")

    def floor(self):
        if self.j >= 0:
            return self
        d = 1 << (-self.j)
        if self.is_concrete():
            return SymT(_const(self.base) // d, 0, checked=True)
        base = self.base

        def make():
            f = CTX.fresh("fl")
            CTX.assume(d * f <= base, base < d * f + d)   # f == floor(base/d)
            return f
        f = CTX.memo_fresh(("fl", base.sexpr(), d), make)
        return SymT(f, 0, what="floor")

    def round(self):
        self.int_expr()          # obligation: already an integer -> round is identity
        return self

    # ---- comparisons (exact) --------------------------------------------- #
    def _cmp(self, o, f):
        o = _t(o)
        x, y, _ = SymT._align(self, o)
        return SymB(f(x, y))

    def __eq__(self, o):
        if isinstance(o, SymV):
            return SymVB([self == e for e in o.elems])
        return self._cmp(o, lambda x, y: x == y)

    def __ne__(self, o):
        return self._cmp(o, lambda x, y: x != y)

    def __lt__(self, o):
        return self._cmp(o, lambda x, y: x < y)

    def __le__(self, o):
        return self._cmp(o, lambda x, y: x <= y)

    def __gt__(self, o):
        return self._cmp(o, lambda x, y: x > y)

    def __ge__(self, o):
        return self._cmp(o, lambda x, y: x >= y)

    __hash__ = None

    # ---- tensor plumbing -------------------------------------------------- #
    shape = (1,)
    device = "cpu"

    @property
    def dtype(self):
        return _real_torch.float64 if CTX.pbits == 53 else _real_torch.float32

    def clone(self):
        return self

    def unsqueeze(self, dim):
        return self

    def __getitem__(self, i):
        return self

    def to(self, dtype):
        if dtype in (_real_torch.float32, _real_torch.float64):
            return self
        if dtype is _real_torch.int64:
            return SymI(self.int_expr())
        raise NotImplementedError(f"SymT.to({dtype})")

    def item(self):
        if self.is_concrete():
            fr = self.as_fraction()
            return float(fr) if fr.denominator != 1 else float(int(fr))
        return SymPyInt(self.int_expr())


def _t(x) -> SymT:
    if isinstance(x, SymT):
        return x
    if isinstance(x, (int, float)):
        b, j = _dyadic(x)
        return SymT(b, j, checked=True)
    raise TypeError(f"cannot lift {type(x)} to SymT")


class SymI:
    """An int64 tensor (only what the I/O boundary needs)."""

    def __init__(self, e):
        self.e = z3.simplify(e)

    def __getitem__(self, i):
        return self

    def item(self):
        if _is_const(self.e):
            return _const(self.e)
        return SymPyInt(self.e)


# uninterpreted symbols for the data operations both sides hand to a unit
# lemma.  MEANING (fixed, used by every lemma statement): on Python ints
#   F_MUL(a,b)=a*b   F_DIV(a,b)=a//b   F_MOD(a,b)=a%b   F_SHL(a,k)=a<<k
#   F_SAR(a,k)=a>>k (floor shift)  F_AND/F_OR/F_XOR = the bitwise ops.
_I = z3.IntSort()
F_MUL = z3.Function("F_MUL", _I, _I, _I)
F_DIV = z3.Function("F_DIV", _I, _I, _I)
F_MOD = z3.Function("F_MOD", _I, _I, _I)
F_SHL = z3.Function("F_SHL", _I, _I, _I)
F_SAR = z3.Function("F_SAR", _I, _I, _I)
F_AND = z3.Function("F_AND", _I, _I, _I)
F_OR = z3.Function("F_OR", _I, _I, _I)
F_XOR = z3.Function("F_XOR", _I, _I, _I)


class Fork:
    history: list = []
    decisions: list = []
    idx: int = 0


def decide(cond) -> bool:
    """Path-forking truth value of a symbolic condition (reference side)."""
    cond = z3.simplify(cond)
    # a solver 'unknown' here only means the branch is not decided by the
    # assumptions: forking (exploring both sides) is sound either way.
    try:
        if CTX.valid(cond):
            return True
        if CTX.valid(z3.Not(cond)):
            return False
    except RuntimeError:
        CTX.__dict__["n_unknown_forks"] = CTX.__dict__.get("n_unknown_forks", 0) + 1
    if Fork.idx < len(Fork.decisions):
        d = Fork.decisions[Fork.idx]
    else:
        d = True
        Fork.decisions.append(True)
    Fork.idx += 1
    CTX.path.append(cond if d else z3.Not(cond))
    return d


def explore(fn):
    """Run ``fn`` once per feasible path; returns [(path_condition, result)]."""
    results = []
    Fork.history = []                # decision vector of each returned path (same order)
    work = [[]]
    while work:
        dec = work.pop()
        Fork.decisions = list(dec)
        Fork.idx = 0
        CTX.path = []
        out = fn()
        results.append((list(CTX.path), out))
        Fork.history.append(tuple(Fork.decisions[:Fork.idx]))
        for i in range(len(dec), len(Fork.decisions)):
            work.append(Fork.decisions[:i] + [False])
    CTX.path = []
    Fork.decisions = []
    Fork.idx = 0
    return results


class SymPyBool:
    def __init__(self, e):
        self.e = e

    def __bool__(self):
        return decide(self.e)


def _pe(x):
    if isinstance(x, SymPyInt):
        return x.e
    if isinstance(x, bool):
        return z3.IntVal(int(x))
    if isinstance(x, int):
        return z3.IntVal(x)
    raise TypeError(f"SymPyInt op with {type(x)}")


class SymPyInt:
    """A symbolic PYTHON int (unbounded integer semantics) — used on the
    reference-interpreter side and at the machines' Python-side I/O boundary."""

    def __init__(self, e):
        self.e = z3.simplify(e) if not isinstance(e, int) else z3.IntVal(e)

    def _c(self):
        """The concrete value if the assumptions determine one, else None."""
        if _is_const(self.e):
            return _const(self.e)
        c = CTX
        c.solver.push()
        for p in c.path:
            c.solver.add(p)
        r = c.solver.check()
        v = c.solver.model().eval(self.e, model_completion=True) if r == z3.sat else None
        c.solver.pop()
        if v is not None and _is_const(v) and c.valid(self.e == v):
            return _const(v)
        return None

    def __add__(self, o):
        return SymPyInt(self.e + _pe(o))

    __radd__ = __add__

    def __sub__(self, o):
        return SymPyInt(self.e - _pe(o))

    def __rsub__(self, o):
        return SymPyInt(_pe(o) - self.e)

    def __neg__(self):
        return SymPyInt(-self.e)

    def __mul__(self, o):
        oe = _pe(o)
        if _is_const(oe) or _is_const(self.e):
            return SymPyInt(self.e * oe)
        return SymPyInt(F_MUL(self.e, oe))

    __rmul__ = __mul__

    def __floordiv__(self, o):
        oe = _pe(o)
        if _is_const(oe) and _const(oe) > 0:
            return SymPyInt(self.e / oe)
        return SymPyInt(F_DIV(self.e, oe))

    def __mod__(self, o):
        oe = _pe(o)
        if _is_const(oe) and _const(oe) > 0:
            return SymPyInt(self.e % oe)
        return SymPyInt(F_MOD(self.e, oe))

    def __lshift__(self, o):
        oe = _pe(o)
        if _is_const(oe):
            return SymPyInt(self.e * (1 << _const(oe)))
        return SymPyInt(F_SHL(self.e, oe))

    def __rshift__(self, o):
        oe = _pe(o)
        if _is_const(oe):
            return SymPyInt(self.e / (1 << _const(oe)))
        return SymPyInt(F_SAR(self.e, oe))

    def __and__(self, o):
        oe = _pe(o)
        if _is_const(oe):
            c = _const(oe)
            if c >= 0 and (c & (c + 1)) == 0:              # 2^k - 1
                return SymPyInt(self.e % (c + 1))
            if c > 0 and (c & (c - 1)) == 0:               # single bit 2^k
                return SymPyInt(z3.If((self.e / c) % 2 == 1, z3.IntVal(c), z3.IntVal(0)))
            raise NotImplementedError(f"& with constant {c:#x}")
        return SymPyInt(F_AND(self.e, oe))

    __rand__ = __and__

    def __or__(self, o):
        return SymPyInt(F_OR(self.e, _pe(o)))

    def __xor__(self, o):
        return SymPyInt(F_XOR(self.e, _pe(o)))

    def __eq__(self, o):
        return SymPyBool(self.e == _pe(o))

    def __ne__(self, o):
        return SymPyBool(self.e != _pe(o))

    def __lt__(self, o):
        return SymPyBool(self.e < _pe(o))

    def __le__(self, o):
        return SymPyBool(self.e <= _pe(o))

    def __gt__(self, o):
        return SymPyBool(self.e > _pe(o))

    def __ge__(self, o):
        return SymPyBool(self.e >= _pe(o))

    __hash__ = None

    def __bool__(self):
        return decide(self.e != 0)

    def __index__(self):
        c = self._c()
        if c is None:
            raise TypeError("symbolic int used as an index")
        return c

    def round(self):
        return self

    def item(self):
        return self


def sym_int(x=0, *a):
    """Replacement for the builtin ``int`` inside the symbolically-executed
    modules: the identity on symbolic ints, the builtin otherwise."""
    if isinstance(x, SymPyInt):
        c = x._c()
        return x if c is None else c
    if isinstance(x, SymT):
        e = x.int_expr()
        return _const(e) if _is_const(e) else SymPyInt(e)
    return int(x, *a)


def sym_float(x=0.0):
    if isinstance(x, SymPyInt):
        return x
    return float(x)


# --------------------------------------------------------------------------- #
# (B, K) stacks
# --------------------------------------------------------------------------- #
class SymV:
    def __init__(self, elems):
        self.elems = list(elems)

    def __mul__(self, o):
        if isinstance(o, SymV):
            return SymV([a * b for a, b in zip(self.elems, o.elems)])
        return SymV([a * o for a in self.elems])

    __rmul__ = __mul__

    def sum(self, dim=-1):
        # torch reduces in an unspecified order; with at most ONE non-zero
        # addend every partial sum is either 0 or that addend, so the result is
        # order-independent and exact.  Obligation: at most one element non-zero.
        nz = [e for e in self.elems if not (e.is_concrete() and _const(e.base) == 0)]
        if len(nz) > 1:
            # general case: left fold with an exactness obligation per partial sum
            # AND a check that it is order-independent (all orders exact because
            # every partial sum of any subset must be representable): we only
            # accept the general case when every element is provably an integer
            # and the sum of absolute values is representable.
            tot = z3.IntVal(0)
            for e in nz:
                a = e.int_expr()
                tot = tot + z3.If(a >= 0, a, -a)
            if not CTX.valid(tot <= (1 << CTX.pbits)):
                CTX.failures.append({"kind": "sum-order", "expr": str(tot)[:300]})
        acc = _t(0)
        for e in nz:
            acc = acc + e
        return acc

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = idx[-1]
        return self.elems[idx]


class SymVB:
    def __init__(self, elems):
        self.elems = list(elems)

    def to(self, dtype):
        return SymV([e.to(dtype) for e in self.elems])

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            idx = idx[-1]
        return self.elems[idx]


# --------------------------------------------------------------------------- #
# the fake ``torch`` namespace
# --------------------------------------------------------------------------- #
class _Functional:
    @staticmethod
    def silu(x):
        raise NotImplementedError("silu is only reached inside unit lemmas (stubbed at step level)")


class _NN:
    functional = _Functional()
    Module = _real_torch.nn.Module
    Parameter = _real_torch.nn.Parameter


class FakeTorch:
    float32 = _real_torch.float32
    float64 = _real_torch.float64
    int64 = _real_torch.int64
    bool = _real_torch.bool
    Tensor = _real_torch.Tensor
    nn = _NN()

    @staticmethod
    def device(x):
        return "cpu"

    @staticmethod
    def zeros(*a, **k):
        if k.get("dtype") is _real_torch.bool:
            return SymB(False)
        return _t(0)

    @staticmethod
    def ones(*a, **k):
        return _t(1)

    @staticmethod
    def full(shape, x, **k):
        if isinstance(x, SymPyInt):
            return SymT(x.e, 0, what="int->float")
        return _t(x)

    @staticmethod
    def full_like(t, x, **k):
        return _t(x)

    @staticmethod
    def zeros_like(t, **k):
        return _t(0)

    @staticmethod
    def tensor(x, **k):
        return _t(x)

    @staticmethod
    def arange(n, **k):
        return SymV([_t(i) for i in range(n)])

    @staticmethod
    def floor(x):
        return _t(x).floor()

    @staticmethod
    def round(x):
        return _t(x).round()

    @staticmethod
    def where(c, a, b):
        c = _b(c)
        if isinstance(a, SymB) or isinstance(b, SymB):          # bool-valued where
            return SymB(z3.If(c.e, _b(a).e, _b(b).e))
        a, b = _t(a), _t(b)
        cc = c.concrete()
        if cc is True:
            return a
        if cc is False:
            return b
        x, y, j = SymT._align(a, b)
        return SymT(z3.If(c.e, x, y), j, checked=True)   # selection never rounds

    @staticmethod
    def stack(lst, dim=-1):
        return SymV([_t(e) for e in lst])

    @staticmethod
    def clamp(x, min=None, max=None):
        x = _t(x)
        if min is not None:
            raise NotImplementedError
        mx = _t(max)
        if CTX.valid((x > mx).e):
            return mx
        if CTX.valid((x <= mx).e):
            return x
        a, b, j = SymT._align(x, mx)
        return SymT(z3.If(a > b, b, a), j, checked=True)

    @staticmethod
    def pow(base, e):
        """torch.pow(2.0, k) for a CONCRETE integer k (lemma POW2: the real
        torch.pow(2.0, k) is exactly 2**k on CPU for the integer k used —
        exhausted with the real op in proof_step.py)."""
        base, e = _t(base), _t(e)
        if not (base.is_concrete() and base.as_fraction() == 2):
            raise NotImplementedError("pow base != 2")
        if not e.is_concrete():
            raise NotImplementedError("symbolic exponent reached torch.pow (case-split first)")
        k = e.as_fraction()
        assert k.denominator == 1
        CTX.use("POW2")
        return SymT(1, int(k), checked=True)


FAKE = FakeTorch()


class patched:
    """Temporarily replace the module-global ``torch`` of the given modules."""

    def __init__(self, *modules, extra=None):
        self.modules = modules
        self.extra = extra or {}
        self._saved = []

    def __enter__(self):
        for m in self.modules:
            self._saved.append((m, "torch", getattr(m, "torch")))
            setattr(m, "torch", FAKE)
        for (m, name), val in self.extra.items():
            self._saved.append((m, name, getattr(m, name, None)))
            setattr(m, name, val)
        return self

    def __exit__(self, *exc):
        for m, name, val in reversed(self._saved):
            if val is None and name != "torch":
                try:
                    delattr(m, name)
                except AttributeError:
                    pass
            else:
                setattr(m, name, val)
        return False
