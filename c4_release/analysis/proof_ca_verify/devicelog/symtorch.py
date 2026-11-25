"""A tiny SYMBOLIC stand-in for the subset of torch that the tier-2 lane memory logs use
(tier2_core.DeviceLog, tier2_fp32.HalfDeviceLog), so that their REAL method code objects
can be executed over Z3 terms with SYMBOLIC shapes (K rows, B lanes, M base rows: z3 Ints).

A tensor is (shape, fn): fn(*index) -> z3 term.  Semantics follow torch:
  * broadcasting of size-1 dims; elementwise ==, >, &, |, -, where, zeros_like;
  * x.any(dim=0)        -> Exists i < T. x[i, b]
  * x.flip(0)           -> x[T-1-i, b]
  * x.argmax(0)         -> a fresh function AM(b) constrained by torch's documented rule
                           "the index of the FIRST maximal value" (axioms in AXIOMS);
  * t.gather(0, idx)    -> t[idx[0, b], b]
  * in-place copy_/fill_/zero_/+= replace fn (torch writes in place).
Integer/bit ops used only to form a KEY (fp32 HalfDeviceLog._key: round, to(int64), <<, &,
|) are kept OPAQUE: each is an uninterpreted function of its arguments.  That is sound for
the claims made here (the log matches rows by key equality only, and the same function is
applied to stored rows and to queries).
Anything outside this subset raises (fail-closed).
"""
import builtins
import itertools

import z3

AXIOMS = []
ARGMAX = []        # (AM, f, n, B) of every argmax taken (for explicit instances)
ARGMAX3 = []       # (AM, f, n, Q, B) of every dim-1 argmax of a (Q, T, B) tensor
ALLS = []          # (f, n) of every .all(dim=0) taken
ANYS = []          # (ANY, W, f, n, dim) of every Skolemised any
SKOLEM = False     # True: any/all become fresh functions with defining axioms (same
                   # semantics as the inline quantifiers, easier for Z3's E-matching)


def _skolem_any(f, n, rest_shape, dim):
    """ANY(idx) <-> exists i < n. f(.. i ..): as a fresh Bool function, a witness W(idx),
    and the two defining axioms."""
    k = len(rest_shape)
    ANY = z3.Function(fresh("any"), *([z3.IntSort()] * k), z3.BoolSort())
    W = z3.Function(fresh("anyw"), *([z3.IntSort()] * k), z3.IntSort())
    ix = [z3.Int(fresh("x")) for _ in range(k)]
    i = z3.Int(fresh("i"))
    put = lambda idx, j: tuple(idx[:dim]) + (j,) + tuple(idx[dim:])  # noqa: E731
    rng = z3.And(*[z3.And(x >= 0, x < E(d)) for x, d in zip(ix, rest_shape)])
    AXIOMS.append(z3.ForAll(ix + [i], z3.Implies(z3.And(rng, i >= 0, i < E(n), f(*put(ix, i))),
                                               ANY(*ix))))
    AXIOMS.append(z3.ForAll(ix, z3.Implies(z3.And(rng, ANY(*ix)), z3.And(
        W(*ix) >= 0, W(*ix) < E(n), f(*put(ix, W(*ix)))))))
    ANYS.append((ANY, W, f, n, dim))
    return ANY


def argmax_instances(b0, idx_terms):
    """Sound INSTANCES of the argmax axioms at lane b0 and the given row indices
    (quantifier-instantiation hints for Z3; each follows from AXIOMS)."""
    out = []
    for AM, f, n, B in ARGMAX:
        a = AM(b0)
        out += [a >= 0, a < E(n), f(a, b0) >= 0]
        for t in idx_terms(E(n), a):
            out += [z3.Implies(z3.And(t >= 0, t < E(n)), f(t, b0) <= f(a, b0)),
                    z3.Implies(z3.And(t >= 0, t < a), f(t, b0) < f(a, b0))]
    return out
_ctr = itertools.count()


def fresh(prefix):
    return f"{prefix}_{next(_ctr)}"


def is1(d):
    return isinstance(d, int) and d == 1


PATH = []          # path assumptions used to decide Python comparisons of symbolic sizes


def E(x):
    """A size / index as a z3 term."""
    if isinstance(x, Dim):
        return x.e
    if isinstance(x, int):
        return z3.IntVal(x)
    return x


class Dim:
    """A symbolic tensor size.  Arithmetic with ints stays a Dim, with z3 terms gives a
    z3 term, with tensors defers to the tensor (NotImplemented).  A Python comparison is
    decided only if PATH implies it (fail-closed otherwise)."""

    def __init__(self, e):
        self.e = e

    def _ar(self, o, op):
        if isinstance(o, T):
            return NotImplemented
        if isinstance(o, (int, Dim)):
            return Dim(op(self.e, E(o)))
        return op(self.e, o)

    def __add__(self, o):
        return self._ar(o, lambda a, b: a + b)

    def __sub__(self, o):
        return self._ar(o, lambda a, b: a - b)

    def __rsub__(self, o):
        if isinstance(o, T):
            return NotImplemented
        return Dim(E(o) - self.e) if isinstance(o, (int, Dim)) else o - self.e

    def _decide(self, f):
        s = z3.Solver()
        s.add(*PATH)
        s.add(z3.Not(f))
        if s.check() == z3.unsat:
            return True
        s = z3.Solver()
        s.add(*PATH)
        s.add(f)
        if s.check() == z3.unsat:
            return False
        raise TypeError(f"symtorch: undecided size comparison {f} under PATH (fail-closed)")

    def __gt__(self, o):
        return self._decide(self.e > E(o))

    def __lt__(self, o):
        return self._decide(self.e < E(o))

    def __ge__(self, o):
        return self._decide(self.e >= E(o))

    def __le__(self, o):
        return self._decide(self.e <= E(o))

    def __index__(self):
        raise TypeError("symtorch: concrete index of a symbolic size (fail-closed)")


class DT:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"symtorch.{self.name}"


float64 = DT("float64")
float32 = DT("float32")
int64 = DT("int64")
uint8 = DT("uint8")
bool_ = DT("bool")


def kind_of(dtype):
    if dtype in (float64, float32, None):
        return "real"
    if dtype in (int64, uint8):
        return "int"
    if dtype is bool_:
        return "bool"
    raise TypeError(f"symtorch: unsupported dtype {dtype}")


def lift(v, kind):
    if isinstance(v, z3.ExprRef):
        return v
    if kind == "real":
        return z3.RealVal(v)
    if kind == "int":
        return z3.IntVal(int(v))
    if kind == "bool":
        return z3.BoolVal(builtins.bool(v))
    raise TypeError(kind)


_OPAQUE = {}


def opaque(name, *args):
    sorts = tuple(a.sort() for a in args)
    key = (name, sorts)
    f = _OPAQUE.get(key)
    if f is None:
        f = _OPAQUE[key] = z3.Function(f"op_{name}_{len(_OPAQUE)}", *sorts, z3.IntSort())
    return f(*args)


class T:
    def __init__(self, shape, fn, kind):
        self.shape = tuple(shape)
        self.fn = fn
        self.kind = kind
        self.opaque = False

    device = None

    # ---- shape helpers
    def dim(self):
        return len(self.shape)

    def __getitem__(self, k):
        raise TypeError("symtorch: indexing not supported (fail-closed)")

    def unsqueeze(self, d):
        if d < 0:
            d = self.dim() + 1 + d
        shp = self.shape[:d] + (1,) + self.shape[d:]
        f = self.fn
        r = T(shp, lambda *ix: f(*(ix[:d] + ix[d + 1:])), self.kind)
        r.opaque = self.opaque
        return r

    def squeeze(self, d):
        assert is1(self.shape[d]), "squeeze of a non-1 dim"
        f = self.fn
        shp = self.shape[:d] + self.shape[d + 1:]
        r = T(shp, lambda *ix: f(*(ix[:d] + (z3.IntVal(0),) + ix[d:])), self.kind)
        r.opaque = self.opaque
        return r

    def flip(self, d):
        if d == 1:                                       # 3-D (Q, T, b) lookups
            n = self.shape[1]
            f = self.fn
            return T(self.shape, lambda q, i, *r: f(q, E(n) - 1 - i, *r), self.kind)
        assert d == 0
        n = self.shape[0]
        f = self.fn
        return T(self.shape, lambda i, *r: f(E(n) - 1 - i, *r), self.kind)

    def to(self, dtype=None, **kw):
        if dtype is None:
            return self
        k = kind_of(dtype)
        f = self.fn
        if self.kind == "bool" and k == "int":
            return T(self.shape, lambda *ix: z3.If(f(*ix), z3.IntVal(1), z3.IntVal(0)), "int")
        if self.kind == k:
            return self
        if self.kind == "real" and k == "int":           # x.round().to(int64): opaque key part
            r = T(self.shape, lambda *ix: opaque("toint", f(*ix)), "int")
            r.opaque = True
            return r
        raise TypeError(f"symtorch: cast {self.kind}->{k}")

    def round(self):
        f = self.fn
        r = T(self.shape, lambda *ix: opaque("round", f(*ix)) if self.kind == "int" else f(*ix),
              self.kind)
        r._rounded = True
        return r

    def all(self, dim):
        assert dim == 0 and self.kind == "bool"
        n = self.shape[0]
        f = self.fn
        ALLS.append((f, n))
        if SKOLEM:      # all = not any(not f)
            nf = lambda *ix: z3.Not(f(*ix))  # noqa: E731
            A = _skolem_any(nf, n, self.shape[1:], 0)
            return T(self.shape[1:], lambda *r: z3.Not(A(*r)), "bool")

        def g(*r):
            i = z3.FreshInt("all_i")
            return z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < E(n)), f(i, *r)))
        return T(self.shape[1:], g, "bool")

    def any(self, dim):
        if SKOLEM:
            assert self.kind == "bool"
            n = self.shape[dim]
            A = _skolem_any(self.fn, n, self.shape[:dim] + self.shape[dim + 1:], dim)
            return T(self.shape[:dim] + self.shape[dim + 1:], lambda *r: A(*r), "bool")
        if dim == 1:
            assert self.kind == "bool" and self.dim() == 3
            n = self.shape[1]
            f = self.fn

            def g1(q, *r):
                i = z3.FreshInt("any_i")
                return z3.Exists([i], z3.And(i >= 0, i < E(n), f(q, i, *r)))
            return T((self.shape[0],) + self.shape[2:], g1, "bool")
        assert dim == 0 and self.kind == "bool"
        n = self.shape[0]
        f = self.fn

        def g(*r):
            i = z3.FreshInt("any_i")
            return z3.Exists([i], z3.And(i >= 0, i < E(n), f(i, *r)))
        return T(self.shape[1:], g, "bool")

    def argmax(self, dim):
        if dim == 1:
            assert self.kind == "int" and self.dim() == 3
            Q, n, B = self.shape
            f = self.fn
            AM = z3.Function(fresh("argmax3"), z3.IntSort(), z3.IntSort(), z3.IntSort())
            q, b, i = z3.Ints(f"{fresh('q')} {fresh('b')} {fresh('i')}")
            AXIOMS.append(z3.ForAll([q, b], z3.Implies(z3.And(q >= 0, q < E(Q), b >= 0, b < E(B)),
                z3.And(AM(q, b) >= 0, AM(q, b) < E(n),
                       z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < E(n)),
                                                 f(q, i, b) <= f(q, AM(q, b), b))),
                       z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < AM(q, b)),
                                                 f(q, i, b) < f(q, AM(q, b), b)))))))
            ARGMAX3.append((AM, f, n, Q, B))
            return T((Q, B), lambda qq, bb: AM(qq, bb), "int")
        assert dim == 0 and self.kind == "int" and self.dim() == 2
        n, B = self.shape
        f = self.fn
        AM = z3.Function(fresh("argmax"), z3.IntSort(), z3.IntSort())
        b, i = z3.Ints(f"{fresh('b')} {fresh('i')}")
        AXIOMS.append(z3.ForAll([b], z3.Implies(z3.And(b >= 0, b < E(B)), z3.And(
            AM(b) >= 0, AM(b) < E(n),
            z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < E(n)), f(i, b) <= f(AM(b), b))),
            z3.ForAll([i], z3.Implies(z3.And(i >= 0, i < AM(b)), f(i, b) < f(AM(b), b)))))))
        ARGMAX.append((AM, f, n, B))
        return T((B,), lambda bb: AM(bb), "int")

    def gather(self, dim, idx):
        if dim == 0 and self.dim() == 2 and idx.dim() == 2 and not is1(idx.shape[0]):
            f, g = self.fn, idx.fn                       # out[q, b] = src[idx[q, b], b]
            return T(idx.shape, lambda q, b: f(g(q, b), b), self.kind)
        assert dim == 0 and self.dim() == 2 and idx.dim() == 2 and is1(idx.shape[0])
        f, g = self.fn, idx.fn
        return T((1, self.shape[1]), lambda z, b: f(g(z3.IntVal(0), b), b), self.kind)

    # ---- in-place
    def fill_(self, v):
        c = lift(v, self.kind)
        self.fn = lambda *ix: c
        return self

    def zero_(self):
        return self.fill_(False if self.kind == "bool" else 0)

    def copy_(self, other):
        other = as_t(other, self.kind)
        o = broadcast_to(other, self.shape)
        k = self.kind
        if o.kind != k:
            if k == "bool" or o.kind == "bool":
                raise TypeError("symtorch: copy_ bool<->number")
            if not (k == "real" and o.kind == "int"):
                raise TypeError(f"symtorch: copy_ {o.kind}->{k}")
            of = o.fn
            o = T(o.shape, lambda *ix: z3.ToReal(of(*ix)), "real")
        self.fn = o.fn
        return self

    def __iadd__(self, v):
        f = self.fn
        c = lift(v, self.kind)
        self.fn = lambda *ix: f(*ix) + c
        return self

    # ---- elementwise
    def _bin(self, other, op, kind=None):
        a, b = bcast(self, as_t(other, self.kind))
        fa, fb = a.fn, b.fn
        return T(a.shape, lambda *ix: op(fa(*ix), fb(*ix)), kind or self.kind)

    def __eq__(self, o):
        return self._bin(o, lambda x, y: x == y, "bool")

    def __gt__(self, o):
        return self._bin(o, lambda x, y: x > y, "bool")

    def __ge__(self, o):
        return self._bin(o, lambda x, y: x >= y, "bool")

    def __lt__(self, o):
        return self._bin(o, lambda x, y: x < y, "bool")

    def __le__(self, o):
        return self._bin(o, lambda x, y: x <= y, "bool")

    def __and__(self, o):
        if self.kind == "bool":
            return self._bin(o, z3.And, "bool")
        return self._bin(o, lambda x, y: opaque("and", x, y), "int")

    def __or__(self, o):
        if self.kind == "bool":
            return self._bin(o, z3.Or, "bool")
        return self._bin(o, lambda x, y: opaque("or", x, y), "int")

    def __lshift__(self, o):
        return self._bin(o, lambda x, y: opaque("shl", x, y), "int")

    def __invert__(self):
        assert self.kind == "bool"
        f = self.fn
        return T(self.shape, lambda *ix: z3.Not(f(*ix)), "bool")

    def __sub__(self, o):
        return self._bin(o, lambda x, y: x - y)

    def __rsub__(self, o):
        if isinstance(o, Dim):
            o = o.e
        return as_t(o, self.kind)._bin(self, lambda x, y: x - y)

    def __add__(self, o):
        return self._bin(o, lambda x, y: x + y)

    def __mul__(self, o):
        return self._bin(o, lambda x, y: x * y)

    def __hash__(self):
        return id(self)

    def __bool__(self):
        raise TypeError("symtorch: data-dependent Python control flow (fail-closed)")


def as_t(v, kind):
    if isinstance(v, T):
        return v
    if isinstance(v, Dim):
        v = v.e
    c = lift(v, kind if not isinstance(v, builtins.bool) else "bool")
    return T((), lambda *ix: c, kind if not isinstance(v, builtins.bool) else "bool")


def bshape(a, b):
    na, nb = len(a), len(b)
    n = max(na, nb)
    a = (1,) * (n - na) + tuple(a)
    b = (1,) * (n - nb) + tuple(b)
    out = []
    for x, y in zip(a, b):
        if is1(x):
            out.append(y)
        elif is1(y):
            out.append(x)
        else:
            if x is not y and not (isinstance(x, int) and isinstance(y, int) and x == y):
                sv = z3.Solver()
                sv.add(*PATH)
                sv.add(E(x) != E(y))
                if sv.check() != z3.unsat:
                    raise ValueError(f"symtorch: shapes {a} vs {b} not provably equal")
            out.append(x)
    return tuple(out)


def broadcast_to(t, shape):
    n = len(shape)
    pad = n - t.dim()
    assert pad >= 0
    src = (1,) * pad + t.shape
    bshape(src, shape)
    f = t.fn

    def g(*ix):
        sub = []
        for d, (s, i) in enumerate(zip(src, ix)):
            if d < pad:
                continue
            sub.append(z3.IntVal(0) if is1(s) and not is1(shape[d]) else i)
        return f(*sub)
    r = T(shape, g, t.kind)
    r.opaque = t.opaque
    return r


def bcast(a, b):
    shp = bshape(a.shape, b.shape)
    return broadcast_to(a, shp), broadcast_to(b, shp)


# ---- torch namespace subset
bool = bool_   # noqa: A001  (torch.bool)


def full(shape, v, dtype=None, device=None):
    k = kind_of(dtype)
    if k == "real" and isinstance(v, (int,)) and dtype in (int64, uint8):
        k = "int"
    c = lift(v, k)
    return T(tuple(shape), lambda *ix: c, k)


def zeros(*shape, dtype=None, device=None):
    if len(shape) == 1 and isinstance(shape[0], tuple):
        shape = shape[0]
    k = kind_of(dtype)
    c = lift(False if k == "bool" else 0, k)
    return T(tuple(shape), lambda *ix: c, k)


def zeros_like(t):
    c = lift(False if t.kind == "bool" else 0, t.kind)
    return T(t.shape, lambda *ix: c, t.kind)


def arange(n, device=None, dtype=None):
    assert dtype in (None, int64)
    return T((n,), lambda i: i, "int")


def where(c, x, y):
    k = x.kind if isinstance(x, T) else (y.kind if isinstance(y, T) else "real")
    c = as_t(c, "bool")
    x, y = as_t(x, k), as_t(y, k)
    shp = bshape(bshape(c.shape, x.shape), y.shape)
    c, x, y = broadcast_to(c, shp), broadcast_to(x, shp), broadcast_to(y, shp)
    fc, fx, fy = c.fn, x.fn, y.fn
    return T(shp, lambda *ix: z3.If(fc(*ix), fx(*ix), fy(*ix)), k)


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def no_grad():
    return _NoGrad()


def device(d):
    return d
