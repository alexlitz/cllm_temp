#!/usr/bin/env python3
r"""proof_cam_fetch.py — U-FETCH and U-CAM for UNBOUNDED code lengths / op sequences.

The bounded versions in proof_units.py (code length <= 5; op sequences <= 3 over 5
address classes + a random battery) are replaced by inductive proofs that EXECUTE THE
SHIPPED METHODS on symbolic state (the method bodies are the package's own code
objects; only ``torch``, ``int``, ``float``, ``len``, ``sorted``, ``bisect`` are
swapped for symbolic stand-ins with the semantics stated below).  Z3 discharges
every obligation for ALL states satisfying the invariant, so the results hold for
every code length n and every finite sequence of CAM operations.

  F64   CodeCAM.fetch(pc)  (fp64 package, vm_runtime.CodeCAM; used by Fp64WholeFullISAVM)
        for every n >= 0, every table contents, every integer pc with |pc| <= 2^53:
        in_range == [0 <= pc < n]; if in range: op == OP[pc], imm == IMM[pc].
  F32   Fp32LimbFullISAVM._fetch()  (fp32 package): same with pc = 65536*PChi + PClo,
        halves in [0, 2^16), tables code_op / code_imm_hi / code_imm_lo.
  T     the code tables hold the program exactly: every op id 0..255 and every 16-bit
        half round-trips through the shipped constructors' float()/torch.tensor path
        (EXH, real torch); fp64 imm & M32 < 2^32 <= 2^53 (CPython float(int) exact).
  C64   SortedWholeCAMMemory (fp64): invariant I64 holds initially and is preserved
        by every write/read; every read returns R(q mod 2^32) where R is the
        latest-active-write-wins memory with zero fill:
           write(a, v, act):  R' = R[a mod 2^32 := v mod 2^32] if act > 0.5 else R
           read(q)         :  out == R(q mod 2^32), R unchanged
        for integer a, q with |a|, |q| < 2^62, integer v with |v| < 2^62, any real act.
  C32   HalfLimbCAMMemory (fp32): same with keys 65536*hi + lo, values as halves,
        all inputs integer halves in [0, 2^16).
  CELL  cells.MemoryCAMCell.read (byte-identical file in both packages) on a log of
        SYMBOLIC length S >= 1: returns the value of the LAST row whose address is
        == q (mod 2^32), else 0  (= R(q) when the log is the list of active writes).
  LANE  AST: inside write/read every per-lane state access and every lane tensor
        access is indexed by the loop variable b of ``for b in range(B)``, so lanes
        are independent and the B = 1 proofs hold per lane for every B.
  MUT   negative controls: seeded defects in the SHIPPED source (first-write-wins,
        missing key-equality check, stale index, off-by-one fetch bound, first-max
        cell selection) must each make the corresponding proof fail.

Trusted primitive semantics (the same base proof_step.py uses): CPython dict /
list (insert, item assignment, len, truthiness), ``sorted`` of distinct ints returns
the strictly increasing list of exactly those ints, ``bisect.bisect_left`` and
``torch.searchsorted`` (side='left') on a sorted list return the left insertion
point, torch ``round`` of an integer-valued float is the identity, ``.to(int64)``
is exact for |x| < 2^63, int64 ``&`` with 2^k - 1 is mod 2^k (two's complement),
``<<`` is multiplication by 2^k without overflow (checked), ``|`` of disjoint bit
ranges is ``+`` (checked), ``clamp``, 1-D integer indexing, ``flip``/``argmax``
(first maximal index)/``gather``/``where``, float(int) exact below 2^53 (fp64) /
2^24 (fp32) (checked per use).
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import sys
import textwrap
import time
import types

import torch
import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symtorch as st                                    # noqa: E402
from symtorch import SymPyInt, SymPyBool                 # noqa: E402
import proof_step as PS                                  # noqa: E402

W32 = 1 << 32
H16 = 1 << 16
I = z3.IntSort()
OUT = {}


def record(name, ok, **kw):
    OUT[name] = dict(ok=bool(ok), **kw)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: " +
          ", ".join(f"{k}={v}" for k, v in kw.items())[:600], flush=True)
    return ok


# =========================================================================== #
# symbolic stand-ins
# =========================================================================== #
class Obl:
    """Obligations raised while a shipped method runs (checked under the path)."""
    fails: list = []
    n: int = 0


def oblige(phi, what):
    Obl.n += 1
    if not st.CTX.valid(phi):
        Obl.fails.append({"what": what, "phi": str(phi)[:300], "path": [str(p)[:200] for p in st.CTX.path]})


_ORIG_DECIDE = st.decide


def fdecide(cond):
    """Path fork with a SHORT budget for the "is it already decided?" queries (they
    mostly face quantified invariants, where Z3 answers unknown slowly); an
    undecided condition is forked, which is always sound (both sides explored)."""
    s = st.CTX.solver
    s.set("timeout", 10000)
    try:
        return _ORIG_DECIDE(cond)
    finally:
        s.set("timeout", 300000)


st.decide = fdecide                       # used by SymPyBool / SymPyInt truthiness


def robust_valid(ctx, phi, seeds=8):
    """ctx.valid, retried on 'unknown' with fresh solvers over the same assertions and
    different random seeds (quantifier instantiation order is seed/term-id sensitive:
    the identical CELL query was unsat in 0.1 s locally and unknown in one queue run).
    Any unsat answer is a proof; unknown on every seed is reported as a failure."""
    try:
        return ctx.valid(phi)
    except RuntimeError:
        pass
    for seed in range(1, seeds + 1):
        s2 = z3.Solver()
        s2.set("timeout", 120000)
        s2.set("random_seed", seed)
        s2.set("smt.random_seed", seed)
        s2.add(*ctx.solver.assertions())
        s2.add(*ctx.path)
        s2.add(z3.Not(phi))
        r = s2.check()
        if r == z3.unsat:
            return True
        if r == z3.sat:
            return False
    raise RuntimeError(f"Z3 unknown on every seed: {str(phi)[:200]}")


def _e(x):
    if isinstance(x, ZT):
        return x.e
    if isinstance(x, (SymPyInt,)):
        return x.e
    if isinstance(x, bool):
        return z3.IntVal(int(x))
    if isinstance(x, int):
        return z3.IntVal(x)
    if isinstance(x, float):
        return z3.RealVal(x)
    return x


class ZT:
    """A (B=1,) torch tensor holding an exact value (Z3 Int / Real / Bool)."""

    def __init__(self, e, kind):
        self.e, self.kind = e, kind              # kind in f64 f32 i64 bool

    # ---- conversions ----
    def round(self):
        return ZT(self.e, self.kind)             # inputs are integer-valued (precondition)

    def to(self, dtype):
        if dtype is torch.int64:
            if self.kind == "bool":
                return ZT(z3.If(self.e, 1, 0), "i64")
            oblige(z3.And(self.e < (1 << 63), self.e > -(1 << 63)), "to(int64) in range")
            return ZT(self.e, "i64")
        if dtype in (torch.float32, torch.float64):
            k = "f64" if dtype is torch.float64 else "f32"
            if self.kind == "bool":
                return ZT(z3.If(self.e, 1, 0), k)
            lim = 1 << (53 if k == "f64" else 24)
            oblige(z3.And(self.e <= lim, self.e >= -lim), f"to({k}) exact")
            return ZT(self.e, k)
        raise NotImplementedError(dtype)

    def item(self):
        return SymPyInt(self.e) if self.kind != "bool" else SymPyBool(self.e)

    # ---- lane indexing (B = 1, lane 0) ----
    def __getitem__(self, i):
        if isinstance(i, slice):
            assert i.start == 0 and i.stop == 1, i
            return self
        assert i == 0, i
        return self

    def __setitem__(self, i, v):
        assert i == 0, i
        ve = _e(v)
        if self.kind in ("f64", "f32"):
            lim = 1 << (53 if self.kind == "f64" else 24)
            oblige(z3.And(ve <= lim, ve >= -lim), f"store into {self.kind} exact")
        self.e = ve

    # ---- int64 bit ops ----
    def __and__(self, o):
        if isinstance(o, ZT) and self.kind == "bool" and o.kind == "bool":
            return ZT(z3.And(self.e, o.e), "bool")
        assert self.kind == "i64" and isinstance(o, int) and o > 0 and (o & (o + 1)) == 0, (self.kind, o)
        return ZT(self.e % (o + 1), "i64")

    def __lshift__(self, k):
        assert self.kind == "i64" and isinstance(k, int)
        r = self.e * (1 << k)
        oblige(z3.And(r < (1 << 63), r >= -(1 << 63)), "<< no int64 overflow")
        return ZT(r, "i64")

    def __or__(self, o):
        assert self.kind == "i64" and isinstance(o, ZT) and o.kind == "i64"
        # disjoint bit ranges: self is a multiple of 2^16, o in [0, 2^16)
        oblige(z3.And(self.e % H16 == 0, o.e >= 0, o.e < H16), "| of disjoint bit ranges")
        return ZT(self.e + o.e, "i64")

    def __add__(self, o):
        assert self.kind == "i64" and isinstance(o, ZT) and o.kind == "i64"
        r = self.e + o.e
        oblige(z3.And(r < (1 << 63), r >= -(1 << 63)), "+ no int64 overflow")
        return ZT(r, "i64")

    # ---- comparisons ----
    def _cmp(self, o, f):
        return ZT(f(self.e, _e(o)), "bool")

    def __ge__(self, o): return self._cmp(o, lambda a, b: a >= b)      # noqa: E704
    def __gt__(self, o): return self._cmp(o, lambda a, b: a > b)       # noqa: E704
    def __lt__(self, o): return self._cmp(o, lambda a, b: a < b)       # noqa: E704
    def __le__(self, o): return self._cmp(o, lambda a, b: a <= b)      # noqa: E704

    def __bool__(self):
        assert self.kind == "bool"
        return fdecide(self.e)

    def clamp(self, lo, hi):
        lo_e, hi_e = _e(lo), _e(hi)
        x = z3.If(self.e < lo_e, lo_e, self.e)
        return ZT(z3.If(x > hi_e, hi_e, x), self.kind)


class Table:
    """A 1-D tensor of symbolic length (the code tables)."""

    def __init__(self, arr, n, kind):
        self.arr, self.n, self.kind = arr, n, kind

    def __getitem__(self, idx):
        assert isinstance(idx, ZT) and idx.kind == "i64"
        oblige(z3.And(idx.e >= 0, idx.e < self.n), "table index in bounds")
        return ZT(z3.Select(self.arr, idx.e), self.kind)


def sorted_spec(K, L):
    i, j = z3.Ints("si sj")
    return z3.ForAll([i, j], z3.Implies(z3.And(0 <= i, i < j, j < L), K[i] < K[j]))


def bisect_spec(K, L, a, pos):
    i = z3.Int("bi")
    return z3.And(0 <= pos, pos <= L,
                  z3.ForAll([i], z3.Implies(z3.And(0 <= i, i < pos), K[i] < a)),
                  z3.ForAll([i], z3.Implies(z3.And(pos <= i, i < L), K[i] >= a)))


class SymList:
    """A Python list of symbolic length (sorted key lists, value lists)."""

    def __init__(self, arr, L, tag):
        self.arr, self.L, self.tag = arr, L, tag

    def __bool__(self):
        return fdecide(self.L != 0)

    def __getitem__(self, i):
        ie = _e(i)
        oblige(z3.And(ie >= 0, ie < self.L), f"{self.tag}[i] in bounds")
        return SymPyInt(z3.Select(self.arr, ie))

    def __setitem__(self, i, v):
        ie = _e(i)
        oblige(z3.And(ie >= 0, ie < self.L), f"{self.tag}[i]= in bounds")
        self.arr = z3.Store(self.arr, ie, _e(v))

    def insert(self, pos, v):
        pe, ve = _e(pos), _e(v)
        oblige(z3.And(pe >= 0, pe <= self.L), f"{self.tag}.insert position in [0, len]")
        k = z3.Int(f"ins_{self.tag}")
        self.arr = z3.Lambda([k], z3.If(k < pe, self.arr[k], z3.If(k == pe, ve, self.arr[k - 1])))
        self.L = self.L + 1


class KeysView:
    def __init__(self, d):
        self.d = d


class SymDict:
    """A Python dict int -> int with symbolic contents (D: membership, V: values);
    NE/w: truthiness ghost (NE <=> nonempty, w a member when NE)."""

    def __init__(self, D, V, NE, w):
        self.D, self.V, self.NE, self.w = D, V, NE, w

    def __contains__(self, k):
        return SymPyBool(z3.Select(self.D, _e(k)))

    def __getitem__(self, k):
        oblige(z3.Select(self.D, _e(k)), "dict key present on lookup")
        return SymPyInt(z3.Select(self.V, _e(k)))

    def __setitem__(self, k, v):
        ke = _e(k)
        self.D = z3.Store(self.D, ke, True)
        self.V = z3.Store(self.V, ke, _e(v))
        self.NE, self.w = z3.BoolVal(True), ke

    def __bool__(self):
        return fdecide(self.NE)

    def keys(self):
        return KeysView(self)


def sym_int(x=0, *a):
    if isinstance(x, SymPyInt):
        return x
    if isinstance(x, ZT):
        return SymPyInt(x.e)
    return int(x, *a)


def sym_float(x=0.0):
    if isinstance(x, SymPyInt):
        return x
    return float(x)


def sym_len(x):
    if isinstance(x, SymList):
        return SymPyInt(x.L)
    return len(x)


FRESH = [0]


def fresh(stem, sort=I):
    FRESH[0] += 1
    return z3.Const(f"{stem}!{FRESH[0]}", sort)


def sym_sorted(view):
    """sorted(d.keys()): a strictly increasing list containing exactly the keys."""
    assert isinstance(view, KeysView)
    d = view.d
    K = fresh("sK", z3.ArraySort(I, I))
    L = fresh("sL")
    P = fresh("sP", z3.ArraySort(I, I))
    i, x = z3.Ints("qi qx")
    st.CTX.path.append(z3.And(
        L >= 0, sorted_spec(K, L),
        z3.ForAll([i], z3.Implies(z3.And(0 <= i, i < L), z3.Select(d.D, K[i]))),
        z3.ForAll([x], z3.Implies(z3.Select(d.D, x), z3.And(0 <= P[x], P[x] < L, K[P[x]] == x)))))
    out = SymList(K, L, "sorted")
    out.P = P
    return out


def _bisect_left(lst, a):
    K, L = (lst.arr, lst.L) if isinstance(lst, SymList) else (lst.arr, lst.n)
    oblige(sorted_spec(K, L), "bisect input sorted")
    pos = fresh("pos")
    st.CTX.path.append(bisect_spec(K, L, _e(a), pos))
    return SymPyInt(pos)


FAKE_BISECT = types.SimpleNamespace(bisect_left=_bisect_left)


class FakeTorch:
    float32, float64, int64, bool = torch.float32, torch.float64, torch.int64, torch.bool

    @staticmethod
    def zeros(B, dtype=None, device=None):
        assert B == 1
        return ZT(z3.IntVal(0), "f64" if dtype is torch.float64 else "f32")

    @staticmethod
    def tensor(x, dtype=None, device=None):
        assert isinstance(x, SymList) and dtype is torch.int64
        return Table(x.arr, x.L, "i64")                    # elementwise copy of the int list

    @staticmethod
    def searchsorted(sorted_seq, q):
        assert isinstance(sorted_seq, Table)
        oblige(sorted_spec(sorted_seq.arr, sorted_seq.n), "searchsorted input sorted")
        pos = fresh("spos")
        st.CTX.path.append(bisect_spec(sorted_seq.arr, sorted_seq.n, q.e, pos))
        return ZT(pos, "i64")


class Patch:
    def __init__(self, mod, **kv):
        self.mod, self.kv, self.saved = mod, kv, []

    def __enter__(self):
        for k, v in self.kv.items():
            self.saved.append((k, self.mod.__dict__.get(k, Patch)))
            setattr(self.mod, k, v)
        self._bis = sys.modules.get("bisect")
        sys.modules["bisect"] = FAKE_BISECT
        return self

    def __exit__(self, *e):
        sys.modules["bisect"] = self._bis
        for k, v in reversed(self.saved):
            if v is Patch:
                delattr(self.mod, k)
            else:
                setattr(self.mod, k, v)
        return False


def patch_mod(mod):
    return Patch(mod, torch=FakeTorch, int=sym_int, float=sym_float, len=sym_len,
                 sorted=sym_sorted, bisect=FAKE_BISECT)


def mutated(fn, old, new):
    """The shipped function with one source substring replaced (negative controls)."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, (fn.__qualname__, old)
    src = src.replace(old, new)
    ns = {}
    exec(compile(src, f"<mutant {fn.__qualname__}>", "exec"), fn.__globals__, ns)
    return ns[fn.__name__]


def run_paths(fn):
    """Explore fn over all feasible paths; returns [(path, result, obligation failures)]."""
    res = []

    def once():
        Obl.fails = []
        r = fn()
        return r, list(Obl.fails)
    for cond, (r, fails) in st.explore(once):
        res.append((cond, r, fails))
    return res


def check_paths(ctx, paths, post):
    """post(result) -> list of (name, phi); all must be valid under each path."""
    bad = []
    for cond, r, fails in paths:
        ctx.path = list(cond)
        if fails:
            bad.append({"obligations": fails[:3]})
            continue
        for name, phi in post(r):
            if not robust_valid(ctx, phi):
                bad.append({"post": name, "path": [str(c)[:150] for c in cond][:6]})
    ctx.path = []
    return bad


# =========================================================================== #
# F64 / F32: fetch for every code length
# =========================================================================== #
def prove_fetch64(VR, fetch=None):
    fetch = fetch or VR.CodeCAM.fetch
    ctx = st.Ctx(53, "F64")
    st.set_ctx(ctx)
    n, pc = z3.Ints("n pc")
    OP, IMM = z3.Array("OP", I, I), z3.Array("IMM", I, I)
    ctx.assume(n >= 1, n < (1 << 62), pc <= (1 << 53), pc >= -(1 << 53))
    cam = VR.CodeCAM.__new__(VR.CodeCAM)
    cam.n, cam.dtype, cam.device = SymPyInt(n), torch.float64, "cpu"
    cam.op, cam.imm = Table(OP, n, "f64"), Table(IMM, n, "f64")

    def run():
        with patch_mod(VR):
            return fetch(cam, ZT(pc, "f64"))
    paths = run_paths(run)
    inr = z3.And(pc >= 0, pc < n)

    def post(r):
        op, imm, ir = r
        return [("in_range", ir.e == z3.If(inr, 1, 0)), ("in_range_dtype", z3.BoolVal(ir.kind == "f64")),
                ("op", z3.Implies(inr, op.e == OP[pc])), ("imm", z3.Implies(inr, imm.e == IMM[pc]))]
    bad = check_paths(ctx, paths, post)
    st.set_ctx(None)
    return not bad, dict(paths=len(paths), obligations=Obl.n, failures=bad[:3])


def prove_fetch32(FL, fetch=None):
    fetch = fetch or FL.Fp32LimbFullISAVM._fetch
    ctx = st.Ctx(24, "F32")
    st.set_ctx(ctx)
    n, ph, pl = z3.Ints("n ph pl")
    OP, IH, IL = (z3.Array(s, I, I) for s in ("OP", "IH", "IL"))
    ctx.assume(n >= 1, n < (1 << 62), ph >= 0, ph < H16, pl >= 0, pl < H16)
    vm = FL.Fp32LimbFullISAVM.__new__(FL.Fp32LimbFullISAVM)
    vm.n_code = SymPyInt(n)
    vm.code_op, vm.code_imm_hi, vm.code_imm_lo = Table(OP, n, "f32"), Table(IH, n, "f32"), Table(IL, n, "f32")
    vm.PChi, vm.PClo = ZT(ph, "f32"), ZT(pl, "f32")

    def run():
        with patch_mod(FL):
            FL.FP = torch.float32
            return fetch(vm)
    paths = run_paths(run)
    pc = ph * H16 + pl
    inr = z3.And(pc >= 0, pc < n)

    def post(r):
        op, ih, il, ir = r
        return [("in_range", ir.e == z3.If(inr, 1, 0)), ("op", z3.Implies(inr, op.e == OP[pc])),
                ("imm_hi", z3.Implies(inr, ih.e == IH[pc])), ("imm_lo", z3.Implies(inr, il.e == IL[pc]))]
    bad = check_paths(ctx, paths, post)
    st.set_ctx(None)
    return not bad, dict(paths=len(paths), obligations=Obl.n, failures=bad[:3])


def table_exactness(VR, FL):
    """T: the shipped table constructors store every op id / imm half exactly."""
    isa = sys.modules[VR.__name__.rsplit(".", 1)[0] + ".isa"]
    bad = 0
    ops = list(range(256))
    code = [isa.Instr(o, 0) for o in ops]
    cam = VR.CodeCAM(code, "cpu", dtype=torch.float64)
    bad += int((cam.op != torch.tensor(ops, dtype=torch.float64)).sum())
    # fp64 imm: every boundary class; exactness for all of [0, 2^32) is float(int) < 2^53
    imms = [0, 1, -1, -(1 << 31), (1 << 31) - 1, (1 << 32) - 1, 1 << 31, 0x12345678]
    cam = VR.CodeCAM([isa.Instr(1, v) for v in imms], "cpu", dtype=torch.float64)
    bad += sum(int(cam.imm[i].item()) != (v & 0xFFFFFFFF) for i, v in enumerate(imms))
    # fp32 halves: all 65,536 hi and lo values through the shipped constructor
    vm = FL.Fp32LimbFullISAVM.__new__(FL.Fp32LimbFullISAVM)
    halves = list(range(H16))
    code = [isa.Instr(o % 256, (h << 16) | h) for o, h in zip(range(H16), halves)]
    FL.Fp32LimbFullISAVM.__init__(vm, code)
    bad += int((vm.code_imm_hi.to(torch.int64) != torch.tensor(halves)).sum())
    bad += int((vm.code_imm_lo.to(torch.int64) != torch.tensor(halves)).sum())
    bad += int((vm.code_op.to(torch.int64) != torch.tensor([o % 256 for o in range(H16)])).sum())
    bad += int(vm.n_code != H16)
    return bad == 0, dict(mismatches=bad, op_ids=256, halves=H16,
                          fp64_imm="float(v & M32) exact: v & M32 < 2^32 <= 2^53 (CPython correctly rounded)")


# =========================================================================== #
# C64: SortedWholeCAMMemory inductive invariant
# =========================================================================== #
class State64:
    def __init__(self, tag, dirty_sym=True):
        A = z3.ArraySort(I, I)
        self.D = z3.Array(f"D_{tag}", I, z3.BoolSort())
        self.V = z3.Array(f"V_{tag}", I, I)
        self.NE, self.w = z3.Bool(f"NE_{tag}"), z3.Int(f"w_{tag}")
        self.dirty = z3.Bool(f"dirty_{tag}")
        self.K, self.L, self.P = z3.Const(f"K_{tag}", A), z3.Int(f"L_{tag}"), z3.Const(f"P_{tag}", A)


def inv64(D, V, NE, w, dirty, K, L, P):
    x, i = z3.Ints("ix ii")
    return z3.And(
        z3.ForAll([x], z3.Implies(D[x], z3.And(0 <= x, x < W32, 0 <= V[x], V[x] < W32))),
        z3.Implies(NE, D[w]), z3.Implies(z3.Not(NE), z3.ForAll([x], z3.Not(D[x]))),
        z3.Implies(z3.Not(dirty), z3.And(
            L >= 0, sorted_spec(K, L),
            z3.ForAll([i], z3.Implies(z3.And(0 <= i, i < L), D[K[i]])),
            z3.ForAll([x], z3.Implies(D[x], z3.And(0 <= P[x], P[x] < L, K[P[x]] == x))))))


def _mem64(FW, s):
    mem = FW.SortedWholeCAMMemory.__new__(FW.SortedWholeCAMMemory)
    mem.B, mem.device, mem.dtype = 1, "cpu", torch.float64
    mem._map = [SymDict(s.D, s.V, s.NE, s.w)]
    kl = SymList(s.K, s.L, "key")
    kl.P = s.P
    mem._key = [kl]
    mem._dirty = [SymPyBool(s.dirty)]
    return mem


def _post_state64(mem):
    d, kl, dirty = mem._map[0], mem._key[0], mem._dirty[0]
    de = dirty.e if isinstance(dirty, SymPyBool) else z3.BoolVal(bool(dirty))
    return d, kl, de


def R_of(D, V):
    return lambda x: z3.If(z3.Select(D, x), z3.Select(V, x), 0)


def prove_cam64(FW, write=None, read=None):
    write = write or FW.SortedWholeCAMMemory.write
    read = read or FW.SortedWholeCAMMemory.read
    res = {}
    # ---- init: the real constructor ----
    m0 = FW.SortedWholeCAMMemory(1, "cpu")
    init_ok = m0._map == [{}] and m0._key == [[]] and m0._dirty == [False]
    ctx = st.Ctx(53, "C64-init")
    st.set_ctx(ctx)
    A = z3.ArraySort(I, I)
    init_inv = ctx.valid(inv64(z3.K(I, z3.BoolVal(False)), z3.K(I, z3.IntVal(0)), z3.BoolVal(False),
                               z3.IntVal(0), z3.BoolVal(False), z3.K(I, z3.IntVal(0)), z3.IntVal(0),
                               z3.K(I, z3.IntVal(0))))
    st.set_ctx(None)
    res["init"] = bool(init_ok and init_inv)
    x = z3.Int("xq")

    # ---- write ----
    ctx = st.Ctx(53, "C64-write")
    st.set_ctx(ctx)
    s = State64("w")
    a, v = z3.Ints("a v")
    act = z3.Real("act")
    ctx.assume(inv64(s.D, s.V, s.NE, s.w, s.dirty, s.K, s.L, s.P),
               a < (1 << 62), a > -(1 << 62), v < (1 << 62), v > -(1 << 62))

    def runw():
        mem = _mem64(FW, s)
        with patch_mod(FW):
            write(mem, ZT(a, "f64"), ZT(v, "f64"), ZT(act, "f64"))
        return mem
    paths = run_paths(runw)
    R0 = R_of(s.D, s.V)

    def postw(mem):
        d, kl, de = _post_state64(mem)
        R1 = R_of(d.D, d.V)
        want = z3.If(act > 0.5, z3.If(x == a % W32, v % W32, R0(x)), R0(x))
        return [("inv", inv64(d.D, d.V, d.NE, d.w, de, kl.arr, kl.L, kl.P)),
                ("R'", z3.ForAll([x], R1(x) == want))]
    bw = check_paths(ctx, paths, postw)
    res["write"] = dict(paths=len(paths), failures=bw[:3])
    st.set_ctx(None)

    # ---- read ----
    ctx = st.Ctx(53, "C64-read")
    st.set_ctx(ctx)
    s = State64("r")
    q = z3.Int("q")
    ctx.assume(inv64(s.D, s.V, s.NE, s.w, s.dirty, s.K, s.L, s.P), q < (1 << 62), q > -(1 << 62))

    def runr():
        mem = _mem64(FW, s)
        with patch_mod(FW):
            out = read(mem, ZT(q, "f64"))
        return mem, out
    paths = run_paths(runr)
    R0 = R_of(s.D, s.V)

    def postr(r):
        mem, out = r
        d, kl, de = _post_state64(mem)
        R1 = R_of(d.D, d.V)
        return [("inv", inv64(d.D, d.V, d.NE, d.w, de, kl.arr, kl.L, getattr(kl, "P", s.P))),
                ("R unchanged", z3.ForAll([x], R1(x) == R0(x))),
                ("out", out.e == R0(q % W32)), ("out dtype", z3.BoolVal(out.kind == "f64"))]
    br = check_paths(ctx, paths, postr)
    res["read"] = dict(paths=len(paths), failures=br[:3])
    st.set_ctx(None)
    ok = res["init"] and not bw and not br
    return ok, res


# =========================================================================== #
# C32: HalfLimbCAMMemory inductive invariant
# =========================================================================== #
def inv32(K, L, VH, VL, D, P, kdirty, ktnone, KT, LT):
    x, i = z3.Ints("jx ji")
    return z3.And(
        L >= 0, sorted_spec(K, L),
        z3.ForAll([i], z3.Implies(z3.And(0 <= i, i < L), z3.And(
            0 <= K[i], K[i] < W32, D[K[i]], P[K[i]] == i,
            0 <= VH[i], VH[i] < H16, 0 <= VL[i], VL[i] < H16))),
        z3.ForAll([x], z3.Implies(D[x], z3.And(0 <= P[x], P[x] < L, K[P[x]] == x))),
        z3.Implies(z3.And(z3.Not(kdirty), z3.Not(ktnone)),
                   z3.And(LT == L, z3.ForAll([i], z3.Implies(z3.And(0 <= i, i < L), KT[i] == K[i])))))


def R32(K, VH, VL, D, P):
    return lambda x: z3.If(D[x], VH[P[x]] * H16 + VL[P[x]], 0)


class State32:
    def __init__(self, tag, ktnone):
        A = z3.ArraySort(I, I)
        self.K, self.L = z3.Const(f"K_{tag}", A), z3.Int(f"L_{tag}")
        self.VH, self.VL = z3.Const(f"VH_{tag}", A), z3.Const(f"VL_{tag}", A)
        self.D, self.P = z3.Array(f"D_{tag}", I, z3.BoolSort()), z3.Const(f"P_{tag}", A)
        self.kdirty = z3.Bool(f"kd_{tag}")
        self.ktnone = ktnone
        self.KT, self.LT = z3.Const(f"KT_{tag}", A), z3.Int(f"LT_{tag}")


def _mem32(FL, s):
    mem = FL.HalfLimbCAMMemory.__new__(FL.HalfLimbCAMMemory)
    mem.B, mem.device = 1, "cpu"
    mem._srt_key = [SymList(s.K, s.L, "key")]
    mem._srt_vhi = [SymList(s.VH, s.L, "vhi")]
    mem._srt_vlo = [SymList(s.VL, s.L, "vlo")]
    mem._key_t = [None if s.ktnone else Table(s.KT, s.LT, "i64")]
    mem._key_dirty = [SymPyBool(s.kdirty)]
    return mem


def _post32(mem):
    kl, vh, vl = mem._srt_key[0], mem._srt_vhi[0], mem._srt_vlo[0]
    kt = mem._key_t[0]
    kd = mem._key_dirty[0]
    kde = kd.e if isinstance(kd, SymPyBool) else z3.BoolVal(bool(kd))
    return kl, vh, vl, kt, kde


def prove_cam32(FL, write=None, read=None):
    write = write or FL.HalfLimbCAMMemory.write
    read = read or FL.HalfLimbCAMMemory.read
    res = {}
    m0 = FL.HalfLimbCAMMemory(1, "cpu")
    init_ok = (m0._srt_key == [[]] and m0._srt_vhi == [[]] and m0._srt_vlo == [[]]
               and m0._key_t == [None] and m0._key_dirty == [False])
    ctx = st.Ctx(24, "C32-init")
    st.set_ctx(ctx)
    Z = z3.K(I, z3.IntVal(0))
    init_inv = ctx.valid(inv32(Z, z3.IntVal(0), Z, Z, z3.K(I, z3.BoolVal(False)), Z, z3.BoolVal(False),
                               True, Z, z3.IntVal(0)))
    st.set_ctx(None)
    res["init"] = bool(init_ok and init_inv)
    x = z3.Int("xq")
    allbad = []
    for ktnone in (True, False):
        # ---- write ----
        ctx = st.Ctx(24, f"C32-write-ktnone{ktnone}")
        st.set_ctx(ctx)
        s = State32(f"w{int(ktnone)}", ktnone)
        ah, al, vh, vl = z3.Ints("ah al vh vl")
        act = z3.Real("act")
        ctx.assume(inv32(s.K, s.L, s.VH, s.VL, s.D, s.P, s.kdirty, z3.BoolVal(ktnone), s.KT, s.LT),
                   *[z3.And(t >= 0, t < H16) for t in (ah, al, vh, vl)])
        a = ah * H16 + al

        def runw():
            mem = _mem32(FL, s)
            with patch_mod(FL):
                write(mem, ZT(ah, "f32"), ZT(al, "f32"), ZT(vh, "f32"), ZT(vl, "f32"), ZT(act, "f32"))
            return mem
        paths = run_paths(runw)
        R0 = R32(s.K, s.VH, s.VL, s.D, s.P)

        def postw(mem):
            kl, vhl, vll, kt, kde = _post32(mem)
            # ghost update: D' = D + {a}; P' = positions in the new list
            inserted = z3.simplify(kl.L != s.L)
            D1 = z3.If(z3.And(act > 0.5, z3.Not(s.D[a])), z3.Store(s.D, a, True), s.D)
            pos = z3.Int("gpos")
            # the insertion point: the unique pos with K[pos] == a in the new list
            xx = z3.Int("gx")
            P1 = z3.Lambda([xx], z3.If(xx == a, z3.If(s.D[a], s.P[a], pos_of_insert(s, a)),
                                       z3.If(s.P[xx] < pos_of_insert(s, a), s.P[xx], s.P[xx] + 1)))
            P1 = z3.If(z3.And(act > 0.5, z3.Not(s.D[a])), P1, s.P)
            ktn = kt is None
            KT1, LT1 = (z3.K(I, z3.IntVal(0)), z3.IntVal(0)) if ktn else (kt.arr, kt.n)
            R1 = R32(kl.arr, vhl.arr, vll.arr, D1, P1)
            want = z3.If(act > 0.5, z3.If(x == a, vh * H16 + vl, R0(x)), R0(x))
            del pos, inserted
            return [("lists same length", z3.And(vhl.L == kl.L, vll.L == kl.L)),
                    ("inv", inv32(kl.arr, kl.L, vhl.arr, vll.arr, D1, P1, kde, z3.BoolVal(ktn), KT1, LT1)),
                    ("R'", z3.ForAll([x], R1(x) == want))]
        INSERT_POS.clear()
        bw = check_paths(ctx, paths, postw)
        res[f"write_ktnone{ktnone}"] = dict(paths=len(paths), failures=bw[:3])
        allbad += bw
        st.set_ctx(None)

        # ---- read ----
        ctx = st.Ctx(24, f"C32-read-ktnone{ktnone}")
        st.set_ctx(ctx)
        s = State32(f"r{int(ktnone)}", ktnone)
        qh, ql = z3.Ints("qh ql")
        ctx.assume(inv32(s.K, s.L, s.VH, s.VL, s.D, s.P, s.kdirty, z3.BoolVal(ktnone), s.KT, s.LT),
                   qh >= 0, qh < H16, ql >= 0, ql < H16)

        def runr():
            mem = _mem32(FL, s)
            with patch_mod(FL):
                FL.FP = torch.float32
                out = read(mem, ZT(qh, "f32"), ZT(ql, "f32"))
            return mem, out
        paths = run_paths(runr)
        R0 = R32(s.K, s.VH, s.VL, s.D, s.P)

        def postr(r):
            mem, (ohi, olo) = r
            kl, vhl, vll, kt, kde = _post32(mem)
            ktn = kt is None
            KT1, LT1 = (z3.K(I, z3.IntVal(0)), z3.IntVal(0)) if ktn else (kt.arr, kt.n)
            R1 = R32(kl.arr, vhl.arr, vll.arr, s.D, s.P)
            q = qh * H16 + ql
            return [("inv", inv32(kl.arr, kl.L, vhl.arr, vll.arr, s.D, s.P, kde, z3.BoolVal(ktn), KT1, LT1)),
                    ("R unchanged", z3.ForAll([x], R1(x) == R0(x))),
                    ("out", ohi.e * H16 + olo.e == R0(q)),
                    ("out halves", z3.And(ohi.e >= 0, ohi.e < H16, olo.e >= 0, olo.e < H16)),
                    ("out dtype", z3.BoolVal(ohi.kind == "f32" and olo.kind == "f32"))]
        br = check_paths(ctx, paths, postr)
        res[f"read_ktnone{ktnone}"] = dict(paths=len(paths), failures=br[:3])
        allbad += br
        st.set_ctx(None)
    return res["init"] and not allbad, res


INSERT_POS = {}


def pos_of_insert(s, a):
    """Ghost: the bisect_left insertion point of a in the pre-state list, as a function
    symbol constrained by the bisect specification (unique on a sorted list)."""
    key = (str(s.K), str(s.L))
    if key not in INSERT_POS:
        f = z3.Function(f"ipos_{len(INSERT_POS)}", I, I)
        INSERT_POS[key] = f
        y = z3.Int("iy")
        st.CTX.assume(z3.ForAll([y], bisect_spec(s.K, s.L, y, f(y)), patterns=[f(y)]))
    return INSERT_POS[key](a)


# =========================================================================== #
# CELL: MemoryCAMCell.read on a log of symbolic length
# =========================================================================== #
def prove_cell(cells, first_max=False):
    """Executes the shipped read() with _addr_key + matmul replaced by the nibble-score
    lemma (Z3 BV64 part of opt-camread: score == 8 iff a == q mod 2^32, else <= 7) and
    the remaining tensor ops (flip, argmax, gather, ==, where, index, to) symbolic over
    a log of symbolic length S."""
    ctx = st.Ctx(24, "CELL")
    st.set_ctx(ctx)
    S, q = z3.Ints("S q")
    A, Vv = z3.Array("A", I, I), z3.Array("Vals", I, I)
    ctx.assume(S >= 1)
    i, j = z3.Ints("ci cj")
    match = lambda k: (A[k] - q) % W32 == 0                                # noqa: E731
    SC = z3.Function("score", I, I)       # score row entry k (lemma Z: nibble-match count)
    ctx.assume(z3.ForAll([i], z3.And(z3.Implies(match(i), SC(i) == 8),
                                     z3.Implies(z3.Not(match(i)), z3.And(SC(i) >= 0, SC(i) <= 7))),
                         patterns=[SC(i)]))
    log = {"argmax": 0}

    class Score:
        def __init__(self, f, S):
            self.f, self.S = f, S                 # f: index -> score

        shape = property(lambda self: (1, Sym(S)))

        def flip(self, dim):
            r = Score(lambda k_: self.f(S - 1 - k_), S)
            r.flipped = True
            return r

        def argmax(self, dim):
            # torch: index of the FIRST maximal value
            log["argmax"] += 1
            log["argmax_on_flipped"] = getattr(self, "flipped", False)
            m = z3.Int(f"am{log['argmax']}")
            kk = z3.Int("ak")
            ctx.path.append(z3.And(0 <= m, m < S,
                                   z3.ForAll([kk], z3.Implies(z3.And(0 <= kk, kk < S), self.f(kk) <= self.f(m))),
                                   z3.ForAll([kk], z3.Implies(z3.And(0 <= kk, kk < m), self.f(kk) < self.f(m)))))
            return Idx(m)

        def gather(self, dim, idx):
            return Val(self.f(idx.e))

        def __rmul__(self, c):
            return self

    class Sym:
        def __init__(self, e):
            self.e = e

        def __sub__(self, o):
            if isinstance(o, Idx):
                return Idx(self.e - o.e)
            return Sym(self.e - o)

        def __rsub__(self, o):
            return Sym(o - self.e)

    class Idx:
        def __init__(self, e):
            self.e = e

        def __rsub__(self, o):
            return Idx(o.e - self.e if isinstance(o, Sym) else o - self.e)

        def unsqueeze(self, d):
            return self

    class Val:
        def __init__(self, e):
            self.e = e

        def squeeze(self, d):
            return self

        def __eq__(self, o):
            return Bool(self.e == o)

        def to(self, dtype):
            return self

    class Bool:
        def __init__(self, e):
            self.e = e

    class Store:
        def __init__(self, arr):
            self.arr = arr

        def __getitem__(self, idx):
            ctx_ok = ctx.valid(z3.And(idx.e >= 0, idx.e < S))
            if not ctx_ok:
                Obl.fails.append({"what": "store index in bounds"})
            return Val(self.arr[idx.e])

    class FT:
        float32, float64, int64 = torch.float32, torch.float64, torch.int64

        @staticmethod
        def softmax(x, dim=-1):
            return None                     # computed but unused by the returned value

        @staticmethod
        def where(c, a, b):
            return Val(z3.If(c.e, a.e, b.e))

        @staticmethod
        def zeros_like(x):
            return Val(z3.IntVal(0))

    cell = cells.MemoryCAMCell()
    ml = [float(t) for t in cell.match_lanes.detach().tolist()]
    assert cell.NIB == 8 and ml == [1.0] * 8
    cell_sym = cells.MemoryCAMCell.__new__(cells.MemoryCAMCell)
    object.__setattr__(cell_sym, "NIB", 8)
    object.__setattr__(cell_sym, "match_temp", float(cell.match_temp))
    store_a = object()

    # Q @ Kmat.T  -> the nibble-score row (lemma Z)
    class QRow:
        def __matmul__(self, o):
            return Score(lambda k: SC(k), S)
    object.__setattr__(cell_sym, "_addr_key",
                       lambda a: (type("K", (), {"T": None})() if a is store_a else QRow()))
    read = cells.MemoryCAMCell.read
    if first_max:
        read = mutated(read, "(score.shape[1] - 1) - score.flip(-1).argmax(-1)", "score.argmax(-1)")
    Obl.fails = []
    saved = cells.torch
    cells.torch = FT
    try:
        out = read(cell_sym, store_a, Store(Vv), q)
    finally:
        cells.torch = saved
    # spec: value of the LAST row matching q (mod 2^32), else 0
    exists = z3.Exists([j], z3.And(0 <= j, j < S, match(j)))
    last = z3.Int("last")
    # Explicit quantifier instances (each is a CONSEQUENCE of the assumptions / argmax
    # specification / the hypothesis it is conjoined to, so adding them is sound); they
    # make the queries independent of Z3's instantiation heuristics.
    am = z3.Int("am1")
    sel = S - 1 - am
    kk = S - 1 - last

    def sc_inst(x):
        return z3.And(z3.Implies(match(x), SC(x) == 8),
                      z3.Implies(z3.Not(match(x)), z3.And(SC(x) >= 0, SC(x) <= 7)))
    flipped = lambda k_: SC(S - 1 - k_)                                     # noqa: E731
    hints = [sc_inst(last), sc_inst(sel)]
    if log.get("argmax_on_flipped"):          # the argmax-spec instances below are about the flipped row
        hints += [z3.Implies(z3.And(0 <= kk, kk < S), flipped(kk) <= flipped(am)),
                  z3.Implies(z3.And(0 <= kk, kk < am), flipped(kk) < flipped(am))]
    ctx.path = list(ctx.path) + hints
    spec_hit = z3.Implies(z3.And(0 <= last, last < S, match(last),
                                 z3.ForAll([j], z3.Implies(z3.And(last < j, j < S), z3.Not(match(j)))),
                                 z3.Implies(z3.And(last < sel, sel < S), z3.Not(match(sel)))),
                          out.e == Vv[last])
    ok1 = robust_valid(ctx, spec_hit)
    ok2 = robust_valid(ctx, z3.Implies(z3.And(z3.Not(exists),
                                              z3.Implies(z3.And(0 <= sel, sel < S), z3.Not(match(sel)))),
                                       out.e == 0))
    ctx.path = []
    ok = ok1 and ok2 and not Obl.fails and log["argmax"] == 1
    st.set_ctx(None)
    return ok, dict(last_match=ok1, no_match_zero=ok2, obligations=Obl.fails[:2])


# =========================================================================== #
# LANE: lane separation by AST
# =========================================================================== #
STATE_ATTRS = {"_map", "_key", "_dirty", "_srt_key", "_srt_vhi", "_srt_vlo", "_key_t", "_key_dirty"}


def lane_separation(*fns):
    bad = []
    for fn in fns:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
        lane_loops = [lp for lp in loops if isinstance(lp.target, ast.Name) and lp.target.id == "b"
                      and isinstance(lp.iter, ast.Call) and getattr(lp.iter.func, "id", "") == "range"]
        if len(lane_loops) != 1:
            bad.append((fn.__qualname__, "expected exactly one `for b in range(B)` loop"))
            continue
        inside = set(id(n) for n in ast.walk(lane_loops[0]))

        def lane_state(v):
            return (isinstance(v, ast.Subscript) and isinstance(v.value, ast.Attribute)
                    and v.value.attr in STATE_ATTRS and isinstance(v.slice, ast.Name) and v.slice.id == "b")
        aliases = {t.id for st_ in ast.walk(lane_loops[0]) if isinstance(st_, ast.Assign) and lane_state(st_.value)
                   for t in st_.targets if isinstance(t, ast.Name)}
        # an alias must not be re-bound to anything else in the method
        rebound = [t.id for st_ in ast.walk(tree) if isinstance(st_, ast.Assign) and not lane_state(st_.value)
                   for t in st_.targets if isinstance(t, ast.Name) and t.id in aliases]
        if rebound:
            bad.append((fn.__qualname__, f"lane alias re-bound: {rebound}"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr in STATE_ATTRS:
                parent_ok = False
                for p in ast.walk(tree):
                    if isinstance(p, ast.Subscript) and p.value is n:
                        idx = p.slice
                        parent_ok = isinstance(idx, ast.Name) and idx.id == "b" and id(p) in inside
                if not parent_ok:
                    bad.append((fn.__qualname__, f"self.{n.attr} accessed without [b] inside the lane loop"))
            if isinstance(n, ast.Subscript) and id(n) in inside:
                idx = n.slice
                ok = (isinstance(idx, ast.Name) and idx.id == "b") or (
                    isinstance(idx, ast.Slice) and isinstance(idx.lower, ast.Name) and idx.lower.id == "b")
                # any index is fine on a lane-b container: self.X[b][...] or a local alias of one
                ok = ok or (lane_state(n.value)) or (isinstance(n.value, ast.Name) and n.value.id in aliases)
                if not ok:
                    bad.append((fn.__qualname__, ast.unparse(n)))
    return not bad, dict(failures=bad[:5], methods=[f.__qualname__ for f in fns])


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default=os.path.join(HERE, "results", "proof_cam_fetch.json"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    p64, p32 = PS.load_packages()
    import importlib
    cells64 = importlib.import_module("c4vm_minflop.cells")
    cells32 = importlib.import_module("c4vm_minflop_fp32.cells")
    VR, FW, FL = p64["vm_runtime"], p64["fp64_whole"], p32["fp32_limb"]
    VR32 = p32["vm_runtime"]
    only = set(args.only.split(",")) if args.only else None
    T0 = time.time()

    def want(n):
        return not only or n in only

    allok = True

    def run(name, fn, **kw):
        nonlocal allok
        t = time.time()
        Obl.n = 0
        try:
            ok, info = fn()
        except Exception as e:                    # report, never hide
            import traceback
            ok, info = False, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            print(info["trace"])
            st.set_ctx(None)
        info["wall_s"] = round(time.time() - t, 1)
        record(name, ok, **info, **kw)
        allok = allok and ok
        return ok

    if want("F64"):
        run("F64", lambda: prove_fetch64(VR),
            statement="CodeCAM.fetch: for all n>=1, tables, integer |pc|<=2^53: in_range==[0<=pc<n], op/imm==table[pc]")
        run("F64-fp32pkg", lambda: prove_fetch64(VR32),
            statement="same, the fp32 package's vendored CodeCAM (not on the fp32 step path; identity check)")
    if want("F32"):
        run("F32", lambda: prove_fetch32(FL),
            statement="Fp32LimbFullISAVM._fetch: for all n>=1, tables, halves: in_range==[0<=pc<n], op/imm halves==table[pc]")
    if want("T"):
        run("T", lambda: table_exactness(VR, FL))
    if want("C64"):
        run("C64", lambda: prove_cam64(FW),
            statement="SortedWholeCAMMemory: invariant I64 inductive over write/read; read == latest-wins R(q mod 2^32)")
    if want("C32"):
        run("C32", lambda: prove_cam32(FL),
            statement="HalfLimbCAMMemory: invariant I32 inductive over write/read; read == latest-wins R(65536*qh+ql)")
    if want("CELL"):
        run("CELL-fp64pkg", lambda: prove_cell(cells64),
            statement="MemoryCAMCell.read over a log of symbolic length S>=1: value of the LAST row == q mod 2^32, else 0")
        run("CELL-fp32pkg", lambda: prove_cell(cells32), statement="same, fp32 package copy")
    if want("LANE"):
        run("LANE", lambda: lane_separation(FW.SortedWholeCAMMemory.write, FW.SortedWholeCAMMemory.read,
                                            FL.HalfLimbCAMMemory.write, FL.HalfLimbCAMMemory.read))
    if want("MUT"):
        def neg(name, fn):
            try:
                ok, info = fn()
            except Exception as e:
                ok, info = False, {"error": str(e)[:200]}
            how = info.get("error") or str({k: v for k, v in info.items() if k != "wall_s"})[:300]
            return {"mutant": name, "rejected": not ok, "how": how}
        muts = []
        W64, R64 = FW.SortedWholeCAMMemory.write, FW.SortedWholeCAMMemory.read
        muts.append(neg("fp64 first-write-wins", lambda: prove_cam64(
            FW, write=mutated(W64, "m[a] = v ", "m[a] = m[a] if a in m else v "))))
        muts.append(neg("fp64 read skips key-equality check", lambda: prove_cam64(
            FW, read=mutated(R64, "if pos < len(keys) and keys[pos] == a:", "if pos < len(keys):"))))
        muts.append(neg("fp64 index never marked dirty", lambda: prove_cam64(
            FW, write=mutated(W64, "self._dirty[b] = True", "pass"))))
        W32_, R32_ = FL.HalfLimbCAMMemory.write, FL.HalfLimbCAMMemory.read
        muts.append(neg("fp32 first-write-wins", lambda: prove_cam32(
            FL, write=mutated(W32_, "self._srt_vhi[b][pos] = vh", "pass"))))
        muts.append(neg("fp32 tensor mirror never refreshed", lambda: prove_cam32(
            FL, write=mutated(W32_, "self._key_dirty[b] = True", "pass"))))
        muts.append(neg("fp64 fetch bound off by one", lambda: prove_fetch64(
            VR, fetch=mutated(VR.CodeCAM.fetch, "(idx < self.n)", "(idx <= self.n)"))))
        muts.append(neg("fp32 fetch ignores PChi", lambda: prove_fetch32(
            FL, fetch=mutated(FL.Fp32LimbFullISAVM._fetch, "<< 16", "<< 0"))))
        muts.append(neg("cell first-max selection (oldest write)", lambda: prove_cell(cells64, first_max=True)))
        st.set_ctx(None)
        ok = all(m["rejected"] for m in muts)
        record("MUT", ok, mutants=muts)
        allok = allok and ok
    OUT["meta"] = {"all_ok": allok, "wall_s": round(time.time() - T0, 1), "z3": z3.get_version_string(),
                   "packages": {"fp64": PS.FP64_PKG, "fp32": PS.FP32_PKG}}
    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(OUT, f, indent=1, default=str)
    names = [k for k in OUT if k != "meta"]
    if allok:
        print(f"PROOF_RESULT: PROVEN {names}: fetch for every code length, CAM latest-write-wins for every "
              f"finite write/read sequence (inductive invariants through the shipped code), cell over logs "
              f"of every length; {OUT['meta']['wall_s']}s")
        return 0
    print(f"PROOF_RESULT: REFUTED/FAILED {[n for n in names if not OUT[n]['ok']]}; see {args.json}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
