#!/usr/bin/env python3
"""Symbolic execution of the REAL bytecam.ByteCells store/read methods over Z3 terms.

Target 3 of proof/complete-all-verify (docs/PROOF_CA_VERIFY.md): the Doom verifiers'
lanes (doom_verify.LayeredByteMem) read a word as the little-endian composition of
bytes q..q+3; the serial machine reads ONE shim cell (bytecam.ByteCells via
ByteCoherentCAM, read = the package's SortedWholeCAMMemory.read).  The assumption

    (A)  in every serial state reachable from boot, for every read address q the
         verifier lets through, cell-view(q) == LE(bytes q..q+3)

is proven here by induction over UNBOUNDED store sequences:

    INV(c)  :=  view(c) == LE(M, c)   with view(c) = cells[c] if c in cells else 0
    KEYS(c) :=  c in key-index  <=>  c in cells
    base    :   empty cells, zero bytes  =>  INV, KEYS everywhere
    step    :   for each store method S of ByteCells (write_word, write_byte,
                write_bytes with ANY length n) and every input (address, value, data):
                INV(c0) & KEYS(c0) before  =>  INV(c0) & KEYS(c0) after, for a
                skolem cell c0 (post-state at c0 depends only on the pre-state at c0
                and on bytes c0..c0+3, which the engine enforces -- see 'partial')
    read    :   ByteCells.read(q) under INV(q) == LE(M, q)

Nothing is retyped: the methods run unmodified; only their module globals (``range``,
``enumerate``, ``len``, ``int``) and the objects they receive (pages, cells, data)
are replaced by symbolic stand-ins.  Loops whose trip count is symbolic (the refresh
sweep of a clipped / n-byte store, the byte loop of write_bytes) are SUMMARISED
soundly:
  pass 1 (probe): the loop body runs once on a fresh index J with every read havoc'd
          and every write recorded, over every body path; this yields, per loop site,
          the key function kf_A(J) of every array A the body writes.  Checked: one
          key function per array (Z3-equivalent across all probes), the body reads a
          loop-written array only at its own key, keys do not depend on read values.
  pass 2 (real): only the iterations i with kf_A(i) in the RELEVANT key set of A
          (bytes (c0+k) mod 2^32, k<4; cells/key-index c0) are executed, each chosen
          by a hit/miss branch (hit: exists i in range with kf(i) = r; miss: forall i
          in range, kf(i) != r).  kf injectivity on the range is proven per path.
          After the loop A is 'partial': any later read of A off its relevant set
          aborts (fail-closed).

Domains (per bytecam version):
  vendored (analysis/speculation_all/doom/vendor/bytecam.py; pre-fix, clipped refresh):
      NO-WRAP domain: every store's bytes lie below 2^32 (a + width <= 2^32), and
      c0 <= 2^32-4.  This contains the verifier's C6 domain (accesses in [0, 2^32-8]).
      EXPECT-SAT control: the full domain (the known D1 wrap defect, cited, not redone).
  fixed (c4_min/doom_minparam/bytecam.py; modular refresh, db0b16de): FULL domain,
      any a, c0 in [0, 2^32), n <= 2^32-6.
  mutant control: a copy of the vendored source with the word refresh lowered by one
      (a-2) must be REFUTED.
"""
from __future__ import annotations

import argparse
import builtins
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VENDOR_BC = os.path.join(C4R, "analysis", "speculation_all", "doom", "vendor", "bytecam.py")
FIXED_BC = os.path.join(C4R, "c4_min", "doom_minparam", "bytecam.py")
W = 64
MASK = 0xFFFFFFFF
BV = z3.BitVecSort(W)


def V(x):
    return z3.BitVecVal(x, W)


class Abort(Exception):
    pass


class Dead(Exception):
    """path infeasible"""


# --------------------------------------------------------------------------- #
# engine state
# --------------------------------------------------------------------------- #
class Eng:
    def __init__(self):
        self.pass_ = 1
        self.registry = {}          # site -> list of (J, {arr: kf})
        self.fresh_n = 0

    def fresh(self, name, sort=BV):
        self.fresh_n += 1
        return z3.Const(f"{name}_{self.fresh_n}", sort)

    # -- a run --
    def start_run(self, forced, base_pc):
        self.forced, self.vec, self.pc = list(forced), [], list(base_pc)
        self.probe = 0                  # probe-mode depth
        self.probe_acc = None           # accesses recorded in probe
        self.loopctx = []               # real summarised iterations: (i, kfs)
        self.partial = {}               # arr -> list of relevant keys
        self.n_checks = 0

    def feasible(self, extra):
        s = z3.Solver()
        s.set("timeout", 60000)
        s.add(*self.pc, *extra)
        r = s.check()
        if r == z3.unknown:
            raise Abort(f"solver unknown on feasibility ({s.reason_unknown()})")
        return r == z3.sat

    def decide2(self, c_true, c_false):
        """Branch on (c_true | c_false).  Returns the branch taken."""
        d = len(self.vec)
        ft = self.feasible([c_true])
        ff = self.feasible([c_false])
        if not ft and not ff:
            raise Dead()
        if d < len(self.forced):
            take = self.forced[d]
            if (take and not ft) or (not take and not ff):
                raise Dead()
        else:
            take = ft
        self.vec.append((take, ft and ff))
        self.pc.append(c_true if take else c_false)
        return take

    def decide(self, cond):
        cond = z3.simplify(cond)
        if z3.is_true(cond):
            return True
        if z3.is_false(cond):
            return False
        return self.decide2(cond, z3.Not(cond))

    def prove(self, goal, what):
        """goal valid under pc (else Abort)."""
        self.n_checks += 1
        s = z3.Solver()
        s.set("timeout", 120000)
        s.add(*self.pc, z3.Not(goal))
        r = s.check()
        if r != z3.unsat:
            raise Abort(f"side condition failed ({r}): {what}")


E = Eng()


def T(x):
    if isinstance(x, SymInt):
        return x.e
    if isinstance(x, bool):
        return V(int(x))
    if isinstance(x, int):
        assert -(1 << 62) < x < (1 << 62), x
        return V(x)
    raise Abort(f"unsupported operand {type(x)}")


class SymBool:
    def __init__(self, e):
        self.e = e

    def __bool__(self):
        return E.decide(self.e)


class SymInt:
    __slots__ = ("e",)

    def __init__(self, e):
        self.e = z3.simplify(e)

    def _c(self):
        v = self.e
        return v.as_signed_long() if z3.is_bv_value(v) else None

    def __add__(self, o): return SymInt(self.e + T(o))
    def __radd__(self, o): return SymInt(T(o) + self.e)
    def __sub__(self, o): return SymInt(self.e - T(o))
    def __rsub__(self, o): return SymInt(T(o) - self.e)
    def __mul__(self, o): return SymInt(self.e * T(o))
    def __rmul__(self, o): return SymInt(T(o) * self.e)
    def __and__(self, o): return SymInt(self.e & T(o))
    def __rand__(self, o): return SymInt(T(o) & self.e)
    def __or__(self, o): return SymInt(self.e | T(o))
    def __ror__(self, o): return SymInt(T(o) | self.e)
    def __rshift__(self, o): return SymInt(self.e >> T(o))      # arithmetic == Python
    def __lshift__(self, o): return SymInt(self.e << T(o))
    def __lt__(self, o): return SymBool(self.e < T(o))           # signed == Python
    def __le__(self, o): return SymBool(self.e <= T(o))
    def __gt__(self, o): return SymBool(self.e > T(o))
    def __ge__(self, o): return SymBool(self.e >= T(o))
    def __eq__(self, o): return SymBool(self.e == T(o))
    def __ne__(self, o): return SymBool(self.e != T(o))
    def __bool__(self): return E.decide(self.e != 0)
    def __hash__(self): raise Abort("symbolic value used as a hash key")
    def __index__(self): raise Abort("symbolic value used as an index")

    def to_bytes(self, n, order):
        assert order == "little"
        return [SymInt((self.e >> (8 * k)) & 0xFF) for k in range(n)]


# --------------------------------------------------------------------------- #
# symbolic arrays: bytes M (via pages), cells P/C, key index KS
# --------------------------------------------------------------------------- #
class Arr:
    """an array = base (uninterpreted z3 array) + ordered list of stores; a read is the
    explicit latest-store-wins If-chain over the stores, else the base (the array
    read-over-write axiom, unfolded -- much cheaper for the solver than Store terms)."""

    def __init__(self, name, rng):
        self.base = z3.Array(name, BV, rng)
        self.stores = []

    def store(self, key, val):
        a = Arr.__new__(Arr)
        a.base, a.stores = self.base, self.stores + [(key, val)]
        return a


def sel(a, key):
    e = z3.Select(a.base, key)
    for k, v in a.stores:
        e = z3.If(key == k, v, e)
    return e


class State:
    def __init__(self):
        self.M = Arr("M0", BV)
        self.P = Arr("P0", z3.BoolSort())
        self.C = Arr("C0", BV)
        self.KS = Arr("KS0", z3.BoolSort())


ST = None


def _read(arr, key):
    """read array ``arr`` ('M','P','C','KS') at key (z3 term)."""
    if E.probe:
        E.probe_acc.append(("r", arr, key))
        return E.fresh(f"havoc_{arr}", z3.BoolSort() if arr in ("P", "KS") else BV)
    for (i, kfs) in E.loopctx:
        if arr in kfs:
            E.prove(key == z3.substitute(kfs[arr][1], (kfs[arr][0], i)),
                    f"read of loop-written {arr} at its own key")
    if arr in E.partial:
        E.prove(z3.Or(*[key == r for r in E.partial[arr]]),
                f"read of partially-summarised {arr} inside its relevant set")
    return sel(getattr(ST, arr), key)


def _write(arr, key, val):
    if E.probe:
        E.probe_acc.append(("w", arr, key))
        return
    for (i, kfs) in E.loopctx:
        if arr not in kfs:
            raise Abort(f"summarised iteration writes {arr}, not seen in the probe")
        E.prove(key == z3.substitute(kfs[arr][1], (kfs[arr][0], i)),
                f"write of {arr} at the registered key")
    setattr(ST, arr, getattr(ST, arr).store(key, val))


class PageView:
    def __init__(self, k):
        self.base = T(k) << 16

    def _idx(self, o):
        return self.base + T(o)

    def __getitem__(self, o):
        if isinstance(o, slice):
            assert o.step is None
            n = z3.simplify(T(o.stop) - T(o.start))
            assert z3.is_bv_value(n) and n.as_long() == 4, n
            return [self[SymInt(T(o.start) + k)] for k in range(4)]
        return SymInt(_read("M", self._idx(o)))

    def __setitem__(self, o, val):
        if isinstance(o, slice):
            assert o.step is None
            n = z3.simplify(T(o.stop) - T(o.start))
            assert z3.is_bv_value(n) and n.as_long() == len(val) == 4, n
            for k in range(4):
                self[SymInt(T(o.start) + k)] = val[k]
            return
        _write("M", self._idx(o), T(val))


class SymPages:
    """Absent page == all-zero page (bytecam: _rb/_compose return 0 for an absent page,
    and a page is created as bytearray(PAGE) = zeros), so every page is 'present'."""

    def get(self, k, default=None):
        return PageView(k)

    def __setitem__(self, k, v):
        raise Abort("page creation reached (unreachable with total pages)")

    def __getitem__(self, k):
        return PageView(k)


class SymCells:
    def __contains__(self, c):
        return SymBool(_read("P", T(c)))      # Python applies bool() -> branch

    def __setitem__(self, c, v):
        k = T(c)
        _write("P", k, z3.BoolVal(True))
        _write("C", k, T(v))

    def get(self, c, default=0):
        k = T(c)
        p = _read("P", k)
        cv = _read("C", k)
        return SymInt(z3.If(p, cv, T(default)))


def on_new_key(c):
    _write("KS", T(c), z3.BoolVal(True))


class SymBytes:
    def __init__(self, n, D):
        self.n, self.D = n, D

    def byte(self, i):
        return SymInt(z3.ZeroExt(W - 8, z3.Select(self.D, T(i))))


# --------------------------------------------------------------------------- #
# patched builtins (module globals of the loaded bytecam copy)
# --------------------------------------------------------------------------- #
RELEVANT = {}       # arr -> list of z3 keys (set per run)


def _site():
    f = inspect.currentframe().f_back.f_back
    return (os.path.basename(f.f_code.co_filename), f.f_code.co_name, f.f_lineno)


def _summarised(lo, hi1, site, wrap):
    """generator over the iterations of range(lo, hi1) with symbolic trip count."""
    lo_e, hi_e = T(lo), T(hi1)
    if E.pass_ == 1:
        if not E.feasible([lo_e < hi_e]):
            return                      # empty on this path: no iteration
        J = E.fresh("J")
        pc_len = len(E.pc)
        E.pc.append(z3.And(lo_e <= J, J < hi_e))
        E.probe += 1
        saved = E.probe_acc
        E.probe_acc = []
        yield wrap(SymInt(J))
        acc = E.probe_acc
        E.probe_acc = saved
        E.probe -= 1
        del E.pc[pc_len:]               # probe constraints are not path facts
        kfs = {}
        for kind, arr, key in acc:
            if kind == "w":
                kfs.setdefault(arr, []).append(key)
        reg = {}
        for arr, keys in kfs.items():
            for k in keys:
                if any(str(d).startswith("havoc") for d in z3.z3util.get_vars(k)):
                    raise Abort(f"{site}: key of {arr} depends on a read value")
                s = z3.Solver()
                s.add(k != keys[0])
                if s.check() != z3.unsat:
                    raise Abort(f"{site}: two different write keys for {arr} in one body")
            reg[arr] = (J, keys[0])
        for kind, arr, key in acc:
            if kind == "r" and arr in reg:
                s = z3.Solver()
                s.add(key != reg[arr][1])
                if s.check() != z3.unsat:
                    raise Abort(f"{site}: body reads loop-written {arr} off its own key")
        E.registry.setdefault(site, []).append(reg)
        return
    if site not in E.registry:
        E.prove(hi_e <= lo_e, f"{site}: loop never probed, must be empty here")
        return
    regs = [r for r in E.registry[site] if r]
    arrs = sorted({a for r in regs for a in r})
    if not arrs:                # no probe path ever wrote: the loop has no effect
        return
    kfs = {}
    for a in arrs:
        cands = [r[a] for r in regs if a in r]
        kfs[a] = cands[0]
        for c in cands[1:]:
            if not _same_kf(c, cands[0]):
                raise Abort(f"{site}: key function of {a} differs between probe paths")
    in_rng = lambda x: z3.And(lo_e <= x, x < hi_e)  # noqa: E731
    # injectivity of every key function on this range (under the current path)
    for a, (J0, k0) in kfs.items():
        i1, i2 = E.fresh("inj"), E.fresh("inj")
        E.prove(z3.Implies(z3.And(in_rng(i1), in_rng(i2),
                                  z3.substitute(k0, (J0, i1)) == z3.substitute(k0, (J0, i2))),
                           i1 == i2), f"{site}: key function of {a} injective")
    # relevant targets, grouped by key function
    targets = []                # (r, [arrays])
    for a in arrs:
        for r in RELEVANT[a]:
            for t in targets:
                if t[1][0] != a and z3.eq(t[0], r) and _same_kf(kfs[t[1][0]], kfs[a]):
                    t[1].append(a)
                    break
            else:
                targets.append((r, [a]))
    hits = []
    for r, group in targets:
        J0, k0 = kfs[group[0]]
        kf = lambda x, J0=J0, k0=k0: z3.substitute(k0, (J0, x))  # noqa: E731
        g = _inverse(kf, in_rng, r, site)
        # hit <=> the unique candidate index lies in the range and maps to r
        if E.decide(z3.And(in_rng(g), kf(g) == r)):
            hits.append(g)
    for i in hits:
        E.loopctx.append((i, kfs))
        yield wrap(SymInt(i))
        E.loopctx.pop()
    for a in arrs:
        E.partial[a] = list(RELEVANT[a])


def _inverse(kf, in_rng, r, site):
    """an index term g(r) with: in_range(i) & kf(i) == r  =>  i == g(r)  (proven under the
    path condition, quantifier-free).  Then 'some iteration hits r' <=> in_range(g) &
    kf(g) == r, and the miss branch needs no quantifier."""
    k0 = kf(V(0))
    i = E.fresh("inv")
    for g in (r - k0, (r - k0) & MASK, r):
        s = z3.Solver()
        s.set("timeout", 60000)
        s.add(*E.pc, in_rng(i), kf(i) == r, i != g)
        if s.check() == z3.unsat:
            return z3.simplify(g)
    raise Abort(f"{site}: no inverse for the key function {kf(i)}")


def _same_kf(k1, k2):
    s = z3.Solver()
    s.add(z3.substitute(k1[1], (k1[0], k2[0])) != k2[1])
    return s.check() == z3.unsat


def sym_range(*args):
    if all(isinstance(a, int) for a in args):
        return builtins.range(*args)
    if len(args) == 1:
        lo, hi1 = 0, args[0]
    else:
        assert len(args) == 2, args
        lo, hi1 = args
    # every loop with SYMBOLIC bounds is summarised (also a constant trip count: only
    # the iterations touching the relevant keys run; the rest are proven irrelevant)
    return _summarised(lo, hi1, _site(), lambda s: s)


def sym_enumerate(x):
    if isinstance(x, SymBytes):
        site = _site()
        return _summarised(0, x.n, site, lambda s: (s, x.byte(s)))
    return builtins.enumerate(x)


def sym_len(x):
    if isinstance(x, SymBytes):
        return x.n
    return builtins.len(x)


class _IntNS:
    def __call__(self, *a, **k):
        return builtins.int(*a, **k)

    @staticmethod
    def from_bytes(bs, order):
        assert order == "little"
        bs = list(bs)
        if all(isinstance(b, int) for b in bs):
            return builtins.int.from_bytes(bytes(bs), order)
        e = V(0)
        for k, b in enumerate(bs):
            e = e | (T(b) << (8 * k))
        return SymInt(e)


def load_bytecam(path, tag, mutate=None):
    src = open(path).read()
    if mutate:
        old, new = mutate
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    spec = importlib.util.spec_from_loader(f"bytecam_{tag}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    mod.range, mod.enumerate, mod.len, mod.int = sym_range, sym_enumerate, sym_len, _IntNS()
    return mod, hashlib.sha256(src.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# the obligations
# --------------------------------------------------------------------------- #
def LE(M, c):
    return z3.Concat(*[z3.Extract(7, 0, sel(M, (c + k) & MASK)) for k in (3, 2, 1, 0)])


def inv_at(st, c):
    view = z3.If(sel(st.P, c), sel(st.C, c), V(0))
    bytes_ok = z3.And(*[z3.ULT(sel(st.M, (c + k) & MASK), 256) for k in range(4)])
    return z3.And(z3.Extract(31, 0, view) == LE(st.M, c), z3.Extract(63, 32, view) == 0,
                  bytes_ok, sel(st.KS, c) == sel(st.P, c))


def obligation(mod, method, domain):
    """Explore every path of ByteCells.<method> on symbolic inputs; prove INV & KEYS
    at a skolem cell c0 are preserved.  Returns (verdict, info)."""
    global ST
    c0 = z3.Const("c0", BV)
    a = z3.Const("a", BV)          # store address as the caller passes it
    v = z3.Const("v", BV)          # word value / byte value as passed
    n = z3.Const("n", BV)          # write_bytes length
    D = z3.Array("D", BV, z3.BitVecSort(8))
    width = {"write_word": V(4), "write_byte": V(1), "write_bytes": n}[method]
    base = [z3.ULE(c0, MASK), z3.ULE(a, MASK), z3.ULE(v, MASK)]
    if method == "write_bytes":
        base.append(z3.ULE(n, (1 << 32) - 6))
    if domain == "nowrap":
        base += [z3.ULE(c0, (1 << 32) - 4), z3.ULE(a + width, 1 << 32)]
    elif domain != "full":
        raise ValueError(domain)
    E.registry = {}
    info = dict(method=method, domain=domain, paths=0, checks=0)

    def run_once(forced):
        global ST
        ST = State()
        pre = inv_at(ST, c0)
        E.start_run(forced, base + [pre])
        RELEVANT.clear()
        RELEVANT.update(M=[(c0 + k) & MASK for k in range(4)], P=[c0], C=[c0], KS=[c0])
        bc = mod.ByteCells(cells=SymCells(), on_new_key=on_new_key)
        bc.pages = SymPages()
        if method == "write_bytes":
            data = SymBytes(SymInt(n), D)
            bc.write_bytes(SymInt(a), data)
        elif method == "write_word":
            bc.write_word(SymInt(a), SymInt(v))
        else:
            bc.write_byte(SymInt(a), SymInt(v))
        return ST

    cex = None
    for pass_ in (1, 2):
        E.pass_ = pass_
        work = [[]]
        while work:
            forced = work.pop()
            try:
                st = run_once(forced)
            except Dead:
                continue
            vec = E.vec
            for d in range(len(forced), len(vec)):
                take, both = vec[d]
                if both and take:
                    work.append([t for t, _ in vec[:d]] + [False])
            if pass_ == 2:
                info["paths"] += 1
                s = z3.Solver()
                s.set("timeout", 300000)
                s.add(*E.pc, z3.Not(inv_at(st, c0)))
                r = s.check()
                info["checks"] += E.n_checks + 1
                if r == z3.sat:
                    m = s.model()
                    cex = {str(d): str(m[d]) for d in m.decls() if d.arity() == 0
                           and not str(d).startswith(("havoc", "q_"))}
                    info["counterexample"] = cex
                    return "sat", info
                if r != z3.unsat:
                    raise Abort(f"post-condition solver {r}")
    return "unsat", info


def read_obligation(mod, domain):
    """ByteCells.read(q) == LE(M, q) under INV(q)."""
    global ST
    q = z3.Const("q", BV)
    ST = State()
    E.pass_ = 2
    E.start_run([], [z3.ULE(q, MASK), inv_at(ST, q)] +
                ([z3.ULE(q, (1 << 32) - 4)] if domain == "nowrap" else []))
    RELEVANT.clear()
    E.partial = {}
    bc = mod.ByteCells(cells=SymCells(), on_new_key=on_new_key)
    bc.pages = SymPages()
    r = bc.read(SymInt(q))
    s = z3.Solver()
    s.add(*E.pc, T(r) != z3.ZeroExt(32, LE(ST.M, q)))
    return str(s.check())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="substring filter on obligation names")
    ap.add_argument("--json", default=os.path.join(HERE, "results_shim_symexec.json"))
    a = ap.parse_args()
    t0 = time.time()
    vend, h_v = load_bytecam(VENDOR_BC, "vendored")
    fixd, h_f = load_bytecam(FIXED_BC, "fixed")
    mut, h_m = load_bytecam(VENDOR_BC, "mutant",
                            mutate=("self._refresh(a - 3, a + 3)", "self._refresh(a - 2, a + 3)"))
    plan = []
    for m in ("write_word", "write_byte", "write_bytes"):
        plan.append((f"vendored/{m}/nowrap", vend, m, "nowrap", "unsat"))
        plan.append((f"fixed/{m}/full", fixd, m, "full", "unsat"))
    plan.append(("vendored/write_word/full (EXPECT-SAT: D1 wrap, cited)", vend, "write_word",
                 "full", "sat"))
    plan.append(("mutant(a-2)/write_word/nowrap (EXPECT-SAT: negative control)", mut,
                 "write_word", "nowrap", "sat"))
    res = dict(files={VENDOR_BC: h_v, FIXED_BC: h_f}, obligations={})
    ok = True
    for name, mod, meth, dom, want in plan:
        if a.only and a.only not in name:
            continue
        t1 = time.time()
        try:
            r, info = obligation(mod, meth, dom)
        except Abort as e:
            r, info = "abort", dict(reason=str(e))
        info.update(result=r, expect=want, seconds=round(time.time() - t1, 1))
        res["obligations"][name] = info
        good = r == want
        ok &= good
        print(f"[{'OK' if good else 'FAIL'}] {name}: {r} paths={info.get('paths')} "
              f"({info['seconds']}s) {info.get('counterexample', info.get('reason', ''))}",
              flush=True)
    for tag, mod, dom in (("vendored", vend, "nowrap"), ("fixed", fixd, "full")):
        name = f"{tag}/read/{dom}"
        if a.only and a.only not in name:
            continue
        r = read_obligation(mod, dom)
        res["obligations"][name] = dict(result=r, expect="unsat")
        ok &= r == "unsat"
        print(f"[{'OK' if r == 'unsat' else 'FAIL'}] {name}: {r}", flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    res["verdict"] = "PROVEN" if ok else "FAIL"
    json.dump(res, open(a.json, "w"), indent=1)
    if ok:
        print("PROOF_RESULT: PROVEN real bytecam.ByteCells (vendored pre-fix sha "
              f"{h_v[:12]} on the no-wrap domain; fixed sha {h_f[:12]} on the full 32-bit "
              "domain): write_word / write_byte / write_bytes (any length) preserve "
              "INV(c)=view(c)==LE(bytes c..c+3) & key-index==cells at every c, read(q)==LE "
              "under INV; vendored full-domain wrap + refresh-mutant found SAT as expected")
        return 0
    print("PROOF_RESULT: REFUTED/INCONCLUSIVE see " + a.json)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
