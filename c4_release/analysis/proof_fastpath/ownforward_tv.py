#!/usr/bin/env python3
"""Translation validation of the own-forward emulator (c4_min/ownforward/gen_emulator.py)
against the shipped fp64 machine's step function — symbolic, no sample programs run.

Two symbolic objects are built and compared with Z3:

 MACHINE  The package's OWN code (CleverVM._step_candidates and
          FullISACleverVM._step_candidates + the real fp_mask and the real
          _shift_candidates) is executed on symbolic values through a ``torch`` shim:
          every tensor is an exact integer term (signed 80-bit bitvector, wide enough
          that nothing wraps), every float constant in the source enters the term
          verbatim.  For every arithmetic node the shim records a proof obligation
          that the node's exact value is fp64-representable; discharging those
          (check T5) is what makes "integer term == float forward" a theorem on the
          stated input range.  The three ALU families that are not transcribed by the
          emulator as formulas (MUL, DIV/MOD) or not at all (OR/AND/XOR) are replaced
          by their specification, which docs/INTERP_DEPLOYED_PROOF.md (coverage A5)
          proves of the shipped cells.

 EMULATOR The WHOLE generated C source is parsed (a parser for exactly this dialect;
          any unrecognised construct aborts) and its step body is executed
          symbolically over 32-bit bitvectors, with the C operators given the
          semantics of the machine opcodes compile_c lowers them to (table checked
          against compile_c in T0b).

Checks
  T0   the whole source parses; operator -> opcode table matches compile_c
  T1   prelude: the embedded code table == the program (op, imm mod 2^32) at every
       address; boot registers; empty log
  T2   for every opcode id 0..39: emulator next (pc, sp, bp, ax) and write
       (active, addr, val) == machine candidate, modulo 2^32  (PROVEN / COUNTEREXAMPLE)
  T3   camread == latest active matching row, 0 if none (loop invariant, any log
       length <= 4095)
  T4   log append, nlog == nstep, running/halt flag, the printed trace row
  T5   fp64-exactness obligations of the machine term (the range statement)
  T6   AX and stored values stay canonical in [0, 2^32) (inductive)
  T7   divmod(): correct for every dividend when 0 <= d <= 32768 (per-iteration
       invariant, 32 iterations); counterexample search beyond

    python analysis/proof_fastpath/ownforward_tv.py            # fp64 package, all battery programs
"""
from __future__ import annotations

import json
import os
import sys
import time
import types

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

W = 80                      # width of the exact-integer machine terms
M32 = 0xFFFFFFFF


def simp(e):
    return z3.simplify(e)


# =========================================================================== #
# 1. the C dialect: tokenizer, parser
# =========================================================================== #
import re

TOK = re.compile(r'\s*(?:(/\*.*?\*/)|("(?:\\.|[^"\\])*")|(\d+)|([A-Za-z_]\w*)|'
                 r'(==|!=|<=|>=|[-+*/%<>=;,(){}\[\]]))', re.S)


def tokenize(src):
    out, i = [], 0
    src = src.rstrip()
    while i < len(src):
        m = TOK.match(src, i)
        if not m:
            raise SyntaxError(f"untokenizable at {src[i:i + 40]!r}")
        i = m.end()
        if m.group(1):
            continue
        if m.group(2):
            out.append(("str", m.group(2)))
        elif m.group(3):
            out.append(("num", int(m.group(3))))
        elif m.group(4):
            out.append(("id", m.group(4)))
        else:
            out.append(("op", m.group(5)))
    return out


class Parser:
    def __init__(self, src):
        self.t = tokenize(src)
        self.i = 0
        self.globals, self.funcs = [], {}
        self.n_stmts = 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else ("eof", None)

    def eat(self, kind=None, val=None):
        tk = self.peek()
        if (kind and tk[0] != kind) or (val is not None and tk[1] != val):
            raise SyntaxError(f"expected {kind} {val}, got {tk} at token {self.i}")
        self.i += 1
        return tk

    def at(self, val):
        return self.peek()[1] == val and self.peek()[0] in ("op", "id")

    def program(self):
        while self.peek()[0] != "eof":
            self.eat("id", "int")
            ptr = False
            if self.at("*"):
                self.eat(); ptr = True
            name = self.eat("id")[1]
            if self.at("("):
                self.eat()
                params = []
                while not self.at(")"):
                    self.eat("id", "int")
                    params.append(self.eat("id")[1])
                    if self.at(","):
                        self.eat()
                self.eat("op", ")")
                self.funcs[name] = (params, self.block())
            else:
                self.eat("op", ";")
                self.globals.append((name, ptr))
        return self

    def block(self):
        self.eat("op", "{")
        out = []
        while not self.at("}"):
            out.append(self.stmt())
        self.eat("op", "}")
        return out

    def stmt(self):
        self.n_stmts += 1
        tk = self.peek()
        if tk == ("id", "int"):
            self.eat()
            if self.at("*"):
                self.eat()
            name = self.eat("id")[1]
            self.eat("op", ";")
            return ("decl", name)
        if tk == ("id", "if"):
            self.eat(); self.eat("op", "(")
            c = self.expr(); self.eat("op", ")")
            th = self.block()
            el = []
            if self.peek() == ("id", "else"):
                self.eat()
                el = self.block()
            return ("if", c, th, el)
        if tk == ("id", "while"):
            self.eat(); self.eat("op", "(")
            c = self.expr(); self.eat("op", ")")
            return ("while", c, self.block())
        if tk == ("id", "return"):
            self.eat()
            e = None if self.at(";") else self.expr()
            self.eat("op", ";")
            return ("return", e)
        if tk[0] == "id" and self.peek(1) == ("op", "="):
            name = self.eat()[1]; self.eat()
            e = self.expr(); self.eat("op", ";")
            return ("assign", name, e)
        if tk[0] == "id" and self.peek(1) == ("op", "["):
            save = self.i
            name = self.eat()[1]; self.eat()
            idx = self.expr(); self.eat("op", "]")
            if self.at("="):
                self.eat()
                e = self.expr(); self.eat("op", ";")
                return ("astore", name, idx, e)
            self.i = save
        e = self.expr(); self.eat("op", ";")
        return ("expr", e)

    LEVELS = [("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%")]

    def expr(self, lvl=0):
        if lvl == len(self.LEVELS):
            return self.unary()
        a = self.expr(lvl + 1)
        while self.peek()[0] == "op" and self.peek()[1] in self.LEVELS[lvl]:
            op = self.eat()[1]
            a = ("bin", op, a, self.expr(lvl + 1))
        return a

    def unary(self):
        if self.at("-"):
            self.eat()
            return ("bin", "-", ("num", 0), self.unary())
        tk = self.eat()
        if tk[0] == "num":
            return tk
        if tk[0] == "str":
            return tk
        if tk == ("op", "("):
            e = self.expr(); self.eat("op", ")")
            return e
        if tk[0] == "id":
            if self.at("("):
                self.eat()
                args = []
                while not self.at(")"):
                    args.append(self.expr())
                    if self.at(","):
                        self.eat()
                self.eat("op", ")")
                return ("call", tk[1], args)
            if self.at("["):
                self.eat()
                idx = self.expr(); self.eat("op", "]")
                return ("index", tk[1], idx)
            return ("var", tk[1])
        raise SyntaxError(f"unexpected {tk}")


# =========================================================================== #
# 2. symbolic execution of the C dialect (32-bit, machine-op semantics)
# =========================================================================== #
# C operator -> machine opcode -> semantics on [0, 2^32) values (coverage A5 proves
# the shipped cells compute these; the table itself is re-checked against compile_c).
C_OP_TO_ISA = {"+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV", "%": "MOD",
               "==": "EQ", "!=": "NE", "<": "LT", ">": "GT", "<=": "LE", ">=": "GE"}


def bv32(n):
    return z3.BitVecVal(n & M32, 32)


def _pow2(e):
    if z3.is_bv_value(e):
        v = e.as_long()
        if v and v & (v - 1) == 0:
            return v.bit_length() - 1
    return None


def c_div(a, b):                       # machine DIV: unsigned floor, x/0 = 0
    k = _pow2(b)
    if k is not None:
        return z3.LShR(a, k)
    return z3.If(b == 0, bv32(0), z3.UDiv(a, b))


def c_mod(a, b):                       # machine MOD: unsigned, x%0 = 0
    k = _pow2(b)
    if k is not None:
        return a & bv32((1 << k) - 1)
    return z3.If(b == 0, bv32(0), z3.URem(a, b))


CMP = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
       "<": lambda a, b: a < b, ">": lambda a, b: a > b,          # signed (LT/GT/LE/GE)
       "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}
ARI = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
       "/": c_div, "%": c_mod}


class Frame:
    def __init__(self):
        self.done = z3.BoolVal(False)
        self.ret = bv32(0)


class Exec:
    def __init__(self, prog: Parser, max_unroll=40):
        self.p = prog
        self.g = {}            # globals: name -> BV32
        self.arr = {}          # arrays (by pointer NAME): name -> Array(BV32 -> BV32)
        self.events = []       # (guard, fmt, [args])
        self.over = {}         # call overrides
        self.max_unroll = max_unroll
        self.fresh_n = 0
        self.unrolled = []
        self.assume_false = []  # boolean terms known false under the caller's hypotheses
        self.assume_true = []

    def fresh(self, tag):
        self.fresh_n += 1
        return z3.BitVec(f"{tag}!{self.fresh_n}", 32)

    # ---- expressions ----
    def cond(self, e, env):
        if e[0] == "bin" and e[1] in CMP:
            c = simp(CMP[e[1]](self.ev(e[2], env), self.ev(e[3], env)))
        else:
            c = simp(self.ev(e, env) != 0)
        if any(z3.eq(c, x) for x in self.assume_false):
            return z3.BoolVal(False)
        if any(z3.eq(c, x) for x in self.assume_true):
            return z3.BoolVal(True)
        return c

    def ev(self, e, env):
        k = e[0]
        if k == "num":
            return bv32(e[1])
        if k == "var":
            if e[1] in env:
                return env[e[1]]
            return self.g[e[1]]
        if k == "bin":
            if e[1] in CMP:
                return simp(z3.If(self.cond(e, env), bv32(1), bv32(0)))
            return simp(ARI[e[1]](self.ev(e[2], env), self.ev(e[3], env)))
        if k == "index":
            return simp(z3.Select(self.arr[e[1]], self.ev(e[2], env)))
        if k == "call":
            return self.call(e[1], [a if a[0] == "str" else self.ev(a, env) for a in e[2]],
                             env)
        raise NotImplementedError(e)

    def call(self, name, args, env, guard=None):
        guard = z3.BoolVal(True) if guard is None else guard
        if name in self.over:
            return self.over[name](*args)
        if name == "printf":
            self.events.append((guard, args[0][1], args[1:]))
            return bv32(0)
        if name == "malloc":
            return self.fresh("malloc")
        params, body = self.p.funcs[name]
        fenv = dict(zip(params, args))
        fr = Frame()
        g0, a0, ev0 = dict(self.g), dict(self.arr), len(self.events)
        self.block(body, fenv, fr, z3.BoolVal(True))
        if not z3.is_true(guard):                 # merge callee effects under the call guard
            for k2 in self.g:
                self.g[k2] = simp(z3.If(guard, self.g[k2], g0[k2]))
            for k2 in self.arr:
                self.arr[k2] = simp(z3.If(guard, self.arr[k2], a0[k2]))
            self.events[ev0:] = [(simp(z3.And(guard, gg)), f, a) for gg, f, a in
                                 self.events[ev0:]]
        return fr.ret

    # ---- statements ----
    def setvar(self, name, val, env, g):
        tgt = env if name in env else self.g
        if name not in tgt:
            raise NameError(name)
        tgt[name] = val if z3.is_true(g) else simp(z3.If(g, val, tgt[name]))

    def block(self, stmts, env, fr, g):
        for s in stmts:
            ge = simp(z3.And(g, z3.Not(fr.done)))
            if z3.is_false(ge):
                return
            k = s[0]
            if k == "decl":
                env[s[1]] = self.fresh("uninit_" + s[1])
            elif k == "assign":
                self.setvar(s[1], self.ev(s[2], env) if s[2][0] != "call"
                            else self.call(s[2][1], [self.ev(a, env) for a in s[2][2]], env, ge),
                            env, ge)
            elif k == "astore":
                idx, val = self.ev(s[2], env), self.ev(s[3], env)
                st = z3.Store(self.arr[s[1]], idx, val)
                self.arr[s[1]] = st if z3.is_true(ge) else simp(z3.If(ge, st, self.arr[s[1]]))
            elif k == "expr":
                e = s[1]
                if e[0] == "call":
                    self.call(e[1], [a if a[0] == "str" else self.ev(a, env) for a in e[2]],
                              env, ge)
                else:
                    self.ev(e, env)
            elif k == "return":
                v = bv32(0) if s[1] is None else self.ev(s[1], env)
                fr.ret = v if z3.is_true(ge) and z3.is_false(fr.done) else \
                    simp(z3.If(ge, v, fr.ret))
                fr.done = simp(z3.Or(fr.done, ge))
            elif k == "if":
                c = self.cond(s[1], env)
                if z3.is_true(c):
                    self.block(s[2], env, fr, ge)
                elif z3.is_false(c):
                    self.block(s[3], env, fr, ge)
                else:
                    self.block(s[2], env, fr, simp(z3.And(ge, c)))
                    self.block(s[3], env, fr, simp(z3.And(ge, z3.Not(c))))
            elif k == "while":
                n = 0
                while True:
                    c = simp(z3.And(self.cond(s[1], env), z3.Not(fr.done)))
                    if z3.is_false(c):
                        break
                    if n >= self.max_unroll:
                        raise RuntimeError(f"loop not bounded by {self.max_unroll} unrollings")
                    self.block(s[2], env, fr, simp(z3.And(ge, c)))
                    n += 1
                self.unrolled.append(n)
            else:
                raise NotImplementedError(s)


# =========================================================================== #
# 3. the machine: the package's own candidate code on symbolic exact integers
# =========================================================================== #
NODES = []          # (Sym, kind) arithmetic nodes -> fp64 representability obligations
RANGE_OBL = []      # (description, z3 bool) side conditions (e.g. pow exponent range)


def _is_pow2_const(c):
    c = float(c)
    return c > 0 and c == int(c) and (int(c) & (int(c) - 1)) == 0


class Sym:
    def __init__(self, e, kind="int", pow2n=None):
        self.e = simp(e)
        self.kind = kind
        self.pow2n = pow2n
        if kind != "const":
            NODES.append(self)

    @staticmethod
    def lift(o):
        if isinstance(o, Sym):
            return o
        if isinstance(o, (int, float)):
            if float(o) != int(o):
                raise ValueError(f"non-integer constant {o!r} in the datapath")
            return Sym(z3.BitVecVal(int(o), W), "const")
        raise TypeError(type(o))

    def __add__(self, o): return Sym(self.e + Sym.lift(o).e)
    __radd__ = __add__
    def __sub__(self, o): return Sym(self.e - Sym.lift(o).e)
    def __rsub__(self, o): return Sym(Sym.lift(o).e - self.e)

    def __mul__(self, o):
        if isinstance(o, (int, float)) and _is_pow2_const(o):
            return Sym(self.e * z3.BitVecVal(int(o), W), "scaled")
        o = Sym.lift(o)
        if o.pow2n is not None or self.pow2n is not None:
            return Sym(self.e * o.e, "scaled")
        return Sym(self.e * o.e)
    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, (int, float)) and _is_pow2_const(o):
            return Frac(self, z3.BitVecVal(int(o).bit_length() - 1, W))
        if isinstance(o, Sym) and o.pow2n is not None:
            return Frac(self, o.pow2n)
        raise ValueError("division by a non-power-of-two in the traced datapath")

    def _c(self, o, f): return SymBool(f(self.e, Sym.lift(o).e))
    def __ge__(self, o): return self._c(o, lambda a, b: a >= b)
    def __gt__(self, o): return self._c(o, lambda a, b: a > b)
    def __le__(self, o): return self._c(o, lambda a, b: a <= b)
    def __lt__(self, o): return self._c(o, lambda a, b: a < b)
    def __eq__(self, o): return self._c(o, lambda a, b: a == b)
    def __ne__(self, o): return self._c(o, lambda a, b: a != b)
    __hash__ = None

    def to(self, *_a, **_k): return self


class Frac:                              # x / 2^k: exact in fp64, only ever floored
    def __init__(self, num, sh):
        self.num, self.sh = num, sh


class SymBool:
    def __init__(self, e): self.e = simp(e)
    def to(self, *_a, **_k): return Sym(z3.If(self.e, z3.BitVecVal(1, W), z3.BitVecVal(0, W)))
    def __and__(self, o): return SymBool(z3.And(self.e, o.e))
    def __or__(self, o): return SymBool(z3.Or(self.e, o.e))
    def __invert__(self): return SymBool(z3.Not(self.e))


class TorchShim:
    def __init__(self, real):
        self._real = real

    def __getattr__(self, n):                 # dtypes etc.
        return getattr(self._real, n)

    def zeros(self, *_a, **_k): return Sym(z3.BitVecVal(0, W), "const")
    def ones(self, *_a, **_k): return Sym(z3.BitVecVal(1, W), "const")
    def zeros_like(self, *_a, **_k): return Sym(z3.BitVecVal(0, W), "const")
    def tensor(self, v, **_k): return float(v)

    def where(self, c, a, b):
        return Sym(z3.If(c.e, Sym.lift(a).e, Sym.lift(b).e))

    def floor(self, x):
        if isinstance(x, Frac):
            return Sym(x.num.e >> x.sh)        # arithmetic shift == floor(x / 2^k)
        return x

    def clamp(self, x, max=None, min=None):
        e = x.e
        if max is not None:
            e = z3.If(e > int(max), z3.BitVecVal(int(max), W), e)
        if min is not None:
            e = z3.If(e < int(min), z3.BitVecVal(int(min), W), e)
        return Sym(e)

    def pow(self, base, n):
        assert float(base) == 2.0
        RANGE_OBL.append(("pow(2, n): 0 <= n <= 64", z3.And(n.e >= 0, n.e <= 64)))
        return Sym(z3.BitVecVal(1, W) << n.e, "pow2", pow2n=n.e)


class FakeMem:
    def __init__(self, table):
        self.table, self.queries = table, []

    def read(self, q):
        for key, val in self.table:
            if z3.eq(simp(q.e), simp(key)):
                self.queries.append(val)
                return val[1]
        raise RuntimeError(f"unexpected memory read address {q.e}")


def trace_machine(pkg):
    """Run the shipped _step_candidates on symbols.  Returns (inputs, candidates,
    read_addresses, stub_notes)."""
    import importlib
    import torch as real_torch
    VR = importlib.import_module(pkg + ".vm_runtime")
    VF = importlib.import_module(pkg + ".vm_fullisa")
    isa = importlib.import_module(pkg + ".isa")
    FW = importlib.import_module(pkg + ".fp64_whole")
    del NODES[:], RANGE_OBL[:]
    var = lambda n: Sym(z3.BitVec(n, W), "const")
    PC, SP, BP, AX, IMM = var("PC"), var("SP"), var("BP"), var("AX"), var("imm")
    stk, liv, lbp, lpc = var("stk"), var("liv"), var("lbp"), var("lpc")
    mem = FakeMem([(SP.e, ("mem[SP]", stk)), (AX.e, ("mem[AX]", liv)),
                   (BP.e, ("mem[BP]", lbp)), (BP.e + 4, ("mem[BP+4]", lpc))])
    vm = object.__new__(FW.Fp64WholeFullISAVM)
    vm.B, vm.device, vm.mask, vm.dtype = 1, "cpu", FW._MASK32, FW.DT
    vm.PC, vm.SP, vm.BP, vm.AX, vm.mem = PC, SP, BP, AX, mem
    lo32 = lambda s: z3.Extract(31, 0, s.e)
    zx = lambda e: Sym(z3.ZeroExt(W - 32, e), "stub")
    bw_syms = {}

    def bitwise_stub(a, b):
        out = {}
        for nm in ("OR", "AND", "XOR"):
            f = {"OR": lambda x, y: x | y, "AND": lambda x, y: x & y,
                 "XOR": lambda x, y: x ^ y}[nm]
            out[getattr(isa, nm)] = zx(f(lo32(a), lo32(b)))
        return out

    def divmod_stub(v, d):
        a, b = lo32(v), lo32(d)
        return {isa.DIV: zx(z3.If(b == 0, bv32(0), z3.UDiv(a, b))),
                isa.MOD: zx(z3.If(b == 0, bv32(0), z3.URem(a, b)))}

    vm._bitwise_candidates = bitwise_stub
    vm._divmod_candidates = divmod_stub
    vm._mul_candidate = lambda a, b: zx(lo32(a) * lo32(b))
    shim = TorchShim(real_torch)
    old = (VR.torch, VF.torch)
    VR.torch = VF.torch = shim
    try:
        cands = VF.FullISACleverVM._step_candidates(vm, None, IMM)
    finally:
        VR.torch, VF.torch = old
    names = ("pc", "sp", "bp", "ax", "waddr", "wval", "wact")
    table = {k: {n: Sym.lift(d[k]) for n, d in zip(names, cands)} for k in range(VR.NUM_OPS)}
    inputs = dict(PC=PC.e, SP=SP.e, BP=BP.e, AX=AX.e, imm=IMM.e, stk=stk.e, liv=liv.e,
                  lbp=lbp.e, lpc=lpc.e)
    return inputs, table, [q[0] for q in mem.queries], isa


def domain(I, sp_bits=52):
    """The input range every claim is stated on."""
    r32 = lambda e: z3.And(e >= 0, e <= M32)
    big = lambda e: z3.And(e > -(1 << sp_bits), e < (1 << sp_bits))
    return [z3.And(I["PC"] >= 0, I["PC"] < (1 << 31)), big(I["SP"]), big(I["BP"]),
            r32(I["AX"]), r32(I["imm"]), r32(I["stk"]), r32(I["liv"]), r32(I["lbp"]),
            r32(I["lpc"])]


def prove(assumptions, goal, timeout_ms=120000):
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*assumptions)
    s.add(z3.Not(goal))
    r = s.check()
    if r == z3.unsat:
        return "PROVEN", None
    if r == z3.sat:
        return "COUNTEREXAMPLE", s.model()
    return "UNKNOWN", None


# =========================================================================== #
# 4. the checks
# =========================================================================== #
def check_operator_table(pkg):
    import importlib
    api = importlib.import_module(pkg + ".api")
    isa = importlib.import_module(pkg + ".isa")
    out = {}
    for cop, name in C_OP_TO_ISA.items():
        ins, _ = api.compile_c("int main() { int a; int b; a = 1; b = 2; return a %s b; }" % cop)
        ops = [isa.NAMES[int(i.op)] for i in ins]
        families = set(C_OP_TO_ISA.values())
        out[cop] = dict(expected=name, emitted=[o for o in ops if o in families],
                        ok=[o for o in ops if o in families] == [name])
    ins, _ = api.compile_c("int main() { int a; a = 3; if (a) { a = 0 - a; } "
                           "while (a) { a = a + 1; } return a; }")
    out["control"] = sorted({isa.NAMES[int(i.op)] for i in ins})
    return out


def split_main(prog):
    body = prog.funcs["main"][1]
    wi = [i for i, s in enumerate(body) if s[0] == "while"]
    assert len(wi) == 2 and body[wi[0]][1] == ("bin", "==", ("var", "running"), ("num", 1))
    return body[:wi[0]], body[wi[0]][2], body[wi[0] + 1:]


def new_exec(prog, arrays=("cop", "cimm", "la", "lv", "lk")):
    ex = Exec(prog)
    for name, ptr in prog.globals:
        ex.g[name] = ex.fresh("g_" + name)
    for a in arrays:
        ex.arr[a] = z3.Array("A_" + a, z3.BitVecSort(32), z3.BitVecSort(32))
    return ex


def check_prelude(prog, instrs, stack_init):
    ex = new_exec(prog)
    pre, _, _ = split_main(prog)
    env, fr = {}, Frame()
    ex.block(pre, env, fr, z3.BoolVal(True))
    bad = []
    for i, ins in enumerate(instrs):
        op = simp(z3.Select(ex.arr["cop"], bv32(i)))
        im = simp(z3.Select(ex.arr["cimm"], bv32(i)))
        if not (z3.is_bv_value(op) and op.as_long() == int(ins.op)
                and z3.is_bv_value(im) and im.as_long() == (int(ins.imm) & M32)):
            bad.append(i)
    want = dict(pc=0, sp=stack_init, bp=stack_init, ax=0, running=1, nstep=0)
    regs_ok = all(z3.is_bv_value(env[k]) and env[k].as_long() == v for k, v in want.items())
    glob_ok = (ex.g["nlog"].as_long() == 0 and ex.g["ncode"].as_long() == len(instrs))
    return dict(code_rows=len(instrs), code_rows_bad=bad, boot_registers_ok=regs_ok,
                nlog0_ncode_ok=glob_ok, ok=(not bad and regs_ok and glob_ok))


GQ = z3.Function("divmod_gq", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
GR = z3.Function("divmod_gr", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))


def emu_step(prog, k, R, immv, abstract=True, assume_true=(), assume_false=()):
    """Symbolically execute ONE iteration of the emulator's main loop with the
    fetched opcode fixed to k.  R: dict of BV32 terms pc sp bp ax stk liv lbp lpc."""
    ex = new_exec(prog)
    ex.arr["cop"] = z3.K(z3.BitVecSort(32), bv32(k))
    ex.arr["cimm"] = z3.K(z3.BitVecSort(32), immv)
    _, body, _ = split_main(prog)
    env = {}
    for name in ("pc", "sp", "bp", "ax"):
        env[name] = R[name]
    env["running"] = bv32(1)
    nstep0, nlog0 = z3.BitVec("nstep0", 32), z3.BitVec("nlog0", 32)
    env["nstep"] = nstep0
    ex.g["nlog"] = nlog0
    ex.g["ncode"] = z3.BitVec("ncode", 32)
    for s in prog.funcs["main"][1]:
        if s[0] == "decl" and s[1] not in env:
            env[s[1]] = ex.fresh("uninit_" + s[1])
    reads = []

    def cam(q):
        for key, val in ((R["sp"], R["stk"]), (R["ax"], R["liv"]), (R["bp"], R["lbp"]),
                         (R["bp"] + 4, R["lpc"])):
            if z3.eq(simp(q), simp(key)):
                reads.append(str(simp(key)))
                return val
        raise RuntimeError(f"emulator reads an unexpected address {q}")
    ex.over["camread"] = cam
    ex.assume_true, ex.assume_false = list(assume_true), list(assume_false)

    def divmod_abs(v, d):                  # divmod() is checked on its own (T7)
        ex.g["gq"], ex.g["gr"] = GQ(v, d), GR(v, d)
        return bv32(0)
    ex.over["divmod"] = divmod_abs
    if abstract:                           # shl()/shr() are checked per count below
        ex.over["shl"] = z3.Function("shl_fn", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
        ex.over["shr"] = z3.Function("shr_fn", z3.BitVecSort(32), z3.BitVecSort(32), z3.BitVecSort(32))
    fr = Frame()
    ex.block(body, env, fr, z3.BoolVal(True))
    sel = lambda a: simp(z3.Select(ex.arr[a], nlog0))
    return dict(env=env, ex=ex, nstep0=nstep0, nlog0=nlog0, reads=reads,
                wa=sel("la"), wv=sel("lv"), wk=sel("lk"))


def check_ops(prog, I, table, isa, emitted_ops, ops=None, quiet=False):
    """T2 + T4 for every opcode id."""
    D = domain(I)
    lo = lambda e: z3.Extract(31, 0, e)
    R = {n.lower(): lo(I[n]) for n in ("PC", "SP", "BP", "AX")}
    R.update(stk=lo(I["stk"]), liv=lo(I["liv"]), lbp=lo(I["lbp"]), lpc=lo(I["lpc"]))
    immv = lo(I["imm"])
    ncode = z3.BitVec("ncode", 32)
    inrange = [ncode > 0, R["pc"] >= 0, R["pc"] < ncode]            # signed, as the C tests
    res = {}
    for k in range(40):
        name = isa.NAMES.get(k, str(k))
        if ops is not None and name not in ops:
            continue
        E = emu_step(prog, k, R, immv)
        env, m = E["env"], table[k]
        goals = dict(
            pc=env["pc"] == lo(m["pc"].e), sp=env["sp"] == lo(m["sp"].e),
            bp=env["bp"] == lo(m["bp"].e), ax=env["ax"] == lo(m["ax"].e),
            wact=z3.If(m["wact"].e == 1, E["wk"] == 1,
                       z3.And(m["wact"].e == 0, E["wk"] != 1)),
            waddr=z3.Implies(m["wact"].e == 1, E["wa"] == lo(m["waddr"].e)),
            wval=z3.Implies(m["wact"].e == 1, E["wv"] == lo(m["wval"].e)))
        rec = dict(name=name, in_emulator_op_set=(k in emitted_ops), outputs={}, cases={})
        if name in ("SHL", "SHR"):
            # the count is AX; split so every loop bound of shl()/shr() is concrete
            # the generator tests the count with the dialect's SIGNED compares
            # 'n < 0' (unsigned n >= 2^31) and 'n >= 32'; each case below fixes the
            # outcome of exactly those two branch conditions (the terms are built the
            # way Exec.cond builds them) and the case's hypothesis on I["AX"] implies it.
            neg = simp(CMP["<"](R["ax"], bv32(0)))
            ge32 = simp(CMP[">="](R["ax"], bv32(32)))
            splits = [(f"n={n}", [I["AX"] == n], dict(R, ax=bv32(n)), {}) for n in range(32)]
            splits.append(("32<=n<2^31", [I["AX"] >= 32, I["AX"] < (1 << 31)], R,
                           dict(assume_true=[ge32], assume_false=[neg])))
            splits.append(("n>=2^31", [I["AX"] >= (1 << 31), I["AX"] <= M32], R,
                           dict(assume_true=[neg])))
            signs = [("", [])] if name == "SHL" else \
                [(",v>=0", [I["stk"] < (1 << 31)]), (",v<0", [I["stk"] >= (1 << 31)])]
            for tag, extra, Rk, kw in splits:
                try:
                    E2 = emu_step(prog, k, Rk, immv, abstract=False, **kw)
                except RuntimeError as e:
                    rec["cases"][tag] = f"UNBOUNDED ({e})"
                    continue
                for stag, sextra in signs:
                    st, mdl = prove(D + inrange + extra + sextra,
                                    E2["env"]["ax"] == lo(m["ax"].e))
                    rec["cases"][tag + stag] = st if st != "COUNTEREXAMPLE" else dict(
                        status=st, stk=mdl.eval(I["stk"], True).as_long(),
                        ax=mdl.eval(I["AX"], True).as_long(),
                        emulator=mdl.eval(E2["env"]["ax"], True).as_long(),
                        machine=mdl.eval(lo(m["ax"].e), True).as_long())
        if name == "DIV":
            goals["ax"] = env["ax"] == GQ(R["stk"], R["ax"])
        if name == "MOD":
            goals["ax"] = env["ax"] == GR(R["stk"], R["ax"])
        for out, goal in goals.items():
            if name in ("SHL", "SHR") and out == "ax":
                ok = all(v == "PROVEN" for v in rec["cases"].values())
                rec["outputs"][out] = "PROVEN" if ok else "COUNTEREXAMPLE (see cases)"
                continue
            st, mdl = prove(D + inrange, goal)
            rec["outputs"][out] = st if st != "COUNTEREXAMPLE" else dict(
                status=st, **{n: mdl.eval(v, True).as_long() for n, v in I.items()},
                emulator=str(mdl.eval({"pc": env["pc"], "sp": env["sp"], "bp": env["bp"],
                                       "ax": env["ax"], "wact": E["wk"], "waddr": E["wa"],
                                       "wval": E["wv"]}[out], True)),
                machine=str(mdl.eval(lo(m[out].e), True)))
        # T4: log append / counters / halt flag / printed row
        post = [
            ("nlog+1", E["ex"].g["nlog"] == E["nlog0"] + 1),
            ("nstep+1", env["nstep"] == E["nstep0"] + 1),
            ("running", (env["running"] == 1) ==
             z3.And(k != isa.HALT, z3.Not(E["nstep0"] + 1 > 400))),
        ]
        rows = [ev for ev in E["ex"].events if ev[1].count("%d") == 4]
        post.append(("trace_row_printed_exactly_once",
                     z3.And(z3.BoolVal(len(rows) == 1), *[g_ for g_, _f, _a in rows])))
        if len(rows) == 1:
            a = rows[0][2]
            post.append(("trace_row_is_(pc,sp,bp,ax)_after_commit",
                         z3.And(a[0] == env["pc"], a[1] == env["sp"], a[2] == env["bp"],
                                a[3] == env["ax"])))
        rec["bookkeeping"] = {n: prove(D + inrange, gl)[0] for n, gl in post}
        rec["reads"] = E["reads"]
        ok_out = all(v == "PROVEN" for v in rec["outputs"].values())
        rec["verdict"] = "PROVEN" if ok_out and all(
            v == "PROVEN" for v in rec["bookkeeping"].values()) else "NOT-EQUAL"
        res[name] = rec
        if not quiet:
          print(f"  op {k:2d} {name:5s} in_set={rec['in_emulator_op_set']!s:5s} {rec['verdict']:9s} "
              + " ".join(f"{o}:{'ok' if v == 'PROVEN' else 'X'}" for o, v in rec["outputs"].items()),
              flush=True)
    return res


def check_camread(prog):
    """T3: loop invariant.  L(i) := index of the latest row j < i with lk[j]==1 and
    la[j]==q, or -1.  Inv: 0<=i<=nlog<=4095, bi==L(i), best == (L(i)<0 ? 0 : 4096-(nlog-L(i)))."""
    params, body = prog.funcs["camread"]
    wi = [i for i, s in enumerate(body) if s[0] == "while"][0]
    pre, loop, post = body[:wi], body[wi], body[wi + 1:]
    out = {}
    q = z3.BitVec("q", 32)
    nlog = z3.BitVec("nlog", 32)

    def fresh_exec():
        ex = new_exec(prog)
        ex.g["nlog"] = nlog
        return ex

    def inv(i, best, bi, L):
        return z3.And(i >= 0, i <= nlog, nlog <= 4095, nlog >= 0, bi == L, L >= -1, L < i,
                      z3.If(L == -1, best == 0, best == 4096 - (nlog - L)))
    # (a) initialisation
    ex = fresh_exec(); env = {"q": q}; fr = Frame()
    ex.block(pre, env, fr, z3.BoolVal(True))
    out["init"] = prove([nlog >= 0, nlog <= 4095],
                        inv(env["i"], env["best"], env["bi"], bv32(-1)))[0]
    # (b) preservation
    ex = fresh_exec()
    i0, b0, bi0, L0 = (z3.BitVec(n, 32) for n in ("i0", "best0", "bi0", "L0"))
    env = {"q": q, "i": i0, "best": b0, "bi": bi0, "s": ex.fresh("s")}
    fr = Frame()
    match = z3.And(z3.Select(ex.arr["lk"], i0) == 1, z3.Select(ex.arr["la"], i0) == q)
    L1 = z3.If(match, i0, L0)
    cond = ex.cond(loop[1], env)
    ex.block(loop[2], env, fr, z3.BoolVal(True))
    out["step"] = prove([inv(i0, b0, bi0, L0), cond],
                        inv(env["i"], env["best"], env["bi"], L1))[0]
    # (c) exit + result
    ex = fresh_exec()
    env = {"q": q, "i": i0, "best": b0, "bi": bi0}
    fr = Frame()
    cond = ex.cond(loop[1], env)
    ex.block(post, env, fr, z3.BoolVal(True))
    spec = z3.If(L0 == -1, bv32(0), z3.Select(ex.arr["lv"], L0))
    out["exit"] = prove([inv(i0, b0, bi0, L0), z3.Not(cond)],
                        z3.And(i0 == nlog, fr.ret == spec, fr.done))[0]
    out["ok"] = all(v == "PROVEN" for v in (out["init"], out["step"], out["exit"]))
    return out


def check_fp_exact(I):
    """T5: every arithmetic node of the traced machine term is fp64-representable on
    the domain: an integer of magnitude < 2^53 ('int'), or such an integer times a
    power of two ('scaled' / 'pow2').  Operands exact + result representable =>
    IEEE-754 returns the exact result, so by induction over the term the float
    forward equals the integer term."""
    D = domain(I)
    B53 = 1 << 53
    tally = dict(int=0, scaled=0, pow2=0, stub=0, failed=[])
    seen = set()
    for n in NODES:
        key = n.e.get_id()
        if n.kind == "int":
            if key in seen:
                continue
            seen.add(key)
            st, _ = prove(D, z3.And(n.e > -B53, n.e < B53), timeout_ms=60000)
            tally["int"] += 1
            if st != "PROVEN":
                tally["failed"].append(str(n.e)[:160])
        else:
            tally[n.kind] += 1
    side = []
    for desc, g in RANGE_OBL:
        side.append((desc, prove(D, g)[0]))
    tally["side_conditions"] = side
    tally["ok"] = (not tally["failed"]) and all(s == "PROVEN" for _, s in side)
    return tally


def check_canonical(I, table):
    D = domain(I)
    r32 = lambda e: z3.And(e >= 0, e <= M32)
    ax = all(prove(D, r32(table[k]["ax"].e))[0] == "PROVEN" for k in range(40))
    wv = all(prove(D, z3.Implies(table[k]["wact"].e == 1, r32(table[k]["wval"].e)))[0]
             == "PROVEN" for k in range(40))
    act = all(prove(D, z3.Or(table[k]["wact"].e == 0, table[k]["wact"].e == 1))[0]
              == "PROVEN" for k in range(40))
    return dict(next_AX_in_0_2p32_all_ops=ax, stored_value_in_0_2p32_all_ops=wv,
                wact_is_0_or_1=act, ok=ax and wv and act)


def check_divmod(prog):
    """T7.  Outer loop body at each concrete i (31..0), symbolic pre-state.
    Invariant J(j): rlo,qlo,rhi,qhi in [0,65536), R=rhi*65536+rlo < d,
    Mq + R == (v >> j) (64-bit, Mq a ghost standing for Q*d), Q = qhi*65536+qlo.
    Step: one of  (Q'=2Q, R'=2R+t, Mq'=2Mq)  or  (Q'=2Q+1, R'=2R+t-d, Mq'=2Mq+d),
    which is exactly the restoring-division step; with distributivity
    ((2Q+g)*d = 2(Q*d)+g*d) the ghost stays Q*d, so at j=0: Q*d + R == v, R < d."""
    params, body = prog.funcs["divmod"]
    wi = [i for i, s in enumerate(body) if s[0] == "while"][0]
    loop = body[wi]
    v, d = z3.BitVec("v", 32), z3.BitVec("d", 32)
    z64 = lambda e: z3.ZeroExt(32, e)
    res = {}
    for label, dom in (("0<d<2^32", d != 0),):
        bad = []
        for i in range(31, -1, -1):
            ex = new_exec(prog)
            names = ("rhi", "rlo", "qhi", "qlo")
            pre = {n: z3.BitVec(n + "0", 32) for n in names}
            env = dict(pre, v=v, d=d, i=bv32(i),
                       dhi=z3.LShR(d, 16), dlo=d & 0xFFFF)
            for n in ("b", "p", "ge", "t"):
                env[n] = ex.fresh(n)
            fr = Frame()
            ex.block(loop[2], env, fr, z3.BoolVal(True))
            Mq = z3.BitVec("Mq", 64)
            R0 = z64(pre["rhi"]) * 65536 + z64(pre["rlo"])
            Q0 = z64(pre["qhi"]) * 65536 + z64(pre["qlo"])
            small = lambda e: z3.ULT(e, 65536)
            J0 = [small(pre[n]) for n in names] + [z3.ULT(R0, z64(d)),
                                                   Mq + R0 == z64(z3.LShR(v, i + 1) if i < 31 else bv32(0)),
                                                   z3.ULT(Q0, 1 << (31 - i))]
            R1 = z64(env["rhi"]) * 65536 + z64(env["rlo"])
            Q1 = z64(env["qhi"]) * 65536 + z64(env["qlo"])
            t = z64(z3.LShR(v, i) & 1)
            keep = z3.And(Q1 == 2 * Q0, R1 == 2 * R0 + t)
            sub = z3.And(Q1 == 2 * Q0 + 1, R1 == 2 * R0 + t - z64(d))
            Mq1 = z3.If(sub, 2 * Mq + z64(d), 2 * Mq)
            goal = z3.And(z3.Or(keep, sub), z3.ULT(R1, z64(d)),
                          *[small(env[n]) for n in names],
                          Mq1 + R1 == z64(z3.LShR(v, i)), z3.ULT(Q1, 1 << (32 - i)),
                          env["i"] == bv32(i - 1))
            st, mdl = prove([dom] + J0, goal, timeout_ms=120000)
            if st != "PROVEN":
                bad.append((i, st))
        res[label] = dict(iterations_proven=32 - len(bad), failed=bad, ok=not bad)
    # initialisation / d == 0 / result packing, on the real function
    ex = new_exec(prog)
    ex.max_unroll = 40
    fr = Frame()
    ex.g["gq"], ex.g["gr"] = z3.BitVec("gq_in", 32), z3.BitVec("gr_in", 32)
    env = {"v": v, "d": bv32(0)}
    ex.block(body, env, fr, z3.BoolVal(True))
    res["d==0_gives_(0,0)"] = bool(z3.is_bv_value(ex.g["gq"]) and ex.g["gq"].as_long() == 0
                                   and z3.is_bv_value(ex.g["gr"]) and ex.g["gr"].as_long() == 0)
    # counterexample search on the WHOLE function (all 32 iterations unrolled)
    ex = new_exec(prog)
    ex.g["gq"], ex.g["gr"] = bv32(0), bv32(0)
    ex.assume_false = [simp(d == 0)]            # the search below is over d > 32768
    ex.call("divmod", [v, d], {})
    gq, gr = ex.g["gq"], ex.g["gr"]
    s = z3.Solver(); s.set("timeout", 300000)
    s.add(z3.UGT(d, 32768), z3.Or(gq != z3.UDiv(v, d), gr != z3.URem(v, d)))
    r = s.check()
    # (a second, independent route: bounded search over the whole 32-iteration
    # unrolling.  'unsat' here is itself a proof for d > 32768; 'unknown' (timeout)
    # does not weaken the invariant proof above, which covers every d != 0.)
    if r == z3.sat:
        m = s.model()
        res["counterexample_d>32768"] = dict(
            v=m.eval(v, True).as_long(), d=m.eval(d, True).as_long(),
            emulator_q=m.eval(gq, True).as_long(), emulator_r=m.eval(gr, True).as_long(),
            true_q=m.eval(z3.UDiv(v, d), True).as_long(),
            true_r=m.eval(z3.URem(v, d), True).as_long())
    else:
        res["counterexample_d>32768"] = str(r)
    res["unrolled_search_d>32768_ok"] = (r != z3.sat)
    # the witness measured on the machine (70000, 40000)
    w = z3.Solver()
    w.add(v == 70000, d == 40000)
    w.check()
    mm = w.model()
    res["witness_70000_40000"] = dict(emulator_q=mm.eval(gq, True).as_long(),
                                      emulator_r=mm.eval(gr, True).as_long(),
                                      true_q=1, true_r=30000)
    return res


REGRESSION_CASES = [
    # (op, stack operand v, AX) -- the S6 counterexamples first, then edges
    ("SHR", -8 & M32, 1),                 # -8 >> 1: machine 0xFFFFFFFC (old emulator 0x7FFFFFFC)
    ("SHL", 5, -1 & M32),                 # 5 << -1: machine 0 (old emulator 5)
    ("MOD", 70000, 40000),                # 70000 % 40000: machine 30000 (old emulator 161072)
    ("DIV", 70000, 40000),
    ("DIV", 4109064068, 3547106304),      # the Z3 witness of PROOF_FASTPATH_SOUNDNESS S6
    ("MOD", 4109064068, 3547106304),
    ("SHR", 0x80000000, 31), ("SHR", 0xFFFFFFFF, 0), ("SHR", 0x80000001, 0x80000000),
    ("SHR", 0x7FFFFFFF, 32), ("SHR", 0x80000000, 33), ("SHL", 1, 31), ("SHL", 3, 32),
    ("SHL", 0xFFFFFFFF, 0xFFFFFFE0), ("DIV", 0xFFFFFFFF, 0xFFFFFFFF), ("MOD", 0xFFFFFFFE, 0xFFFFFFFF),
    ("DIV", 0xFFFFFFFF, 65536), ("MOD", 0xFFFFFFFF, 65537), ("DIV", 5, 0), ("MOD", 5, 0),
]


def check_regressions(prog, I, table, isa):
    """T8: the historical counterexamples (and edges), concretely: the emulator's
    committed AX (shl/shr through the real step body; divmod() executed for real,
    not abstracted) == the traced machine term evaluated at the same inputs."""
    out = []
    for name, v, n in REGRESSION_CASES:
        k = getattr(isa, name)
        sub = [(I["stk"], z3.BitVecVal(v, W)), (I["AX"], z3.BitVecVal(n, W)),
               (I["PC"], z3.BitVecVal(7, W)), (I["SP"], z3.BitVecVal(0x1000, W)),
               (I["BP"], z3.BitVecVal(0x2000, W)), (I["imm"], z3.BitVecVal(0, W))]
        mach = z3.simplify(z3.substitute(table[k]["ax"].e, *sub))
        mach = z3.simplify(z3.Extract(31, 0, mach)).as_long()
        if name in ("SHL", "SHR"):
            R = dict(pc=bv32(7), sp=bv32(0x1000), bp=bv32(0x2000), ax=bv32(n), stk=bv32(v),
                     liv=bv32(0), lbp=bv32(0), lpc=bv32(0))
            E = emu_step(prog, k, R, bv32(0), abstract=False)
            # pc=7 is in range: fix the (otherwise symbolic) code length to 1000
            emu = z3.simplify(z3.substitute(E["env"]["ax"],
                                            (z3.BitVec("ncode", 32), bv32(1000))))
        else:
            ex = new_exec(prog)
            ex.g["gq"], ex.g["gr"] = bv32(0), bv32(0)
            ex.call("divmod", [bv32(v), bv32(n)], {})
            emu = simp(ex.g["gq"] if name == "DIV" else ex.g["gr"])
        emu = emu.as_long() if z3.is_bv_value(emu) else str(emu)
        out.append(dict(op=name, v=v, n=n, machine=mach, emulator=emu, ok=(emu == mach)))
    return dict(cases=out, ok=all(c["ok"] for c in out))


def run(pkg="c4vm_minflop", only=None):
    t0 = time.time()
    if pkg == "c4vm_minflop":
        from c4_min.ownforward import gen_emulator as G
    else:
        from c4_min.ownforward import gen_emulator_fp32 as G
    res = dict(package=pkg)
    res["T0b_operator_table"] = check_operator_table(pkg)
    print("T0b operator table:", {k: v["ok"] for k, v in res["T0b_operator_table"].items()
                                  if k != "control"})
    I, table, read_addrs, isa = trace_machine(pkg)
    res["machine_trace"] = dict(read_addresses=read_addrs, arithmetic_nodes=len(NODES))
    print("machine reads:", read_addrs, "| arithmetic nodes:", len(NODES), flush=True)
    res["T5_fp64_exactness"] = check_fp_exact(I)
    print("T5:", {k: v for k, v in res["T5_fp64_exactness"].items() if k != "failed"},
          "failed:", len(res["T5_fp64_exactness"]["failed"]), flush=True)
    res["T6_canonical"] = check_canonical(I, table)
    print("T6:", res["T6_canonical"], flush=True)
    emitted = {k for _, k in G.OPS}
    progs = G.BATTERY + [G.EXTRA_DIVIDE] + list(getattr(G, "EXTRA_REGRESSION", []))
    res["programs"] = {}
    first = True
    for name, src in progs:
        if only and name not in only:
            continue
        instrs, _ = G.compile_c(src)
        csrc = G.emulator_source(instrs)
        prog = Parser(csrc).program()
        rec = dict(source_bytes=len(csrc), tokens=len(prog.t), statements=prog.n_stmts,
                   functions=sorted(prog.funcs), all_tokens_consumed=(prog.i == len(prog.t)))
        rec["T1_prelude"] = check_prelude(prog, instrs, G.STACK_INIT)
        print(f"[{name}] parsed {rec['tokens']} tokens / {rec['statements']} statements; "
              f"T1 {rec['T1_prelude']['ok']} ({len(instrs)} code rows)", flush=True)
        if first:
            # everything below the code table is program-independent text: check it once
            # and assert the text is identical for the other programs.
            res["step_text_sha"] = _sha(csrc, instrs)
            res["T3_camread"] = check_camread(prog)
            print("T3 camread:", res["T3_camread"], flush=True)
            res["T7_divmod"] = check_divmod(prog)
            print("T7 divmod:", json.dumps(res["T7_divmod"]), flush=True)
            res["T8_regressions"] = check_regressions(prog, I, table, isa)
            print("T8 regressions:", [(c["op"], c["v"], c["n"], c["emulator"], c["ok"])
                                      for c in res["T8_regressions"]["cases"]], flush=True)
            res["T2_T4_ops"] = check_ops(prog, I, table, isa, emitted)
            # negative controls: the validator must reject a mutated emulator
            muts = {}
            for tag, old, new, op in (
                    ("LEV sp: bp + 8 -> bp + 4", '"lpc", "bp + 8"', None, "LEV"),
                    ("LC: lcsel - 256 -> lcsel - 255", "lcsel = lcsel - 256", "lcsel = lcsel - 255", "LC"),
                    ("JSR ret: pc + 1 -> pc + 2", "cwv = cwv + oh * (pc + 1)", "cwv = cwv + oh * (pc + 2)", "JSR")):
                if new is None:
                    old, new = "csp = csp + oh * (bp + 8)", "csp = csp + oh * (bp + 4)"
                assert csrc.count(old) == 1, (tag, csrc.count(old))
                pm = Parser(csrc.replace(old, new)).program()
                v = check_ops(pm, I, table, isa, emitted, ops=[op], quiet=True)[op]["verdict"]
                muts[tag] = dict(op=op, verdict=v, rejected=(v != "PROVEN"))
            old = "s = 4096 - (nlog - i)"
            assert csrc.count(old) == 1
            pm = Parser(csrc.replace(old, "s = 4096 + (nlog - i)")).program()
            cm = check_camread(pm)
            muts["camread: recency sign flipped"] = dict(verdict=cm, rejected=not cm["ok"])
            # the two historical defects, re-introduced, must be rejected
            old = "if (v < 0) { return (0 - 1) - ((0 - 1 - v) / p); }"
            assert csrc.count(old) == 1
            pm = Parser(csrc.replace(old, "")).program()
            v = check_ops(pm, I, table, isa, emitted, ops=["SHR"], quiet=True)["SHR"]["verdict"]
            muts["SHR: negative operand divided unsigned (old defect)"] = dict(
                op="SHR", verdict=v, rejected=(v != "PROVEN"))
            old = "if (n < 0) { return 0; }"
            assert csrc.count(old) == 1
            pm = Parser(csrc.replace(old, "")).program()
            v = check_ops(pm, I, table, isa, emitted, ops=["SHL"], quiet=True)["SHL"]["verdict"]
            muts["SHL: count >= 2^31 not saturated (old defect)"] = dict(
                op="SHL", verdict=v, rejected=(v != "PROVEN"))
            old = "rhi = rhi - dhi - 1;"
            assert csrc.count(old) == 1
            pm = Parser(csrc.replace(old, "rhi = rhi - dhi;")).program()
            dmm = check_divmod(pm)
            muts["divmod: borrow dropped"] = dict(verdict={k: v for k, v in dmm.items()
                                                          if k != "witness_70000_40000"},
                                                 rejected=not dmm["0<d<2^32"]["ok"])
            res["negative_controls"] = muts
            print("negative controls:", {k: v["rejected"] for k, v in muts.items()}, flush=True)
            first = False
        rec["step_text_identical_to_first"] = (_sha(csrc, instrs) == res["step_text_sha"])
        res["programs"][name] = rec
    # the fp32 sibling generator must emit the same emulator text (its machine side
    # is NOT traced here; see the doc)
    try:
        import subprocess
        code = ("import sys,hashlib,re;sys.path.insert(0,%r);"
                "from c4_min.ownforward import gen_emulator_fp32 as G;"
                "i,_=G.compile_c(G.BATTERY[0][1]);print('SRC'+G.emulator_source(i)+'END')" % REPO)
        o = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=300, env=dict(os.environ, PYTHONHASHSEED="0")).stdout
        src32 = o[o.index("SRC") + 3:o.rindex("END")]
        i64, _ = G.compile_c(G.BATTERY[0][1])
        res["fp32_generator_emits_identical_source"] = (src32 == G.emulator_source(i64))
    except Exception as e:                                   # pragma: no cover
        res["fp32_generator_emits_identical_source"] = f"not checked: {e!r}"[:200]
    print("fp32 generator text identical:", res["fp32_generator_emits_identical_source"])
    res["wall_s"] = time.time() - t0
    return res


def _sha(csrc, instrs):
    import hashlib
    lines = [l for l in csrc.splitlines() if not re.match(r"\s*cop\[\d+\] = ", l)]
    txt = "\n".join(lines)
    txt = re.sub(r"malloc\(\d+\)", "malloc(N)", txt, count=2)
    txt = re.sub(r"ncode = \d+;", "ncode = N;", txt)
    return hashlib.sha256(txt.encode()).hexdigest()


def main():
    pkg = "c4vm_minflop"
    sys.path.insert(0, os.path.join(REPO, "..", "hf_release", "c4-vm-minflop"))
    res = run(pkg)
    from c4_min.ownforward import gen_emulator as G
    EMU_OP_NAMES = [n for n, _ in G.OPS]
    ops = res["T2_T4_ops"]
    proven = sorted(n for n, r in ops.items() if r["verdict"] == "PROVEN")
    noteq_in = sorted(n for n, r in ops.items() if r["verdict"] != "PROVEN" and r["in_emulator_op_set"])
    noteq_out = sorted(n for n, r in ops.items() if r["verdict"] != "PROVEN" and not r["in_emulator_op_set"])
    dm_ok = res["T7_divmod"]["0<d<2^32"]["ok"] and res["T7_divmod"]["d==0_gives_(0,0)"]
    full_eq = [n for n in proven if n not in ("DIV", "MOD")]
    res["summary"] = dict(
        ops_proven_equal_full_domain=full_eq + (["DIV", "MOD"] if dm_ok and
                                                 "DIV" in proven and "MOD" in proven else []),
        divmod_full_domain=("wiring proven (DIV/MOD candidates == divmod() results); "
                            "divmod() == unsigned floor division / remainder for every "
                            "v in [0,2^32), d in [1,2^32) (32-iteration invariant), "
                            "d == 0 -> (0, 0): %s" % dm_ok),
        ops_in_set_not_equal=noteq_in,
        ops_outside_emulator_set_commit_zeros=noteq_out)
    print(json.dumps(res["summary"], indent=1))
    json.dump(res, open(os.path.join(HERE, "results_ownforward_tv.json"), "w"), indent=1,
              default=str)
    print(f"wall {res['wall_s']:.0f}s")
    progs_ok = all(r["T1_prelude"]["ok"] and r["all_tokens_consumed"] and
                   r["step_text_identical_to_first"] for r in res["programs"].values())
    tab_ok = all(v["ok"] for k, v in res["T0b_operator_table"].items() if k != "control")
    neg_ok = all(v["rejected"] for v in res.get("negative_controls", {}).values())
    eq = res["summary"]["ops_proven_equal_full_domain"]
    fp32_same = res.get("fp32_generator_emits_identical_source") is True
    parts = dict(T0b=tab_ok, T1=progs_ok, T3=res["T3_camread"]["ok"],
                 T5=res["T5_fp64_exactness"]["ok"], T6=res["T6_canonical"]["ok"],
                 T7=dm_ok, T8_regressions=res["T8_regressions"]["ok"],
                 negative_controls=neg_ok, fp32_text_identical=fp32_same,
                 no_in_set_op_unequal=not noteq_in,
                 ops=set(EMU_OP_NAMES) <= set(eq))
    res["parts"] = parts
    if all(parts.values()):
        print("PROOF_RESULT: PROVEN own-forward emulator C (whole generated source, "
              f"{len(res['programs'])} programs, step text sha {res['step_text_sha'][:12]}; the "
              "fp32 generator emits the identical text) equals the fp64 package step for ALL "
              f"{len(eq)} emulator opcodes {eq} -- SHL/SHR for every count in [0,2^32) and "
              "operand in [0,2^32), DIV/MOD for every dividend and divisor (d=0 -> 0) -- on "
              "PC<2^31, |SP|,|BP|<2^52, AX/imm/mem in [0,2^32) (mod 2^32, Z3); camread, prelude, "
              "bookkeeping, fp64-exactness of every machine node; T8 regressions "
              f"({len(res['T8_regressions']['cases'])} concrete cases incl. -8>>1, 5<<-1, "
              f"70000%40000) equal; {res['summary']['ops_outside_emulator_set_commit_zeros']} "
              "are outside the emulator set (commit zeros, not claimed)")
        return 0
    print(f"PROOF_RESULT: REFUTED sub-checks failed: {[k for k, v in parts.items() if not v]}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
