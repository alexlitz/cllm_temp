#!/usr/bin/env python3
r"""proof_step.py — the composed-step proof for the two shipped min-param machines.

    llmvm-fp64  hf_release/c4-vm-minflop        c4vm_minflop.fp64_whole.Fp64WholeFullISAVM
    llmvm-fp32  hf_release/c4-vm-minflop-fp32   c4vm_minflop_fp32.fp32_limb.Fp32LimbFullISAVM

THEOREM (per machine, per opcode; see docs/PROOF_MINPARAM_COMPOSED_STEP.md):
for every machine state satisfying the invariant I and every immediate, one
call of the SHIPPED ``step()`` commutes with one iteration of the SHIPPED
reference interpreter loop (``abi.ref_trace_compiler_abi``) under the
abstraction alpha (registers mod 2^32, memory as a function), with every
floating-point operation on the path exact, and I is preserved.

METHOD.  Both sides are the shipped source, executed symbolically:
  * machine: the real ``step`` / ``_step_candidates`` / ``_candidates`` /
    ``_neural_step`` and the real half-limb primitives run on ``symtorch``
    values (exact dyadic rationals over Z3 Ints) — every fp op discharges a
    representability obligation;
  * reference: the loop body of ``ref_trace_compiler_abi`` is AST-extracted
    (not transcribed) and run on path-forking symbolic Python ints;
  * the finite control domain (opcode x halted x in-range) is enumerated;
  * the arithmetic units (MUL / DIV / MOD / bitwise / shifts) enter as LEMMAS:
    their producers are replaced by their specifications, and every
    replacement is logged with the artifact that proves the specification.
    proof_units.py re-proves the ones this method can reach.
Nothing is sampled.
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

import z3

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import symtorch as st                                    # noqa: E402
from symtorch import (SymT, SymB, SymPyInt, F_MUL, F_DIV, F_MOD, F_SHL, F_SAR,   # noqa: E402
                      F_AND, F_OR, F_XOR)

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FP64_PKG = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop"))
FP32_PKG = os.environ.get(
    "C4_FP32_PKG",
    os.path.abspath(os.path.join(REPO, "..", "pkg-fp32", "hf_release", "c4-vm-minflop-fp32")))

W32 = 1 << 32
M32 = W32 - 1
H16 = 1 << 16

IO_OPS = (30, 31, 32, 33)
LIB_INTRINSIC_OPS = (34, 35, 36, 37)        # reference intrinsics; NOT machine opcodes
PC_WRITERS_FROM_IMM = (2, 3, 4, 5)          # JMP JSR BZ BNZ


# --------------------------------------------------------------------------- #
# the reference: AST-extract ONE iteration of ref_trace_compiler_abi's loop
# --------------------------------------------------------------------------- #
_DROP_TARGETS = {"mem", "sp", "bp", "ax", "pc", "steps", "runner"}


def build_ref_body(abi_mod):
    src = textwrap.dedent(inspect.getsource(abi_mod.ref_trace_compiler_abi))
    fn = ast.parse(src).body[0]
    prelude, loop = [], None
    for node in fn.body:
        if isinstance(node, ast.While):
            loop = node
            break
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue                                            # docstring
        if isinstance(node, ast.ImportFrom):
            continue                                            # NRT injected
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tg = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {t.id for t in tg if isinstance(t, ast.Name)}
            if names & _DROP_TARGETS:
                continue
        prelude.append(node)
    assert loop is not None

    class NL(ast.NodeTransformer):                              # nonlocal -> global
        def visit_Nonlocal(self, n):
            return ast.copy_location(ast.Global(names=n.names), n)
    once = ast.For(target=ast.Name(id="_once", ctx=ast.Store()),
                   iter=ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load()),
                   body=loop.body, orelse=[])
    mod = ast.Module(body=[NL().visit(n) for n in prelude] + [NL().visit(once)],
                     type_ignores=[])
    ast.fix_missing_locations(mod)
    code = compile(mod, "<ref_trace_compiler_abi loop body>", "exec")
    cond_src = ast.unparse(loop.test)
    return code, cond_src


class RefMem:
    """The reference's ``mem`` dict as the abstract memory function M."""

    def __init__(self, M, ctx):
        self.M, self.ctx, self.writes = M, ctx, []

    def get(self, k, default=0):
        assert default == 0
        ke = st._pe(k)
        cur = self.M
        for (wk, wv) in self.writes:
            cur = z3.Store(cur, wk, wv)
        v = z3.Select(cur, ke)
        if not self.writes:
            self.ctx.assume(z3.Select(self.M, ke) >= 0, z3.Select(self.M, ke) < W32)
        return SymPyInt(v)

    def __setitem__(self, k, v):
        self.writes.append((st._pe(k), st._pe(v)))


class RefCode:
    def __init__(self, op, imm):
        self.ins = type("Ins", (), {"op": op, "imm": imm})()

    def __getitem__(self, pc):
        return self.ins

    def __len__(self):
        raise RuntimeError("len(code) is handled by the in-range assumption")


def run_ref(ctx, abi_mod, isa_mod, body_code, op, state, imm_raw, extra_ns=None):
    """All feasible paths of one reference iteration for a concrete opcode."""
    def once():
        ns = dict(abi_mod.__dict__)
        mem = RefMem(state["M"], ctx)
        ns.update(mem=mem, sp=SymPyInt(state["SP"]), bp=SymPyInt(state["BP"]),
                  ax=SymPyInt(state["AX"]), pc=SymPyInt(state["PC"]), steps=0,
                  code=RefCode(op, SymPyInt(imm_raw)), runner=None, NRT=None)
        if extra_ns:
            ns.update(extra_ns(mem))
        exec(body_code, ns)
        g = lambda k: st._pe(ns[k])                        # noqa: E731
        # the reference returns sp/bp/ax masked (its final-regs line)
        return {"pc": g("pc"), "sp": g("sp") % W32, "bp": g("bp") % W32,
                "ax": g("ax") % W32, "writes": list(mem.writes),
                "halted": op == isa_mod.HALT, "calls": ns.get("_calls", [])}
    return st.explore(once)


# --------------------------------------------------------------------------- #
# unit-lemma registry (what each replaced producer is assumed to compute, and
# the checked artifact for it).  proof_units.py holds the re-proofs.
# --------------------------------------------------------------------------- #
LEMMAS = {
    "FETCH64": "CodeCAM.fetch(PC) == (op[PC], imm[PC] mod 2^32, 0<=PC<n) for integer |PC|<2^53 "
               "[W5 exhaustive (proof_deployed) + U-FETCH (proof_units, real code, exhaustive small n)]",
    "CAM64": "SortedWholeCAMMemory: read(a) == value of the latest active write to (a mod 2^32), "
             "else 0; keys/values are Python ints [U-CAM (proof_units) + W4/T1i]",
    "MUL64": "mul_direct_halves(a,b,2^32-1) == (a*b) mod 2^32, a,b in [0,2^32) "
             "[T1c + W2c all 2^32 pairs/term (proof_deployed) + U-MUL64 (proof_units, Z3 through the code)]",
    "DIV64": "_divmod_candidates(v,d) == (v//d mod 2^32, v%d) for d>0, (0,0) for d==0, v,d in [0,2^32) "
             "[W2d ALL 2^32-1 divisors + T1d/T1e (proof_deployed --full, re-run here)]",
    "BIT64": "_bitwise_candidates(a,b) == (a|b, a&b, a^b), a,b in [0,2^32) "
             "[W2f + L1/L6 (proof_deployed) + U-BIT64 (proof_units)]",
    "SHIFT64": "_shift_candidates(v,n): SHL == (v<<n) mod 2^32 for n<32 else 0; SHR == "
               "floor(signed(v)/2^n) mod 2^32 for n<32 else sign-fill; v,n in [0,2^32) "
               "[U-SHIFT64 (proof_units: Z3 through the shipped code, every n) ; T1f/W2b]",
    "FETCH32": "Fp32LimbFullISAVM._fetch == (op[PC], halves(imm[PC] mod 2^32), 0<=PC<n) "
               "[U-FETCH (proof_units)]",
    "CAM32": "HalfLimbCAMMemory: read(hi,lo) == halves of the latest active write to 65536*hi+lo, "
             "else (0,0), for integer halves in [0,65535] [U-CAM (proof_units) + L14]",
    "MUL32": "_mul_halves(a,b) == halves((a*b) mod 2^32) [U-MUL32 (proof_units: columns/carries by Z3 "
             "through the shipped code + byte gate exhausted 65,536 pairs) ; L9]",
    "DIV32": "_divmod_halves(v,d,2^32-1) == halves(v//d), halves(v%d) for d>0; zeros for d==0 "
             "[U-DIV32 (proof_units: 32 inductive steps by Z3 through the shipped primitives) ; L10]",
    "BIT32": "BitSerialBitwise(a,b,op) == a op b for a,b in [0,65536) "
             "[U-BIT32 (proof_units) ; L7]",
    "POW32": "_pow2_halves(n) == halves(2^n) for n in [0,31], (0,0) for n in [32,63] "
             "[U-POW32 (proof_units, real torch, all 64 n) ; L8]",
    "SHR32": "_shr_halves(v,n,2^32-1) == halves(floor(signed(v)/2^n) mod 2^32), n in [0,31]; "
             "sign-fill for n in [32,63] [U-SHR32 (proof_units: Z3 through the shipped code, every n, "
             "given DIV32+POW32)]",
    "POW2": "torch.pow(2.0, k) == 2^k exactly for the integer k reached (CPU) [U-POW2 (proof_units)]",
    "BRIDGE": "definitional: F_MUL(a, 2^n) == F_SHL(a, n); F_AND/OR/XOR split over 16-bit halves "
              "[U-BRIDGE (proof_units, Z3 bit-vectors)]",
    # --machine mixed (c4_min/mixed_precision/machine.py, DOOM_REALTIME_2 §C): the same three
    # specifications as MUL32 / DIV32 / SHR32, for the mixed machine's fp64-island producers
    "MIXMUL": "MixedFullISAVM._mul_halves(a,b) == halves((a*b) mod 2^32) [proof_mixed_units.py: "
              "join/split exact in fp64, given MUL64]",
    "MIXDIV": "MixedFullISAVM._divmod_halves(v,d) == halves(v//d), halves(v%d) for d>0; zeros for d==0 "
              "[proof_mixed_units.py, given DIV64]",
    "MIXSHR": "MixedFullISAVM._shr_halves(v,n) == halves(floor(signed(v)/2^n) mod 2^32), n in [0,31]; "
              "sign-fill for n in [32,63] [proof_mixed_units.py, given SHIFT64]",
}
# the machine variants of DOOM_REALTIME_2: mx = llmvm-fp64 + macro instructions (c4_min/mx),
# mixed = llmvm-fp32 limbs + fp64 islands (c4_min/mixed_precision)
MX_PC_WRITERS = (2, 3, 4, 5, 42)


# --------------------------------------------------------------------------- #
# fp64 machine
# --------------------------------------------------------------------------- #
class Mem64Stub:
    """Lemma CAM64: the sorted CAM as the abstract memory function M."""

    def __init__(self, M, ctx):
        self.M, self.ctx, self.writes = M, ctx, []

    def read(self, addr: SymT) -> SymT:
        self.ctx.use("CAM64")
        a = addr.int_expr()                       # obligation: integer address
        if not self.ctx.valid(z3.And(a < (1 << 62), a > -(1 << 62))):
            self.ctx.failures.append({"kind": "cam-key-range", "expr": str(a)[:200]})
        key = a % W32
        v = z3.Select(self.M, key)
        self.ctx.assume(v >= 0, v < W32)          # memory invariant, instantiated
        return SymT(v, 0, what="mem-read")

    def write(self, addr, val, active):
        self.ctx.use("CAM64")
        a, v = addr.int_expr(), val.int_expr()
        self.writes.append((active > 0.5, a % W32, v % W32, v))


def make_fp64_vm(pk, ctx, state, op, imm, in_range, halted):
    FW, VR, VF, isa = pk["fp64_whole"], pk["vm_runtime"], pk["vm_fullisa"], pk["isa"]
    cls = pk.get("vm_cls", FW.Fp64WholeFullISAVM)
    vm = cls.__new__(cls)
    vm.device, vm.B, vm.mask, vm.dtype = "cpu", 1, M32, st.FAKE.float64
    vm.PC, vm.SP = SymT(state["PC"], what="PC"), SymT(state["SP"], what="SP")
    vm.BP, vm.AX = SymT(state["BP"], what="BP"), SymT(state["AX"], what="AX")
    vm.halted = SymB(halted)
    vm.mem = Mem64Stub(state["M"], ctx)
    vm.syscalls_hit = set()

    class Code:
        def fetch(self, pc):
            ctx.use("FETCH64")
            pc.int_expr()
            return SymT(op), SymT(imm, what="imm"), SymT(1 if in_range else 0)
    vm.code = Code()

    def chk_u32(*xs):
        for x in xs:
            e = x.int_expr()
            if not ctx.valid(z3.And(e >= 0, e < W32)):
                ctx.failures.append({"kind": "lemma-precondition", "expr": str(e)[:200]})
        return [x.int_expr() for x in xs]

    def bitwise(a, b):
        ctx.use("BIT64")
        a, b = chk_u32(a, b)
        return {isa.OR: SymT(F_OR(a, b) % W32), isa.AND: SymT(F_AND(a, b) % W32),
                isa.XOR: SymT(F_XOR(a, b) % W32)}

    def shift(v, n):
        ctx.use("SHIFT64")
        v, n = chk_u32(v, n)
        vs = z3.If(v >= (1 << 31), v - W32, v)
        return {isa.SHL: SymT(z3.If(n < 32, F_SHL(v, n) % W32, 0)),
                isa.SHR: SymT(z3.If(n < 32, F_SAR(vs, n) % W32, z3.If(vs < 0, M32, 0)))}

    def divmod_(v, d):
        ctx.use("DIV64")
        v, d = chk_u32(v, d)
        return {isa.DIV: SymT(z3.If(d == 0, 0, F_DIV(v, d) % W32)),
                isa.MOD: SymT(z3.If(d == 0, 0, F_MOD(v, d) % W32))}

    def mul(a, b):
        ctx.use("MUL64")
        a, b = chk_u32(a, b)
        return SymT(F_MUL(a, b) % W32)
    vm._bitwise_candidates, vm._shift_candidates = bitwise, shift
    vm._divmod_candidates, vm._mul_candidate = divmod_, mul
    return vm


def machine_out_fp64(vm):
    w = vm.mem.writes or [(SymB(False), z3.IntVal(0), z3.IntVal(0), z3.IntVal(0))]
    assert len(w) == 1
    return {"pc": vm.PC.int_expr(), "sp": vm.SP.int_expr(), "bp": vm.BP.int_expr(),
            "ax": vm.AX.int_expr(), "write": w[0], "halted": vm.halted}


# --------------------------------------------------------------------------- #
# fp32 limb machine
# --------------------------------------------------------------------------- #
class Mem32Stub:
    """Lemma CAM32: the half-limb CAM as the abstract memory function M."""

    def __init__(self, M, ctx):
        self.M, self.ctx, self.writes = M, ctx, []

    def _half(self, x, what):
        e = x.int_expr()
        if not self.ctx.valid(z3.And(e >= 0, e < H16)):
            self.ctx.failures.append({"kind": "cam-half-range", "what": what, "expr": str(e)[:200]})
        return e

    def read(self, qhi, qlo):
        self.ctx.use("CAM32")
        key = self._half(qhi, "qhi") * H16 + self._half(qlo, "qlo")
        v = z3.Select(self.M, key)
        self.ctx.assume(v >= 0, v < W32)
        def make():
            hi, lo = self.ctx.fresh("mh"), self.ctx.fresh("ml")
            self.ctx.assume(hi >= 0, hi < H16, lo >= 0, lo < H16, hi * H16 + lo == v)
            return hi, lo
        hi, lo = self.ctx.memo_fresh(("mhl", key.sexpr()), make)
        return SymT(hi, 0, what="mem-hi"), SymT(lo, 0, what="mem-lo")

    def write(self, ahi, alo, vhi, vlo, active):
        self.ctx.use("CAM32")
        act = active > 0.5
        c = act.concrete()
        if c is False:
            self.writes.append((act, z3.IntVal(0), z3.IntVal(0), z3.IntVal(0)))
            return
        key = self._half(ahi, "ahi") * H16 + self._half(alo, "alo")
        val = self._half(vhi, "vhi") * H16 + self._half(vlo, "vlo")
        self.writes.append((act, key, val, val))


def _join(hi: SymT, lo: SymT):
    return hi.int_expr() * H16 + lo.int_expr()


def _split(ctx, e):
    """Fresh halves (hi, lo) of an Int term known to lie in [0, 2^32)."""
    def make():
        hi, lo = ctx.fresh("h"), ctx.fresh("l")
        ctx.assume(hi >= 0, hi < H16, lo >= 0, lo < H16, hi * H16 + lo == e)
        return hi, lo
    hi, lo = ctx.memo_fresh(("split", z3.simplify(e).sexpr()), make)
    return SymT(hi, 0, what="half"), SymT(lo, 0, what="half")


def make_fp32_vm(pk, ctx, state, op, imm, in_range, halted):
    FL, isa = pk["fp32_limb"], pk["isa"]
    cls = pk.get("vm_cls", FL.Fp32LimbFullISAVM)
    vm = cls.__new__(cls)
    mixed = cls is not FL.Fp32LimbFullISAVM
    vm.device, vm.B, vm.mask, vm.dtype = "cpu", 1, M32, st.FAKE.float32
    for r in ("PC", "SP", "BP", "AX"):
        setattr(vm, r + "hi", SymT(state[r + "hi"], what=r))
        setattr(vm, r + "lo", SymT(state[r + "lo"], what=r))
    vm.halted = SymB(halted)
    vm.mem = Mem32Stub(state["M"], ctx)
    vm.syscalls_hit = set()
    imm_hi, imm_lo = _split(ctx, imm)

    def fetch():
        ctx.use("FETCH32")
        return SymT(op), imm_hi, imm_lo, SymT(1 if in_range else 0)
    vm._fetch = fetch

    def u16(x, what):
        e = x.int_expr()
        if not ctx.valid(z3.And(e >= 0, e < H16)):
            ctx.failures.append({"kind": "lemma-precondition", "what": what, "expr": str(e)[:200]})
        return e

    def val32(hi, lo, what):
        return u16(hi, what) * H16 + u16(lo, what)

    def halves_of(e):
        ctx.assume(e >= 0, e < W32) if False else None
        return _split(ctx, e)

    def bitwise(a, b, name):
        ctx.use("BIT32")
        f = {"OR": F_OR, "AND": F_AND, "XOR": F_XOR}[name]
        r = ctx.fresh("bw")
        ae, be = u16(a, "bw-a"), u16(b, "bw-b")
        ctx.assume(r == f(ae, be), r >= 0, r < H16)   # 16-bit op of 16-bit args
        # BRIDGE (U-BRIDGE): the shipped code calls the cell on the LOW halves, then
        # the HIGH halves, of the same operand pair; bitwise ops act per bit, so
        #   f(65536*ah+al, 65536*bh+bl) == 65536*f(ah,bh) + f(al,bl).
        pend = bw_pending.setdefault(name, [])
        pend.append((ae, be, r))
        if len(pend) == 2:
            (al, bl, rl), (ah, bh, rh) = pend
            ctx.use("BRIDGE")
            ctx.assume(f(ah * H16 + al, bh * H16 + bl) == rh * H16 + rl)
            pend.clear()
        return SymT(r, 0, what="bitwise")
    bw_pending = {}
    vm.bitwise = bitwise

    pow_terms = []

    def mul_halves(ahi, alo, bhi, blo, m):
        ctx.use("MIXMUL" if mixed else "MUL32")
        assert m == M32
        a, b = val32(ahi, alo, "mul-a"), val32(bhi, blo, "mul-b")
        # BRIDGE (U-BRIDGE): for every power-of-two term p == 2^n (n<32) / 0 (n>=32)
        # handed out by the POW32 lemma, a*p == a<<n (resp. 0) — definitional.
        for (p, ne) in pow_terms:
            ctx.use("BRIDGE")
            ctx.assume(F_MUL(a, p) == z3.If(ne < 32, F_SHL(a, ne), 0))
        return _split(ctx, F_MUL(a, b) % W32)
    vm._mul_halves = mul_halves

    def divmod_halves(vhi, vlo, dhi, dlo, m):
        ctx.use("MIXDIV" if mixed else "DIV32")
        assert m == M32
        v, d = val32(vhi, vlo, "div-v"), val32(dhi, dlo, "div-d")
        q = z3.If(d == 0, 0, F_DIV(v, d) % W32)
        r = z3.If(d == 0, 0, F_MOD(v, d) % W32)
        return (*_split(ctx, q), *_split(ctx, r))
    vm._divmod_halves = divmod_halves

    def pow2_halves(n):
        ctx.use("POW32")
        ne = n.int_expr()
        if not ctx.valid(z3.And(ne >= 0, ne <= 63)):
            ctx.failures.append({"kind": "lemma-precondition", "what": "pow2 n", "expr": str(ne)[:200]})
        p = ctx.fresh("pow2")
        ctx.assume(p >= 0, p < W32, z3.Implies(ne >= 32, p == 0))
        pow_terms.append((p, ne))
        return _split(ctx, p)
    vm._pow2_halves = pow2_halves
    vm._pow_terms = pow_terms

    def shr_halves(vhi, vlo, n, m):
        ctx.use("MIXSHR" if mixed else "SHR32")
        assert m == M32
        v, ne = val32(vhi, vlo, "shr-v"), n.int_expr()
        vs = z3.If(v >= (1 << 31), v - W32, v)
        return _split(ctx, z3.If(ne < 32, F_SAR(vs, ne) % W32, z3.If(vs < 0, M32, 0)))
    vm._shr_halves = shr_halves
    return vm


def machine_out_fp32(vm):
    w = vm.mem.writes or [(SymB(False), z3.IntVal(0), z3.IntVal(0), z3.IntVal(0))]
    assert len(w) == 1
    return {"pc": _join(vm.PChi, vm.PClo), "sp": _join(vm.SPhi, vm.SPlo),
            "bp": _join(vm.BPhi, vm.BPlo), "ax": _join(vm.AXhi, vm.AXlo),
            "halves": [getattr(vm, r + h).int_expr() for r in ("PC", "SP", "BP", "AX")
                       for h in ("hi", "lo")],
            "write": w[0], "halted": vm.halted}


# --------------------------------------------------------------------------- #
# package loading
# --------------------------------------------------------------------------- #
def load_packages():
    import importlib
    sys.path.insert(0, FP64_PKG)
    sys.path.insert(0, FP32_PKG)
    p64 = {n: importlib.import_module(f"c4vm_minflop.{n}")
           for n in ("isa", "vm_runtime", "vm_fullisa", "fp64_whole", "abi", "limbs")}
    p32 = {n: importlib.import_module(f"c4vm_minflop_fp32.{n}")
           for n in ("isa", "vm_runtime", "vm_fullisa", "fp32_limb", "abi", "limbs")}
    return p64, p32


MX_NAMES = {42: "JSRP", 43: "LDL", 45: "LDLP", 62: "LEAP"}


def op_name(machine, isa, op):
    if machine == "mx" and op >= 40:
        if 46 <= op <= 61:
            return isa.NAMES.get(op - 32, "?") + "_I"
        if 66 <= op <= 81:
            return isa.NAMES.get(op - 52, "?") + "_L"
        return MX_NAMES.get(op, f"op{op}")
    return isa.NAMES.get(op, f"op{op}")


def mx_mutant(cls, which):
    """negative controls for the mx proof: seeded defects that the proof must REFUTE"""
    class Mut(cls):
        def _step_candidates(self, op_f, imm_f):
            nPC, nSP, nBP, nAX, wADDR, wVAL, wACT = super()._step_candidates(op_f, imm_f)
            z = wACT[0] * 0.0
            if which == "opi-no-shadow":          # OPI ADD without the shadow push
                wACT[46 + 25 - 14] = z
            elif which == "ldl-no-scale":         # LDL reads BP + imm instead of BP + 4 imm
                nAX[43] = self.mem.read(self.BP + imm_f)
            elif which == "pop-ignores-imm":      # ADD pops 4 bytes whatever its imm
                nSP[25] = self.SP + 4.0
            elif which == "jsrp-ret-pc":          # JSRP stores PC instead of PC + 1
                wVAL[42] = self.PC
            return nPC, nSP, nBP, nAX, wADDR, wVAL, wACT
    Mut.__name__ = f"MxMutant_{which}"
    return Mut


def load_variant(name, p64, p32):
    """the DOOM_REALTIME_2 opt-in machines: the package modules plus the variant class (and,
    for mx, the mx reference interpreter c4_min/mx/abi_mx.py in place of the package abi)"""
    import importlib
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    if root not in sys.path:
        sys.path.insert(0, root)
    if name == "mx":
        m = importlib.import_module("c4_min.mx.machine")
        a = importlib.import_module("c4_min.mx.abi_mx")
        pk = dict(p64)
        cls = m.MxFp64VM
        if os.environ.get("PROOF_MX_MUTANT"):
            cls = mx_mutant(cls, os.environ["PROOF_MX_MUTANT"])
        pk.update(vm_cls=cls, abi=a, extra_mods=(m,),
                  what="c4_min/mx/machine.py MxFp64VM + c4_min/mx/abi_mx.py (generated from the package abi)")
        # the I/O marshaller (CompilerABINeuralIO) stays the package's
        pk["abi_pkg"] = p64["abi"]
        return pk
    m = importlib.import_module("c4_min.mixed_precision.machine")
    pk = dict(p32)
    pk.update(vm_cls=m.MixedFullISAVM, extra_mods=(m,),
              what="c4_min/mixed_precision/machine.py MixedFullISAVM (fp32 limbs + fp64 islands)")
    return pk


# --------------------------------------------------------------------------- #
# one (machine, opcode, control) case
# --------------------------------------------------------------------------- #
SP_BOUND_64 = (1 << 53) - (1 << 35)          # |SP|,|BP| bound of the fp64 invariant
SP_GROWTH_64 = (1 << 34) + 8                 # max growth of max(|SP|,|BP|) per step
# fp64 invariant variant.  "bounded": the shipped v1 machine (SP/BP unwrapped,
# |SP|,|BP| <= SP_BOUND_64, congruent to the reference).  "wrapped": the v2 machine
# with the SP/BP pointer-wrap cell (fix/fp64-horizon): SP, BP in [0, 2^32), EQUAL
# to the reference's, and preserved by every step (no step bound).
FP64_INV = os.environ.get("C4_FP64_INV", "bounded")


def prove_case(machine, pk, body_code, op, in_range, halted, argc=None):
    isa = pk["isa"]
    fp64like = machine in ("fp64", "mx")
    ctx = st.Ctx(53 if fp64like else 24, f"{machine}/{op}")
    st.set_ctx(ctx)
    M = z3.Array("M", z3.IntSort(), z3.IntSort())
    IMMRAW = z3.Int("IMMRAW")
    IMM = z3.Int("IMM")
    ctx.assume(IMM >= 0, IMM < W32, IMMRAW >= -(1 << 31), IMMRAW < W32)
    k = ctx.fresh("k")
    ctx.assume(IMMRAW == IMM + W32 * k)                       # IMM == IMMRAW mod 2^32
    if op in (MX_PC_WRITERS if machine == "mx" else PC_WRITERS_FROM_IMM):
        ctx.assume(IMMRAW >= 0)                               # well-formed branch target
    if argc is not None:
        ctx.assume(IMMRAW == argc)
    res = {"machine": machine, "op": int(op), "name": op_name(machine, isa, op),
           "in_range": in_range, "halted": halted}
    t0 = time.time()

    if fp64like:
        PC, SP, BP, AX = z3.Ints("PC SP BP AX")
        if FP64_INV == "wrapped":
            ctx.assume(AX >= 0, AX < W32, SP >= 0, SP < W32, BP >= 0, BP < W32)
        else:
            ctx.assume(AX >= 0, AX < W32, SP >= -SP_BOUND_64, SP <= SP_BOUND_64,
                       BP >= -SP_BOUND_64, BP <= SP_BOUND_64)
        if in_range:
            ctx.assume(PC >= 0, PC <= W32 - 2)                # 0 <= PC < n <= 2^32-1
        else:
            ctx.assume(PC >= 0, PC < W32)                     # invariant inv_pc
        state = {"PC": PC, "SP": SP, "BP": BP, "AX": AX, "M": M}
        ref_state = {"PC": PC, "SP": SP % W32, "BP": BP % W32, "AX": AX, "M": M}
        mods = (pk["vm_runtime"], pk["vm_fullisa"], pk["fp64_whole"]) + tuple(pk.get("extra_mods", ()))
        pre = {"pc": PC, "sp": SP, "bp": BP, "ax": AX}
    else:
        names = [r + h for r in ("PC", "SP", "BP", "AX") for h in ("hi", "lo")]
        syms = {n: z3.Int(n) for n in names}
        for n in names:
            ctx.assume(syms[n] >= 0, syms[n] < H16)
        val = lambda r: syms[r + "hi"] * H16 + syms[r + "lo"]     # noqa: E731
        if in_range:
            ctx.assume(val("PC") <= W32 - 2)
        state = dict(syms, M=M)
        ref_state = {"PC": val("PC"), "SP": val("SP"), "BP": val("BP"), "AX": val("AX"), "M": M}
        mods = (pk["fp32_limb"], pk["limbs"], pk["vm_fullisa"]) + tuple(pk.get("extra_mods", ()))
        pre = {"pc": val("PC"), "sp": val("SP"), "bp": val("BP"), "ax": val("AX")}

    # ---- run the SHIPPED step on the symbolic state ----
    # (path-explored: the only data-dependent Python branch on the machine side is
    #  the I/O marshaller's ``0 < a < 2**24`` string test; every other op has ONE path)
    alive = in_range and not halted
    mk = make_fp64_vm if fp64like else make_fp32_vm
    mout = machine_out_fp64 if fp64like else machine_out_fp32

    def machine_once():
        vm = mk(pk, ctx, state, op, IMM, in_range, halted)
        io_calls = []
        extra = io_patches(pk, ctx, vm, "fp64" if fp64like else "fp32", io_calls, pre) if op in IO_OPS else {}
        with st.patched(*mods, extra=extra):
            vm.step()
        o = mout(vm)
        o["calls"] = io_calls
        return o
    mpaths = st.explore(machine_once)
    mdec = list(st.Fork.history)
    res["machine_paths"] = len(mpaths)
    res["exactness_obligations"] = ctx.n_oblig

    checks = {}

    def chk(name, phi):
        ok = ctx.valid(phi)
        checks[name] = ok
        if not ok:
            m = ctx.counterexample(phi)
            checks[name + "_cex"] = str(m)[:800]
        return ok

    rpaths = None
    if alive:
        # ---- run the SHIPPED reference loop body, all paths ----
        ns_fn = (lambda mem: io_ref_ns(pk, ctx, mem)) if op in IO_OPS else None
        rpaths = run_ref(ctx, pk["abi"], isa, body_code, op, ref_state, IMMRAW, ns_fn)
        rdec = list(st.Fork.history)
        res["ref_paths"] = len(rpaths)
    covered = []
    implied_all = True                 # every machine path matched by implication?
    for mi, (m_cond, out) in enumerate(mpaths):
        wact, wkey, wval, wraw = out["write"]
        ctx.path = list(m_cond)
        if not alive:
            # frozen: registers unchanged, no write, halted
            chk("frozen_pc", out["pc"] == pre["pc"]); chk("frozen_sp", out["sp"] == pre["sp"])
            chk("frozen_bp", out["bp"] == pre["bp"]); chk("frozen_ax", out["ax"] == pre["ax"])
            chk("frozen_nowrite", z3.Not(wact.e))
            chk("frozen_halted", out["halted"].e)
            continue
        # Pairing.  Both sides run the same marshalling code (abi), so the machine
        # path with decision vector d normally lies inside the reference path with
        # the same vector: if C_m(d) => C_r(d) is VALID, that single pair covers
        # every state of machine path d (no other pair is feasible-and-needed).
        # Otherwise fall back to every satisfiable pair.  Either way the final
        # paths_cover_all_states check is still run.
        cand = None
        same = [i for i, d in enumerate(rdec) if d == mdec[mi]]
        if len(same) == 1:
            ctx.path = list(m_cond)
            try:
                if ctx.valid(z3.And(*(list(rpaths[same[0]][0]) + [z3.BoolVal(True)]))):
                    cand = same
            except RuntimeError:
                cand = None
        if cand is None:
            implied_all = False
            cand = range(len(rpaths))
        for i in cand:
            r_cond, r = rpaths[i]
            ctx.path = list(m_cond) + list(r_cond)
            if len(cand) > 1 and not ctx.satisfiable():
                continue                                   # this (machine, reference) path pair is empty
            covered.append((mi, i))
            t = f"m{mi}p{i}:"
            chk(t + "pc", out["pc"] == r["pc"])
            chk(t + "ax", out["ax"] == r["ax"])
            if fp64like and FP64_INV == "wrapped":
                chk(t + "sp", out["sp"] == r["sp"])            # equal, not just congruent
                chk(t + "bp", out["bp"] == r["bp"])
            else:
                chk(t + "sp", out["sp"] % W32 == r["sp"])
                chk(t + "bp", out["bp"] % W32 == r["bp"])
            chk(t + "halted", out["halted"].e == z3.BoolVal(r["halted"]))
            if len(r["writes"]) == 0:
                chk(t + "nowrite", z3.Not(wact.e))
            else:
                assert len(r["writes"]) == 1, r["writes"]
                rk, rv = r["writes"][0]
                chk(t + "write", z3.And(wact.e, wkey == rk, wval == rv))
            if op in IO_OPS:
                chk(t + "io_call", io_equal(out["calls"], r["calls"]))
        ctx.path = list(m_cond)
        # ---- invariant preservation ----
        chk(f"m{mi}:inv_ax", z3.And(out["ax"] >= 0, out["ax"] < W32))
        chk(f"m{mi}:inv_pc", z3.And(out["pc"] >= 0, out["pc"] < W32))
        chk(f"m{mi}:inv_write_val_u32", z3.Implies(wact.e, z3.And(wraw >= 0, wraw < W32)))
        if fp64like and FP64_INV == "wrapped":
            chk(f"m{mi}:inv_sp_bp_u32", z3.And(out["sp"] >= 0, out["sp"] < W32,
                                               out["bp"] >= 0, out["bp"] < W32))
        elif fp64like:
            mx = lambda e: z3.If(e >= 0, e, -e)                         # noqa: E731
            pre_m = z3.If(mx(pre["sp"]) >= mx(pre["bp"]), mx(pre["sp"]), mx(pre["bp"]))
            chk(f"m{mi}:inv_sp_growth", z3.And(mx(out["sp"]) <= pre_m + SP_GROWTH_64,
                                               mx(out["bp"]) <= pre_m + SP_GROWTH_64))
        else:
            chk(f"m{mi}:inv_halves", z3.And(*[z3.And(h >= 0, h < H16) for h in out["halves"]]))
    ctx.path = []
    if alive:
        # the feasible (machine path, reference path) pairs cover the whole state space
        if implied_all and len(covered) == len(mpaths):
            # each machine path implies its paired reference path: the pairs cover
            # exactly the union of the machine path conditions
            cover = z3.Or(*[z3.And(*(list(mpaths[a][0]) + [z3.BoolVal(True)])) for (a, b) in covered])
        else:
            cover = z3.Or(*[z3.And(*(list(mpaths[a][0]) + list(rpaths[b][0]) + [z3.BoolVal(True)]))
                            for (a, b) in covered]) if covered else z3.BoolVal(False)
        res["pairing"] = "implication" if implied_all else "satisfiable-pairs"
        chk("paths_cover_all_states", cover)
        res["path_pairs"] = len(covered)

    res["checks"] = checks
    res["failures"] = ctx.failures
    res["lemmas_used"] = dict(ctx.lemma_uses)
    res["solver_queries"] = ctx.n_checks
    res["ok"] = (not ctx.failures) and all(v for kk, v in checks.items() if not kk.endswith("_cex"))
    res["wall_s"] = round(time.time() - t0, 2)
    st.set_ctx(None)
    return res


# --------------------------------------------------------------------------- #
# I/O syscalls: both sides are host code calling the SAME FileRunner; the claim
# proven is that the REQUEST (kind + every argument) and the register commit are
# equal for every state.  The runner / read_cstring are replaced on both sides
# by recorders that return shared uninterpreted results.
# --------------------------------------------------------------------------- #
F_CSTR = z3.Function("F_CSTR", z3.IntSort(), z3.IntSort())      # token for read_cstring(mem, ptr)
RESULT = z3.Int("IO_RESULT")                                    # runner.apply(...) & MASK32


class _SymStr:
    """read_cstring result: an opaque token; PRTF's ``fmt`` must be concrete to
    count its '%' — the I/O cases are run per concrete argc with a fmt whose
    '%' count is argc-1 (forced consistent on both sides)."""

    def __init__(self, tok, nargs):
        self.tok, self.nargs = tok, nargs

    def replace(self, a, b):
        return self

    def count(self, c):
        return self.nargs


def _mk_nfs(ctx, calls, nargs_holder):
    class ToolCall:
        def __init__(self, fid, kind, args):
            self.fid, self.kind, self.args = fid, kind, args

    def read_cstring(shim, ptr):
        return _SymStr(F_CSTR(st._pe(ptr) if not isinstance(ptr, int) else z3.IntVal(ptr)),
                       nargs_holder[0])

    class Runner:
        stdout = bytearray()
        log = []

        def handle(self, call):
            calls.append(call)
            return "resp"

        def apply(self, call, resp, shim):
            return SymPyInt(RESULT)
    return type("NFS", (), {"ToolCall": ToolCall, "read_cstring": staticmethod(read_cstring)}), Runner()


def io_patches(pk, ctx, vm, machine, calls, pre):
    """Machine side: install the compiler-ABI I/O object exactly as api.py does
    (``_install_compiler_abi`` + ``io._cur_sp = int(SP)``), with recorders."""
    abi = pk.get("abi_pkg", pk["abi"])
    nargs = [0]
    NFS, runner = _mk_nfs(ctx, calls, nargs)
    io = abi.CompilerABINeuralIO.__new__(abi.CompilerABINeuralIO)
    io.runner, io._fid = runner, 1
    io._cur_sp = SymPyInt(pre["sp"])                 # api.py: vm.io._cur_sp = int(vm.SP[0].round().item())
    vm.io = io
    vm._io_nargs = nargs
    mod = pk["vm_fullisa"] if machine == "fp64" else pk["fp32_limb"]
    extra = {(abi, "NFS"): NFS, (abi, "int"): st.sym_int, (mod, "int"): st.sym_int,
             (mod, "float"): st.sym_float}
    if machine == "fp32":
        extra[(mod, "_join32_int")] = lambda hi, lo: SymPyInt(_join(hi, lo))
        FL = pk["fp32_limb"]

        def split32(v, B, device):
            if isinstance(v, SymPyInt):
                return _split(ctx, v.e % W32)
            return SymT((v >> 16) & 0xFFFF), SymT(v & 0xFFFF)
        extra[(mod, "_split32")] = split32
    return extra


def io_ref_ns(pk, ctx, mem):
    calls = []
    NFS, runner = _mk_nfs(ctx, calls, IO_NARGS)
    return {"NFS": NFS, "runner": runner, "_calls": calls, "int": st.sym_int}


IO_NARGS = [0]


def io_equal(mcalls, rcalls):
    if len(mcalls) != 1 or len(rcalls) != 1:
        return z3.BoolVal(False)
    a, b = mcalls[0], rcalls[0]
    if a.kind != b.kind or set(a.args) != set(b.args):
        return z3.BoolVal(False)
    conj = [z3.IntVal(a.fid) == z3.IntVal(b.fid)]

    def eq(x, y):
        if isinstance(x, _SymStr):
            return x.tok == y.tok
        if isinstance(x, list):
            return z3.And(len(x) == len(y), *[eq(u, v) for u, v in zip(x, y)]) if len(x) == len(y) \
                else z3.BoolVal(False)
        if isinstance(x, dict):
            # 'strings': {str(arg): read_cstring(mem, arg) if 0 < arg < 2^24 else ""};
            # keys are the printed symbolic args (side-specific text), so compare the
            # values in insertion (= argument) order: same string token or both "".
            xv, yv = list(x.values()), list(y.values())
            if len(xv) != len(yv):
                return z3.BoolVal(False)
            cs = []
            for u, v in zip(xv, yv):
                if isinstance(u, _SymStr) and isinstance(v, _SymStr):
                    cs.append(u.tok == v.tok)
                elif u == "" and v == "":
                    cs.append(z3.BoolVal(True))
                else:
                    cs.append(z3.BoolVal(False))
            return z3.And(*cs) if cs else z3.BoolVal(True)
        return st._pe(x) == st._pe(y)
    for kk in a.args:
        conj.append(eq(a.args[kk], b.args[kk]))
    return z3.And(*conj)


# --------------------------------------------------------------------------- #
def selftest(p64, p32):
    """The method must REJECT broken machines / over-wide domains (mutation tests)."""
    global SP_BOUND_64, FP64_INV
    out = []
    b64, _ = build_ref_body(p64["abi"])
    b32, _ = build_ref_body(p32["abi"])
    isa = p64["isa"]

    def expect_fail(label, machine, pk, body, op):
        r = prove_case(machine, pk, body, op, True, False)
        out.append({"mutation": label, "machine": machine, "op": isa.NAMES[op],
                    "rejected": not r["ok"],
                    "how": [k for k, v in r["checks"].items() if v is False][:4] +
                           [f["kind"] for f in r["failures"][:2]]})
    VR = p64["vm_runtime"]
    orig = VR.fp_mask
    VR.fp_mask = lambda x, m: x                       # M1: drop the 32-bit wrap
    try:
        expect_fail("fp64: fp_mask := identity", "fp64", p64, b64, isa.ADD)
    finally:
        VR.fp_mask = orig
    old, old_inv = SP_BOUND_64, FP64_INV
    SP_BOUND_64 = 1 << 54                             # M2: state domain beyond the fp64 integer range
    FP64_INV = "bounded"                              # (M2 is a statement about the bounded domain)
    try:
        expect_fail("fp64: |SP|,|BP| <= 2^54 allowed", "fp64", p64, b64, isa.PSH)
    finally:
        SP_BOUND_64, FP64_INV = old, old_inv
    FL = p32["fp32_limb"]
    orig = FL._sub32_halves

    def bad_sub(ahi, alo, bhi, blo):                  # M3: forget the borrow into the high half
        hi, lo = orig(ahi, alo, bhi, blo)
        return FL._fold16(ahi - bhi), lo
    FL._sub32_halves = bad_sub
    try:
        expect_fail("fp32: _sub32_halves without borrow", "fp32", p32, b32, isa.PSH)
    finally:
        FL._sub32_halves = orig
    VR32 = p32["fp32_limb"]
    orig = VR32._ge_s32_halves
    VR32._ge_s32_halves = VR32._ge_u32_halves         # M4: unsigned compare (the pre-G3 defect)
    try:
        expect_fail("fp32: signed compare := unsigned", "fp32", p32, b32, isa.LT)
    finally:
        VR32._ge_s32_halves = orig
    # M5: the pre-G4 defect (JSR return address masked to a byte) on the fp64 machine
    import linecache
    orig_fp = VR.fp_mask
    hits = {"n": 0}

    def jsr_byte(x, m):
        # mask to a byte ONLY at the call site whose source line assigns wVAL[isa.JSR]
        f = sys._getframe(1)
        if "wVAL[isa.JSR]" in linecache.getline(f.f_code.co_filename, f.f_lineno):
            hits["n"] += 1
            return orig_fp(x, 0xFF)
        return orig_fp(x, m)
    VR.fp_mask = jsr_byte
    try:
        expect_fail("fp64: JSR return address masked to 0xFF (pre-G4)", "fp64", p64, b64, isa.JSR)
    finally:
        VR.fp_mask = orig_fp
    out[-1]["mutation_site_hits"] = hits["n"]
    if hits["n"] == 0:
        out[-1]["rejected"] = False
        out[-1]["how"] = ["mutation site not reached: selftest itself is broken"]
    # M6 (wrapped invariant only): remove the SP/BP pointer-wrap cell -> the
    # v1 behaviour must be rejected under the wrapped invariant (ADJ and ENT).
    FW = p64["fp64_whole"].Fp64WholeFullISAVM
    if FP64_INV == "wrapped" and hasattr(FW, "_wrap_ptr_candidates"):
        orig_w = FW.__dict__["_wrap_ptr_candidates"]
        FW._wrap_ptr_candidates = staticmethod(lambda c: dict(c))
        try:
            expect_fail("fp64: SP/BP pointer-wrap cell removed", "fp64", p64, b64, isa.ADJ)
            expect_fail("fp64: SP/BP pointer-wrap cell removed", "fp64", p64, b64, isa.ENT)
        finally:
            FW._wrap_ptr_candidates = orig_w
    elif FP64_INV == "wrapped":
        out.append({"mutation": "fp64: SP/BP pointer-wrap cell removed", "rejected": False,
                    "how": ["package has no _wrap_ptr_candidates: wrong package for C4_FP64_INV=wrapped"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="both", choices=["fp64", "fp32", "both", "mx", "mixed"])
    ap.add_argument("--ops", default="")
    ap.add_argument("--json", default=os.path.join(HERE, "results", "proof_step.json"))
    ap.add_argument("--max-argc", type=int, default=5)
    ap.add_argument("--argc", default="", help="only these I/O argument counts (comma list); default 0..max-argc")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    p64, p32 = load_packages()
    if args.selftest:
        r = selftest(p64, p32)
        print(json.dumps(r, indent=1))
        name = "selftest.json" if FP64_INV == "bounded" else "selftest_wrapped.json"
        with open(os.path.join(HERE, "results", name), "w") as f:
            json.dump(r, f, indent=1)
        ok = all(x["rejected"] for x in r)
        print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
              f"mutation selftest: {sum(x['rejected'] for x in r)}/{len(r)} seeded defects rejected by the step-proof method")
        return 0 if ok else 1
    out = {"cases": [], "lemmas": LEMMAS,
           "packages": {"fp64": FP64_PKG, "fp32": FP32_PKG}, "fp64_invariant": FP64_INV,
           "z3": z3.get_version_string()}
    allok = True
    T0 = time.time()
    variants = [("fp64", p64), ("fp32", p32)]
    if args.machine in ("mx", "mixed"):
        variants = [(args.machine, load_variant(args.machine, p64, p32))]
        out["packages"][args.machine] = variants[0][1]["what"]
    for machine, pk in variants:
        if args.machine not in (machine, "both"):
            continue
        isa = pk["isa"]
        body_code, cond_src = build_ref_body(pk["abi"])
        out.setdefault("ref_loop_condition", cond_src)
        default_ops = list(range(40))
        if machine == "mx":
            default_ops += [42, 43, 45, 62] + list(range(46, 62)) + list(range(66, 82))
        ops = [int(o) for o in args.ops.split(",")] if args.ops else default_ops
        for op in ops:
            if op in LIB_INTRINSIC_OPS:
                continue                       # outside the theorem: see doc section "Out of domain"
            cases = [(True, False), (False, False), (True, True), (False, True)]
            for (in_range, halted) in cases:
                argcs = [None]
                if op in IO_OPS and in_range and not halted:
                    argcs = list(range(0, args.max_argc + 1))
                    if args.argc:
                        argcs = [int(a) for a in args.argc.split(",")]
                for argc in argcs:
                    if argc is not None:
                        IO_NARGS[0] = max(argc - 1, 0)
                    try:
                        r = prove_case(machine, pk, body_code, op, in_range, halted, argc)
                    except Exception as e:          # report, never hide
                        import traceback
                        r = {"machine": machine, "op": op, "name": op_name(machine, isa, op),
                             "in_range": in_range, "halted": halted, "ok": False,
                             "error": f"{type(e).__name__}: {e}",
                             "trace": traceback.format_exc()[-1500:]}
                        st.set_ctx(None)
                    if argc is not None:
                        r["argc"] = argc
                    out["cases"].append(r)
                    allok = allok and r["ok"]
                    tag = "PROVEN" if r["ok"] else "FAIL"
                    if in_range and not halted or not r["ok"]:
                        print(f"[{machine}] {r['name']:>5s} op={op:2d} alive={in_range and not halted} "
                              f"argc={argc} paths={r.get('ref_paths','-')} "
                              f"oblig={r.get('exactness_obligations','-')} "
                              f"{r.get('wall_s','-')}s -> {tag}", flush=True)
                    if not r["ok"]:
                        bad = {k: v for k, v in r.get("checks", {}).items() if v is not True}
                        print("     ", json.dumps(bad)[:1500], r.get("failures", "")
                              if r.get("failures") else "", r.get("error", ""), flush=True)
                        if r.get("trace"):
                            print(r["trace"])
    out["all_ok"] = allok
    out["wall_s"] = round(time.time() - T0, 1)
    out["n_cases"] = len(out["cases"])
    out["n_ok"] = sum(1 for c in out["cases"] if c["ok"])
    out["total_exactness_obligations"] = sum(c.get("exactness_obligations", 0) for c in out["cases"])
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"\n{out['n_ok']}/{out['n_cases']} cases proven; obligations "
          f"{out['total_exactness_obligations']}; wall {out['wall_s']}s -> {args.json}")
    scope = (f"machine={args.machine} ops={args.ops or 'all 0..39 except 34..37'} "
             f"io_argc={args.argc if args.argc else '0..' + str(args.max_argc)} fp64_invariant={FP64_INV}")
    if allok:
        print(f"PROOF_RESULT: PROVEN composed step == reference loop body, {out['n_ok']}/{out['n_cases']} "
              f"(op x in_range x halted[x argc]) cases, {out['total_exactness_obligations']} fp-exactness "
              f"obligations discharged; {scope}; modulo unit lemmas {sorted(LEMMAS)}")
    else:
        bad = [f"{c['machine']}/{c['name']}" for c in out["cases"] if not c["ok"]][:10]
        print(f"PROOF_RESULT: REFUTED {out['n_cases']-out['n_ok']} cases failed: {bad}; see {args.json}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
