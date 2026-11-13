#!/usr/bin/env python3
"""proof_oracles.py — W-O: the ORACLE-trustworthiness cross-differential proof.

Every proof in the INTERP campaign (INTERP_PROOF_COVERAGE A1-A9, W-T, W-D) is
RELATIVE to a reference oracle; the oracles themselves were never cross-verified
as a population.  Two forks already surfaced (``ref_state_trace_syscalls``
unsigned CMP — fixed fb6859c0; FX-2 flagged a third latent instance in
``ref_trace_compiler_abi``).  This artifact is the foundation-layer check:

  1. INVENTORY every oracle implementation (Python VMs, the c4 C references,
     gcc -m32 -std=c90 native) with its per-column semantics (CMP signed?,
     SHR sign-fill?, shift-count masking?, JSR ret-addr width?, DIV/MOD
     convention) and the gates that exercise it — see docs/INTERP_ORACLE_PROOF.md.
  2. CROSS-DIFFERENTIAL over the whole ISA on the semantic FORK classes the
     campaign found: sign-crossing CMP pairs, SHR v<0 with counts in [0,64),
     shift counts >= 32 and >= 2^16, JSR past 256 instructions, wide IMM/LEA,
     signed-char LC, sign-class DIV/MOD (+ b==0), and wrap-control classes.
     Enumerable fork domains are EXHAUSTED; the rest are dense-sampled with a
     stated N (seeded).  Every oracle is required to agree with the ISA-ANCHOR
     (the deployed machine semantics: signed CMP at bit 31 + the W-A6 G1-G5
     fixed states) and with gcc-native ground truth wherever C90 DEFINES the
     result; classes where C90 is UB (shift count >= width, DIV by zero,
     INT_MIN/-1) are recorded as documented ISA-vs-C gaps, never silently
     dropped.
  3. Machine spot-check: the same fork-class programs run through the two
     DEPLOYED example machines (Fp64WholeFullISAVM whole-value + the
     Fp32LimbFullISAVM min-flop limb cell, CPU, B=1) tie the anchor to the
     real datapaths (NOT the 1096-layer full VM — never loaded here).

Standard of proof: full exhaustion of the enumerable fork domains + stated-N
dense samples + verbatim witnesses for every divergence; "never weaken" — a
divergence is either FIXED (compute-path, matching the ISA) or REPORTED with a
witness, never thresholded away.

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_oracle/proof_oracles.py
    ... --quick           # smoke (small N per class)
    ... --no-machines     # skip the deployed-machine spot-check
    ... --c4vm32-path P   # optional c4vm32.py (c4_doom checkout; SKIP if absent)
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_REPO, os.path.join(_REPO, "src"), os.path.join(_REPO, "examples"),
          os.path.join(_REPO, "id_port"), os.path.join(_REPO, "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from c4_min import isa  # noqa: E402

MASK32 = 0xFFFFFFFF
SIGN32 = 1 << 31

# =========================================================================== #
# 1. THE ISA ANCHOR — the deployed-machine semantics the oracles must match.
#    Derived from examples/clever_vm_runtime.py::_step_candidates (CMP signed
#    fold at 2^31 = W-A6 G3; JSR ret masked to the REGISTER width = G4),
#    examples/clever_vm_fullisa.py::_shift_candidates / _divmod_candidates
#    (shift-count collapse; unsigned restoring DIV/MOD with d==0 -> 0) and
#    examples/clever_minflop_fp32_runtime.py (limb machine: count taken AS-IS,
#    >= 2^16 folded onto the >= 32 collapse sentinel = G2; SHR arithmetic with
#    floor for negatives = G1; DIV/MOD unsigned on the masked halves).
# =========================================================================== #


def s32(v: int) -> int:
    v &= MASK32
    return v - (1 << 32) if v & SIGN32 else v


def isa_anchor(op: int, a: int, b: int, mask: int = MASK32) -> int:
    """The ISA-authoritative result of ``pop() OP ax`` (a = popped stack value,
    b = AX) at width ``mask``, matching the deployed machines'
    _step_candidates exactly.  ``mask=0xFF`` (the 8-bit fold): the CMP sign
    fold stays at the FIXED 2^31 boundary (the machine's gadget — so the 8-bit
    order is the unsigned byte order), SHR sign-fills at the width's sign bit,
    and shift counts collapse at the width's bit_length."""
    a &= mask
    b &= mask
    m = mask
    if op == isa.ADD:
        return (a + b) & m
    if op == isa.SUB:
        return (a - b) & m
    if op == isa.MUL:
        return (a * b) & m
    if op == isa.AND:
        return a & b
    if op == isa.OR:
        return a | b
    if op == isa.XOR:
        return a ^ b
    width_bits = m.bit_length()                     # 8 / 32
    sign_bit = (m >> 1) + 1
    if op == isa.SHL:
        # count AS-IS (no 5-bit mask); >= width collapses to 0 mod 2^width
        return (a << b) & m if b < width_bits else 0
    if op == isa.SHR:
        # arithmetic (sign-filling) at the WIDTH's sign bit; >= width collapses
        sa = a - (m + 1) if a & sign_bit else a
        if b < width_bits:
            return (sa >> b) & m
        return m if sa < 0 else 0
    if op == isa.DIV:
        # unsigned floor on the masked values; b == 0 -> 0 (ISA extension)
        return (a // b) if b else 0
    if op == isa.MOD:
        return (a % b) if b else 0
    if op == isa.EQ:
        return int(a == b)
    if op == isa.NE:
        return int(a != b)
    # ordering CMP: the machine's signed-compare gadget folds at the FIXED
    # 2^31 sign bit at every width (below 2^31 == the unsigned order)
    def _fold(v):
        v &= MASK32
        return v - (1 << 32) if v & SIGN32 else v
    if op == isa.LT:
        return int(_fold(a) < _fold(b))
    if op == isa.GT:
        return int(_fold(a) > _fold(b))
    if op == isa.LE:
        return int(_fold(a) <= _fold(b))
    if op == isa.GE:
        return int(_fold(a) >= _fold(b))
    raise ValueError(f"anchor: unsupported op {op}")


def c_defines(op: int, a: int, b: int) -> bool:
    """C90-DEFINED-ness at 32 bits (gcc -m32 -std=c90 -O0, i386): True -> the
    oracle must match gcc; False -> C90 UB (gcc's executed i386 artifact is
    still recorded; the ISA's own definition governs = documented gap)."""
    if op in (isa.SHL, isa.SHR):
        return 0 <= b <= 31            # count >= width: C90 UB (i386 masks &31)
    if op in (isa.DIV, isa.MOD):
        return b != 0 and not (a == 0x80000000 and b == MASK32)  # else SIGFPE
    return True


# =========================================================================== #
# 2. UNIFORM SINGLE-OP PROGRAMS
#    AX = a is PUSHed (the popped operand); AX = b stays in the register; OP
#    computes ``ax = pop() OP ax``; HALT.  32-bit constants are built by byte
#    composition (IMM 8 / SHL 8 / OR) so the SAME program runs on every oracle,
#    including the byte-IMM ones (ref_interpret keeps IMM & 0xFF today).
# =========================================================================== #


def build_const(x: int):
    """Instructions leaving AX = x (mod 2^32) in every oracle (byte-IMM safe).

    Byte composition MSB-first: acc = (acc << 8) + byte (ADD, not OR — the
    low byte of acc<<8 is zero so they coincide, and ADD is mask-aware in
    every oracle while ref_interpret keeps OR/XOR/AND hardcoded to 8 bits).
    SHL/ADD pop their LEFT operand, so the accumulator is PUSHed before the
    immediate is loaded: ``PSH; IMM 8; SHL`` -> acc<<8, ``PSH; IMM byte; ADD``
    -> acc+byte."""
    out = []
    x &= MASK32
    if x <= 0xFF:                       # single-IMM shortcut (byte-IMM safe)
        return [isa.Instr(int(isa.IMM), x)]
    for shift in (24, 16, 8, 0):
        byte = (x >> shift) & 0xFF
        if not out:
            out.append(isa.Instr(int(isa.IMM), byte))
        else:
            # acc = acc << 8 (shift FIRST), then acc |= byte  — MSB-first
            out.append(isa.Instr(int(isa.PSH), 0))
            out.append(isa.Instr(int(isa.IMM), 8))
            out.append(isa.Instr(int(isa.SHL), 0))
            if byte:
                out.append(isa.Instr(int(isa.PSH), 0))
                out.append(isa.Instr(int(isa.IMM), byte))
                out.append(isa.Instr(int(isa.ADD), 0))
    return out


def single_op_prog(op: int, a: int, b: int):
    """Program: AX=a; PSH; AX=b; OP; HALT  ->  final AX = a OP b (a popped)."""
    code = build_const(a)
    code.append(isa.Instr(int(isa.PSH), 0))
    code += build_const(b)
    code.append(isa.Instr(int(op), 0))
    code.append(isa.Instr(int(isa.HALT), 0))
    return code


# =========================================================================== #
# 3. ORACLE ADAPTERS — uniform (code) -> final AX (or SKIP)
# =========================================================================== #
SKIP = object()


class Oracle:
    name = "?"
    family = "isa"           # isa | c-family | width8 | absent
    can_32 = True
    machine = False

    def run(self, code, max_steps=200000):
        raise NotImplementedError


class _FnOracle(Oracle):
    def __init__(self, name, fn, family="isa", can_32=True):
        self.name, self.fn, self.family, self.can_32 = name, fn, family, can_32

    def run(self, code, max_steps=200000):
        try:
            return self.fn(list(code), max_steps) & MASK32
        except NotImplementedError:
            return SKIP
        except (MemoryError, OverflowError, ValueError, RecursionError):
            return SKIP


def _mk_oracles(c4vm32_path=None):
    O = []
    import c4_min.nibble_pure_forward_complete as PF

    def _isa8(code, ms):
        return isa.interpret(list(code), mem_size=256, max_steps=ms)[-1]

    def _pf(mask):
        def f(code, ms):
            return PF.ref_interpret(list(code), max_steps=ms, mask=mask)[-1]
        return f

    def _words(code, ms):
        from c4_min.nibble_runtime import ref_interpret_words
        return ref_interpret_words(list(code), max_steps=ms)[0]

    def _word32(code, ms):
        from c4_min.selfhost.word32_draft_vm import ref_interpret_word32
        return ref_interpret_word32(list(code), max_steps=ms)[0][-1]

    def _full8(code, ms):
        import examples.clever_vm_fullisa as FI
        return FI.ref_state_trace_full(list(code), max_steps=ms)[0][-1]["ax"]

    def _sysc(code, ms):
        import examples.clever_vm_fullisa as FI
        return FI.ref_state_trace_syscalls(
            list(code), max_steps=ms, mem_init={})[0][-1]["ax"]

    def _cab(code, ms):
        from examples.coreutils_on_minflop_cpu import ref_trace_compiler_abi
        return ref_trace_compiler_abi(list(code), ms, b"", {})[0]["ax"]

    def _traced(code, ms):
        from analysis.decompiler._trace_ref import ref_traced
        return ref_traced(list(code), ms, b"", {})[0]["ax"]

    def _native(code, ms):
        from id_port.c90_e2e import native_c4
        return native_c4.run(list(code), max_steps=ms)[0]

    O.append(_FnOracle("isa.interpret (8-bit)", _isa8, "width8", can_32=False))
    O.append(_FnOracle("ref_interpret mask=0xFF", _pf(0xFF), "width8",
                       can_32=False))
    O.append(_FnOracle("ref_interpret mask=0xFFFFFFFF", _pf(MASK32)))
    O.append(_FnOracle("nibble_runtime.ref_interpret_words", _words))
    O.append(_FnOracle("word32_draft_vm.ref_interpret_word32", _word32))
    O.append(_FnOracle("ref_state_trace_full (8-bit)", _full8, "width8",
                       can_32=False))
    O.append(_FnOracle("ref_state_trace_syscalls", _sysc))
    O.append(_FnOracle("ref_trace_compiler_abi", _cab))
    O.append(_FnOracle("decompiler._trace_ref.ref_traced", _traced))
    O.append(_FnOracle("id_port.native_c4.run", _native, "c-family"))
    O.append(_StaticFnOracle())
    if c4vm32_path and os.path.isfile(c4vm32_path):
        O.append(_C4VM32Oracle(c4vm32_path))
    else:
        O.append(_MissingOracle("c4vm32 (c4_doom checkout)",
                                "module absent from every accessible tree"))
    return O


def _run_isa_interpret(code, max_steps):
    return isa.interpret(list(code), mem_size=256, max_steps=max_steps)[-1]


class _StaticFnOracle(Oracle):
    """analysis/interp_hypothesis_test.ref_alu32 — a pure function (documented
    domain: shift imm clamped to [0,31], DIV/MOD domain b >= 1); participates
    on its own stated domain only."""

    name = "interp_hypothesis_test.ref_alu32"
    family = "isa"

    def __init__(self):
        from analysis.interp_hypothesis_test import ref_alu32
        self.fn = ref_alu32
        self._map = {isa.ADD: 0, isa.SUB: 1, isa.MUL: 2, isa.DIV: 3,
                     isa.MOD: 4, isa.AND: 5, isa.OR: 6, isa.XOR: 7,
                     isa.SHL: 8, isa.SHR: 9, isa.EQ: 10, isa.LT: 11}

    def run(self, code, max_steps=200000):
        return SKIP                       # not a VM; run_op only

    def run_op(self, op, a, b):
        if op not in self._map:
            return SKIP
        if op in (isa.SHL, isa.SHR) and not (0 <= b <= 31):
            return SKIP                   # documented domain
        if op in (isa.DIV, isa.MOD) and b == 0:
            return SKIP                   # documented domain (b >= 1)
        imm = b if op in (isa.SHL, isa.SHR) else 0    # its count rides imm
        return int(self.fn(self._map[op], a & MASK32, b & MASK32, imm)) & MASK32


class _MissingOracle(Oracle):
    family = "absent"

    def __init__(self, name, why):
        self.name, self.why = name, why

    def run(self, code, max_steps=200000):
        return SKIP


class _C4VM32Oracle(Oracle):
    """c4_doom/id_port/c4vm32.py — the 32-bit value / 8-byte-stride C-port VM
    (the value-semantics sibling of the transpiler harness's c4vm32u, which is
    ABSENT from every accessible tree — recorded as a reproducibility gap)."""

    name = "c4vm32 (c4_doom/id_port)"
    family = "c-family"

    def __init__(self, path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("_c4vm32_oracle", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.vm = mod.C4VM32([], b"")
        self.stack_top = mod.STACK_TOP

    def run(self, code, max_steps=200000):
        vm = self.vm
        vm.ax = 0
        vm.sp = self.stack_top
        vm.bp = self.stack_top
        vm.pc = 0
        vm.cycle = 0
        vm.halted = False
        vm.code = [(int(i.op), int(i.imm)) for i in code]
        try:
            return int(vm.run(max_cycles=max_steps)) & MASK32
        except RuntimeError:
            return SKIP


# =========================================================================== #
# 4. gcc -m32 -std=c90 NATIVE ORACLE (batched) + the c4 C reference
# =========================================================================== #
_C_EXPR = {
    isa.ADD: "(a + b)", isa.SUB: "(a - b)", isa.MUL: "(a * b)",
    isa.AND: "(a & b)", isa.OR: "(a | b)", isa.XOR: "(a ^ b)",
    isa.SHL: "(a << b)", isa.SHR: "(a >> b)",
    isa.DIV: "(a / b)", isa.MOD: "(a % b)",
    isa.EQ: "(a == b)", isa.NE: "(a != b)", isa.LT: "(a < b)",
    isa.GT: "(a > b)", isa.LE: "(a <= b)", isa.GE: "(a >= b)",
}
# the c4 C reference gets the same expressions with LITERAL operands substituted
# (its own C subset has no volatile arrays; straight-line literals exercise its
# own executed semantics)


class GccOracle:
    """Compiles ONE batched C file per (class, op): volatile operand arrays so
    the i386 shift/div units execute at runtime (-O0), one %d line per case."""

    name = "gcc -m32 -std=c90 -O0 (i386 native)"

    def __init__(self, scratch):
        self.scratch = scratch
        os.makedirs(scratch, exist_ok=True)
        self._n = 0

    def run_batch(self, op: int, cases):
        self._n += 1
        base = os.path.join(self.scratch, f"g{self._n:03d}_{isa.NAMES[op]}")
        with open(base + ".c", "w") as f:
            f.write("#include <stdio.h>\n")
            f.write("static volatile int A[] = {%s};\n" % ",".join(
                str(s32(a)) for a, _ in cases))
            f.write("static volatile int B[] = {%s};\n" % ",".join(
                str(s32(b)) for _, b in cases))
            f.write("int main(void){ unsigned i; int n = %d;\n" % len(cases))
            f.write("  for (i = 0; i < n; i++) { int a = A[i]; int b = B[i];\n")
            f.write("    printf(\"%%d\\n\", %s); }\n  return 0; }\n"
                    % _C_EXPR[op])
        r = subprocess.run(["gcc", "-m32", "-std=c90", "-O0", "-w",
                            base + ".c", "-o", base], capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("gcc failed: " + r.stderr.decode())
        p = subprocess.run([base], capture_output=True, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"gcc binary rc={p.returncode}")
        lines = p.stdout.decode().strip().splitlines()
        if len(lines) != len(cases):
            raise RuntimeError(f"gcc lines {len(lines)} != {len(cases)}")
        return [int(line) & MASK32 for line in lines]


class C4ReferenceOracle:
    """old/c4_original.c compiled natively (`#define int long long` — a 64-bit
    value VM), run on straight-line literal C.  Where the 64-bit width itself
    decides the result (shift-count folding &63, INT_MIN/-1 not trapping) the
    matrix records it as the documented c4-width semantic, not an oracle bug."""

    name = "old/c4_original.c (64-bit c4)"

    def __init__(self, scratch):
        self.scratch = scratch
        os.makedirs(scratch, exist_ok=True)
        exe = os.path.join(scratch, "c4ref")
        src = None
        for cand in (os.path.join(_REPO, "old", "c4_original.c"),
                     os.path.join(os.path.dirname(_REPO), "old",
                                  "c4_original.c")):
            if os.path.isfile(cand):
                src = cand
                break
        if src is None:
            raise FileNotFoundError("old/c4_original.c not found")
        r = subprocess.run(["gcc", "-w", "-static-libgcc", src, "-o", exe],
                           capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("c4_original build failed: " + r.stderr.decode())
        self.exe = exe
        self._n = 0

    def run_batch(self, op: int, cases):
        self._n += 1
        base = os.path.join(self.scratch, f"c4_{self._n:03d}")
        with open(base + ".c", "w") as f:
            f.write("int main() {\n")
            for a, b in cases:
                expr = _C_EXPR[op].replace("a", str(s32(a))).replace(
                    "b", str(s32(b)))
                f.write("  printf(\"%%d\\n\", %s);\n" % expr)
            f.write("  return 0; }\n")
        p = subprocess.run([self.exe, base + ".c"], capture_output=True,
                           timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"c4 rc={p.returncode}: "
                               f"{p.stderr.decode()[:200]}")
        lines = [ln for ln in p.stdout.decode().strip().splitlines()
                 if not ln.startswith("exit(")]
        if len(lines) != len(cases):
            raise RuntimeError(f"c4 lines {len(lines)} != {len(cases)}")
        return [int(line) & MASK32 for line in lines]


# =========================================================================== #
# 5. THE FORK-CLASS CASE GENERATORS
#    (class, op, cases[(a, b)...], exhaustive) — a = popped operand, b = AX
# =========================================================================== #

def _sign_edge_set():
    S = {0, 1, 2, 3, 7, 15, 63, 64, 127, 128, 254, 255,
         0x7FFF, 0x8000, 0xFFFE, 0xFFFF,
         0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE,
         0xFFFFFFFF, 0xFFFFFF00, 0xFFFF8000, 0xC0000000, 0xA0000000}
    for k in range(1, 8):
        S.update({0x80000000 + k, 0x7FFFFFFF - k, 0xFFFFFFFF - k})
    return sorted(S)


def _neg_edge_set():
    return sorted({0x80000000, 0x80000001, 0x80000002, 0x8000007F,
                   0x80000080, 0x800000FF, 0xA0000000, 0xBFFFFFFF,
                   0xC0000000, 0xF0000000, 0xFFFF0000, 0xFFFFFF00,
                   0xFFFFFF80, 0xFFFFFFFE, 0xFFFFFFFF, 0x80005555})


def _small_edge_set():
    return [0, 1, 2, 3, 5, 7, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000,
            0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000, 0xDEADBEEF, 0xFFFFFFFF]


def _shift_count_set():
    return list(range(0, 36)) + [40, 48, 63, 64, 65, 127, 128, 255, 256,
                                 65534, 65535, 65536, 65537, 65568, 65569,
                                 131072, 1048576]


def gen_classes(quick=False):
    rnd = random.Random(0xC0FFEE)
    S = _sign_edge_set()
    NEG = _neg_edge_set()
    SMALL = _small_edge_set()
    K = _shift_count_set()
    cmp_ops = [isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE]

    # CMP sign-crossing: EXHAUSTIVE over the sign-edge cross product
    for op in cmp_ops:
        yield ("cmp_signcross_exh", op, [(a, b) for a in S for b in S], True)

    # CMP sign-crossing: dense stratified sample over the 4 sign quadrants
    N = 150 if quick else 1500
    quad = []
    for _ in range(N):
        q = rnd.randrange(4)
        lo = lambda: rnd.randrange(0, 0x80000000)
        hi = lambda: rnd.randrange(0x80000000, 1 << 32)
        a, b = [(lo(), lo()), (lo(), hi()), (hi(), lo()), (hi(), hi())][q]
        quad.append((a, b))
    for op in cmp_ops:
        yield ("cmp_signcross_dense", op, quad, False)

    # SHR/SHL on negative v, counts [0,64): EXHAUSTIVE
    counts64 = list(range(0, 64))
    yield ("shr_neg_counts_exh", isa.SHR,
           [(v, k) for v in NEG for k in counts64], True)
    yield ("shl_neg_counts_exh", isa.SHL,
           [(v, k) for v in NEG for k in counts64], True)
    pos_ctrl = [0, 1, 0x7FFFFFFF, 0x7FFFFFFE, 0x40000000, 0xFFFF]
    yield ("shr_pos_counts_ctrl", isa.SHR,
           [(v, k) for v in pos_ctrl for k in counts64], True)

    # shift-count edges: the >= 32 and >= 2^16 classes, EXHAUSTIVE over the set
    vals = [0, 1, 5, 0x7F, 0xFF, 0x80000000, 0xFFFFFFFF, 0x12345678,
            0x7FFFFFFF, 0xFFFF0000]
    for op in (isa.SHL, isa.SHR):
        yield ("shift_count_edges", op, [(v, k) for v in vals for k in K],
               True)

    # DIV/MOD sign classes (b != 0), EXHAUSTIVE
    D = sorted({1, 2, 3, 4, 5, 6, 7, 10, 16, 0x100, 0x7FFF, 0x8000, 0xFFFF,
                0x10000, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xC0000000,
                0x40000000, 0xFFFFFFFE, 0xFFFFFFFF})
    for op in (isa.DIV, isa.MOD):
        yield ("divmod_sign_exh", op,
               [(a, b) for a in D for b in D if b != 0], True)
    # b == 0 (ISA defines 0; C SIGFPEs — excluded from the gcc binary)
    yield ("divmod_bzero", isa.DIV, [(a, 0) for a in D], True)
    yield ("divmod_bzero", isa.MOD, [(a, 0) for a in D], True)

    # wrap control (every oracle family must agree)
    N = 100 if quick else 1500
    pairs = [(rnd.randrange(1 << 32), rnd.randrange(1 << 32))
             for _ in range(N)]
    pairs += [(a, b) for a in SMALL for b in SMALL]
    for op in (isa.ADD, isa.SUB, isa.MUL, isa.AND, isa.OR, isa.XOR):
        yield ("alu_wrap_dense", op, pairs, False)


# structural (non-ALU) classes: JSR return-address width, IMM width, LEA wrap,
# LC signed char — see run_structural()
JSR_FILLERS = list(range(4, 9)) + [254, 255, 256, 257, 258, 300, 511, 512,
                                   1023, 1024, 4095, 4096]
IMM_CASES = [0xFF, 0x100, 0x101, 0x1234, 0xDEADBEEF, 0x7FFFFFFF, 0x80000000,
             0xFFFFFFFF]
LEA_CASES = [1, 2, 63, 0x3FFFFFFF, 0x40000000, 0x7FFFFFFF]


def jsr_prog(n_filler: int, sentinel_ok=0x5A):
    """JMP over ``n_filler`` never-executed filler to the JSR AT slot
    ``n_filler``; the callee is a bare ENT/LEV pair (AX untouched), and the
    RETURN SLOT writes the sentinel.  Final AX is ``sentinel_ok`` iff the
    return address survives at full width: a wrapped return lands in the
    filler, falls through to the JSR again, and loops (AX keeps its pre-JSR
    value 0x11) — the sentinel IMM at the return slot never executes, so the
    loop can never fake a pass."""
    T = n_filler + 3                                   # callee target slot
    code = [isa.Instr(int(isa.IMM), 0x11),             # pre-JSR AX (loop value)
            isa.Instr(int(isa.JMP), n_filler)]
    code += [isa.Instr(int(isa.NOP), 0) for _ in range(n_filler - 2)]
    code.append(isa.Instr(int(isa.JSR), T))            # slot n_filler
    code.append(isa.Instr(int(isa.IMM), sentinel_ok))  # slot n_filler+1: the
    code.append(isa.Instr(int(isa.HALT), 0))           #   ONLY sentinel write
    code.append(isa.Instr(int(isa.ENT), 0))            # slot T
    code.append(isa.Instr(int(isa.LEV), 0))
    code.append(isa.Instr(int(isa.IMM), 0x11))         # fallthrough guard
    code.append(isa.Instr(int(isa.HALT), 0))
    return code


def imm_prog(v: int):
    return [isa.Instr(int(isa.IMM), v & MASK32), isa.Instr(int(isa.HALT), 0)]


def lea_prog(k: int):
    def mk(kk):
        return [isa.Instr(int(isa.ENT), 0), isa.Instr(int(isa.LEA), kk),
                isa.Instr(int(isa.HALT), 0)]
    return mk(0), mk(k)


def lc_prog(byte: int):
    """Self-seeding signed-char load: SC the byte at 0x40, then LC it."""
    code = build_const(0x40)
    code.append(isa.Instr(int(isa.PSH), 0))
    code.append(isa.Instr(int(isa.IMM), byte & 0xFF))
    code.append(isa.Instr(int(isa.SC), 0))
    code += build_const(0x40)
    code.append(isa.Instr(int(isa.LC), 0))
    code.append(isa.Instr(int(isa.HALT), 0))
    return code


# =========================================================================== #
# 6. THE DIFFERENTIAL RUNNER
# =========================================================================== #

MACHINE_SAMPLE_MAX = 60      # per class; stride-sampled, N stated in the row


def _sample(cases, cap):
    if len(cases) <= cap:
        return cases
    step = len(cases) / float(cap)
    return [cases[int(i * step)] for i in range(cap)]


def run_class_row(orc, cls_, op, cases, gt, gt4):
    n_ok = n_bad = n_skip = 0
    gcc_ok = gcc_bad = 0
    c4_ok = c4_bad = 0
    witnesses = []
    if orc.family == "absent":
        return {"skip": "absent"}
    wmask = 0xFF if orc.family == "width8" else MASK32
    for a, b in cases:
        want = isa_anchor(op, a, b, wmask)
        if not orc.can_32 and (a > 0xFF or b > 0xFF or want > 0xFF):
            n_skip += 1
            continue
        got = None
        if isinstance(orc, _StaticFnOracle):
            got = orc.run_op(op, a, b)
        else:
            got = orc.run(single_op_prog(op, a, b))
        if got is SKIP or got is None:
            n_skip += 1
            continue
        if got != want:
            n_bad += 1
            if len(witnesses) < 6:
                witnesses.append({"class": cls_, "op": isa.NAMES[op],
                                  "a": hex(a), "b": hex(b), "oracle": orc.name,
                                  "got": hex(got), "isa_anchor": hex(want)})
        else:
            n_ok += 1
        if (a, b) in gt:
            if got == gt[(a, b)]:
                gcc_ok += 1
            else:
                gcc_bad += 1
                if len(witnesses) < 10:
                    witnesses.append(
                        {"class": cls_, "op": isa.NAMES[op], "a": hex(a),
                         "b": hex(b), "oracle": orc.name, "got": hex(got),
                         "gcc_native": hex(gt[(a, b)]),
                         "note": "vs gcc on a C-DEFINED case"})
        if (a, b) in gt4:
            if got == gt4[(a, b)]:
                c4_ok += 1
            else:
                c4_bad += 1
    return {"n": n_ok, "bad": n_bad, "skip": n_skip,
            "gcc_ok": gcc_ok, "gcc_bad": gcc_bad,
            "c4ref_ok": c4_ok, "c4ref_bad": c4_bad,
            "witnesses": witnesses}


def run_diff(quick=False, machines=True, scratch=None, c4vm32_path=None):
    scratch = scratch or tempfile.mkdtemp(prefix="oracle_diff_")
    gcc = GccOracle(os.path.join(scratch, "gcc"))
    c4ref = None
    try:
        c4ref = C4ReferenceOracle(os.path.join(scratch, "c4ref"))
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[c4ref] SKIP: {e}")
    oracles = _mk_oracles(c4vm32_path)
    machine_oracles = _mk_machines() if machines else []

    report = {
        "meta": {"quick": quick, "seed": "PYTHONHASHSEED=0 / Random(0xC0FFEE)",
                 "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "machine_sample_max": MACHINE_SAMPLE_MAX,
                 "gcc": gcc.name,
                 "c4_reference": c4ref.name if c4ref else "ABSENT"},
        "classes": {},
    }

    classes = list(gen_classes(quick=quick))
    # pre-batch the gcc + c4ref ground truth per (class, op)
    batch_gt, batch_gt4 = {}, {}
    for cls_, op, cases, _exh in classes:
        eligible = [(a, b) for (a, b) in cases if c_defines(op, a, b)]
        if eligible:
            batch_gt[(cls_, op)] = dict(zip(eligible,
                                            gcc.run_batch(op, eligible)))
        if c4ref is not None:
            ok4 = [(a, b) for (a, b) in cases
                   if not (op in (isa.DIV, isa.MOD) and b == 0)
                   and not (op in (isa.DIV, isa.MOD)
                            and a == 0x80000000 and b == MASK32)]
            batch_gt4[(cls_, op)] = dict(zip(ok4, c4ref.run_batch(op, ok4)))

    for cls_, op, cases, exh in classes:
        key = f"{cls_}/{isa.NAMES[op]}"
        gt = batch_gt.get((cls_, op), {})
        gt4 = batch_gt4.get((cls_, op), {})
        entry = {"n_cases": len(cases), "exhaustive": exh,
                 "oracle_rows": {}}
        for orc in oracles:
            entry["oracle_rows"][orc.name] = run_class_row(
                orc, cls_, op, cases, gt, gt4)
        mcases = _sample(cases, MACHINE_SAMPLE_MAX)
        entry["machine_sample_n"] = len(mcases)
        for morc in machine_oracles:
            entry["oracle_rows"][morc.name] = run_class_row(
                morc, cls_, op, mcases, gt, gt4)
        report["classes"][key] = entry
    return report


# =========================================================================== #
# 7. DEPLOYED-MACHINE SPOT CHECK (examples machines, CPU, B=1)
# =========================================================================== #

def _mk_machines():
    import torch
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM, \
        _split32, _join32_int
    from examples.coreutils_on_minflop_cpu import STACK_TOP

    class _Whole(Oracle):
        name = "machine: Fp64WholeFullISAVM (fp64 whole, CPU B=1)"
        machine = True

        def run(self, code, max_steps=200000):
            vm = Fp64WholeFullISAVM(list(code), B=1, device="cpu",
                                    mask=MASK32, files={}, stdin_bytes=b"",
                                    mem_init={}, neural_stdin=True)
            z = lambda v: torch.full((1,), float(v), dtype=vm.dtype,
                                     device=vm.device)
            vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP)
            vm.AX = z(0)
            steps = 0
            while steps < max_steps and not bool(vm.halted[0]):
                vm.step()
                steps += 1
            return int(vm.AX[0].round().item()) & MASK32

    class _Limb(Oracle):
        name = "machine: Fp32LimbFullISAVM (min-flop limb, CPU B=1)"
        machine = True

        def run(self, code, max_steps=200000):
            vm = Fp32LimbFullISAVM(list(code), B=1, device="cpu",
                                    mask=MASK32, files={}, stdin_bytes=b"",
                                    mem_init={}, neural_stdin=True)
            vm.PChi, vm.PClo = _split32(0, 1, vm.device)
            vm.SPhi, vm.SPlo = _split32(STACK_TOP, 1, vm.device)
            vm.BPhi, vm.BPlo = _split32(STACK_TOP, 1, vm.device)
            vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
            steps = 0
            while steps < max_steps and not bool(vm.halted[0]):
                vm.step()
                steps += 1
            return _join32_int(vm.AXhi, vm.AXlo) & MASK32

    return [_Whole(), _Limb()]


# =========================================================================== #
# 8. STRUCTURAL PROBES: JSR / IMM / LEA / LC classes
# =========================================================================== #

def run_structural(oracles, machine_oracles, report):
    out = {}
    everyone = [o for o in oracles + machine_oracles
                if o.family != "absent"]

    # ---- JSR return-address width (the > 256 instructions class) ---------- #
    rowset = {}
    for n in JSR_FILLERS:
        code = jsr_prog(n)
        for orc in everyone:
            try:
                got = orc.run(code, max_steps=30000 + 12 * n)
            except Exception as e:  # noqa: BLE001
                got = f"EXC:{type(e).__name__}"
            if got is SKIP or got is None:
                got = "SKIP"
            r = rowset.setdefault(orc.name,
                                  {"n": 0, "bad": 0, "skip": 0, "witnesses": []})
            if not isinstance(got, int):
                r["skip"] += 1          # op not implemented by this oracle
                continue
            if orc.family == "width8":
                # byte machine: ret addr beyond 0xFF is a WIDTH limit, not a
                # fork — skip (documented); below it must still return cleanly
                if n + 1 > 0xFF:
                    continue
            r["n"] += 1
            ok = got == 0x5A
            if not ok:
                r["bad"] += 1
                if len(r["witnesses"]) < 4:
                    r["witnesses"].append(
                        {"n_filler": n, "got": hex(got) if isinstance(got, int)
                         else got, "want": "0x5a",
                         "note": "JSR ret addr (i+1) not full-width"})
    out["jsr_retaddr_width"] = rowset

    # ---- IMM width -------------------------------------------------------- #
    rowset = {}
    for v in IMM_CASES:
        code = imm_prog(v)
        for orc in everyone:
            try:
                got = orc.run(code)
            except Exception as e:  # noqa: BLE001
                got = f"EXC:{type(e).__name__}"
            if got is SKIP or got is None:
                got = "SKIP"
            want = v & (0xFF if orc.family == "width8" else MASK32)
            r = rowset.setdefault(orc.name,
                                  {"n": 0, "bad": 0, "skip": 0, "witnesses": []})
            if not isinstance(got, int):
                r["skip"] += 1
                continue
            ok = got == want
            r["n"] += 1
            if not ok:
                r["bad"] += 1
                if len(r["witnesses"]) < 4:
                    r["witnesses"].append(
                        {"imm": hex(v),
                         "got": hex(got) if isinstance(got, int) else got,
                         "want": hex(want)})
    out["imm_width"] = rowset

    # ---- LEA wrap (address arithmetic wraps at the REGISTER width) -------- #
    rowset = {}
    for k in LEA_CASES:
        c0, ck = lea_prog(k)
        for orc in everyone:
            if orc.family == "c-family":
                continue          # documented byte-offset LEA ABI (SCALE=1)
            wmask = 0xFF if orc.family == "width8" else MASK32
            try:
                a0 = orc.run(c0)
                ak = orc.run(ck)
                got = (ak - a0) & wmask if isinstance(a0, int) and \
                    isinstance(ak, int) else None
            except Exception:  # noqa: BLE001
                got = None
            want = (4 * k) & wmask
            r = rowset.setdefault(orc.name,
                                  {"n": 0, "bad": 0, "skip": 0, "witnesses": []})
            if got is None:
                r["skip"] += 1
                continue
            ok = got == want
            r["n"] += 1
            if not ok:
                r["bad"] += 1
                if len(r["witnesses"]) < 4:
                    r["witnesses"].append(
                        {"lea_imm": hex(k),
                         "delta": hex(got) if got is not None else None,
                         "want": hex(want)})
    out["lea_wrap"] = rowset

    # ---- nibble_runtime.ref_interpret_words LT (direct; full-width IMM) ---- #
    # This partial oracle has no SHL, so byte-composed 32-bit constants SKIP
    # it; its own IMM is full-width, so probe LT with plain immediates.
    rowset = {}
    for orc in everyone:
        if orc.name != "nibble_runtime.ref_interpret_words":
            continue
        for a, b in [(0x80000000, 1), (0xFFFFFFFF, 0), (1, 0x80000000),
                     (0x7FFFFFFF, 0x80000000), (0xFFFFFFFE, 0x00000002),
                     (0x80000001, 0x7FFFFFFF)]:
            code = [isa.Instr(int(isa.IMM), a), isa.Instr(int(isa.PSH), 0),
                    isa.Instr(int(isa.IMM), b), isa.Instr(int(isa.LT), 0),
                    isa.Instr(int(isa.HALT), 0)]
            want = isa_anchor(isa.LT, a, b)
            try:
                got = orc.run(code)
            except Exception as e:  # noqa: BLE001
                got = f"EXC:{type(e).__name__}"
            r = rowset.setdefault(orc.name,
                                  {"n": 0, "bad": 0, "skip": 0, "witnesses": []})
            r["n"] += 1
            if got != want:
                r["bad"] += 1
                if len(r["witnesses"]) < 6:
                    r["witnesses"].append(
                        {"a": hex(a), "b": hex(b),
                         "got": hex(got) if isinstance(got, int) else got,
                         "want": hex(want), "note": "LT unsigned in the "
                         "partial oracle (c4 LT is signed at bit 31)"})
    out["rt_words_lt_direct"] = rowset

    # ---- LC signed char (EXHAUSTIVE over all 256 bytes) ------------------- #
    rowset = {}
    for byte in range(256):
        code = lc_prog(byte)
        for orc in everyone:
            try:
                got = orc.run(code)
            except Exception as e:  # noqa: BLE001
                got = f"EXC:{type(e).__name__}"
            if got is SKIP or got is None:
                got = "SKIP"
            want_w = (byte - 0x100) & MASK32 if byte & 0x80 else byte
            want = byte & 0xFF if orc.family == "width8" else want_w & MASK32
            r = rowset.setdefault(orc.name,
                                  {"n": 0, "bad": 0, "skip": 0, "witnesses": []})
            if not isinstance(got, int):
                r["skip"] += 1
                continue
            ok = got == want
            r["n"] += 1
            if not ok:
                r["bad"] += 1
                if len(r["witnesses"]) < 4:
                    r["witnesses"].append(
                        {"byte": hex(byte),
                         "got": hex(got) if isinstance(got, int) else got,
                         "want": hex(want)})
    out["lc_signed_exh"] = rowset
    report["structural"] = out
    return out


# =========================================================================== #
# 9. MAIN
# =========================================================================== #


def render_matrix(prefix_json, postfix_json):
    """Console table: per-oracle anchor-divergence totals pre/post fix + the
    gcc-agreement column on C-DEFINED cases (the two documented ISA-vs-C
    classes — negative DIV/MOD, and the 8-bit width artifacts — are annotated
    in docs/INTERP_ORACLE_PROOF.md, not counted as oracle faults)."""
    import json as _json

    def agg(path):
        r = _json.load(open(path))
        per = {}
        for key, entry in r["classes"].items():
            for oname, row in entry.get("oracle_rows", {}).items():
                if not isinstance(row, dict) or "bad" not in row:
                    continue
                d = per.setdefault(oname, {"bad": 0, "n": 0, "skip": 0,
                                           "gcc_ok": 0, "gcc_bad": 0})
                for k in ("bad", "n", "skip", "gcc_ok", "gcc_bad"):
                    d[k] += row.get(k, 0) or 0
        for skey, rowset in r.get("structural", {}).items():
            if skey.startswith("_"):
                continue
            for oname, row in rowset.items():
                if "bad" not in row:
                    continue
                d = per.setdefault(oname + " #structural",
                                   {"bad": 0, "n": 0, "skip": 0})
                d["bad"] += row["bad"]
                d["n"] += row["n"]
                d["skip"] += row.get("skip", 0)
        return per

    P, Q = agg(prefix_json), agg(postfix_json)
    print(f"| {'oracle':50s} | pre | post |  ok  | skip | gcc ok/bad |")
    print("|" + "-" * 52 + "|" + "-" * 5 + "|" + "-" * 6 + "|" + "-" * 6 +
          "|" + "-" * 6 + "|" + "-" * 12 + "|")
    for n in Q:
        q, p = Q[n], P.get(n, {"bad": "-"})
        print(f"| {n:50s} | {str(p.get('bad', '-')):>3s} | {q['bad']:>4d} | "
              f"{q['n']:>4d} | {q['skip']:>4d} | "
              f"{q.get('gcc_ok', 0)}/{q.get('gcc_bad', 0)} |")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-machines", action="store_true")
    ap.add_argument("--scratch", default=None)
    ap.add_argument("--c4vm32-path",
                    default=os.environ.get(
                        "C4VM32_PATH",
                        "/home/alexlitz/Documents/misc/c4_doom/id_port/c4vm32.py"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results",
        "oracle_proof.json"))
    a = ap.parse_args()

    t0 = time.time()
    report = run_diff(quick=a.quick, machines=not a.no_machines,
                      scratch=a.scratch, c4vm32_path=a.c4vm32_path)
    oracles = _mk_oracles(a.c4vm32_path)
    machines = [] if a.no_machines else _mk_machines()
    run_structural(oracles, machines, report)
    report["meta"]["wall_s"] = round(time.time() - t0, 1)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)

    # ---- console summary ------------------------------------------------- #
    print("=" * 100)
    print(f"W-O ORACLE DIFFERENTIAL {'(quick)' if a.quick else ''}  "
          f"wall={report['meta']['wall_s']}s  out={a.out}")
    print("=" * 100)
    bad_total = 0
    for key, entry in report["classes"].items():
        for oname, row in entry.get("oracle_rows", {}).items():
            if not isinstance(row, dict) or "bad" not in row:
                continue
            if row["bad"]:
                bad_total += row["bad"]
                w0 = row["witnesses"][0] if row["witnesses"] else None
                print(f"[FORK] {key:42s} {oname:46s} bad={row['bad']:>6} "
                      f"n={row['n']:>6} gcc_bad={row['gcc_bad']:>5} w0={w0}")
    for skey, rowset in report.get("structural", {}).items():
        for oname, row in rowset.items():
            if row["bad"]:
                bad_total += row["bad"]
                w0 = row["witnesses"][0] if row["witnesses"] else None
                print(f"[FORK] structural/{skey:20s} {oname:46s} "
                      f"bad={row['bad']:>3} n={row['n']:>3} w0={w0}")
    print(f"TOTAL anchor divergences: {bad_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
