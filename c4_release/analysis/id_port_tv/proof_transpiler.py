#!/usr/bin/env python3
r"""proof_transpiler.py — per-CONSTRUCT TRANSLATION VALIDATION of the C90->C4 transpiler.

Wave W-T (docs/INTERP_PROOF_COVERAGE.md section E).  Upgrades the existing
PER-CASE conformance evidence (id_port/c90_e2e: 281/281 in-subset vs gcc) to
PER-CONSTRUCT translation validation: for every C90 construct the transpiler
handles, a PARAMETERIZED source program exercises the construct over an
exhausted or densely-parametrized input domain; the transpiled bytecode is
executed on the reference VM and must match the gcc-compiled native behavior
on ALL of them.  A bytecode->C decompiler round-trip
(analysis/decompiler/c4_decompiler.py) is run per construct as the structural
check.

This is TRANSLATION VALIDATION, explicitly NOT a verified compiler: each
cyclic check covers (generated source S in family F) x (domain point d in
D_F); the family-to-generator coverage claim is auditable by reading this
file.  No algorithm-level correctness proof of the transpiler is attempted
(CompCert-scale; stated boundary in the coverage sheet).

Machinery (all IMPORTED, never modified):
  * transpiler under test : c4_doom id_port/transpile.py (flags: preprocess=True,
    native32=True, fnptr=True — the exact 281/281 configuration of
    transpiler_harness32.run_port), located via C4_DOOM_IDPORT.
  * codegen + reference VM: c4_release src/compiler32.py (WORD=4) +
    c4_doom id_port/c4vm32u.py (STRIDE=4) — the genuinely-32-bit machine that
    matches the `gcc -m32 -std=c90 -O0` oracle NATIVELY (no emul_i32).
  * oracles:
      - PRIMARY  gcc -m32 -std=c90 -w -O0 (batch: one compile per construct,
                 one native run over the whole stdin domain stream);
      - SECONDARY hand-written Python C-int32/char/int64 semantic oracle for
                 the arithmetic constructs (independent of both gcc and the
                 VM; agreement recorded, gcc remains the authority).
  * round-trip: C4Decompiler on the compiled unit -> recompile via
    compiler32.compile_c(src_dec, link_stdlib=True) -> run both units on the
    reference VM over the SAME domain points -> compare stdout+exit per batch.
    (compile_source_like_driver in analysis/decompiler/roundtrip.py is the
    precedent for the link_stdlib recompile path.)

Two program shapes per construct:
  MODE param : program reads N then N parameter tuples from stdin (getchar-
               based decimal reader `rd`, itself validated as construct
               `io_channel`); gcc runs once on the full stream, the VM runs
               the SAME compiled program in fresh-VM batches of BATCH points
               (the parameter enters as DATA, so one transpile+compile covers
               the whole domain).
  MODE sweep : program embeds the domain as nested loops over hardcoded
               literals (e.g. all 256x256 signed-char pairs) and prints one
               line per cell; both sides run once; the full output stream is
               compared byte-exact.  The sweep skeleton (while + printf) is
               itself TV'd (constructs while_loop / io_channel), so sweep
               exhaustion proofs compose.

UB exclusion (stated per row, never silently dropped): division/modulo by
zero, INT_MIN/-1 (x86 SIGFPE) — including values DERIVED inside a compound
sequence (filtered by the Python semantic model, see _compound_ok) — and
shift counts >= 32 or < 0 (C90 UB).  Signed overflow IS exercised (wrap):
UB by the standard, but gcc -O0 on x86 and the c4 machine both define it as
two's-complement wrap; rows say so.

INPUT-SHAPE BOUNDARIES (found while shaping the battery; verbatim witnesses
in BOUNDARY_WITNESSES below and in the results JSON): the transpiler accepts
a slightly SMALLER source surface than vanilla C90 for a few constructs —
two struct-typed values in one function, struct-value + local-array mix,
fnptr tables, varargs calls nested in printf arguments, sizeof(struct) in a
large local context.  The battery rows cover the SUPPORTED shapes; the
boundary shapes are reported, not tested-to-pass, and the transpiler was NOT
modified (analysis-only).

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python3 analysis/id_port_tv/proof_transpiler.py \
        [--constructs a,b] [--quick] [--no-roundtrip] [--json PATH]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

os.environ.setdefault("C4_DOOM_IDPORT", "/tmp/wt_c90_tv/id_port")
os.environ.setdefault("C4_RELEASE_ROOT", REPO)
for p in (os.environ["C4_DOOM_IDPORT"], os.environ["C4_RELEASE_ROOT"],
          os.path.join(REPO, "id_port", "c90_e2e"),
          os.path.join(REPO, "analysis", "decompiler"),
          os.path.join(REPO, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import transpiler_harness32 as H          # noqa: E402  (id_port/c90_e2e — imported, not modified)
import transpile as T                     # noqa: E402  (c4_doom id_port/transpile.py)
import c4vm32u as c4vm                    # noqa: E402  (c4_doom id_port/c4vm32u.py)
from src.compiler32 import Compiler32     # noqa: E402
import compiler32 as C32                  # noqa: E402
from c4_decompiler import C4Decompiler    # noqa: E402

BATCH = 64                # param points per fresh-VM batch
VM_CYCLES = 8_000_000     # per batch/sweep run (sweeps are the long ones)
GCC_TIMEOUT = 60

# The includes are for the GCC ORACLE only; the transpiler's cpp pass drops
# #include lines (gcc 16 makes implicit function declarations errors).
INCLUDES = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
READER = (
    "int rd(){int c;int v;int s;v=0;s=1;c=getchar();"
    "if(c==45){s=0-1;c=getchar();}"
    "while(c>=48&&c<=57){v=v*10+(c-48);c=getchar();}return v*s;}\n"
)


def c32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def u32(v: int) -> int:
    return v & 0xFFFFFFFF


def cdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return c32(-q if (a < 0) != (b < 0) else q)


def cmod(a: int, b: int) -> int:
    return c32(a - cdiv(a, b) * b)


# --------------------------------------------------------------------------- #
# pipeline (mirrors transpiler_harness32.run_port; compiled ONCE per program)
# --------------------------------------------------------------------------- #
@dataclass
class Unit:
    code: list
    data: bytes
    argc_at: dict
    bc: list
    tsrc: str = ""
    src: str = ""


_UNIT_CACHE: Dict[str, Unit] = {}


def compile_unit(src: str) -> Unit:
    key = hashlib.sha1(src.encode()).hexdigest()
    if key in _UNIT_CACHE:
        return _UNIT_CACHE[key]
    contract = H.build_file_contract(src)
    tsrc = T.transpile(src, contract=contract, preprocess=True, native32=True,
                       fnptr=True) if contract is not None else \
        T.transpile(src, preprocess=True, native32=True, fnptr=True)
    tsrc = H._inject_static_init_call(tsrc)
    stdlib = (Path(H.C4_RELEASE) / "src" / "stdlib" / "memory.c4").read_text()
    corpus_libc = (Path(H.HARNESS_DIR) / "corpus_libc.c4").read_text()
    stdlib = stdlib + "\n" + corpus_libc
    full = tsrc + "\n" + stdlib
    probe = Compiler32()
    probe.compile(full)
    gtop = max((s.value for s in probe.symbols.values()
                if getattr(s, "sclass", "") == "Glo"), default=0x20000)
    heap_base = max(((gtop + 0x10000) + 0xFFFF) & ~0xFFFF, 0x100000)
    stdlib2 = stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
    full = tsrc + "\n" + stdlib2
    bc, data = Compiler32().compile(full)
    code = H._decode(bc)
    unit = Unit(code=code, data=bytes(data), argc_at=H._compute_argc(code),
                bc=list(bc), tsrc=tsrc, src=src)
    _UNIT_CACHE[key] = unit
    del probe
    return unit


def run_vm(unit: Unit, stdin: bytes, max_cycles: int = VM_CYCLES
           ) -> Tuple[bool, Optional[int], bytes, str]:
    """Fresh VM; returns (halted, exit&0xFF, stdout, detail).

    Memory discipline: c4vm32u.C4VM32U holds a 269MB `mem` bytearray and a
    BOUND-METHOD self-reference (printf_impl) that makes every instance
    cyclic garbage; we break the cycle before returning so the buffer is
    freed by refcount (peak RSS stays ~0.6GB instead of GBs).
    """
    vm = c4vm.C4VM(unit.code, unit.data, stdin=stdin)
    try:
        vm.run(max_cycles=max_cycles, syscall_argc=unit.argc_at)
        halted = vm.halted
        out = bytes(vm.stdout)
        if not halted:
            return False, None, out, f"no-halt within {max_cycles:,} cycles"
        ex = vm.exit_code & 0xFF
    except Exception as e:
        halted, ex, out = False, None, bytes(vm.stdout)
        err = f"{type(e).__name__}: {str(e)[:160]}"
        vm.printf_impl = None
        del vm
        return halted, ex, out, err
    vm.printf_impl = None
    del vm
    return True, ex, out, ""


# --------------------------------------------------------------------------- #
# gcc oracle (batch: one compile, one run over the full domain stream)
# --------------------------------------------------------------------------- #
_GCC_DIR = tempfile.mkdtemp(prefix="c90tv_gcc_")


def gcc_oracle(src: str, stdin: bytes) -> Tuple[Optional[int], bytes, str]:
    h = hashlib.sha1(src.encode()).hexdigest()[:16]
    cpath = os.path.join(_GCC_DIR, h + ".c")
    bpath = os.path.join(_GCC_DIR, h + ".bin")
    if not os.path.exists(cpath):
        with open(cpath, "w") as f:
            f.write(src)
        cp = subprocess.run(["gcc", "-m32", "-std=c90", "-w", "-O0", cpath,
                             "-o", bpath], capture_output=True, timeout=GCC_TIMEOUT)
        if cp.returncode != 0:
            return None, b"", "gcc-compile: " + cp.stderr.decode("latin-1", "replace")[:300]
    try:
        rp = subprocess.run([bpath], input=stdin, capture_output=True,
                            timeout=GCC_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, b"", "gcc-run TIMEOUT"
    rc = rp.returncode
    exit_code = (128 + (-rc)) & 0xFF if rc < 0 else rc & 0xFF
    return exit_code, rp.stdout, ""


# --------------------------------------------------------------------------- #
# domains
# --------------------------------------------------------------------------- #
INT_MIN = -2147483647 - 1
INT_MAX = 2147483647

BOUNDARY = [0, 1, -1, 2, -2, 3, -3, 7, -7, 15, 16, 17, 31, 32, 33, 63, 64, 100,
            127, 128, 129, 255, 256, 1000, 4095, 32767, 32768, 65535, 65536,
            INT_MAX - 1, INT_MAX, -1000, -32768, -65536, INT_MIN + 1, INT_MIN]


def value_domain(extra_random: int = 24, seed: int = 1234) -> List[int]:
    rng = random.Random(seed)
    return list(BOUNDARY) + [rng.randint(-2**31, 2**31 - 1)
                             for _ in range(extra_random)]


def pair_domain(n_random: int = 512, seed: int = 1234) -> List[Tuple[int, int]]:
    """all boundary x boundary pairs (incl. every INT_MIN/INT_MAX corner) +
    seeded random pairs."""
    rng = random.Random(seed)
    pts = [(a, b) for a in BOUNDARY for b in BOUNDARY]
    pts += [(rng.randint(-2**31, 2**31 - 1), rng.randint(-2**31, 2**31 - 1))
            for _ in range(n_random)]
    return pts


def _compound_ok(a: int, b: int) -> bool:
    """Domain filter for the compound-assignment sequence: simulate the exact
    in-program chain and reject points whose GUARDED division would receive
    (INT_MIN, -1) (x86 SIGFPE / C UB).  b==0 is fine (guarded in-program)."""
    x = c32(c32(c32(a + b) - b) * b)
    if b != 0:
        if x == INT_MIN and b == -1:
            return False
        x = cdiv(x, b)
        if x == INT_MIN and b == -1:
            return False
    return True


# --------------------------------------------------------------------------- #
# construct registry
# --------------------------------------------------------------------------- #
@dataclass
class Construct:
    name: str
    family: str
    mode: str                               # 'param' | 'sweep'
    src: str                                # full C source (gcc oracle input)
    points: List[tuple] = field(default_factory=list)
    n_domain: int = 0                       # sweep: domain size (for the table)
    py: Optional[Callable[[tuple], List[str]]] = None
    note: str = ""
    gap: str = ""

    def stdin_for(self, pts: List[tuple]) -> bytes:
        lines = [str(len(pts))] + [" ".join(str(x) for x in p) for p in pts]
        return ("\n".join(lines) + "\n").encode()


def param_prog(body: str, decls: str = "", prelude: str = "") -> str:
    """Standard stdin-parameterized driver: reads N, then N tuples.  Driver
    vars are named pn/pi so construct decls can never collide."""
    return (INCLUDES + READER + prelude +
            "int main(){int pn;int pi;\n" + decls + "pn=rd();pi=0;\n"
            "while(pi<pn){\n" + body + "\npi=pi+1;}\nreturn 0;}\n")


def sweep_prog(body: str, prelude: str = "") -> str:
    """Single-run program: domain embedded as loops/literals in `body`."""
    return INCLUDES + prelude + "int main(){\n" + body + "\nreturn 0;}\n"


CHARNEST = (
    "int a;int b;a=-128;\nwhile(a<128){\n b=-128;\n while(b<128){\n  {body}\n"
    "  b=b+1;}\n a=a+1;}\n"
)

CONSTRUCTS: List[Construct] = []


def C(name, family, mode, src, points=None, py=None, note="", gap="",
      n_domain=0):
    CONSTRUCTS.append(Construct(name, family, mode, src, points or [], n_domain,
                                py, note, gap))


# ==== 1. the I/O channel itself (getchar reader + printf %d): the harness ====
C("io_channel", "io", "param",
  param_prog('a=rd(); printf("%d\\n", a);', decls="int a;"),
  points=[(v,) for v in value_domain(40, seed=7)],
  py=lambda p: [str(p[0])],
  note="the stdin/observable channel every other param lemma uses")

# ==== 2..7 int arithmetic (value enters as DATA) ====
C("arith_add_sub", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%d %d\\n", a+b, a-b);',
             decls="int a;int b;"),
  points=pair_domain(),
  py=lambda p: [f"{c32(p[0]+p[1])} {c32(p[0]-p[1])}"],
  note="all boundary pairs incl. INT_MIN/INT_MAX wrap corners; wrap is "
       "UB-by-standard, de-facto two's-complement on both gcc -O0 and c4")
C("arith_mul", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%d\\n", a*b);', decls="int a;int b;"),
  points=pair_domain(),
  py=lambda p: [str(c32(p[0] * p[1]))],
  note="low-32 wrap product; wrap corners included")
C("arith_div_signed", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%d\\n", a/b);', decls="int a;int b;"),
  points=[(a, b) for (a, b) in pair_domain(256, seed=11) if b != 0
          and not (a == INT_MIN and b == -1)],
  py=lambda p: [str(cdiv(p[0], p[1]))],
  gap="div-by-0 and INT_MIN/-1 excluded from the domain (UB / x86 SIGFPE)")
C("arith_mod_signed", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%d\\n", a%b);', decls="int a;int b;"),
  points=[(a, b) for (a, b) in pair_domain(256, seed=12) if b != 0
          and not (a == INT_MIN and b == -1)],
  py=lambda p: [str(cmod(p[0], p[1]))],
  gap="div-by-0 and INT_MIN/-1 excluded from the domain (UB / x86 SIGFPE)")
C("arith_divmod_unsigned", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%u %u\\n",'
             ' (unsigned)a/(unsigned)b, (unsigned)a%(unsigned)b);',
             decls="int a;int b;"),
  points=[(a, b) for (a, b) in pair_domain(256, seed=13) if b != 0],
  py=lambda p: [f"{u32(p[0])//u32(p[1])} {u32(p[0])%u32(p[1])}"],
  gap="div-by-0 excluded (UB); unsigned lowering via __udiv32/__uge32 helpers")
C("arith_unsigned_wrap", "arith", "param",
  param_prog('a=rd(); b=rd(); printf("%u %u\\n",'
             ' (unsigned)a+(unsigned)b, (unsigned)a*(unsigned)b);',
             decls="int a;int b;"),
  points=pair_domain(128, seed=14),
  py=lambda p: [f"{u32(u32(p[0])+u32(p[1]))} {u32(u32(p[0])*u32(p[1]))}"])

# ==== 8 bitwise: FULL 256x256 signed-char domain + int dense ====
C("bitwise_and_or_xor_not", "bitwise", "sweep",
  sweep_prog(CHARNEST.replace(
      "{body}", 'printf("%d %d %d %d\\n", a&b, a|b, a^b, ~a);')),
  n_domain=65536,
  note="ALL 65536 signed-char pairs, one line per cell (not a digest): "
       "exhaustion of the char-lane bitwise domain")
C("bitwise_int_dense", "bitwise", "param",
  param_prog('a=rd(); b=rd(); printf("%d %d %d %d\\n", a&b, a|b, a^b, ~a);',
             decls="int a;int b;"),
  points=pair_domain(),
  py=lambda p: [f"{p[0]&p[1]} {p[0]|p[1]} {p[0]^p[1]} {c32(~p[0])}"],
  note="int-lane dense/boundary parametrization; full 2^64 domain out of "
       "reach — composition: char-lane exhaustion + value-set parametrization")

# ==== 9 unary ====
C("unary_neg_not", "unary", "sweep",
  sweep_prog("int a;a=-128;\nwhile(a<128){\n"
             ' printf("%d %d %d\\n", -a, ~a, !a);\n a=a+1;\n}'),
  n_domain=256, note="all 256 signed-char values")
C("unary_int_dense", "unary", "param",
  param_prog('a=rd(); printf("%d %d %d\\n", 0-a, ~a, !a);', decls="int a;"),
  points=[(v,) for v in value_domain()],
  py=lambda p: [f"{c32(-p[0])} {c32(~p[0])} {1 if p[0]==0 else 0}"])

# ==== 10..12 shifts (k = 0..31 EXHAUSTIVE x operand set) ====
_shift_pts = [(a, k) for a in value_domain(16, seed=21) for k in range(32)]
C("shift_shl", "shift", "param",
  param_prog('a=rd(); k=rd(); printf("%d\\n", a<<k);',
             decls="int a;int k;"),
  points=_shift_pts,
  py=lambda p: [str(c32(p[0] << p[1]))],
  note="k=0..31 exhaustive x 45-value operand set",
  gap="k>=32 / k<0 excluded (C90 UB)")
C("shift_shr_signed", "shift", "param",
  param_prog('a=rd(); k=rd(); printf("%d\\n", a>>k);',
             decls="int a;int k;"),
  points=_shift_pts,
  py=lambda p: [str(p[0] >> p[1])],
  note="arithmetic shift: negative operands included")
C("shift_shr_unsigned", "shift", "param",
  param_prog('a=rd(); k=rd(); printf("%u\\n", (unsigned)a>>k);',
             decls="int a;int k;"),
  points=_shift_pts,
  py=lambda p: [str(u32(p[0]) >> p[1])],
  note="logical shift via the native32 unsigned helper")

# ==== 13 comparisons ====
C("cmp_six", "cmp", "sweep",
  sweep_prog(CHARNEST.replace(
      "{body}",
      'printf("%d %d %d %d %d %d\\n", a==b, a!=b, a<b, a>b, a<=b, a>=b);')),
  n_domain=65536,
  note="all 65536 signed-char pairs, all six relational/equality ops")
C("cmp_int_dense", "cmp", "param",
  param_prog('a=rd(); b=rd(); printf("%d %d %d %d %d %d\\n",'
             ' a==b, a!=b, a<b, a>b, a<=b, a>=b);', decls="int a;int b;"),
  points=pair_domain(),
  py=lambda p: [f"{int(p[0]==p[1])} {int(p[0]!=p[1])} {int(p[0]<p[1])} "
                f"{int(p[0]>p[1])} {int(p[0]<=p[1])} {int(p[0]>=p[1])}"],
  note="sign-crossing int pairs incl. INT_MIN/INT_MAX")
C("ucmp_six", "cmp", "param",
  param_prog('a=rd(); b=rd(); printf("%d %d %d\\n",'
             ' (unsigned)a<(unsigned)b, (unsigned)a>=(unsigned)b,'
             ' (unsigned)a==(unsigned)b);', decls="int a;int b;"),
  points=pair_domain(256, seed=22),
  py=lambda p: [f"{int(u32(p[0])<u32(p[1]))} {int(u32(p[0])>=u32(p[1]))} "
                f"{int(u32(p[0])==u32(p[1]))}"],
  note="unsigned compare lowering (__uge32 sign-bit flip)")

# ==== 14 short-circuit / ternary ====
C("logic_shortcircuit", "logic", "param",
  param_prog('a=rd(); b=rd(); g=0; r1=f(a)&&f(b); r2=f(a)||f(b);'
             ' printf("%d %d %d\\n", r1, r2, g);',
             decls="int a;int b;int r1;int r2;",
             prelude="int g;\nint f(int x){ g=g+1; return x; }\n"),
  points=pair_domain(128, seed=23),
  note="call-count side effect pins the evaluation ORDER (short-circuit), "
       "not just the truth value")
C("ternary", "logic", "param",
  param_prog('a=rd(); b=rd(); printf("%d\\n", a>b ? a-b : b-a ? 0-(b-a) : 7);',
             decls="int a;int b;"),
  points=pair_domain(128, seed=24),
  py=lambda p: [str(c32(p[0]-p[1]) if p[0] > p[1] else
                    (c32(-(p[1]-p[0])) if p[1]-p[0] != 0 else 7))],
  note="nested ?:")

# ==== 15 char promotion / truncation (FULL char domains) ====
C("char_promote_trunc", "promote", "sweep",
  sweep_prog(CHARNEST.replace(
      "{body}", 'printf("%d %d %d %d\\n", a+b, a-b, a*b, (char)(a*b));')),
  n_domain=65536,
  note="all 65536 signed-char pairs: promoted arithmetic + truncation to char")
C("char_trunc_domain", "promote", "sweep",
  sweep_prog("int i;i=-129;\nwhile(i<385){\n"
             ' printf("%d %d\\n", (char)i, (unsigned char)i);\n i=i+1;\n}'),
  n_domain=514,
  note="every int in -129..384 through (char)/(unsigned char) truncation")
C("char_signed_cmp", "promote", "sweep",
  sweep_prog("int i;i=-129;\nwhile(i<257){\n"
             " char c; c=(char)i;\n"
             ' printf("%d %d\\n", c<0, c==i);\n i=i+1;\n}'),
  n_domain=386,
  note="signed-char compare domain (gcc x86 char signed; c4 char likewise)")

# ==== 16 ++/-- ====
def _py_incdec(pt):
    v = pt[0]
    i = v
    a = i
    i = c32(i + 1)
    i = c32(i + 1)
    b = i
    c = i
    i = c32(i - 1)
    i = c32(i - 1)
    d = i
    return [f"{v} {a} {b} {c} {d} {i}"]


C("incdec_pre_post", "incdec", "param",
  param_prog('i=rd(); x0=i; a=i++; b=++i; c=i--; d=--i;'
             ' printf("%d %d %d %d %d %d\\n", x0, a, b, c, d, i);',
             decls="int i;int x0;int a;int b;int c;int d;"),
  points=[(v,) for v in value_domain()],
  py=_py_incdec,
  note="pre/post on both sides, value and effect distinguished")
C("incdec_lvalues", "incdec", "param",
  param_prog('i=rd(); arr[1]=i; p=arr+2;'
             ' a=arr[1]++; b=++arr[1]; c=(*p)--; d=--*p;'
             ' printf("%d %d %d %d %d %d\\n", a, b, c, d, arr[1], *p);',
             decls="int i;int a;int b;int c;int d;int arr[4];int *p;"),
  points=[(v,) for v in value_domain(16, seed=31)],
  note="++/-- on array-element and deref lvalues")

# ==== 17..18 compound assignment ====
_comp_body = (
    'x=rd(); y=rd(); k=rd();'
    ' x+=y; printf("%d ", x); x-=y; printf("%d ", x);'
    ' x*=y; printf("%d ", x);'
    ' if(y!=0){x/=y;} printf("%d ", x);'
    ' if(y!=0){x%=y;} printf("%d ", x);'
    ' x&=y; printf("%d ", x); x|=y; printf("%d ", x);'
    ' x^=y; printf("%d ", x);'
    ' if(k>=0&&k<32){x<<=k;} printf("%d ", x);'
    ' if(k>=0&&k<32){x>>=k;} printf("%d\\n", x);')


def _py_compound(p):
    x, y, k = p
    out = []
    x = c32(x + y)
    out.append(x)
    x = c32(x - y)
    out.append(x)
    x = c32(x * y)
    out.append(x)
    if y != 0:
        x = cdiv(x, y)
    out.append(x)
    if y != 0:
        x = cmod(x, y)
    out.append(x)
    x = c32(x & y)
    out.append(x)
    x = c32(x | y)
    out.append(x)
    x = c32(x ^ y)
    out.append(x)
    if 0 <= k < 32:
        x = c32(x << k)
    out.append(x)
    if 0 <= k < 32:
        x = c32(x) >> k
    out.append(x)
    return [" ".join(str(v) for v in out)]


C("compound_int", "compound", "param",
  param_prog(_comp_body, decls="int x;int y;int k;"),
  points=[(a, b, k) for (a, b) in pair_domain(96, seed=32) for k in (1, 3)
          if _compound_ok(a, b)],
  py=_py_compound,
  gap="points whose GUARDED /= or %= would receive (INT_MIN,-1) through the "
      "compound chain are filtered by the Python semantic model (UB / SIGFPE); "
      "compound <<= >>= with k outside 0..31 skipped in-program (UB)")
C("compound_lvalues", "compound", "param",
  param_prog('v=rd(); w=rd();'
             ' arr[1]=v; arr[2]=v; arr[2]+=w; p=arr+1; *p*=3; p[0]-=w;'
             ' printf("%d %d\\n", arr[2], *p);',
             decls="int v;int w;int arr[4];int *p;"),
  points=[(a, b) for (a, b) in pair_domain(48, seed=33)],
  note="compound assignment on a[i], *p and p[0] lvalues (struct-field "
       "compound covered by the corpus ca_on_field case; struct+array mix "
       "is an input-shape boundary — see BOUNDARY_WITNESSES)")

# ==== 19 comma ====
C("comma_operator", "expr", "param",
  param_prog('a=rd(); b=rd(); c=(a+b, a*b, a-b);'
             ' for(i=0,j=b; i<3; i++, j=j-1) c=c+j;'
             ' printf("%d %d\\n", c, j);',
             decls="int a;int b;int c;int i;int j;"),
  points=pair_domain(48, seed=34),
  note="comma in an expression and in for init/update")

# ==== control flow ====
C("if_else_chain", "control", "param",
  param_prog('v=rd();'
             ' if(v==0) r=1;'
             ' else if(v>0 && v<10) r=2;'
             ' else if(v>=10 && v<100) r=3;'
             ' else if(v<0 && v>-100) r=4;'
             ' else r=5;'
             ' printf("%d\\n", r);',
             decls="int v;int r;"),
  points=[(v,) for v in [-2147483648, -150, -100, -99, -1, 0, 1, 5, 9, 10,
                          11, 99, 100, 101, 2147483647, 42]])
C("while_loop", "control", "param",
  param_prog('n=rd(); i=0; s=0; q=0;'
             ' while(i<n){ s=s+i; i=i+1; }'
             ' i=0; while(i<n){ if(i%3==0){ i=i+1; continue; }'
             '  q=q+i; i=i+1; }'
             ' j=0; t=0; while(j<n){ k=0; while(k<j){ t=t+1; k=k+1; } j=j+1; }'
             ' printf("%d %d %d\\n", s, q, t);',
             decls="int n;int i;int j;int k;int s;int q;int t;"),
  points=[(n,) for n in [0, 1, 2, 3, 4, 5, 7, 8, 10, 16, 33]],
  note="trip counts 0/1/n + continue + nested while")
C("for_loop", "control", "param",
  param_prog('n=rd(); s=0;'
             ' for(i=0;i<n;i=i+1) s=s+i;'
             ' for(i=0,j=n;i<j;i++,j--) s=s+i-j;'
             ' for(i=0;i<n;) { s=s+1; i=i+1; }'
             ' for(i=0;i<n;i=i+1) { if(i%2==0) continue; s=s+10; }'
             ' for(;n>0;) { n=n-1; s=s+100; }'
             ' printf("%d\\n", s);',
             decls="int n;int i;int j;int s;"),
  points=[(n,) for n in [0, 1, 2, 3, 5, 8, 13]],
  note="multi-init/update comma, empty-update form, continue-with-update "
       "(the historical Class-4 bug), final while-form")
C("do_while", "control", "param",
  param_prog('n=rd(); i=0; s=0;'
             ' do { s=s+i; i=i+1; } while(i<n);'
             ' j=0; hits=0;'
             ' do { hits=hits+1; if(j==2) break; j=j+1; } while(j<n);'
             ' printf("%d %d %d\\n", s, hits, i);',
             decls="int n;int i;int j;int s;int hits;"),
  points=[(n,) for n in [0, 1, 2, 3, 5, 9]],
  note="n=0 executes the body ONCE (do-while semantics pin); break inside")
C("break_continue", "control", "param",
  param_prog('n=rd(); s=0;'
             ' i=0; while(1){ if(i>=n) break; if(i%2==0){ i=i+1; continue; }'
             '  s=s+i; i=i+1; }'
             ' for(i=0;i<n;i=i+1){ for(j=0;j<n;j=j+1){ if(j>i) break;'
             '  if((i+j)%3==0) continue; s=s+1; } }'
             ' printf("%d\\n", s);',
             decls="int n;int i;int j;int s;"),
  points=[(n,) for n in [0, 1, 2, 3, 4, 6, 9]],
  note="break/continue in while(1), nested for, inner-only break")
C("switch_full", "control", "param",
  param_prog('v=rd(); r=0;'
             ' switch(v){ case 0: r=r+1; case 1: r=r+10; break;'
             '  case 3: r=r+100; case 4: case 5: r=r+1000; break;'
             '  case 100: r=r+10000; break;'
             '  default: r=r+100000; }'
             ' switch((char)v){ case 65: r=r+7; break; case 66: r=r+8;'
             '  default: r=r+9; }'
             ' printf("%d\\n", r);',
             decls="int v;int r;"),
  points=[(v,) for v in [-3, -1, 0, 1, 2, 3, 4, 5, 6, 64, 65, 66, 99, 100,
                          101, 1000]],
  note="fallthrough, multi-case label, mid-list default, char-typed switch")
C("goto_full", "control", "param",
  param_prog('n=rd(); i=0; s=0;'
             ' back: if(i<n){ s=s+i; i=i+1; goto back; }'
             ' if(n>2) goto skip;'
             ' s=s+100;'
             ' skip:'
             ' j=0;'
             ' while(j<n){ k=0; while(k<n){ if(k==2) goto out; k=k+1; } j=j+1; }'
             ' out: s=s+k+j;'
             ' dead: goto fin; s=s+999;'
             ' fin: printf("%d\\n", s);',
             decls="int n;int i;int j;int k;int s;"),
  points=[(n,) for n in [0, 1, 2, 3, 5, 8]],
  note="backward goto loop, forward goto, goto out of nested loops, dead "
       "label + unreachable statement after goto")

# ==== functions ====
_fn_prelude = (
    "int add2(int a, int b){ return a+b; }\n"
    "int add6(int a, int b, int c, int d, int e, int f)"
    "{ return a+b+c+d+e+f; }\n"
    "int fact(int n){ if(n<=1) return 1; return n*fact(n-1); }\n"
    "int fib(int n){ if(n<2) return n; return fib(n-1)+fib(n-2); }\n"
    "int isev(int n); int iod(int n);\n"
    "int isev(int n){ if(n==0) return 1; return iod(n-1); }\n"
    "int iod(int n){ if(n==0) return 0; return isev(n-1); }\n"
    "int gcd(int a, int b){ if(b==0) return a; return gcd(b, a%b); }\n"
    "int early(int x){ if(x<0) return -1; if(x==0) return 0; return 1; }\n")
C("fn_call_args", "fn", "param",
  param_prog('a=rd(); b=rd();'
             ' printf("%d %d %d %d %d %d %d\\n",'
             ' add2(a,b), add6(a,b,a,b,a,b), fact(a&7), fib(a&9),'
             ' isev(a&15), gcd(a<0?0-a:a, b<0?0-b:b), early(a));',
             decls="int a;int b;", prelude=_fn_prelude),
  points=pair_domain(64, seed=41),
  note="2/6-arg calls, recursion (fact/fib), MUTUAL recursion (isev/iod), "
       "gcd, early returns; args side-effect-free (arg order is UB)")
C("recursion_deep", "fn", "param",
  param_prog('nf=rd(); nfa=rd(); nd=rd();'
             ' printf("%d %d %d\\n", fib(nf), fact(nfa), depth(nd));',
             decls="int nf;int nfa;int nd;",
             prelude=("int fib(int n){ if(n<2) return n;"
                      " return fib(n-1)+fib(n-2); }\n"
                      "int fact(int n){ if(n<=1) return 1;"
                      " return n*fact(n-1); }\n"
                      "int depth(int n){ if(n<=0) return 0;"
                      " return 1+depth(n-1); }\n")),
  points=[(nf, nfa, nd) for nf in (0, 1, 2, 5, 10, 16, 20)
          for nfa in (0, 1, 5, 12, 20) for nd in (0, 1, 64, 300)],
  note="frame-chain depth 300 pins JSR/ENT/ADJ/LEV; fact wraps mod 2^32 "
       "above 13 (de-facto wrap on both sides)")
C("fnptr_optin", "fnptr", "param",
  param_prog('sel=rd(); x=rd();'
             ' if(sel==0) fp=inc;'
             ' else if(sel==1) fp=dec;'
             ' else if(sel==2) fp=neg;'
             ' else fp=sq;'
             ' r=apply(fp, x);'
             ' r2=fp(r);'
             ' printf("%d %d\\n", r, r2);',
             decls="int sel;int x;int r;int r2;int (*fp)(int);",
             prelude=("int inc(int x){ return x+1; }\n"
                      "int dec(int x){ return x-1; }\n"
                      "int neg(int x){ return 0-x; }\n"
                      "int sq(int x){ return x*x; }\n"
                      "int apply(int (*f)(int), int x){ return f(x); }\n")),
  points=[(s, x) for s in [0, 1, 2, 3, 7, -1]
          for x in [0, 1, -1, 5, 100, -32768]],
  note="OPT-IN generic fnptr lowering (fnptr=True): local fnptr variable, "
       "assignment through an if/else chain, fnptr as call argument, "
       "indirect call; fnptr TABLES are an input-shape boundary (see "
       "BOUNDARY_WITNESSES)")
C("varargs_optin", "varargs", "param",
  param_prog('a=rd(); b=rd(); c=rd();'
             ' x=vsum(2,a,b); y=vsum(3,a,b,c); z=vsum(5,a,b,c,a,b);'
             ' printf("%d %d %d\\n", x, y, z);',
             decls="int a;int b;int c;int x;int y;int z;",
             prelude=("#include <stdarg.h>\n"
                      "int vsum(int k, ...){ va_list ap; int i; int s;"
                      " va_start(ap,k); s=0; i=0;"
                      " while(i<k){ s=s+va_arg(ap,int); i=i+1; }"
                      " va_end(ap); return s; }\n")),
  points=[(a, b, c) for a in (0, 1, -5, 1000) for b in (2, -7, 55)
          for c in (3, -9, 77)],
  note="OPT-IN user-varargs lowering (#958): va_list/va_start/va_arg/va_end, "
       "arg counts 2/3/5 assigned then printed; a varargs call NESTED IN "
       "printf args is an input-shape boundary (see BOUNDARY_WITNESSES)")

# ==== data / aggregates ====
C("globals_static_init", "storage", "sweep",
  sweep_prog(
      'g1=5; garr[0]=1; garr[1]=2; garr[2]=3; garr[3]=4;'
      ' g2d[0][0]=1; g2d[0][1]=2; g2d[1][0]=3; g2d[1][1]=4;'
      ' gs="hey"; gc=90+1; ginit=42;'
      ' t1=si(); t2=si();'
      ' printf("%d %d %d %d %d %d %c %s %d\\n", g1, g2, garr[3],'
      ' g2d[1][0]+g2d[0][1], gc, ginit, gs[0], gs, t1*10+t2);',
      prelude=("int g1; int g2; int garr[4]; int g2d[2][2]; char *gs;"
               " char gc; int ginit; int t1; int t2;\n"
               "int si(){ static int c; c=c+1; return c; }\n")),
  n_domain=1,
  note="uninitialized-global zeroing, per-cell global writes, 2d global, "
       "string global, char global, static-local init-once (two calls)")
C("globals_initializer_lists", "storage", "sweep",
  sweep_prog(
      ' printf("%d %d %d %s %d %s\\n", ga[0]+ga[3], gm[1][2], gscalar,'
      ' gcs, gcs[1], gstr);',
      prelude=("int ga[4] = {10, 20, 30, 40};\n"
               "int gm[2][3] = {{1,2,3},{4,5,6}};\n"
               "char gcs[4] = {97,98,99,0};\n"
               "int gscalar = 77;\n"
               "char *gstr = \"str!\";\n")),
  n_domain=1,
  note="deferred global initializer lists (the c4_static_init link step), "
       "2d init list, char-array init, scalar + string init")
C("local_arrays", "arrays", "param",
  param_prog('v=rd(); i=rd();'
             ' a[0]=v; a[1]=v*2; a[2]=v*3; a[3]=v*4;'
             ' cs[0]=(char)v; cs[1]=(char)(v>>8); cs[2]=0;'
             ' r=a[i&3]+cs[0];'
             ' printf("%d %d %s\\n", r, a[(i+1)&3], cs);',
             decls="int v;int i;int r;int a[4];char cs[4];"),
  points=[(v, i) for v in (0, 1, -1, 7, 100, 1000, 65537, INT_MIN, INT_MAX)
          for i in (0, 1, 2, 3, 5, -1)],
  note="local int/char arrays (transpiled to storage), masked index, "
       "char-array as printf %s")
C("multidim_arrays", "arrays", "param",
  param_prog('v=rd();'
             ' i=0; while(i<3){ j=0; while(j<4){ m[i][j]=v+i*4+j; j=j+1; }'
             ' i=i+1; }'
             ' c3[1][1][1]=v; c3[0][0][0]=v+1;'
             ' printf("%d %d %d %d\\n", m[2][3], m[0][0], c3[1][1][1],'
             ' m[1][3]-m[1][2]);',
             decls="int v;int i;int j;int m[3][4];int c3[2][2][2];"),
  points=[(v,) for v in (0, 1, -1, 5, 127, -1000, 65535, INT_MIN)],
  note="2d + 3d local arrays, row-major strides (the historical Class-1 bug)")
_struct_pts = [(a, b, c, d) for a in (0, 1, -1, 32768, -32768, INT_MAX, INT_MIN, 7)
               for b in (0, -1, 255, 65536, INT_MIN + 1, -1000)
               for c in (1, -32768, 100)
               for d in (2, 65535, INT_MIN)] \
             + [(117, -999, 4096, -2147483647)]
C("structs_full", "struct", "param",
  param_prog('arr[0].x=rd(); arr[0].y=rd(); arr[1].x=rd(); arr[1].y=rd();'
             ' sp=&arr[1];'
             ' printf("%d %d %d\\n", arr[0].x+arr[1].y, sp->x, sp->y);',
             decls="struct P arr[2];struct P *sp;",
             prelude="struct P { int x; int y; };\n"),
  points=_struct_pts,
  note="ONE struct type/value (supported shape): fields, array-of-struct, "
       "&struct-elem, -> access, field arithmetic over 4-tuple field "
       "domains (each point supplies all four field values); per-file "
       "struct contract via struct_engine.  Input-shape boundaries (verbatim "
       "witnesses): TWO struct values in one function; struct value + "
       "local-array mix; struct array/pointer + int LOCAL mix; sizeof(struct) "
       "in a large local context (covered by struct_sizeof_alone)")
C("struct_sizeof_alone", "struct", "sweep",
  sweep_prog(' printf("%d %d\\n", sizeof(struct P), sizeof(arr));',
             prelude="struct P { int x; int y; };\nstruct P arr[4];\n"),
  n_domain=1,
  note="sizeof(struct) + sizeof(global struct array) in the minimal "
       "supported context")
C("unions_full", "union", "param",
  param_prog('v=rd(); k=rd();'
             ' u.i=v;'
             ' r=u.c[k&3];'
             ' u2.i=v; u2.c[1]=(char)(v+1);'
             ' printf("%d %d %d %d\\n", r, u.c[0], u2.i, u2.c[1]);',
             decls="int v;int k;int r;union U u;union U u2;",
             prelude="union U { int i; char c[4]; };\n"),
  points=[(v, k) for v in (0, 1, -1, 0x41424344, 0x7FFFFFFF, INT_MIN, 255, 256)
          for k in (0, 1, 2, 3, 7)],
  note="ONE union type, TWO union values (supported): int/char[4] byte view "
       "(LITTLE-endian pinned on both gcc x86 and c4vm32u), union reuse; "
       "union-value + struct-value mixed in one function is an input-shape "
       "boundary (see BOUNDARY_WITNESSES)")
C("enums_full", "enum", "param",
  param_prog('v=rd(); e=v&3;'
             ' switch(e){ case 0: r=1; break; case 1: r=2; break;'
             '  case 10: r=30; break; case 11: r=41; break;'
             '  default: r=0; }'
             ' ea[0]=1; ea[1]=2; ea[10]=3; ea[11]=4;'
             ' printf("%d %d %d %d\\n", r, ea[10], 0+11, e);',
             decls="int v;int r;int e;int ea[12];",
             prelude="enum E { A, B, C=10, D };\nenum E g;\n"),
  points=[(v,) for v in (0, 1, 2, 3, 4, -1, 10, 11, 100)],
  note="implicit+explicit+gap enum values, enum-typed global decl, enum "
       "value arithmetic")
C("pointers_full", "ptr", "param",
  param_prog('v=rd(); w=rd();'
             ' x=v; p=&x;'
             ' pp=&p;'
             ' r=**pp;'
             ' p2=arr+2; *p2=w; p2=p2-1; *p2=v;'
             ' diff=p2-arr;'
             ' cp=(char*)arr; cp[0]=(char)v;'
             ' printf("%d %d %d %d %d\\n", r, *p2, diff, arr[2],'
             ' (int)cp[0]);',
             decls="int v;int w;int x;int r;int diff;int arr[4];"
                   "int *p;int **pp;int *p2;char *cp;"),
  points=pair_domain(48, seed=52),
  note="&x, *p, **pp, arr+k, *(p-1), pointer difference within one array, "
       "(char*) byte view; cross-object ptr diff is a documented decompiler "
       "gap (not tested)")
C("strings_literals", "strings", "sweep",
  sweep_prog(
      's="a\\tb\\nc\\\\d\\"e";'
      ' i=0; n=0;'
      ' while(s[i]!=0){ putchar(s[i]); i=i+1; n=n+1; }'
      ' putchar(10);'
      ' printf("%d %c %c %s\\n", n, s[0], s[4], "lit\\nend");',
      prelude="char *s; int i; int n;\n"),
  n_domain=1,
  note="escapes \\\" \\n \\t \\\\ in literals, NUL-terminated walk, putchar, "
       "printf %s %c, literal as argument")
C("heap_malloc", "heap", "param",
  param_prog('n=rd()&15; v=rd();'
             ' p=(int*)malloc((n+1)*4);'
             ' i=0; while(i<=n){ p[i]=v+i; i=i+1; }'
             ' s=0; i=0; while(i<=n){ s=s+p[i]; i=i+1; }'
             ' cp=(char*)malloc(8);'
             ' memset(cp, 65, 8);'
             ' q=(int*)malloc(n*4+4); q[0]=v; free(q);'
             ' free(p);'
             ' printf("%d %d %d\\n", s, cp[3], cp[7]);',
             decls="int n;int v;int i;int s;int *p;int *q;char *cp;"),
  points=[(n, v) for n in (0, 1, 2, 3, 7, 15, 100, -5)
          for v in (0, 1, -1, 999)],
  note="malloc/free/memset bump heap, per-index write/read domain, second "
       "allocation + free; negative n masked to a small size")

# ==== long long (softint64 two-word lowering) ====
def _py_ll(p):
    a, b = p
    M64 = (1 << 64) - 1

    def s64(v):
        v &= M64
        return v - (1 << 64) if v & (1 << 63) else v

    def d64(x, y):
        qq = abs(x) // abs(y)
        return s64(-qq if (x < 0) != (y < 0) else qq)

    def m64(x, y):
        return s64(x - d64(x, y) * y)

    la = s64(a * 1000003)
    lb = s64(b - 7)
    vals = [s64(la + lb), s64(la - lb), s64(la * 3), la >> 3, s64(la << 2),
            d64(la, lb) if lb != 0 else 0, m64(la, lb) if lb != 0 else 0]
    parts = []
    for v in vals:
        parts += [str(c32(v >> 32)), str(c32(v))]
    return [" ".join(parts)]


C("longlong_softint64", "longlong", "param",
  param_prog('a=rd(); b=rd();'
             ' la=(long long)a*1000003LL; lb=(long long)b-7LL;'
             ' v1=la+lb; v2=la-lb; v3=la*3LL; v4=la>>3; v5=la<<2;'
             ' v6=(lb!=0)?la/lb:0; v7=(lb!=0)?la%lb:0;'
             ' printf("%d %d %d %d %d %d %d %d %d %d %d %d %d %d\\n",'
             ' (int)(v1>>32),(int)v1,(int)(v2>>32),(int)v2,'
             ' (int)(v3>>32),(int)v3,(int)(v4>>32),(int)v4,'
             ' (int)(v5>>32),(int)v5,(int)(v6>>32),(int)v6,'
             ' (int)(v7>>32),(int)v7);',
             decls="int a;int b;long long la;long long lb;long long v1;"
                   "long long v2;long long v3;long long v4;long long v5;"
                   "long long v6;long long v7;"),
  points=[(a, b) for a in (0, 1, -1, 12345, -99999, 2147483647, INT_MIN)
          for b in (1, -3, 7, 0, 1000)],
  py=_py_ll,
  gap="div/mod by zero guarded in-program; values printed as 32-bit halves "
      "(VM printf is 32-bit).  KNOWN DIVERGENT (see BOUNDARY_WITNESSES: the "
      "guarded ternary with long-long arms corrupts later (x>>32) lowering)")

# ==== preprocessor ====
C("preproc_macros", "preproc", "param",
  param_prog('a=rd(); b=rd(); xy=a*3;'
             ' printf("%d %d %d %d %d\\n", SUM(a,b), SQ(a), CAT(x, y),'
             ' MAX(a,b), 4);',
             decls="int a;int b;int xy;",
             prelude=("#define SUM(a,b) ((a)+(b))\n"
                      "#define SQ(x) ((x)*(x))\n"
                      "#define CAT(a,b) a##b\n"
                      "#define MAX(a,b) ((a)>(b)?(a):(b))\n")),
  points=pair_domain(48, seed=61),
  note="function-like macros, ## token paste onto a global (xy), macro "
       "condition; #include lines dropped by the cpp pass")
C("casts_sizeof", "cast", "param",
  param_prog('v=rd();'
             ' c=(char)v; uc=(unsigned char)v; ui=(unsigned)v;'
             ' ll=(long long)v*4294967296LL;'
             ' printf("%d %d %u %d %d %d %d\\n",'
             ' c, uc, ui, (int)uc, (int)ll, sizeof(int), sizeof(char));',
             decls="int v;char c;unsigned char uc;unsigned ui;long long ll;"),
  points=[(v,) for v in value_domain(24, seed=71)],
  note="narrowing + unsigned casts, int->long long widening (2^32 scale), "
       "sizeof(int)/sizeof(char); sizeof(struct) in a large local context "
       "is an input-shape boundary (struct_sizeof_alone covers the "
       "supported shape)")

# ==== printf format surface (the observable channel) ====
C("io_printf_formats", "io", "param",
  param_prog('a=rd();'
             ' printf("%d|%x|%X|%u|%c|%s|%%|%05d|%-5d|\\n", a, a, a,'
             ' (unsigned)a, (char)(a&127), "s", a, a);',
             decls="int a;"),
  points=[(v,) for v in (0, 1, -1, 10, 255, 4096, 65535, -65536, INT_MAX,
                         INT_MIN)],
  note="the observable channel's format surface: %d %x %X %u %c %s %% "
       "width/flag forms (VM _printf vs glibc)")


# --------------------------------------------------------------------------- #
# input-shape boundaries found while shaping this battery (VERBATIM witnesses;
# the transpiler was NOT modified — analysis-only)
# --------------------------------------------------------------------------- #
BOUNDARY_WITNESSES = [
    {"boundary": "two struct-typed VALUES in one function (any types, "
                 "incl. same type / typedef form)",
     "witness_src": "struct P { int x; int y; };\n"
                    "int main(){ struct P a; struct P b; a.x=1; b.y=2;"
                    " return a.x+b.y; }",
     "error": "SyntaxError: Undefined: struct at line 10 (c4 compile of the "
              "transpiled output — the struct is not lowered away)"},
    {"boundary": "struct ARRAY + struct POINTER + an int LOCAL in one "
                 "function (without the int local the shape compiles)",
     "witness_src": "struct P { int x; int y; };\n"
                    "int rd(){return 1;}\n"
                    "int main(){int r;struct P arr[2];struct P *sp;"
                    " arr[0].x=rd(); arr[1].y=rd(); sp=&arr[1]; r=sp->y;"
                    " return r;}",
     "error": "SyntaxError: Undefined: struct at line 19"},
    {"boundary": "struct VALUE + local ARRAY in one function",
     "witness_src": "struct S2 { int f; int g; };\n"
                    "int main(){int v;int arr[4];struct S2 s; v=3;"
                    " arr[2]=v; s.f=v; return arr[2]+s.f;}",
     "error": "SyntaxError: Undefined: struct at line 13"},
    {"boundary": "union VALUE + struct VALUE mixed in one function",
     "witness_src": "union U { int i; char c[4]; };\n"
                    "struct S { int tag; union { int j; char d; } val; };\n"
                    "int main(){ union U u; struct S s; u.i=5; s.val.j=7;"
                    " return u.i+s.val.j; }",
     "error": "SyntaxError: Undefined: struct at line 20"},
    {"boundary": "fnptr TABLE (array of function pointers), local or global, "
                 "typed or untyped",
     "witness_src": "int inc(int x){ return x+1; }\n"
                    "int main(){ int (*tbl[1])(int); tbl[0]=inc;"
                    " return tbl[0](4); }",
     "error": "SyntaxError: Expected 56, got 50 at line 13 (the exact "
              "corpus fp_table shape also fails)"},
    {"boundary": "varargs call NESTED INSIDE printf's argument list",
     "witness_src": "#include <stdarg.h>\n"
                    "int vsum(int k, ...){ va_list ap; int i; int s;"
                    " va_start(ap,k); s=0; i=0;"
                    " while(i<k){ s=s+va_arg(ap,int); i=i+1; }"
                    " va_end(ap); return s; }\n"
                    "int main(){ printf(\"%d\\n\", vsum(3,1,2,3));"
                    " return 0; }",
     "error": "SyntaxError: Unexpected token: 56 at line 28 (assigning the "
              "result to a variable first WORKS — that is the battery shape)"},
    {"boundary": "BEHAVIORAL: guarded ternary with long-long arms corrupts "
                 "the lowering of LATER (x>>32) expressions in the same "
                 "function (softint64)",
     "witness_src": "int main(){int a;int b;long long la;long long lb;"
                    "long long v1;long long v2;long long v6;"
                    "a=0; b=1;"
                    "la=(long long)a*1000003LL; lb=(long long)b-7LL;"
                    "v1=la+lb; v2=la-lb;"
                    "v6=(lb!=0)?la+lb:0;"
                    "printf(\"%d %d %d %d\\n\", (int)(v1>>32),(int)v1,"
                    "(int)(v2>>32),(int)v2); return 0;}",
     "error": "gcc -m32: '-1 -6 0 6'  vs  transpiled-on-c4vm32u: "
              "'-6 -6 6 6'  (the high word prints as the LOW word; without "
              "the ternary statement the shift is correct — bisected in the "
              "W-T probe; MINIMAL: v6=(lb!=0)?la+lb:0 is sufficient, "
              "v6=la+lb alone is fine)"},
]


# --------------------------------------------------------------------------- #
# runners
# --------------------------------------------------------------------------- #
def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def tv_construct(c: Construct) -> dict:
    """Translation validation of one construct vs gcc (+ py oracle)."""
    row = {"name": c.name, "family": c.family, "mode": c.mode,
           "n_points": len(c.points) or c.n_domain, "note": c.note,
           "gap": c.gap, "tv": {}, "roundtrip": None}
    t0 = time.time()
    try:
        unit = compile_unit(c.src)
    except Exception as e:
        row["tv"] = {"gcc_oracle": "TRANSPILE_COMPILE_ERROR",
                     "detail": f"{type(e).__name__}: {str(e)[:300]}",
                     "src": c.src}
        return row
    stdin_all = c.stdin_for(c.points) if c.mode == "param" else b""
    gexit, gout, gerr = gcc_oracle(c.src, stdin_all)
    if gexit is None:
        row["tv"] = {"gcc_oracle": "GCC_FAIL", "detail": gerr[:300],
                     "src": c.src}
        return row
    vm_out = bytearray()
    vm_exit = None
    vm_err = ""
    if c.mode == "param":
        for ch in chunks(c.points, BATCH):
            halted, ex, out, err = run_vm(unit, c.stdin_for(ch))
            vm_out += out
            vm_exit = ex
            if not halted:
                vm_err = err
                break
    else:
        halted, vm_exit, out, vm_err = run_vm(unit, b"")
        vm_out += out
        if not halted and not vm_err:
            vm_err = "no-halt"
    if vm_err:
        row["tv"] = {"gcc_oracle": "VM_ERROR", "detail": vm_err,
                     "gcc_out_head": gout[:200].decode("latin-1"),
                     "src": c.src}
        return row
    ok = (bytes(vm_out) == gout and (vm_exit & 0xFF) == (gexit & 0xFF))
    detail = ""
    if not ok:
        gl = gout.decode("latin-1").splitlines()
        vl = bytes(vm_out).decode("latin-1").splitlines()
        idx = next((i for i, (x, y) in enumerate(zip(gl, vl)) if x != y),
                   min(len(gl), len(vl)))
        pt = None
        if c.mode == "param" and c.points:
            per = _LINES_PER_PT.get(c.name, 1)
            pt = c.points[min(idx // per, len(c.points) - 1)]
        detail = {"first_divergent_line": idx,
                  "gcc": gl[idx] if idx < len(gl) else "<eof>",
                  "vm": vl[idx] if idx < len(vl) else "<eof>",
                  "point": pt,
                  "gcc_nlines": len(gl), "vm_nlines": len(vl),
                  "exit_gcc": gexit, "exit_vm": vm_exit,
                  "src": c.src, "transpiled_head": unit.tsrc[:1500]}
    row["tv"] = {"gcc_oracle": "PASS" if ok else "MISMATCH", "detail": detail,
                 "elapsed_s": round(time.time() - t0, 1)}
    if c.py is not None and c.mode == "param" and ok:
        py_lines = []
        try:
            for p in c.points:
                py_lines += c.py(p)
        except Exception as e:
            row["tv"]["py_oracle"] = "PY_ORACLE_BUG"
            row["tv"]["py_oracle_detail"] = f"{type(e).__name__}: {str(e)[:160]}"
            py_lines = None
        if py_lines is not None:
            py_txt = ("\n".join(py_lines) + "\n").encode()
            row["tv"]["py_oracle"] = "PASS" if py_txt == gout else "DISAGREE_WITH_GCC"
            if py_txt != gout:
                gl = gout.decode().splitlines()
                pl = py_txt.decode().splitlines()
                idx = next((i for i, (x, y) in enumerate(zip(gl, pl)) if x != y),
                           min(len(gl), len(pl)))
                row["tv"]["py_oracle_detail"] = {
                    "line": idx, "gcc": gl[idx] if idx < len(gl) else "<eof>",
                    "py": pl[idx] if idx < len(pl) else "<eof>"}
    elif c.py is None:
        row["tv"]["py_oracle"] = "SKIP(no-py-oracle)"
    else:
        row["tv"]["py_oracle"] = "SKIP(not-run)"
    del unit
    gc.collect()
    return row


# printed lines per point (for divergence -> point attribution)
_LINES_PER_PT: Dict[str, int] = {}


def _count_lines_per_point():
    for c in CONSTRUCTS:
        if c.mode != "param" or not c.py or not c.points:
            continue
        try:
            _LINES_PER_PT[c.name] = len(c.py(c.points[0]))
        except Exception:
            pass


def _decompile_error_context(src_dec: str, err: str) -> str:
    """Extract decompiled-source lines around the reported 'at line N'."""
    import re as _re
    m = _re.search(r"at line (\d+)", err)
    if not m:
        return ""
    n = int(m.group(1))
    lines = src_dec.splitlines()
    lo, hi = max(0, n - 3), min(len(lines), n + 1)
    return "\n".join(f"{i+1}: {lines[i]}" for i in range(lo, hi))[:600]


def roundtrip_construct(c: Construct, row: dict) -> dict:
    """bytecode -> decompiler -> recompile -> reference VM == original VM."""
    rt = {"stage": "", "n_batches": 0, "byte_identity": None,
          "unrecovered": None, "detail": ""}
    try:
        unit = compile_unit(c.src)
    except Exception as e:
        rt["stage"] = "compile_error"
        rt["detail"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["roundtrip"] = rt
        return rt
    ops = [int(w) & 0xFF for w in unit.bc]
    imms = [int(w) >> 8 for w in unit.bc]
    try:
        dec = C4Decompiler(ops, imms, data_bytes=unit.data, main_argc=0)
        src_dec = dec.decompile()
    except Exception as e:
        rt["stage"] = "decompile_error"
        rt["detail"] = f"{type(e).__name__}: {str(e)[:200]}"
        row["roundtrip"] = rt
        return rt
    rt["unrecovered"] = src_dec.count("@@@")
    try:
        bc2, data2 = C32.compile_c(src_dec, link_stdlib=True)
    except Exception as e:
        rt["stage"] = "recompile_error"
        rt["detail"] = (f"{type(e).__name__}: {str(e)[:200]}\n"
                        "decompiled context:\n"
                        + _decompile_error_context(src_dec, str(e)))
        row["roundtrip"] = rt
        return rt
    n = max(len(unit.bc), len(bc2))
    same = sum(1 for a, b in zip(unit.bc, bc2) if a == b)
    rt["byte_identity"] = round(same / n, 4) if n else 1.0
    code2 = H._decode(bc2)
    unit2 = Unit(code=code2, data=bytes(data2), argc_at=H._compute_argc(code2),
                 bc=list(bc2))
    ok = True
    first = None
    if c.mode == "param":
        for ch in chunks(c.points, BATCH):
            sin = c.stdin_for(ch)
            h1, e1, o1, _ = run_vm(unit, sin)
            h2, e2, o2, d2 = run_vm(unit2, sin)
            rt["n_batches"] += 1
            if not h2:
                ok = False
                first = {"vm_detail": d2, "point": ch[0] if ch else None}
                break
            if o1 != o2 or (e1 & 0xFF) != (e2 & 0xFF):
                ok = False
                l1 = o1.decode("latin-1").splitlines()
                l2 = o2.decode("latin-1").splitlines()
                idx = next((i for i, (x, y) in enumerate(zip(l1, l2))
                            if x != y), min(len(l1), len(l2)))
                first = {"orig": l1[idx] if idx < len(l1) else "<eof>",
                         "recomp": l2[idx] if idx < len(l2) else "<eof>",
                         "line": idx, "point": ch[0] if ch else None}
                break
    else:
        h1, e1, o1, _ = run_vm(unit, b"")
        h2, e2, o2, d2 = run_vm(unit2, b"")
        rt["n_batches"] = 1
        if not h2 or o1 != o2 or (e1 & 0xFF) != (e2 & 0xFF):
            ok = False
            l1 = o1.decode("latin-1").splitlines()
            l2 = (o2.decode("latin-1") if h2 else []).splitlines()
            idx = next((i for i, (x, y) in enumerate(zip(l1, l2)) if x != y),
                       min(len(l1), len(l2)))
            first = {"orig": l1[idx] if idx < len(l1) else "<eof>",
                     "recomp": l2[idx] if idx < len(l2) else ("<no-halt " + d2 + ">" if not h2 else "<eof>"),
                     "line": idx, "orig_nlines": len(l1),
                     "recomp_nlines": len(l2)}
    rt["stage"] = "PASS" if ok else "MISMATCH"
    rt["detail"] = first or ""
    row["roundtrip"] = rt
    del unit, unit2
    gc.collect()
    return rt


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--constructs", default=None,
                    help="comma-separated construct names (default all)")
    ap.add_argument("--quick", action="store_true",
                    help="thin every param domain to <=16 points (smoke)")
    ap.add_argument("--no-roundtrip", action="store_true")
    ap.add_argument("--json",
                    default=os.path.join(RESULTS_DIR, "transpile_tv.json"))
    args = ap.parse_args()

    _count_lines_per_point()
    sel = CONSTRUCTS
    if args.constructs:
        want = set(args.constructs.split(","))
        sel = [c for c in CONSTRUCTS if c.name in want]
        missing = want - {c.name for c in sel}
        if missing:
            print(f"unknown constructs: {sorted(missing)}", file=sys.stderr)
            return 2
    if args.quick:
        thin = []
        for c in sel:
            if c.mode == "param" and len(c.points) > 16:
                thin.append(Construct(c.name, c.family, c.mode, c.src,
                                      c.points[:16], 16, c.py, c.note, c.gap))
            else:
                thin.append(c)
        sel = thin

    gcc_ver = subprocess.run(["gcc", "--version"], capture_output=True,
                             text=True).stdout.splitlines()[0]
    try:
        rel_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                    capture_output=True,
                                    text=True).stdout.strip()
    except Exception:
        rel_commit = "unknown"
    meta = {
        "wave": "W-T per-construct translation validation (C90 -> C4)",
        "date": time.strftime("%Y-%m-%d"),
        "machine": "compiler32 (WORD=4) + c4vm32u (STRIDE=4), native32",
        "transpiler_flags": "preprocess=True, native32=True, fnptr=True",
        "transpiler_path": os.environ["C4_DOOM_IDPORT"],
        "transpiler_branch_note": "c4_doom branch ctorture-to-100 (79748c9), "
                                  "the state that produced C90_FINAL 281/281 "
                                  "in-subset and the c-torture 816/1100 "
                                  "master",
        "c4_release_commit": rel_commit,
        "gcc": gcc_ver,
        "batch_points_per_vm": BATCH,
        "python": sys.version.split()[0],
        "scope_statement": (
            "TRANSLATION VALIDATION of generated in-family programs, NOT a "
            "verified compiler; per-construct domain coverage stated per "
            "row; UB corners (div0, INT_MIN/-1, shift>=32) excluded by "
            "domain, never by weakening the oracle"),
    }
    results = []
    t00 = time.time()
    for i, c in enumerate(sel):
        print(f"[{i+1}/{len(sel)}] {c.name} ({c.family}, {c.mode}, "
              f"N={len(c.points) or c.n_domain}) ...", flush=True)
        row = tv_construct(c)
        if not args.no_roundtrip and row["tv"].get("gcc_oracle") not in \
                ("GCC_FAIL", "TRANSPILE_COMPILE_ERROR", "VM_ERROR"):
            roundtrip_construct(c, row)
        results.append(row)
        print(f"    tv={row['tv'].get('gcc_oracle')}  "
              f"py={row['tv'].get('py_oracle','-')}  "
              f"roundtrip={(row.get('roundtrip') or {}).get('stage','-')}",
              flush=True)

    tv_pass = sum(1 for r in results if r["tv"].get("gcc_oracle") == "PASS")
    rt_done = [r for r in results if r.get("roundtrip")]
    rt_pass = sum(1 for r in rt_done if r["roundtrip"].get("stage") == "PASS")
    summary = {
        "n_constructs": len(results),
        "tv_pass": tv_pass,
        "tv_fail": len(results) - tv_pass,
        "roundtrip_attempted": len(rt_done),
        "roundtrip_pass": rt_pass,
        "roundtrip_fail": len(rt_done) - rt_pass,
        "py_oracle_pass": sum(1 for r in results
                              if r["tv"].get("py_oracle") == "PASS"),
        "py_oracle_skip": sum(1 for r in results
                              if str(r["tv"].get("py_oracle", "")).startswith("SKIP")),
        "total_domain_points": sum(r["n_points"] for r in results),
        "input_shape_boundaries": len(BOUNDARY_WITNESSES),
        "wall_s": round(time.time() - t00, 1),
        "peak_rss_gb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2),
    }
    out = {"meta": meta, "summary": summary,
           "boundary_witnesses": BOUNDARY_WITNESSES,
           "constructs": results}
    with open(args.json, "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print(f"{'construct':26s} {'mode':6s} {'N':>7s} {'gcc-TV':>8s} "
          f"{'py-oracle':>16s} {'roundtrip':>10s} {'byte-id':>8s}")
    print("-" * 104)
    for r in results:
        rt = r.get("roundtrip") or {}
        bid = rt.get("byte_identity")
        print(f"{r['name']:26s} {r['mode']:6s} {r['n_points']:>7d} "
              f"{r['tv'].get('gcc_oracle','-'):>8s} "
              f"{str(r['tv'].get('py_oracle','-'))[:16]:>16s} "
              f"{rt.get('stage','-'):>10s} "
              f"{('%0.3f' % bid) if bid is not None else '-':>8s}")
    print("=" * 104)
    print(json.dumps(summary, indent=1))
    print(f"\nresults -> {args.json}")
    return 0 if summary["tv_fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
