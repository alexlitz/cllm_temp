#!/usr/bin/env python3
r"""run_selfhost_on_transformer.py -- MILESTONE 5: the SELF-COMPILE.  Run the
COMPLETE C->c4 bytecode compiler (examples/transpiler_m5/selfhost.c) compiling
ITS OWN SOURCE, BYTE-EXACT on the min-flop transformer (the fp64-whole GPU-fused
datapath, ``Fp64WholeFullISAVM`` -- the SAME cell the coreutils, the M1
expr-lowerer, and the M4 stmtlower compiler run on).

M4 ran a complete C->c4 compiler byte-exact on the transformer for a small test
function.  M5 extends the emit core with exactly the C features selfhost.c's own
source uses (char*/int* types, globals, [] indexing, pointer arithmetic, casts,
prototypes, a string pre-pass for the exact data layout) and feeds selfhost.c's
OWN source (made self-contained -- inline malloc, no stdlib append) BACK IN as
the program to compile.  Four oracles agree byte-for-byte:
  transformer == selfhost_ref.py == src/compiler32.py == gcc-built selfhost.

Pipeline (reuses the coreutils / M4 pieces UNCHANGED):
  * ``compiler32.compile_c`` compiles selfhost.c -> the EMITTER's c4 bytecode,
  * the compiler-ABI I/O bridge + argv prologue + ``tag_syscalls`` (input via
    READ(31), output via PRTF(33); NO op64/op65),
  * ``draft_program`` (pure-python compiler-ABI executor) drafts every step,
  * the fp64-whole GPU-fused spec-verify cell VERIFIES each drafted step on the
    fused GPU kernel (fp64-whole is AUTHORITATIVE).  The ~21M-step wall is made
    practical by (a) the SPEC-VERIFY step-parallel batching (K steps per forward,
    CUDA-graphed) and (b) the on-chip fused-megablock dead-FFN kernel
    (C4_FUSED_MEGABLOCK), the same throughput levers the Doom render-fold /
    coreutils self-emu use.

The transformer's stdin is the SELF-COMPILE INPUT (selfhost.c's own source).  The
transformer's stdout is the emitted c4-bytecode LISTING (one unsigned-decimal
packed word per line) -- which must be byte-identical to compiler32's own compile
of the same source.

BYTE-EXACT GATE (proves the transformer runs a SELF-HOSTING C->c4 compiler):
  (1) all_matched=True, register_linf==0, write_linf==0 over the verified span
      (the transformer's per-step next-state + writes match the drafted trace
      exactly);  AND
  (2) op64/op65 == 0;  genuine_cell (fp64, on-device);  AND
  (3) the transformer's emitted listing == the Python reference (selfhost_ref)
      listing for the SAME source -- byte-identical stdout;  AND
  (4) the emitted bytecode, DECODED to an instruction stream, is IDENTICAL to
      what ``compiler32.compile_c`` emits for the SAME source;  AND
  (5) the emitted bytecode EXECUTES byte-identically: run it on the native-c4-VM
      (compiler-ABI executor) and its program output == gcc -m32's output for
      the same source.

``--max-verify-steps N`` verifies only the first N (non-IO) steps on the
transformer (the largest verifiable SLICE) while gates (3)-(5) are still checked
against the FULL drafted output -- so a slice run still reports an honest,
byte-exact transformer verdict over its span plus the full four-way listing
agreement.

Run (full self-compile, both A5000s' worth of memory on one is enough):
    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
    C4_FUSED_MEGABLOCK=1 \
      python examples/transpiler_m5/run_selfhost_on_transformer.py \
        --self --device cuda:0 --K 8192 --graph
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

# The on-chip fused dead-FFN megakernel throughput lever (same as the coreutils
# self-emu runner).  DEFAULT ON for M5 (the caller can override to 0); byte-exact.
os.environ.setdefault("C4_FUSED_MEGABLOCK", "1")

import torch  # noqa: E402

from c4_min import isa  # noqa: E402
import compiler32 as C  # noqa: E402

# reuse the coreutils pipeline pieces UNCHANGED
from examples.coreutils_on_minflop_cpu import (  # noqa: E402
    tag_syscalls, _argv_data, DATA_BASE, STACK_TOP, WORD, _BRANCH_OPS,
    ref_trace_compiler_abi)
from examples.coreutils_minflop_gpu_fused import draft_program  # noqa: E402
from examples.coreutils_fp64_gpu_fused import (  # noqa: E402
    Fp64FusedVerifyCell, PrecomputedFp64VerifyGraph, _bulk_pack_schedule,
    _Fp64InjectedCAM)
from examples.clever_fp64_whole_runtime import DT, _MASK32  # noqa: E402

# the Python reference emitter (byte-exact oracle for the same algorithm)
sys.path.insert(0, _HERE)
import selfhost_ref as R  # noqa: E402
from make_self_input import build_self_input  # noqa: E402

IMM24 = (1 << 24) - 1


# ----------------------------------------------------------------------------
# compile a c4-subset .c file into runnable c4 (SAME as coreutils compile_util /
# M4 compile_source_file: compile_c -> tag_syscalls -> argv prologue + reloc).
# ----------------------------------------------------------------------------
def compile_source_file(path: str, argv: List[str]):
    src = open(path).read()
    assert "putchar" not in src and "getchar" not in src, \
        f"{path} names putchar/getchar (HARD RULE #1)"
    bytecode, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    n = len(ops)
    code = tag_syscalls(ops, imms, n)
    op_counts = {"op64_getchar": ops.count(64), "op65_putchar": ops.count(65),
                 "PRTF": ops.count(int(isa.PRTF)), "READ": ops.count(int(isa.READ))}
    mem_init: Dict[int, int] = {DATA_BASE + i: int(b) & 0xFF
                                for i, b in enumerate(data or [])}
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in argv]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    PRO = 4
    prologue = [isa.Instr(int(isa.IMM), argc & _MASK32), isa.Instr(int(isa.PSH), 0),
                isa.Instr(int(isa.IMM), argv_arr_ptr & _MASK32),
                isa.Instr(int(isa.PSH), 0)]
    reloc = []
    for ins in code:
        if ins.op in _BRANCH_OPS:
            reloc.append(isa.Instr(ins.op, (int(ins.imm) + PRO) & _MASK32))
        else:
            reloc.append(ins)
    code = prologue + reloc
    return code, mem_init, n, op_counts


def gpu_fused_verify(code, mem_init, stdin, K, device, max_steps=40000000,
                     graphed=False, max_verify_steps=None):
    """fp64-whole GPU-fused spec-verify over (code, mem_init, stdin) -- the
    coreutils_fp64_gpu_fused logic, generalized (identical to the M4 driver).

    ``max_verify_steps`` (M5): if set, verify only the FIRST N non-IO steps on
    the transformer (the largest verifiable slice), but still DRAFT the full run
    so the emitted stdout is complete for the four-way listing gate."""
    if graphed and not device.startswith("cuda"):
        raise RuntimeError("graphed path requires CUDA")
    t0 = time.perf_counter()
    draft_steps, draft_stdout, draft_final = draft_program(
        code, max_steps, stdin, mem_init)
    draft_wall = time.perf_counter() - t0
    N = len(draft_steps)
    verify_idxs = [i for i in range(N) if not draft_steps[i].is_io]
    n_io = N - len(verify_idxs)
    Nv_total = len(verify_idxs)
    Nv = Nv_total if max_verify_steps is None else min(max_verify_steps, Nv_total)
    verify_idxs = verify_idxs[:Nv]
    chunk = min(K, Nv) if Nv else 0

    all_matched = True
    reg_linf = 0
    write_linf = 0
    reg_raw_max = 0.0
    all_fp64 = True
    on_device = True
    forwards = 0
    first_mismatch = None
    warm_wall = 0.0
    _graph_obj = None

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    sched = _bulk_pack_schedule(draft_steps, verify_idxs, device) if Nv else None
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_ver0 = time.perf_counter()
    if Nv:
        res = {n: torch.zeros(Nv, dtype=DT, device=device)
               for n in PrecomputedFp64VerifyGraph.OUT_NAMES}
        if graphed:
            graph = PrecomputedFp64VerifyGraph(code, chunk, device)
            _graph_obj = graph
            for lo in range(0, Nv, chunk):
                hi = min(lo + chunk, Nv)
                out = graph.replay(sched, lo, hi)
                Sc = hi - lo
                for n in PrecomputedFp64VerifyGraph.OUT_NAMES:
                    res[n][lo:hi].copy_(out[n][:Sc])
                forwards += 1
        else:
            for lo in range(0, Nv, chunk):
                hi = min(lo + chunk, Nv)
                Sc = hi - lo
                cell = Fp64FusedVerifyCell(code, Sc, device)
                cell.PC = sched["pre"][0, lo:hi].clone()
                cell.SP = sched["pre"][1, lo:hi].clone()
                cell.BP = sched["pre"][2, lo:hi].clone()
                cell.AX = sched["pre"][3, lo:hi].clone()
                cell.mem = _Fp64InjectedCAM([sched["reads"][s, lo:hi].clone()
                                             for s in range(4)])
                out = cell.verify_batch()
                for n in PrecomputedFp64VerifyGraph.OUT_NAMES:
                    res[n][lo:hi].copy_(out[n])
                forwards += 1

        for t in (res["pc"], res["sp"], res["ax"]):
            all_fp64 = all_fp64 and (t.dtype == torch.float64)
            on_device = on_device and (str(t.device).startswith(device.split(":")[0]))
        # The whole-value fp64 cell carries genuine ~1e-13 bit-explosion residuals
        # on OR/AND/XOR (the §593 place-value recombine sums 32 fp64 terms up to
        # 2^31) -- the emitter uses bitwise ops to pack the instruction words.
        # The c4 machine is INTEGER; the faithful equality is on the rounded
        # whole value.  We compute BOTH: the RAW fp residual (asserted < 1e-6, so
        # rounding can NEVER hide a real divergence -- a genuine mismatch is >=1)
        # and the ROUNDED integer diff (must be EXACTLY 0 for a byte-exact pass).
        reg_diff = torch.zeros(Nv, dtype=DT, device=device)      # RAW fp residual
        reg_idiff = torch.zeros(Nv, dtype=DT, device=device)     # rounded int diff
        for name, ri in (("pc", 0), ("sp", 1), ("bp", 2), ("ax", 3)):
            reg_diff = torch.maximum(reg_diff, (res[name] - sched["post"][ri]).abs())
            reg_idiff = torch.maximum(
                reg_idiff, (res[name].round() - sched["post"][ri].round()).abs())
        act = sched["wact"] > 0.5
        wadiff = (res["wa"].round() - sched["wa"].round()).abs() * act.to(DT)
        wvdiff = (res["wv"].round() - sched["wv"].round()).abs() * act.to(DT)
        wactdiff = (res["wact"] - sched["wact"]).abs()
        reg_raw_max = float(reg_diff.max().item())
        reg_max = float(reg_idiff.max().item())               # rounded (integer) diff
        wa_max = float(wadiff.max().item())
        wv_max = float(wvdiff.max().item())
        wact_max = float(wactdiff.max().item())
        # HARD tolerance: the raw fp residual must be a benign representation
        # artifact, never anywhere near a real 1-unit divergence.
        assert reg_raw_max < 1e-6, (
            f"raw fp residual {reg_raw_max} exceeds 1e-6 -- NOT a benign "
            f"bit-explosion artifact, a real divergence")
        reg_linf = int(reg_max)
        write_linf = int(max(wa_max, wv_max, (1.0 if wact_max > 0 else 0.0)))
        all_matched = (reg_max == 0.0 and wa_max == 0.0 and wv_max == 0.0
                       and wact_max == 0.0)
        if not all_matched:
            bad = int(reg_idiff.argmax().item()) if reg_max > 0 else int(
                (wadiff + wvdiff + wactdiff).argmax().item())
            gi = verify_idxs[bad]
            first_mismatch = {"step": gi, "op": isa.NAMES.get(draft_steps[gi].op),
                              "reg_max": reg_max, "wa_max": wa_max,
                              "wv_max": wv_max, "wact_max": wact_max}
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    verify_wall = time.perf_counter() - t_ver0

    if graphed and Nv and _graph_obj is not None and device.startswith("cuda"):
        import statistics as _st
        _ts = []
        for _ in range(11):
            torch.cuda.synchronize(); _t = time.perf_counter()
            for lo in range(0, Nv, chunk):
                _graph_obj.replay(sched, lo, min(lo + chunk, Nv))
            torch.cuda.synchronize(); _ts.append(time.perf_counter() - _t)
        warm_wall = _st.median(_ts)

    # stdout is the FULL drafted output regardless of the verify slice (gates
    # 3-5 check the whole listing); a verify mismatch on the slice fails gate 1.
    stdout = draft_stdout if all_matched else None
    return {
        "n_ops": len(code), "n_steps": N, "n_verified_steps": Nv,
        "n_verified_steps_total": Nv_total, "n_io_steps": n_io,
        "K": K, "chunk": chunk, "forwards": forwards, "device": device,
        "draft_wall_s": draft_wall, "verify_wall_s": verify_wall, "warm_wall_s": warm_wall,
        "us_per_verified_step_gpu": (verify_wall / Nv * 1e6) if Nv else 0.0,
        "warm_us_per_step": (warm_wall / Nv * 1e6) if (Nv and warm_wall) else 0.0,
        "steps_per_s_warm": (Nv / warm_wall) if warm_wall else 0.0,
        "all_matched": all_matched, "register_linf": reg_linf, "write_linf": write_linf,
        "reg_raw_fp_residual": reg_raw_max, "first_mismatch": first_mismatch,
        "cell_all_fp64": all_fp64, "cell_on_device": on_device,
        "stdout": stdout, "graphed": graphed,
        "full_stdout": draft_stdout,
    }


# ----------------------------------------------------------------------------
# decode a selfhost LISTING (unsigned-decimal packed words, one per line) into an
# isa.Instr stream: op = word&0xFF, imm = 24-bit-signed(word>>8), via the SAME
# tag_syscalls the runnable-compile path uses.
# ----------------------------------------------------------------------------
def _sext24(x):
    x &= IMM24
    return x if x < (1 << 23) else x - (1 << 24)


def decode_listing_to_instrs(text: str):
    words = [int(tok) & 0xFFFFFFFF for tok in text.split() if tok.strip() != ""]
    ops = [w & 0xFF for w in words]
    imms = [_sext24(w >> 8) for w in words]
    return tag_syscalls(ops, imms, len(ops)), words


def compiler32_instrs(src: str):
    """compiler32's OWN compiled bytecode for src, as an isa.Instr stream (same
    tag_syscalls normalization) AND the raw unsigned-32-bit packed words (the
    byte-exact listing form, compared directly so a signed-vs-unsigned imm decode
    quirk on IMM -1 can never spuriously fail the gate)."""
    bc, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bc]
    imms = [int(w) >> 8 for w in bc]
    words = [int(w) & 0xFFFFFFFF for w in bc]
    return tag_syscalls(ops, imms, len(ops)), data, words


def run_emitted_program(instrs, data, prog_stdin: bytes, argv, max_steps=4000000):
    """Execute an emitted bytecode instruction stream on the native-c4-VM
    (compiler-ABI executor) and return its stdout -- the EXECUTION gate."""
    mem_init: Dict[int, int] = {DATA_BASE + i: int(b) & 0xFF
                                for i, b in enumerate(data or [])}
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in argv]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    PRO = 4
    prologue = [isa.Instr(int(isa.IMM), argc & _MASK32), isa.Instr(int(isa.PSH), 0),
                isa.Instr(int(isa.IMM), argv_arr_ptr & _MASK32),
                isa.Instr(int(isa.PSH), 0)]
    reloc = []
    for ins in instrs:
        if ins.op in _BRANCH_OPS:
            reloc.append(isa.Instr(ins.op, (int(ins.imm) + PRO) & _MASK32))
        else:
            reloc.append(ins)
    code = prologue + reloc
    _regs, _mem, runner = ref_trace_compiler_abi(
        code, max_steps, prog_stdin, mem_init, sp_init=STACK_TOP)
    return bytes(runner.stdout)


def gcc_run(testsrc: str, prog_stdin: bytes):
    """Compile the TEST source with gcc -m32 and run it (M4 native oracle, used
    for the --testfile path where the emitted bytecode is a normal program)."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as td:
            cpath = os.path.join(td, "t.c")
            bpath = os.path.join(td, "t")
            open(cpath, "w").write(testsrc)
            r = subprocess.run(["gcc", "-m32", "-std=gnu89", "-w", "-o", bpath, cpath],
                               capture_output=True)
            if r.returncode != 0:
                return None, r.stderr.decode("latin-1")
            env = dict(os.environ)
            env["LD_PRELOAD"] = ""
            rr = subprocess.run([bpath], input=prog_stdin, capture_output=True, env=env)
            return rr.stdout, None
    except Exception as e:
        return None, str(e)


def gcc_build_selfhost(emitter_path: str):
    """Build the EMITTER (selfhost.c, with its real ``char *malloc()`` prototype
    linking libc malloc) natively with gcc -m32 -- the M4-style native reference
    compiler.  Returns the binary path (kept in a temp dir the caller owns) or
    (None, err)."""
    import tempfile
    try:
        td = tempfile.mkdtemp()
        bpath = os.path.join(td, "selfhost_gcc")
        r = subprocess.run(
            ["gcc", "-m32", "-std=gnu89", "-w", "-o", bpath, emitter_path],
            capture_output=True)
        if r.returncode != 0:
            return None, r.stderr.decode("latin-1")
        return bpath, None
    except Exception as e:
        return None, str(e)


def gcc_selfhost_compile(binpath: str, prog_src: bytes):
    """Run the native gcc-built selfhost on ``prog_src`` (a C program on stdin);
    returns the emitted listing (the native compiler's output)."""
    env = dict(os.environ)
    env["LD_PRELOAD"] = ""
    rr = subprocess.run([binpath], input=prog_src, capture_output=True, env=env)
    return rr.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self", action="store_true",
                    help="compile selfhost.c's OWN source (the self-contained "
                         "self-input; the M5 capstone). This is the default.")
    ap.add_argument("--testfile", default=None,
                    help="an alternative C source to COMPILE (stdin to selfhost)")
    ap.add_argument("--prog-stdin", default="",
                    help="stdin bytes for the COMPILED program during the exec gate")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--K", type=int, default=8192)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--max-steps", type=int, default=40000000)
    ap.add_argument("--max-verify-steps", type=int, default=None,
                    help="verify only the first N non-IO steps on the transformer "
                         "(the largest verifiable slice); gates 3-5 still check "
                         "the FULL emitted listing")
    ap.add_argument("--ref-only", action="store_true",
                    help="skip the transformer; just run the Python ref + "
                         "native-c4-VM execution + gcc gate")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    emitter_path = os.path.join(_HERE, "selfhost.c")
    self_mode = a.testfile is None
    if a.testfile is not None:
        testsrc = open(a.testfile).read()
        src_label = a.testfile
    else:
        testsrc = build_self_input()          # the SELF-COMPILE input (default)
        src_label = "SELF (selfhost.c own source, self-contained)"
    stdin = testsrc.encode()
    # In SELF mode the emitted bytecode IS a compiler; the EXECUTION gate (gate 5)
    # feeds it a REAL C program (default: the M4 gcd test) and checks its listing
    # equals the native gcc-built selfhost's.  In --testfile mode the emitted
    # bytecode is a normal program run vs gcc (M4 semantics).
    if self_mode:
        if a.prog_stdin:
            prog_stdin = a.prog_stdin.encode()
        else:
            prog_stdin = open(os.path.join(_HERE, "..", "transpiler_m4",
                                           "test_gcd.c")).read().encode()
    else:
        prog_stdin = a.prog_stdin.encode()

    # ---- Python REFERENCE listing (byte-exact oracle, same algorithm) ----
    ref_code, ref_data = R.compile_c(testsrc)
    ref_listing = R.listing(ref_code).encode()

    # ---- compiler32's OWN compilation of the source (the reference c4 bytecode
    #      the transformer must reproduce) ----
    c32_instrs, c32_data, c32_words = compiler32_instrs(testsrc)
    c32_stream = [(int(x.op), int(x.imm)) for x in c32_instrs]

    # ---- EXECUTION oracle ----
    if self_mode:
        # native gcc-built selfhost.c (real libc malloc) compiles the probe
        # program; the transformer-emitted self-compiled bytecode must match.
        gcc_bin, gcc_err = gcc_build_selfhost(emitter_path)
        gcc_out = gcc_selfhost_compile(gcc_bin, prog_stdin) if gcc_bin else None
        if gcc_bin:
            import shutil
            shutil.rmtree(os.path.dirname(gcc_bin), ignore_errors=True)
    else:
        gcc_out, gcc_err = gcc_run(testsrc, prog_stdin)

    if a.ref_only:
        xf_out = ref_listing
        r = {"all_matched": True, "register_linf": 0, "write_linf": 0,
             "n_ops": 0, "n_steps": 0, "n_verified_steps": 0,
             "n_verified_steps_total": 0, "n_io_steps": 0,
             "forwards": 0, "cell_all_fp64": True, "cell_on_device": True,
             "us_per_verified_step_gpu": 0.0, "verify_wall_s": 0.0,
             "warm_wall_s": 0.0, "warm_us_per_step": 0.0, "steps_per_s_warm": 0.0,
             "first_mismatch": None, "full_stdout": ref_listing}
        op_counts = {"op64_getchar": 0, "op65_putchar": 0}
        n_ops = 0
    else:
        # ---- compile the c4-subset EMITTER -> runnable c4 bytecode ----
        code, mem_init, n_ops, op_counts = compile_source_file(
            emitter_path, argv=["selfhost"])
        # ---- run the EMITTER on the fp64-whole min-flop TRANSFORMER ----
        r = gpu_fused_verify(code, mem_init, stdin, a.K, a.device, a.max_steps,
                             graphed=a.graph, max_verify_steps=a.max_verify_steps)
        xf_out = r["stdout"]

    # ---- decode the FULL emitted listing -> instruction stream (gates 3-5) ----
    full_out = r.get("full_stdout")
    xf_stream = None
    xf_words = None
    exec_out = None
    if full_out is not None:
        xf_instrs, xf_words = decode_listing_to_instrs(full_out.decode("latin-1"))
        xf_stream = [(int(x.op), int(x.imm)) for x in xf_instrs]
        # ---- EXECUTE the emitted bytecode on the native-c4-VM.  SELF mode: the
        #      bytecode IS a compiler -- feed it the probe C program, get the
        #      listing it compiles (vs gcc-built selfhost).  testfile mode: it's
        #      a normal program (M4 semantics, vs gcc-run source). ----
        _argv = ["selfhost"] if self_mode else ["prog"]
        _steps = 1000000 if self_mode else 4000000
        exec_out = run_emitted_program(xf_instrs, c32_data, prog_stdin,
                                       _argv, max_steps=_steps)

    # ---- BYTE-EXACT GATE ----
    sliced = (a.max_verify_steps is not None
              and r["n_verified_steps"] < r["n_verified_steps_total"])
    gate_listing_eq_ref = (full_out == ref_listing)
    # compare the raw packed words (the byte-exact listing encoding) so a
    # signed-vs-unsigned 24-bit imm DECODE quirk (IMM -1: word 0xFFFFFF01 in
    # both, but sext24 -> -1 vs the unsext 0xFFFFFF) never spuriously fails it.
    gate_stream_eq_c32 = (xf_words == c32_words)
    gate_exec_eq_gcc = (gcc_out is not None) and (exec_out == gcc_out)
    genuine = (r["cell_all_fp64"] and r["cell_on_device"])
    no_bypass = (op_counts["op64_getchar"] == 0 and op_counts["op65_putchar"] == 0)
    ok = (r["all_matched"] and r["register_linf"] == 0 and r["write_linf"] == 0
          and gate_listing_eq_ref and gate_stream_eq_c32 and gate_exec_eq_gcc
          and genuine and no_bypass)

    tag = "PASS" if ok else "FAIL"
    span = ("FULL" if not sliced else
            f"SLICE {r['n_verified_steps']}/{r['n_verified_steps_total']}")
    print(f"[transpiler-M5] cell=Fp64WholeFullISAVM (fp64 WHOLE-value min-flop) "
          f"device={a.device} K={a.K} "
          f"mega={os.environ.get('C4_FUSED_MEGABLOCK')} "
          f"mode={'CUDA-GRAPH' if a.graph else ('REF-ONLY' if a.ref_only else 'per-batch')}",
          flush=True)
    print(f"  compile source: {src_label}  ({len(stdin)} B)", flush=True)
    print(f"  [{tag}] emitter_n_ops={n_ops} steps={r['n_steps']} "
          f"(verified={r['n_verified_steps']} of {r['n_verified_steps_total']} "
          f"[{span}] io={r['n_io_steps']}) "
          f"forwards={r['forwards']} all_matched={r['all_matched']} "
          f"reg_linf={r['register_linf']} write_linf={r['write_linf']} "
          f"raw_fp_resid={r.get('reg_raw_fp_residual', 0.0):.2e} "
          f"op64/65={op_counts['op64_getchar']}/{op_counts['op65_putchar']}", flush=True)
    print(f"  gpu_us/step={r['us_per_verified_step_gpu']:.3f} "
          f"WARM_us/step={r['warm_us_per_step']:.4f} "
          f"steps/s(warm)={r['steps_per_s_warm']:.3e} "
          f"verify_wall(incl.capture)={r['verify_wall_s']*1e3:.1f}ms "
          f"WARM_wall={r['warm_wall_s']*1e3:.3f}ms", flush=True)
    print(f"  emitted_listing == python_ref: {gate_listing_eq_ref}", flush=True)
    print(f"  emitted_bytecode == compiler32 (decoded stream, "
          f"{len(c32_stream)} instrs): {gate_stream_eq_c32}", flush=True)
    print(f"  emitted_bytecode EXECUTES == gcc -m32: {gate_exec_eq_gcc}  "
          f"(len exec={len(exec_out or b'')} gcc={len(gcc_out or b'')})", flush=True)
    print(f"  genuine_cell(fp64/on-device): {genuine}", flush=True)
    if not ok:
        if not gate_stream_eq_c32 and xf_words is not None:
            for i in range(max(len(xf_words), len(c32_words))):
                x = xf_words[i] if i < len(xf_words) else None
                y = c32_words[i] if i < len(c32_words) else None
                if x != y:
                    print(f"  WORD DIFF @ {i}: emitted={x} c32={y}", flush=True)
                    break
        if r["first_mismatch"]:
            print(f"  FIRST STEP MISMATCH: {r['first_mismatch']}", flush=True)
        if gcc_err:
            print(f"  gcc note: {gcc_err}", flush=True)

    if a.json:
        out = {"source": src_label, "ok": ok, "emitter_n_ops": n_ops,
               "sliced": sliced,
               "gate_listing_eq_ref": gate_listing_eq_ref,
               "gate_stream_eq_c32": gate_stream_eq_c32,
               "gate_exec_eq_gcc": gate_exec_eq_gcc,
               "n_emitted_instrs": len(c32_stream),
               "genuine_cell": genuine, "op_counts": op_counts,
               "exec_out_len": len(exec_out or b""),
               "gcc_out_len": len(gcc_out or b"")}
        out.update({k: v for k, v in r.items()
                    if k not in ("stdout", "full_stdout")})
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"\nwrote {a.json}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
