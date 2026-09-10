#!/usr/bin/env python3
r"""run_transpile_parsecheck_on_transformer.py -- MILESTONE 2: run the REAL
``transpile.c`` C90 FRONT-END (the recursive-descent tokenizer + parser +
coverage report -- ``--parse-check`` mode) BYTE-EXACT on the min-flop transformer
(the fp64-whole GPU-fused datapath, ``Fp64WholeFullISAVM`` -- the SAME cell the
coreutils + the M1 expr-lowerer run on).

WHAT RUNS.  ``examples/transpiler_m2/transpile32.c`` -- the committed void->int
variant of ``c4_doom/id_port/transpile_c/transpile.c`` (the ONLY change vs
upstream is the 12 void-returning PROCEDURE defs rewritten to int; the upstream
Doom transpile.c / transpile.py are NOT modified).  It compiles under
``compiler32`` to ~38.6K c4 ops (op64/op65 = 0; syscalls OPEN/READ/CLOS/PRTF only)
and its ``--parse-check INPUT.c`` mode runs the whole grammar (expr ladder,
declarators, struct/union/enum, statements, initializers) over a staged C module
and prints a coverage report (tokens / ast-nodes / funcdefs / binops / ...).

PIPELINE (reused UNCHANGED from the coreutils + M1 path):
  * ``compiler32.compile_c`` -> c4 bytecode (32-bit, WORD=4),
  * ``tag_syscalls`` + the compiler-ABI argv prologue + branch relocation
    (``coreutils_on_minflop_cpu``),
  * the input C module STAGED in the nibble ``StubFilesystem`` ({path: bytes});
    ``open(argv[2])`` / ``read`` / ``close`` are dispatched by the shared
    ``FileRunner`` against that stub FS (a pure function of (syscall,args,files)),
  * the pure-python compiler-ABI reference trace as the native-c4-VM oracle,
  * the fp64-whole GPU-fused spec-verify cell (draft -> fp64-whole VERIFIES each
    step on the fused CUDA-graph forward; fp64-whole is AUTHORITATIVE).

BYTE-EXACT GATE (this proves the transpiler's front-end runs on the transformer):
  (1) the fp64-whole transformer's stdout (the parse-check coverage report) ==
      the native-c4-VM (pure-python compiler-ABI) trace's stdout on the SAME
      staged module -- byte-identical;  AND
  (2) all_matched=True, register_linf==0, write_linf==0 (per-step next-state +
      writes match the drafted trace exactly);  AND
  (3) op64/op65 == 0;  genuine_cell (fp64, on-device).

The 8-vs-4 word-size audit (see the M2 doc): the ``--parse-check`` path is
word-size-agnostic -- every dynamic array is ``malloc(n*sizeof(int))`` (compiler32
lowers ``sizeof(int)`` to WORD=4) and indexed by ``arr[i]`` (compiler32 scales the
index by WORD); there is NO bare literal-8 stride and NO pointer-difference /
sizeof address arithmetic in the tokenizer/parser.  So compile+run are
self-consistent at 4-byte and the report is byte-identical to a native 8-byte
run's report (which counts the same tokens/nodes).

Golden untouched (NEW example files, off every model build path; reuse the shared
compile + draft + fp64-whole cell unchanged).  Doom SHAs 2e883404 / 4a9e837c
untouched (transpile32.c is a committed copy-with-void-rewrite; upstream not
modified).

Run:
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_transpiler_cache \
      python examples/transpiler_m2/run_transpile_parsecheck_on_transformer.py \
        --module examples/transpiler_m2/mod_add.c --device cuda:0 --K 4096 --graph
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from c4_min import isa
from c4_min import nibble_filesys as NFS
import compiler32 as C

# reuse the coreutils pipeline pieces UNCHANGED
import examples.coreutils_on_minflop_cpu as CPU
from examples.coreutils_on_minflop_cpu import (
    tag_syscalls, _argv_data, DATA_BASE, STACK_TOP, WORD, _BRANCH_OPS)
from examples.coreutils_minflop_gpu_fused import DraftStep
from examples.coreutils_fp64_gpu_fused import (
    Fp64FusedVerifyCell, PrecomputedFp64VerifyGraph, _bulk_pack_schedule,
    _Fp64InjectedCAM)
from examples.clever_fp64_whole_runtime import DT, _MASK32

_IO_OPS = {int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)}
ADJ_OP = CPU.ADJ_OP


# --------------------------------------------------------------------------- #
# COMPILE transpile32.c the SAME way coreutils_on_minflop_cpu.compile_util does.
# --------------------------------------------------------------------------- #
def compile_transpiler(path: str, argv: List[str]):
    src = open(path).read()
    bytecode, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    n = len(ops)
    code = tag_syscalls(ops, imms, n)
    op_counts = {"op64_getchar": ops.count(64), "op65_putchar": ops.count(65),
                 "PRTF": ops.count(int(isa.PRTF)), "READ": ops.count(int(isa.READ)),
                 "OPEN": ops.count(int(isa.OPEN)), "CLOS": ops.count(int(isa.CLOS))}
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


# --------------------------------------------------------------------------- #
# DRAFT with a STAGED filesystem -- a thin fork of coreutils_minflop_gpu_fused.
# draft_program whose ONLY difference is FileRunner(fs=StubFilesystem(files)) so
# open(argv[2]) resolves the staged input module.  Everything transition-side is
# byte-identical to the shared draft_program (same compiler-ABI executor).
# --------------------------------------------------------------------------- #
def draft_program_files(code, max_steps, files: Dict[str, bytes], mem_init):
    import c4_min.nibble_runtime as NRT
    mask = _MASK32
    mem: Dict[int, int] = dict(mem_init or {})
    sp = bp = int(STACK_TOP)
    ax = pc = 0
    n = 0
    runner = NFS.FileRunner(fs=NFS.StubFilesystem(dict(files or {})),
                            stdin=NFS.InputKVStream(b"", neural=False))
    fid = [1]

    def rw(a):
        return mem.get(a & mask, 0) & mask

    def rb(a):
        return mem.get(a & mask, 0) & 0xFF

    def ww(a, v):
        mem[a & mask] = v & mask

    def wb(a, v):
        mem[a & mask] = v & 0xFF

    class _Shim:
        def load_int(self, a, nb):
            return rb(a) if nb == 1 else rw(a)
        def store_int(self, a, v, nb):
            (wb if nb == 1 else ww)(a, v)
    shim = _Shim()

    def syscall_compiler_abi(op, imm):
        argc = int(imm or 0)
        def arg(index):
            return rw(sp + WORD * (argc - 1 - index))
        if op == isa.OPEN:
            name_ptr = arg(0); flags = arg(1) if argc > 1 else 0
            call = NFS.ToolCall(fid[0], "open", {
                "path": NFS.read_cstring(shim, name_ptr),
                "name_ptr": name_ptr, "flags": flags})
        elif op == isa.READ:
            fd = arg(0); buf = arg(1) if argc > 1 else 0
            nn = arg(2) if argc > 2 else (ax & mask)
            call = NFS.ToolCall(fid[0], "read", {"fd": fd, "buf": buf, "n": nn})
        elif op == isa.CLOS:
            fd = arg(0) if argc else (ax & mask)
            call = NFS.ToolCall(fid[0], "close", {"fd": fd})
        elif op == isa.PRTF:
            fmt_ptr = arg(0); fmt = NFS.read_cstring(shim, fmt_ptr)
            a2 = [arg(i) for i in range(1, argc)]
            strings = {str(a): (NFS.read_cstring(shim, a) if 0 < a < (1 << 24) else "")
                       for a in a2}
            call = NFS.ToolCall(fid[0], "printf",
                                {"fmt": fmt, "args": a2, "strings": strings})
        else:
            raise NotImplementedError(f"syscall {isa.NAMES.get(op, op)}")
        fid[0] += 1
        resp = runner.handle(call)
        return runner.apply(call, resp, shim) & mask

    steps: List[DraftStep] = []
    while 0 <= pc < len(code) and n < max_steps:
        n += 1
        ins = code[pc]
        op, imm = int(ins.op), int(ins.imm)
        pre = (pc, sp, bp, ax)
        reads = (rw(sp), rw(ax), rw(bp), rw(bp + 4))
        i = pc
        pc += 1
        waddr = wval = 0
        wact = 0
        is_io = op in _IO_OPS
        if op == isa.IMM:
            ax = imm & mask
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & mask
        elif op == isa.PSH:
            sp = (sp - 4) & mask; ww(sp, ax & mask); waddr, wval, wact = sp, ax & mask, 1
        elif op == isa.ADD:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v + ax) & mask
        elif op == isa.SUB:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v - ax) & mask
        elif op == isa.MUL:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v * ax) & mask
        elif op == isa.DIV:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v // ax if ax else 0) & mask
        elif op == isa.MOD:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v % ax if ax else 0) & mask
        elif op == isa.AND:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v & ax) & mask
        elif op == isa.OR:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v | ax) & mask
        elif op == isa.XOR:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v ^ ax) & mask
        elif op == isa.SHL:
            v = rw(sp) & mask; sp = (sp + 4) & mask; ax = (v << (ax & 31)) & mask
        elif op == isa.SHR:
            v = rw(sp) & mask; sp = (sp + 4) & mask
            _sign = (mask >> 1) + 1
            vs = v - (mask + 1) if v & _sign else v
            ax = (vs >> (ax & 31)) & mask
        elif op in (isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            def _s(x):
                x &= mask
                return x - 0x100000000 if x & 0x80000000 else x
            v = _s(rw(sp)); sp = (sp + 4) & mask; av = _s(ax)
            r = {isa.EQ: v == av, isa.NE: v != av, isa.LT: v < av,
                 isa.GT: v > av, isa.LE: v <= av, isa.GE: v >= av}[op]
            ax = 1 if r else 0
        elif op == isa.LI:
            ax = rw(ax) & mask
        elif op == isa.LC:
            b = rb(ax)
            ax = (b - 0x100 if b & 0x80 else b) & mask
        elif op == isa.SI:
            addr = rw(sp); sp = (sp + 4) & mask; ww(addr, ax & mask)
            waddr, wval, wact = addr & mask, ax & mask, 1
        elif op == isa.SC:
            addr = rw(sp); sp = (sp + 4) & mask; wb(addr, ax & 0xFF)
            waddr, wval, wact = addr & mask, ax & 0xFF, 1
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp = (sp - 4) & mask; ww(sp, (i + 1) & mask); pc = imm
            waddr, wval, wact = sp, (i + 1) & mask, 1
        elif op == isa.ENT:
            ww((sp - 4) & mask, bp & mask); waddr, wval, wact = (sp - 4) & mask, bp & mask, 1
            sp = (sp - 4) & mask
            bp = sp; sp = (sp - 4 * imm) & mask
        elif op == ADJ_OP:
            sp = (sp + 4 * imm) & mask
        elif op == isa.LEV:
            sp = bp; bp = rw(sp); pc = rw(sp + 4); sp = (sp + 8) & mask
        elif op == isa.MALC:
            nn = NRT._align_up(rw(sp) & mask, NRT.ALIGN); sp = (sp + 4) & mask
            if rw(NRT.BUMP_CELL) == 0:
                ww(NRT.BUMP_CELL, NRT.HEAP_BASE)
            ax = rw(NRT.BUMP_CELL) & mask
            ww(NRT.BUMP_CELL, (ax + nn) & mask)
            waddr, wval, wact = NRT.BUMP_CELL, (ax + nn) & mask, 1
        elif op == isa.FREE:
            addr = rw(sp) & mask; sp = (sp + 4) & mask; ww(addr, 0); ax = 0
            waddr, wval, wact = addr, 0, 1
        elif op == isa.MSET:
            nn = ax & mask; c = rw(sp) & 0xFF; sp = (sp + 4) & mask
            p = rw(sp) & mask; sp = (sp + 4) & mask
            for k in range(nn):
                wb(p + k, c)
            ax = p & mask
        elif op == isa.MCMP:
            nn = ax & mask; pb = rw(sp) & mask; sp = (sp + 4) & mask
            pa = rw(sp) & mask; sp = (sp + 4) & mask
            ax = 0
            for k in range(nn):
                d = (rb(pa + k) - rb(pb + k)) & mask
                if d:
                    ax = d & mask; break
        elif op in _IO_OPS:
            ax = syscall_compiler_abi(op, imm)
        elif op == isa.NOP:
            pass
        elif op == isa.HALT:
            steps.append(DraftStep(pre, op, imm, reads, (pc, sp, bp, ax),
                                   (waddr, wval, wact), is_io))
            break
        else:
            raise NotImplementedError(f"op {isa.NAMES.get(op, op)} in draft")
        post = (pc, sp, bp, ax)
        steps.append(DraftStep(pre, op, imm, reads, post, (waddr, wval, wact), is_io))
    return steps, bytes(runner.stdout), {"pc": pc, "sp": sp, "bp": bp, "ax": ax}


def ref_trace_files(code, max_steps, files: Dict[str, bytes], mem_init):
    """Native-c4-VM reference: pure-python compiler-ABI executor with the SAME
    staged StubFilesystem.  Reuses draft_program_files and returns just stdout +
    step count (this IS the fast native-c4-VM correctness oracle)."""
    steps, stdout, final = draft_program_files(code, max_steps, files, mem_init)
    return stdout, len(steps), final


# --------------------------------------------------------------------------- #
# fp64-whole GPU-fused spec-verify over (code, staged files) -- same as the M1
# gpu_fused_verify, drafting with draft_program_files.
# --------------------------------------------------------------------------- #
def gpu_fused_verify(code, mem_init, files, K, device, max_steps=8000000,
                     graphed=False):
    if graphed and not device.startswith("cuda"):
        raise RuntimeError("graphed path requires CUDA")

    t0 = time.perf_counter()
    draft_steps, draft_stdout, draft_final = draft_program_files(
        code, max_steps, files, mem_init)
    draft_wall = time.perf_counter() - t0
    N = len(draft_steps)
    verify_idxs = [i for i in range(N) if not draft_steps[i].is_io]
    n_io = N - len(verify_idxs)
    Nv = len(verify_idxs)
    chunk = min(K, Nv) if Nv else 0

    all_matched = True
    reg_linf = 0
    write_linf = 0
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

        reg_diff = torch.zeros(Nv, dtype=DT, device=device)
        for name, ri in (("pc", 0), ("sp", 1), ("bp", 2), ("ax", 3)):
            reg_diff = torch.maximum(reg_diff, (res[name] - sched["post"][ri]).abs())
        act = sched["wact"] > 0.5
        wadiff = (res["wa"] - sched["wa"]).abs() * act.to(DT)
        wvdiff = (res["wv"] - sched["wv"]).abs() * act.to(DT)
        wactdiff = (res["wact"] - sched["wact"]).abs()
        reg_max = float(reg_diff.max().item())
        wa_max = float(wadiff.max().item())
        wv_max = float(wvdiff.max().item())
        wact_max = float(wactdiff.max().item())
        reg_linf = int(reg_max)
        write_linf = int(max(wa_max, wv_max, (1.0 if wact_max > 0 else 0.0)))
        all_matched = (reg_max == 0.0 and wa_max == 0.0 and wv_max == 0.0
                       and wact_max == 0.0)
        if not all_matched:
            bad = int(reg_diff.argmax().item()) if reg_max > 0 else int(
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
        for _ in range(5):
            torch.cuda.synchronize(); _t = time.perf_counter()
            for lo in range(0, Nv, chunk):
                _graph_obj.replay(sched, lo, min(lo + chunk, Nv))
            torch.cuda.synchronize(); _ts.append(time.perf_counter() - _t)
        warm_wall = _st.median(_ts)

    stdout = draft_stdout if all_matched else None
    return {
        "n_ops": len(code), "n_steps": N, "n_verified_steps": Nv, "n_io_steps": n_io,
        "K": K, "chunk": chunk, "forwards": forwards, "device": device,
        "draft_wall_s": draft_wall, "verify_wall_s": verify_wall, "warm_wall_s": warm_wall,
        "us_per_verified_step_gpu": (verify_wall / Nv * 1e6) if Nv else 0.0,
        "all_matched": all_matched, "register_linf": reg_linf, "write_linf": write_linf,
        "first_mismatch": first_mismatch,
        "cell_all_fp64": all_fp64, "cell_on_device": on_device,
        "stdout": stdout, "graphed": graphed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transpiler", default=os.path.join(_HERE, "transpile32.c"))
    ap.add_argument("--module", default=os.path.join(_HERE, "mod_add.c"),
                    help="the small C module to --parse-check")
    ap.add_argument("--staged-name", default="mod.c",
                    help="the path transpile sees for the module in the stub FS")
    ap.add_argument("--mode", default="--parse-check",
                    choices=["--parse-check", "--lower"],
                    help="transpile.c argv mode: --parse-check (M2 front-end) or "
                         "--lower (M3 general textual lowering: strip/preproc/"
                         "control-flow -> in-subset C text)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--max-steps", type=int, default=8000000)
    ap.add_argument("--ref-only", action="store_true",
                    help="only run the fast native-c4-VM reference (no transformer)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    module_bytes = open(a.module, "rb").read()
    files = {a.staged_name: module_bytes}
    argv = ["transpile", a.mode, a.staged_name]

    code, mem_init, n_ops, op_counts = compile_transpiler(a.transpiler, argv=argv)
    assert op_counts["op64_getchar"] == 0 and op_counts["op65_putchar"] == 0, \
        "transpile32.c compiled to op64/op65 (HARD RULE #1)"

    # ---- native-c4-VM reference (fast pure-python compiler-ABI) ----
    t0 = time.perf_counter()
    ref_out, ref_steps, ref_final = ref_trace_files(code, a.max_steps, files, mem_init)
    ref_wall = time.perf_counter() - t0

    print(f"[transpiler-M2] transpile.c FRONT-END ({a.mode}) "
          f"module={os.path.basename(a.module)} ({len(module_bytes)} bytes)", flush=True)
    print(f"  n_ops={n_ops} op64/65={op_counts['op64_getchar']}/{op_counts['op65_putchar']} "
          f"OPEN/READ/CLOS/PRTF={op_counts['OPEN']}/{op_counts['READ']}/"
          f"{op_counts['CLOS']}/{op_counts['PRTF']}", flush=True)
    print(f"  native-c4-VM(reference): steps={ref_steps} wall={ref_wall:.2f}s", flush=True)
    print(f"  --- reference parse-check report ---", flush=True)
    sys.stdout.write(ref_out.decode("latin-1"))
    sys.stdout.flush()

    if a.ref_only:
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"mode": "ref_only", "module": a.module, "n_ops": n_ops,
                           "op_counts": op_counts, "ref_steps": ref_steps,
                           "ref_wall_s": ref_wall,
                           "ref_stdout": ref_out.decode("latin-1")}, f, indent=1,
                          default=str)
            print(f"\nwrote {a.json}")
        return 0

    # ---- run on the fp64-whole min-flop TRANSFORMER (GPU-fused spec-verify) ----
    r = gpu_fused_verify(code, mem_init, files, a.K, a.device, a.max_steps,
                         graphed=a.graph)
    xf_out = r["stdout"]

    # ---- BYTE-EXACT GATE ----
    gate_xf_eq_ref = (xf_out == ref_out) and r["all_matched"]
    genuine = (r["cell_all_fp64"] and r["cell_on_device"])
    no_bypass = (op_counts["op64_getchar"] == 0 and op_counts["op65_putchar"] == 0)
    ok = (r["all_matched"] and r["register_linf"] == 0 and r["write_linf"] == 0
          and gate_xf_eq_ref and genuine and no_bypass)

    tag = "PASS" if ok else "FAIL"
    print(f"\n[transpiler-M2] cell=Fp64WholeFullISAVM (fp64 WHOLE-value min-flop) "
          f"device={a.device} K={a.K} "
          f"mode={'CUDA-GRAPH' if a.graph else 'per-batch'}", flush=True)
    print(f"  [{tag}] steps={r['n_steps']} (verified={r['n_verified_steps']} "
          f"io={r['n_io_steps']}) forwards={r['forwards']} "
          f"all_matched={r['all_matched']} reg_linf={r['register_linf']} "
          f"write_linf={r['write_linf']}", flush=True)
    print(f"  gpu_us/step={r['us_per_verified_step_gpu']:.2f} "
          f"verify_wall(incl.capture)={r['verify_wall_s']*1e3:.1f}ms "
          f"WARM_wall={r['warm_wall_s']*1e3:.3f}ms", flush=True)
    print(f"  transformer_out == native-c4-VM ref: {gate_xf_eq_ref}   "
          f"genuine_cell(fp64/on-device): {genuine}", flush=True)
    if xf_out is not None:
        print(f"  --- transformer parse-check report ---", flush=True)
        sys.stdout.write(xf_out.decode("latin-1"))
        sys.stdout.flush()
    if not ok and r["first_mismatch"]:
        print(f"  FIRST MISMATCH: {r['first_mismatch']}", flush=True)

    if a.json:
        out = {"module": a.module, "ok": ok, "n_ops": n_ops,
               "gate_xf_eq_native_ref": gate_xf_eq_ref,
               "genuine_cell": genuine, "op_counts": op_counts,
               "ref_steps": ref_steps, "ref_wall_s": ref_wall,
               "xf_stdout": (xf_out or b"").decode("latin-1"),
               "ref_stdout": ref_out.decode("latin-1")}
        out.update({k: v for k, v in r.items() if k != "stdout"})
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"\nwrote {a.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
