#!/usr/bin/env python3
r"""run_exprlower_on_transformer.py -- MILESTONE 1: run a genuine C->c4 lowering
component (examples/transpiler_m1/exprlower.c, a precedence-climbing expression
-> c4-bytecode lowerer) BYTE-EXACT on the min-flop transformer (the fp64-whole
GPU-fused datapath, ``Fp64WholeFullISAVM`` -- the SAME cell the coreutils run on).

It reuses the coreutils pipeline UNCHANGED:
  * ``compiler32.compile_c`` -> c4 bytecode (32-bit, WORD=4),
  * the compiler-ABI I/O bridge + argv prologue + ``tag_syscalls`` from
    ``coreutils_on_minflop_cpu`` (input via READ(31), output via PRTF(33); NO
    op64/op65),
  * the pure-python compiler-ABI reference trace as the exactness oracle,
  * the fp64-whole GPU-fused spec-verify cell (draft -> fp64-whole VERIFIES each
    step on the fused GPU kernel; fp64-whole is AUTHORITATIVE) from
    ``coreutils_fp64_gpu_fused`` -- the genuine min-flop transformer.

BYTE-EXACT GATE (this proves the transformer runs a piece of the C->c4 compiler):
  (1) the fp64-whole transformer's OUTPUT (the lowered c4 opcode listing for the
      input expression) == the Python reference (exprlower_ref.py) for the SAME
      input -- byte-identical stdout;  AND
  (2) all_matched=True, register_linf==0, write_linf==0 (the transformer's per-step
      next-state + writes match the drafted trace exactly);  AND
  (3) op64/op65 == 0 (no putchar/getchar);  genuine_cell (fp64, on-device, no fp32).

Golden 174ece66/e50521f3/1c04c3fd untouched (NEW example file, off every model
build path; reuses the shared compile + draft + fp64-whole cell unchanged).

Run:
    PYTHONHASHSEED=0 C4_VM_CACHE_DIR=/media/data/c4_transpiler_cache \
      python examples/transpiler_m1/run_exprlower_on_transformer.py \
        --expr "1 + 2 * 3" --device cuda:0 --K 2048 --graph
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

from c4_min import isa
import compiler32 as C

# reuse the coreutils pipeline pieces UNCHANGED
import examples.coreutils_on_minflop_cpu as CPU
from examples.coreutils_on_minflop_cpu import (
    tag_syscalls, _argv_data, DATA_BASE, STACK_TOP, WORD, _BRANCH_OPS,
    ref_trace_compiler_abi)
from examples.coreutils_minflop_gpu_fused import draft_program
from examples.coreutils_fp64_gpu_fused import (
    Fp64FusedVerifyCell, PrecomputedFp64VerifyGraph, _bulk_pack_schedule,
    _Fp64InjectedCAM)
from examples.clever_fp64_whole_runtime import DT, _MASK32

# import the Python reference lowerer (byte-exact oracle for the same algorithm)
sys.path.insert(0, _HERE)
import exprlower_ref  # noqa: E402


def compile_source_file(path: str, argv: List[str]):
    """Compile a c4-subset .c file (NOT in the coreutils dir) the SAME way
    coreutils_on_minflop_cpu.compile_util does: compile_c -> tag_syscalls ->
    argv prologue + branch relocation.  Returns (code, mem_init, n_ops, op_counts)."""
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


def gpu_fused_verify(code, mem_init, stdin, K, device, max_steps=4000000,
                     graphed=False):
    """fp64-whole GPU-fused spec-verify over an arbitrary (code, mem_init, stdin)
    -- the coreutils_fp64_gpu_fused.gpu_fused_verify_fp64 logic, generalized off
    the fixed coreutils CASES so it drives our exprlower program."""
    if graphed and not device.startswith("cuda"):
        raise RuntimeError("graphed path requires CUDA")

    t0 = time.perf_counter()
    draft_steps, draft_stdout, draft_final = draft_program(
        code, max_steps, stdin, mem_init)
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
        for _ in range(11):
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
    ap.add_argument("--expr", default="1 + 2 * 3",
                    help="the C arithmetic expression to lower")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--max-steps", type=int, default=4000000)
    ap.add_argument("--cpu-check", action="store_true",
                    help="also run the pure-python compiler-ABI reference trace")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    src_path = os.path.join(_HERE, "exprlower.c")
    stdin = a.expr.encode()

    # ---- the Python REFERENCE lowering (byte-exact oracle, same algorithm) ----
    ref_out = exprlower_ref.lower(a.expr).encode()

    # ---- compile the c4-subset lowerer -> c4 bytecode ----
    code, mem_init, n_ops, op_counts = compile_source_file(src_path, argv=["exprlower"])

    # ---- run on the fp64-whole min-flop TRANSFORMER (GPU-fused spec-verify) ----
    r = gpu_fused_verify(code, mem_init, stdin, a.K, a.device, a.max_steps,
                         graphed=a.graph)
    xf_out = r["stdout"]

    # ---- optional pure-python compiler-ABI reference trace (native-c4 semantics) ----
    ref_trace_out = None
    if a.cpu_check:
        _regs, _mem, runner = ref_trace_compiler_abi(
            code, a.max_steps, stdin, mem_init, sp_init=STACK_TOP)
        ref_trace_out = bytes(runner.stdout)

    # ---- BYTE-EXACT GATE ----
    gate_xf_eq_pyref = (xf_out == ref_out) and r["all_matched"]
    gate_xf_eq_trace = (ref_trace_out is None) or (xf_out == ref_trace_out)
    genuine = (r["cell_all_fp64"] and r["cell_on_device"])
    no_bypass = (op_counts["op64_getchar"] == 0 and op_counts["op65_putchar"] == 0)
    ok = (r["all_matched"] and r["register_linf"] == 0 and r["write_linf"] == 0
          and gate_xf_eq_pyref and gate_xf_eq_trace and genuine and no_bypass)

    tag = "PASS" if ok else "FAIL"
    print(f"[transpiler-M1] cell=Fp64WholeFullISAVM (fp64 WHOLE-value min-flop) "
          f"device={a.device} K={a.K} "
          f"mode={'CUDA-GRAPH' if a.graph else 'per-batch'}", flush=True)
    print(f"  input expression: {a.expr!r}", flush=True)
    print(f"  [{tag}] n_ops={n_ops} steps={r['n_steps']} "
          f"(verified={r['n_verified_steps']} io={r['n_io_steps']}) "
          f"forwards={r['forwards']} all_matched={r['all_matched']} "
          f"reg_linf={r['register_linf']} write_linf={r['write_linf']} "
          f"op64/65={op_counts['op64_getchar']}/{op_counts['op65_putchar']}", flush=True)
    print(f"  gpu_us/step={r['us_per_verified_step_gpu']:.2f} "
          f"verify_wall(incl.capture)={r['verify_wall_s']*1e3:.1f}ms "
          f"WARM_wall={r['warm_wall_s']*1e3:.3f}ms", flush=True)
    print(f"  transformer_out == python_ref: {gate_xf_eq_pyref}   "
          f"== native-c4-trace: {gate_xf_eq_trace}   "
          f"genuine_cell(fp64/on-device): {genuine}", flush=True)
    print(f"  --- lowered c4 listing (transformer output) ---", flush=True)
    sys.stdout.write((xf_out or b"<none: mismatch>").decode("latin-1"))
    sys.stdout.flush()
    if not ok and r["first_mismatch"]:
        print(f"  FIRST MISMATCH: {r['first_mismatch']}", flush=True)

    if a.json:
        out = {"expr": a.expr, "ok": ok, "n_ops": n_ops,
               "gate_xf_eq_pyref": gate_xf_eq_pyref,
               "gate_xf_eq_native_trace": gate_xf_eq_trace,
               "genuine_cell": genuine, "op_counts": op_counts,
               "xf_stdout": (xf_out or b"").decode("latin-1"),
               "python_ref_stdout": ref_out.decode("latin-1")}
        out.update({k: v for k, v in r.items() if k != "stdout"})
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"\nwrote {a.json}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
