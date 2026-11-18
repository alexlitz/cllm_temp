"""Measured CPU timing of the llmvm machines on one fixed program set.

Every number is a wall-clock measurement of a real run to HALT (no projection).
Each run is also checked against the plain Python c4 interpreter (stdout + exit code).

    PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python analysis/bench_variants/bench_cpu.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import examples.coreutils_on_minflop_cpu as CU  # noqa: E402
from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM  # noqa: E402
from examples.clever_minflop_fp32_runtime import Fp32LimbFullISAVM, _split32, _join32_int  # noqa: E402
from c4_min import isa  # noqa: E402
import compiler32 as C  # noqa: E402

M32 = 0xFFFFFFFF
PROGRAMS = {
    "arith": 'int main(){ printf("%d %d %d\\n", 123*456, 99999/7, 99999%7); return 0; }',
    "loop_sum_1000": 'int main(){ int i; int s; s=0; i=1; while(i<=1000){ s=s+i; i=i+1; } '
                     'printf("%d\\n", s); return 0; }',
    "fib_15": 'int f(int n){ if(n<2) return n; return f(n-1)+f(n-2); } '
              'int main(){ printf("%d\\n", f(15)); return 0; }',
    "sort_20": 'char *malloc(); int main(){ int *a; int i; int j; int t; a = malloc(80); '
               'i=0; while(i<20){ a[i]=(i*37+11)%101; i=i+1; } '
               'i=0; while(i<20){ j=0; while(j<19-i){ if(a[j]>a[j+1]){ t=a[j]; a[j]=a[j+1]; a[j+1]=t; } '
               'j=j+1; } i=i+1; } printf("%d %d\\n", a[0], a[19]); return 0; }',
}


def compile_prog(src):
    bc, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bc]
    imms = [int(w) >> 8 for w in bc]
    code = CU.tag_syscalls(ops, imms, len(ops))
    mem = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    am, arr, argc = CU._argv_data([b"a.out"])
    mem.update(am)
    pro = [isa.Instr(int(isa.IMM), argc), isa.Instr(int(isa.PSH), 0),
           isa.Instr(int(isa.IMM), arr), isa.Instr(int(isa.PSH), 0)]
    code = pro + [isa.Instr(i.op, (int(i.imm) + 4) & M32) if i.op in CU._BRANCH_OPS else i
                  for i in code]
    return code, mem


def run_fp64(code, mem):
    vm = Fp64WholeFullISAVM(code, B=1, device="cpu", mask=M32, files={}, stdin_bytes=b"",
                            mem_init=dict(mem), neural_stdin=True)
    CU._install_compiler_abi(vm)
    z = lambda v: torch.full((1,), float(v), dtype=vm.dtype)  # noqa: E731
    vm.PC = z(0); vm.SP = z(CU.STACK_TOP); vm.BP = z(CU.STACK_TOP); vm.AX = z(0)
    t = time.perf_counter()
    n = CU._run_to_halt(vm, 10_000_000, CU._sp_of_fp64)
    dt = time.perf_counter() - t
    return bytes(vm.io.stdout), int(vm.AX[0].round().item()) & M32, n, dt


def run_fp32(code, mem):
    vm = Fp32LimbFullISAVM(code, B=1, device="cpu", mask=M32, files={}, stdin_bytes=b"",
                           mem_init=dict(mem), neural_stdin=True)
    CU._install_compiler_abi(vm)
    vm.PChi, vm.PClo = _split32(0, 1, vm.device)
    vm.SPhi, vm.SPlo = _split32(CU.STACK_TOP, 1, vm.device)
    vm.BPhi, vm.BPlo = _split32(CU.STACK_TOP, 1, vm.device)
    vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)
    t = time.perf_counter()
    n = CU._run_to_halt(vm, 10_000_000, CU._sp_of_limb)
    dt = time.perf_counter() - t
    return bytes(vm.io.stdout), _join32_int(vm.AXhi, vm.AXlo) & M32, n, dt


def run_ref(code, mem):
    t = time.perf_counter()
    regs, _m, runner = CU.ref_trace_compiler_abi(code, 10_000_000, b"", dict(mem),
                                                 sp_init=CU.STACK_TOP)
    dt = time.perf_counter() - t
    return bytes(runner.stdout), regs["ax"] & M32, regs.get("steps", -1), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    env = {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
           "threads": torch.get_num_threads()}
    rows = []
    for name, src in PROGRAMS.items():
        if a.only and name not in a.only.split(","):
            continue
        code, mem = compile_prog(src)
        ref = run_ref(code, mem)
        for eng, fn in (("fp64", run_fp64), ("fp32", run_fp32)):
            out, ax, n, dt = fn(code, mem)
            ok = (out, ax) == (ref[0], ref[1])
            rows.append(dict(program=name, engine=eng, steps=n, wall_s=round(dt, 3),
                             steps_per_s=round(n / dt, 1) if dt else None,
                             matches_reference=ok, stdout=out.decode("latin-1")))
            print(f"{name:14s} {eng:5s} steps={n:8d} wall={dt:8.2f}s "
                  f"{n/dt:9.1f} steps/s  match={ok}", flush=True)
        rows.append(dict(program=name, engine="python-reference", steps=None,
                         wall_s=round(ref[3], 4), matches_reference=True))
    json.dump({"env": env, "rows": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
