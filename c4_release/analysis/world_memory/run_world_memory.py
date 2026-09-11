#!/usr/bin/env python3
r"""run_world_memory.py — RUN the c4 computer with its MEMORY IN THE ENVIRONMENT.

Couples the World+FlyAgent (analysis/world_memory/world.py) into the fp64-whole
min-flop c4 VM (examples/clever_fp64_whole_runtime.Fp64WholeFullISAVM) as a DROP-IN
replacement for its ``SortedWholeCAMMemory``, then runs a real memory-using c4
program (``rev`` — reverse each stdin line: it STOREs bytes to RAM + LOADs them
back + uses the STACK, plus DIV/MOD in the line loop) and gates BYTE-EXACT vs the
reference c4 VM (``ref_trace_compiler_abi``) and gcc -m32 -std=c90.

There is NO ``SortedWholeCAMMemory`` in the run path (confirmed by construction:
we OVERWRITE ``vm.mem`` with a WorldMemory before any step, and assert the type).
The world holds every byte; each memory access is the fly-agent flying to a cell
and sensing/depositing.

Run:
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/world_memory/run_world_memory.py --util rev --grid
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/world_memory/run_world_memory.py --util rev --spatial
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/world_memory/run_world_memory.py --all         # grid + spatial, rev
"""
from __future__ import annotations

import argparse
import os
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from world import WorldMemory, SpatialWorldMemory  # noqa: E402

_MASK32 = (1 << 32) - 1
DT = torch.float64


def _build_world_vm(kind: str, code, B, stdin_bytes, mem_init, keep_log=False,
                    arena_w=1 << 16):
    """Build the fp64-whole VM, then REPLACE its SortedWholeCAMMemory with a
    World-backed memory (the environment holds every byte).  Re-seed the data
    segment into the world (deposit each literal byte at its address), because we
    swapped the memory AFTER the VM's constructor seeded the CAM."""
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, SortedWholeCAMMemory
    from examples.coreutils_on_minflop_cpu import _install_compiler_abi, STACK_TOP

    vm = Fp64WholeFullISAVM(code, B=B, device="cpu", mask=_MASK32, files={},
                            stdin_bytes=stdin_bytes, mem_init=None, neural_stdin=True)
    assert isinstance(vm.mem, SortedWholeCAMMemory)     # the thing we are replacing

    # --- REPLACE the CAM with the WORLD.  No SortedWholeCAMMemory in the run path. ---
    if kind == "grid":
        wm = WorldMemory(B, vm.device, dtype=DT, keep_log=keep_log)
    elif kind == "spatial":
        wm = SpatialWorldMemory(B, vm.device, dtype=DT, keep_log=keep_log, arena_w=arena_w)
    else:
        raise ValueError(kind)
    vm.mem = wm
    assert not isinstance(vm.mem, SortedWholeCAMMemory)

    # --- seed the data segment into the WORLD (deposit each literal byte). ---
    if mem_init:
        one = torch.ones(B, dtype=DT, device=vm.device)
        for addr, val in mem_init.items():
            a = torch.full((B,), float(addr), dtype=DT, device=vm.device)
            vv = torch.full((B,), float(val & _MASK32), dtype=DT, device=vm.device)
            vm.mem.write(a, vv, one)

    _install_compiler_abi(vm)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)
    vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)
    return vm, wm


def run_world_util(kind: str, util: str, B: int = 1, max_steps: int = 200000,
                   keep_log: bool = False, arena_w: int = 1 << 16, log_head: int = 24) -> dict:
    """Run ``util`` on the World-backed fp64-whole VM and gate BYTE-EXACT vs the
    pure-python c4 reference (ref_trace_compiler_abi) + gcc."""
    import examples.coreutils_on_minflop_cpu as CU
    from examples.coreutils_on_minflop_cpu import (compile_util, ref_trace_compiler_abi,
                                                   gcc_run, STACK_TOP, _sp_of_fp64,
                                                   _run_to_halt)
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM

    case = {x[0]: x for x in CU.CASES}[util]
    _, argv, stdin = case
    code, mem_init, n_ops, has_dm, _ = compile_util(util, argv=argv)

    t0 = time.perf_counter()
    vm, wm = _build_world_vm(kind, code, B, stdin, mem_init, keep_log=keep_log,
                             arena_w=arena_w)
    # data-seed accesses are setup, not program flight — snapshot the log length so
    # the reported flight log/distance is the PROGRAM's, not the seeding's.
    seed_writes = wm._agents[0].n_writes
    seed_dist = wm._agents[0].total_distance
    seed_log_len = len(wm.log) if wm.log is not None else 0

    steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    wall = time.perf_counter() - t0

    vm_stdout = bytes(vm.io.stdout)
    vm_ax = int(vm.AX[0].round().item()) & _MASK32
    vm_sp = int(vm.SP[0].round().item())
    vm_bp = int(vm.BP[0].round().item())

    # BYTE-EXACT gate: reg + mem L-inf vs the pure-python c4 reference; stdout vs gcc.
    shim = Fp64WholeFullISAVM._CAMemShim(vm)         # reads through the WORLD now
    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    reg_linf = max(abs(vm_ax - (ref_regs["ax"] & _MASK32)),
                   abs(vm_sp - ref_regs["sp"]), abs(vm_bp - ref_regs["bp"]))
    mem_linf = 0
    n_cells = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = shim.load_int(addr, 4)                  # sense the world cell (word)
        n_cells += 1
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    gcc_stdout = gcc_run(util, argv, stdin)

    stats = wm.flight_stats(0)
    # program-only flight (exclude the data-seed deposits)
    prog_dist = stats["total_flight_distance"] - seed_dist
    prog_writes = stats["writes"] - seed_writes

    result = {
        "kind": kind, "util": util, "n_ops": n_ops, "has_divmod": has_dm,
        "steps": steps, "wall_s": wall, "batch": B,
        "register_linf": reg_linf, "memory_linf": mem_linf, "n_ref_mem_cells": n_cells,
        "stdout": vm_stdout, "gcc_stdout": gcc_stdout, "ref_stdout": ref_stdout,
        "stdout_eq_ref": vm_stdout == ref_stdout, "stdout_eq_gcc": vm_stdout == gcc_stdout,
        "byte_exact": (reg_linf == 0 and mem_linf == 0
                       and vm_stdout == ref_stdout and vm_stdout == gcc_stdout),
        "flight_reads": stats["reads"], "flight_writes": stats["writes"],
        "flight_accesses": stats["accesses"],
        "program_flight_reads": stats["reads"],          # all reads are program reads
        "program_flight_writes": prog_writes,
        "total_flight_distance": stats["total_flight_distance"],
        "program_flight_distance": prog_dist,
        "seed_flight_distance": seed_dist,
        "occupied_cells": stats["occupied_cells"],
        "used_cam": False,
    }
    if keep_log and wm.log is not None:
        result["flight_log_head"] = wm.log[seed_log_len:seed_log_len + log_head]
        result["flight_log_total"] = len(wm.log) - seed_log_len
    return result


def _fmt_addr(a: int) -> str:
    return f"0x{a:x}"


def _print_run(r: dict, show_log: bool = False):
    tag = {"grid": "ABSTRACT-GRID", "spatial": "SPATIAL-ARENA"}[r["kind"]]
    print(f"\n[{tag}] util={r['util']}  ({r['n_ops']} ops, DIV/MOD={'yes' if r['has_divmod'] else 'no'})")
    print(f"    NO SortedWholeCAMMemory in run path: used_cam={r['used_cam']}  "
          f"(vm.mem = World+FlyAgent, holds every byte)")
    print(f"    steps={r['steps']}  wall={r['wall_s']:.1f}s  B={r['batch']}")
    print(f"    BYTE-EXACT gate:  register L-inf={r['register_linf']}  "
          f"memory L-inf={r['memory_linf']} ({r['n_ref_mem_cells']} ref cells)")
    print(f"      stdout == c4-reference : {r['stdout_eq_ref']}")
    print(f"      stdout == gcc -m32     : {r['stdout_eq_gcc']}")
    print(f"      stdout                 : {bytes(r['stdout'])!r}")
    print(f"      --> {'BYTE-EXACT (L-inf=0)' if r['byte_exact'] else 'FAIL'}")
    print(f"    FLIGHT: reads={r['flight_reads']}  writes={r['program_flight_writes']}  "
          f"accesses={r['flight_reads']+r['program_flight_writes']}  "
          f"occupied world cells={r['occupied_cells']}")
    if r["kind"] == "grid":
        print(f"      total program flight distance (Σ|Δ cell|) = "
              f"{r['program_flight_distance']:,.0f} pointer-steps")
    else:
        print(f"      total program flight distance (Σ Manhattan |Δx|+|Δy|) = "
              f"{r['program_flight_distance']:,.0f} tiles")
    if show_log and "flight_log_head" in r:
        print(f"    FLIGHT LOG (first {len(r['flight_log_head'])} of "
              f"{r['flight_log_total']} program memory accesses):")
        print(f"        {'#':>3s} {'op':5s} {'addr':>12s} {'value':>12s} "
              f"{'from':>10s} {'to':>10s} {'dist':>10s}")
        for i, fr in enumerate(r["flight_log_head"]):
            print(f"        {i:3d} {fr.op:5s} {_fmt_addr(fr.addr):>12s} "
                  f"{fr.value:>12d} {_fmt_addr(fr.from_pos):>10s} "
                  f"{_fmt_addr(fr.to_pos):>10s} {fr.distance:>10.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default="rev")
    ap.add_argument("--grid", action="store_true", help="abstract-grid version")
    ap.add_argument("--spatial", action="store_true", help="spatial-arena version")
    ap.add_argument("--all", action="store_true", help="both versions on --util")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--arena-w", type=int, default=1 << 16)
    ap.add_argument("--log-head", type=int, default=24)
    args = ap.parse_args()
    if not (args.grid or args.spatial or args.all):
        args.all = True
    if args.all:
        args.grid = args.spatial = True

    print("=" * 92)
    print("MEMORY IN THE ENVIRONMENT — the c4 computer's state held in an external WORLD,")
    print("accessed by an embodied FLY-AGENT that MOVES to a cell to read/write (stigmergy).")
    print("Compute = fp64-whole min-flop c4 VM; memory/CAM = World+Agent.  Byte-exact gate.")
    print("=" * 92)

    all_ok = True
    if args.grid:
        r = run_world_util("grid", args.util, B=args.batch, keep_log=True,
                           log_head=args.log_head)
        _print_run(r, show_log=True)
        all_ok = all_ok and r["byte_exact"]
    if args.spatial:
        r = run_world_util("spatial", args.util, B=args.batch, keep_log=False,
                           arena_w=args.arena_w)
        _print_run(r, show_log=False)
        all_ok = all_ok and r["byte_exact"]

    print("\n" + "=" * 92)
    print(f"VERDICT: memory-in-environment c4 VM -> "
          f"{'ALL BYTE-EXACT (World+Agent replaces the CAM, L-inf=0)' if all_ok else 'FAIL'}")
    print("  This is a DEMO/SIMULATION (world = byte-cell array, agent = moving pointer);")
    print("  the aerodynamic flight sim is OUT OF SCOPE.  Golden untouched (analysis/ only).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
