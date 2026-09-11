#!/usr/bin/env python3
r"""run_fly_in_env.py — CLOSE THE LOOP: the c4 computer with BOTH its COMPUTE on the
fly connectome's wiring AND its MEMORY in the environment, in ONE byte-exact run.

The two halves already exist and are byte-exact SEPARATELY:

  1. COMPUTE ON FLY WIRING  (analysis/connectome_embed/run_on_connectome.py)
     ``RoutedController`` routes the min-flop ALU primitives — the §593 SwiGLU
     product (MUL + bitwise AND/OR/XOR per-bit), the §591 add / place-value
     recombine, the §574 zero-detector (CMP) — onto GENUINE FlyWire synapses
     (direct synapse / 1-hop inhibitory relay / multi-hop fly path), 100% on
     wiring.  ``make_coupled_vm`` returns a ``ConnectomeCoupledVM`` (subclass of
     ``Fp64WholeFullISAVM``) whose ``_mul_candidate`` / ``_bitwise_candidates``
     compute THROUGH the fly-routed edges.  Its memory is the CAM.

  2. MEMORY IN THE ENVIRONMENT  (analysis/world_memory/world.py)
     ``WorldMemory`` / ``SpatialWorldMemory`` are DROP-IN replacements for the VM's
     ``SortedWholeCAMMemory``: every mutable byte lives in an external WORLD, and a
     read/write is an embodied fly-agent MOVING to the addressed cell and
     sensing / depositing (no CAM, no content-addressable data structure).

THIS FILE JOINS THEM.  It builds a ``ConnectomeCoupledVM`` (fly-routed compute) and
then OVERWRITES ``vm.mem`` with a ``WorldMemory`` (environment) — so in ONE run the
ALU rides fly synapses AND every byte of state lives in the world.  We then run a
real c4 program (``rev`` on stdin, and ``sort``) and gate BYTE-EXACT (reg L-inf=0,
mem L-inf=0, stdout == reference c4 VM == gcc -m32 -std=c90).

We CONFIRM BOTH PROPERTIES SIMULTANEOUSLY in the SAME run object:
  * COMPUTE ON FLY WIRING: the fly-routed §593/§591/§574 maps still equal the
    min-flop reference (L-inf=0), and the on-wiring routing % (100%) — read off the
    SAME ``RoutedController`` the VM's ALU is calling into.
  * MEMORY IN THE WORLD: ``used_cam=False`` / ``assert not isinstance(vm.mem,
    SortedWholeCAMMemory)``, every byte in the World; the world memory-access
    flight log (length + total distance) for the run.

HONESTY.  This is a SIMULATION: the world is a byte-cell array + a moving-pointer
agent (no aerodynamic flight model), and we impose OUR min-flop weight VALUES on the
fly's TOPOLOGY (we use the fly's wiring, not its biological synapse strengths).  The
COMPUTE genuinely rides real fly synapses (the routed maps are asserted L-inf=0
against the min-flop reference) and the MEMORY genuinely lives in the world (no
CAM in the run path).  Byte-exact is the gate.

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
      PYTHONPATH=<repo> python analysis/fly_in_env/run_fly_in_env.py --util rev --grid
    ... --util sort --grid          (sort)
    ... --all                       (rev+sort, grid; + spatial rev if --spatial/--all-modes)

MEASURE-ONLY: analysis/ off every model build path.  Golden untouched.  Never
densifies the connectome (CSR row slices only) nor the address space (the world is a
dict of occupied cells).  Deterministic (PYTHONHASHSEED=0).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))          # c4_release/ (python root)
_CONN = os.path.join(_REPO, "analysis", "connectome_embed")
_WORLD = os.path.join(_REPO, "analysis", "world_memory")
for p in (_REPO, _CONN, _WORLD):
    if p not in sys.path:
        sys.path.insert(0, p)

# --- half 1: fly-routed compute ---
from run_on_connectome import (RoutedController, build_placement,     # noqa: E402
                               make_coupled_vm, route_full_controller,
                               verify_maps)
# --- half 2: memory in the environment ---
from world import WorldMemory, SpatialWorldMemory                     # noqa: E402

_MASK32 = (1 << 32) - 1
DT = torch.float64


# =========================================================================== #
# THE JOIN — build a ConnectomeCoupledVM (fly-routed ALU) and set its memory to a
# WorldMemory (environment).  ONE VM object with BOTH properties.
# =========================================================================== #
def build_fly_in_env_vm(rc: RoutedController, kind: str, code, B, stdin_bytes,
                        mem_init, stack_top, keep_log=False, arena_w=1 << 16):
    """Return a single VM whose ALU rides the FLY-ROUTED controller (``rc``) AND
    whose memory is a World (environment), plus the WorldMemory handle.

    Step 1: ``make_coupled_vm`` builds the ``ConnectomeCoupledVM`` — its
            ``_mul_candidate`` / ``_bitwise_candidates`` compute through ``rc``'s
            fly-routed §593 product.  It comes up with a ``SortedWholeCAMMemory``.
    Step 2: OVERWRITE ``vm.mem`` with the World-backed memory (no CAM in the run
            path) and RE-SEED the data segment into the world (deposit each literal
            byte), because ``make_coupled_vm`` seeded the now-discarded CAM.
    """
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory
    from examples.coreutils_on_minflop_cpu import _install_compiler_abi

    # --- Step 1: fly-routed-ALU VM (comes up with the CAM). ---
    vm = make_coupled_vm(rc, code, B, stdin_bytes, mem_init, stack_top)
    assert type(vm).__name__ == "ConnectomeCoupledVM"        # the fly-routed ALU VM
    assert isinstance(vm.mem, SortedWholeCAMMemory)          # the thing we replace

    # --- Step 2: REPLACE the CAM with the WORLD.  Memory now lives in the env. ---
    if kind == "grid":
        wm = WorldMemory(B, vm.device, dtype=DT, keep_log=keep_log)
    elif kind == "spatial":
        wm = SpatialWorldMemory(B, vm.device, dtype=DT, keep_log=keep_log,
                                arena_w=arena_w)
    else:
        raise ValueError(kind)
    vm.mem = wm
    assert not isinstance(vm.mem, SortedWholeCAMMemory)      # no CAM in the run path

    # --- re-seed the data segment into the WORLD (the CAM seed is gone). ---
    if mem_init:
        one = torch.ones(B, dtype=DT, device=vm.device)
        for addr, val in mem_init.items():
            a = torch.full((B,), float(addr), dtype=DT, device=vm.device)
            vv = torch.full((B,), float(val & _MASK32), dtype=DT, device=vm.device)
            vm.mem.write(a, vv, one)

    # re-install the compiler ABI (make_coupled_vm did NOT; run_util_coupled does it
    # externally — we own the VM now, so do it here) and re-seed the registers.
    _install_compiler_abi(vm)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)
    vm.PC = z(0); vm.SP = z(stack_top); vm.BP = z(stack_top); vm.AX = z(0)
    return vm, wm


# =========================================================================== #
# RUN a util through the JOINED system + gate byte-exact (reg/mem + gcc), and
# confirm BOTH properties in the SAME run object.
# =========================================================================== #
def run_fly_in_env_util(rc: RoutedController, kind: str, util: str, B: int = 1,
                        max_steps: int = 200000, keep_log: bool = False,
                        arena_w: int = 1 << 16, log_head: int = 24) -> dict:
    import examples.coreutils_on_minflop_cpu as CU
    from examples.coreutils_on_minflop_cpu import (compile_util,
                                                   ref_trace_compiler_abi, gcc_run,
                                                   STACK_TOP, _sp_of_fp64, _run_to_halt)
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, SortedWholeCAMMemory

    case = {x[0]: x for x in CU.CASES}[util]
    _, argv, stdin = case
    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    t0 = time.perf_counter()
    vm, wm = build_fly_in_env_vm(rc, kind, code, B, stdin, mem_init, STACK_TOP,
                                 keep_log=keep_log, arena_w=arena_w)
    # data-seed accesses are setup, not program flight — snapshot to subtract.
    seed_dist = wm._agents[0].total_distance
    seed_writes = wm._agents[0].n_writes
    seed_log_len = len(wm.log) if wm.log is not None else 0

    # ---- BOTH-PROPERTIES ASSERTS, on the SAME run object, BEFORE stepping ----
    # (A) memory genuinely in the world: no CAM in the run path.
    used_cam = isinstance(vm.mem, SortedWholeCAMMemory)
    assert not used_cam, "a SortedWholeCAMMemory leaked into the run path"
    # (B) compute genuinely on fly wiring: the VM's ALU calls into THIS rc, whose
    #     fly-routed maps equal the min-flop reference.  Verify on the run's rc.
    map_res = verify_maps(rc)
    maps_linf = max(il for (_fl, il) in map_res.values())
    assert maps_linf == 0, f"fly-routed maps not byte-exact: int-Linf={maps_linf}"
    routing = rc.report()

    steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    wall = time.perf_counter() - t0

    vm_stdout = bytes(vm.io.stdout)
    vm_ax = int(vm.AX[0].round().item()) & _MASK32
    vm_sp = int(vm.SP[0].round().item())
    vm_bp = int(vm.BP[0].round().item())

    # BYTE-EXACT gate: reg + mem L-inf vs the pure-python c4 reference; stdout vs gcc.
    shim = Fp64WholeFullISAVM._CAMemShim(vm)                  # reads through the WORLD
    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    reg_linf = max(abs(vm_ax - (ref_regs["ax"] & _MASK32)),
                   abs(vm_sp - ref_regs["sp"]), abs(vm_bp - ref_regs["bp"]))
    mem_linf = 0
    n_cells = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = shim.load_int(addr, 4)                          # sense the world cell
        n_cells += 1
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    gcc_stdout = gcc_run(util, argv, stdin)

    stats = wm.flight_stats(0)
    prog_dist = stats["total_flight_distance"] - seed_dist
    prog_writes = stats["writes"] - seed_writes
    lanes_identical = all(bool((t == t[0]).all()) for t in (vm.PC, vm.SP, vm.BP, vm.AX))

    result = {
        "kind": kind, "util": util, "n_ops": n_ops, "has_divmod": has_dm,
        "op_counts": dict(op_counts), "steps": steps, "wall_s": wall, "batch": B,
        "register_linf": reg_linf, "memory_linf": mem_linf, "n_ref_mem_cells": n_cells,
        "stdout": vm_stdout, "gcc_stdout": gcc_stdout, "ref_stdout": ref_stdout,
        "stdout_eq_ref": vm_stdout == ref_stdout, "stdout_eq_gcc": vm_stdout == gcc_stdout,
        "all_lanes_identical": lanes_identical,
        "byte_exact": (reg_linf == 0 and mem_linf == 0
                       and vm_stdout == ref_stdout and vm_stdout == gcc_stdout),
        # --- compute-on-wiring (the SAME rc the ALU used) ---
        "used_cam": used_cam,
        "fly_maps_int_linf": maps_linf,
        "fly_maps": {k: v for k, v in map_res.items()},
        "on_wiring": routing["on_wiring"],
        "total_controller_edges": routing["total_controller_edges"],
        "on_wiring_pct": routing["on_wiring_pct"],
        "hop_hist": routing["hop_hist"],
        "external_bypass": routing["external_bypass"],
        # --- memory-in-world flight log ---
        "flight_reads": stats["reads"], "flight_writes": prog_writes,
        "flight_accesses": stats["reads"] + prog_writes,
        "total_flight_distance": stats["total_flight_distance"],
        "program_flight_distance": prog_dist,
        "occupied_cells": stats["occupied_cells"],
    }
    if keep_log and wm.log is not None:
        result["flight_log_head"] = wm.log[seed_log_len:seed_log_len + log_head]
        result["flight_log_total"] = len(wm.log) - seed_log_len
    return result


def _fmt_hop_hist(hist) -> str:
    if not hist:
        return "(none)"
    label = {1: "1-hop(direct)", 2: "2-hop(relay)"}
    return "  ".join(f"{label.get(int(h), f'{h}-hop')}={c}" for h, c in sorted(hist.items()))


def _fmt_addr(a: int) -> str:
    return f"0x{a:x}"


def _print_run(r: dict, full_routing: dict, show_log: bool = False):
    tag = {"grid": "ABSTRACT-GRID", "spatial": "SPATIAL-ARENA"}[r["kind"]]
    print(f"\n[{tag}] util={r['util']}  ({r['n_ops']} ops, "
          f"DIV/MOD={'yes' if r['has_divmod'] else 'no'})   steps={r['steps']}  "
          f"wall={r['wall_s']:.1f}s  B={r['batch']}")

    print("  --- BYTE-EXACT gate (the JOINED system: fly-routed ALU + world memory) ---")
    print(f"    register L-inf = {r['register_linf']}     memory L-inf = {r['memory_linf']} "
          f"({r['n_ref_mem_cells']} ref cells)     lanes_identical={r['all_lanes_identical']}")
    print(f"    stdout == c4-reference : {r['stdout_eq_ref']}")
    print(f"    stdout == gcc -m32     : {r['stdout_eq_gcc']}")
    print(f"    stdout                 : {bytes(r['stdout'])!r}")
    print(f"    ==> {'BYTE-EXACT (L-inf=0)' if r['byte_exact'] else 'FAIL'}")

    print("  --- PROPERTY 1: COMPUTE genuinely ON FLY WIRING (same run object) ---")
    print(f"    fly-routed §593/§591/§574 maps == min-flop reference: "
          f"int-Linf = {r['fly_maps_int_linf']}  "
          f"({'BYTE-EXACT' if r['fly_maps_int_linf'] == 0 else 'FAIL'})")
    for tag2, (fl, il) in r["fly_maps"].items():
        print(f"        {tag2:44s} int-Linf={il}  {'PASS' if il == 0 else 'FAIL'}")
    print(f"    controller compute edges on GENUINE fly wiring = "
          f"{r['on_wiring']}/{r['total_controller_edges']} ({r['on_wiring_pct']:.1f}%)   "
          f"external_bypass={r['external_bypass']}")
    print(f"    FULL controller dataflow on wiring = {full_routing['on_wiring']}/"
          f"{full_routing['total_edges']} ({full_routing['on_wiring_pct']:.1f}%)  "
          f"[{_fmt_hop_hist(full_routing['hop_hist'])}]")

    print("  --- PROPERTY 2: MEMORY genuinely IN THE WORLD (same run object) ---")
    print(f"    used_cam = {r['used_cam']}   (vm.mem = World+FlyAgent; "
          f"no SortedWholeCAMMemory in the run path)")
    print(f"    world flight log: reads={r['flight_reads']}  writes={r['flight_writes']}  "
          f"accesses={r['flight_accesses']}  occupied world cells={r['occupied_cells']}")
    unit = "pointer-steps" if r["kind"] == "grid" else "tiles (Σ Manhattan)"
    print(f"    total program flight distance = {r['program_flight_distance']:,.0f} {unit}")
    if show_log and "flight_log_head" in r:
        print(f"    FLIGHT LOG (first {len(r['flight_log_head'])} of "
              f"{r['flight_log_total']} program memory accesses):")
        print(f"        {'#':>3s} {'op':5s} {'addr':>12s} {'value':>12s} "
              f"{'from':>10s} {'to':>10s} {'dist':>12s}")
        for i, fr in enumerate(r["flight_log_head"]):
            print(f"        {i:3d} {fr.op:5s} {_fmt_addr(fr.addr):>12s} "
                  f"{fr.value:>12d} {_fmt_addr(fr.from_pos):>10s} "
                  f"{_fmt_addr(fr.to_pos):>10s} {fr.distance:>12.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default="rev")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--spatial", action="store_true")
    ap.add_argument("--all", action="store_true", help="rev + sort (grid)")
    ap.add_argument("--all-modes", action="store_true",
                    help="also run the spatial-arena version of each util")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--arena-w", type=int, default=1 << 16)
    ap.add_argument("--log-head", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=200000)
    args = ap.parse_args()

    if args.all:
        utils = ["rev", "sort"]
    else:
        utils = [args.util]
    if not (args.grid or args.spatial):
        args.grid = True
    modes = []
    if args.grid:
        modes.append("grid")
    if args.spatial or args.all_modes:
        modes.append("spatial")

    print("=" * 96)
    print("FLY-IN-ENV — the c4 computer with BOTH its COMPUTE on the fly connectome's")
    print("wiring AND its MEMORY in the environment, in ONE byte-exact run.")
    print("=" * 96)

    # --- build the placement + route the fly-wiring controller ONCE (shared). ---
    print("\n[1] building the placement (study G_vm -> FlyWire neurons) + routing the")
    print("    controller ALU onto genuine fly synapses...")
    t0 = time.time()
    fly, placement, rel, gvm_edges = build_placement()
    full_routing = route_full_controller(fly, gvm_edges, placement)
    rc = RoutedController(fly, placement)
    rep = rc.report()
    print(f"    fly neurons = {fly['n']:,}   placed controller units = {len(placement)}   "
          f"({time.time()-t0:.1f}s)")
    print(f"    FULL controller dataflow on GENUINE fly wiring = {full_routing['on_wiring']}/"
          f"{full_routing['total_edges']} ({full_routing['on_wiring_pct']:.1f}%)  "
          f"[{_fmt_hop_hist(full_routing['hop_hist'])}]  bypass={full_routing['external_bypass']}")
    print(f"    concrete weighted primitives on wiring = {rep['on_wiring']}/"
          f"{rep['total_controller_edges']} ({rep['on_wiring_pct']:.1f}%)  "
          f"[{_fmt_hop_hist(rep['hop_hist'])}]  bypass={rep['external_bypass']}")

    all_ok = True
    for util in utils:
        for kind in modes:
            r = run_fly_in_env_util(rc, kind, util, B=args.batch,
                                    max_steps=args.max_steps,
                                    keep_log=(kind == "grid"), arena_w=args.arena_w,
                                    log_head=args.log_head)
            _print_run(r, full_routing, show_log=(kind == "grid"))
            both = (r["byte_exact"] and r["fly_maps_int_linf"] == 0
                    and not r["used_cam"])
            all_ok = all_ok and both

    print("\n" + "=" * 96)
    print(f"VERDICT: fly-routed COMPUTE + world MEMORY, ONE run -> "
          f"{'ALL BYTE-EXACT, BOTH properties confirmed' if all_ok else 'FAIL'}")
    print("  HONEST: simulation — the world is a byte-cell array + moving-pointer agent")
    print("  (no aerodynamic flight), and we impose our min-flop weights on the fly")
    print("  TOPOLOGY (its wiring, not its biological synapse strengths).  The compute")
    print("  rides genuine fly synapses (maps L-inf=0) and every byte lives in the world")
    print("  (no CAM).  Golden untouched (analysis/ only).")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
