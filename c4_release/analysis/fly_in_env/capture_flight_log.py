#!/usr/bin/env python3
r"""capture_flight_log.py — run the SPATIAL fly-in-env (SpatialWorldMemory) on a
short c4 util (default `rev`) and dump the FULL flight log (every read/write with
its 2-D arena position + distance + the c4 op/step context) to an .npz for the
animation (make_fly_video.py).

This reuses the EXACT joined-system builder from run_fly_in_env.py: a
ConnectomeCoupledVM (ALU on genuine fly wiring, 100% on-wiring) whose memory is a
SpatialWorldMemory (every byte in a 2-D world, accessed by a moving fly-agent).
It gates BYTE-EXACT (reg/mem L-inf=0, stdout == c4 reference == gcc) before
dumping, so the animation is of a real byte-exact run — not a mockup.

We also record, for each memory access, the VM's current PC (program counter) and
the c4 opcode being executed, by wrapping the VM's memory read/write so the
flight-log record is tagged with the step's op. This is what the caption shows.

HONEST: simulation — world = byte-cell array, agent = moving (x,y) pointer flying
a Manhattan path (no aerodynamics); we impose our min-flop weights on the fly's
TOPOLOGY. Compute rides real fly synapses (maps L-inf=0); memory lives in the
world (no CAM). Byte-exact is the gate.

Usage:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=... \
  PYTHONPATH=<repo> python analysis/fly_in_env/capture_flight_log.py \
     --util rev --arena-w 4096 --out analysis/videos/_fly_rev.npz
"""
from __future__ import annotations
import argparse, os, sys, time

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_CONN = os.path.join(_REPO, "analysis", "connectome_embed")
_WORLD = os.path.join(_REPO, "analysis", "world_memory")
for p in (_REPO, _CONN, _WORLD):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_on_connectome import (build_placement, route_full_controller,          # noqa: E402
                               RoutedController, make_coupled_vm, verify_maps)
from world import SpatialWorldMemory                                            # noqa: E402
import run_fly_in_env as FIE                                                    # noqa: E402

_MASK32 = 0xFFFFFFFF
DT = torch.float64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default="rev")
    ap.add_argument("--arena-w", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--out", default=os.path.join(_REPO, "analysis", "videos", "_fly_rev.npz"))
    args = ap.parse_args()

    print(f"[1] building placement + routing controller onto fly wiring ...")
    t0 = time.time()
    fly, placement, rel, gvm_edges = build_placement()
    full_routing = route_full_controller(fly, gvm_edges, placement)
    rc = RoutedController(fly, placement)
    rep = rc.report()
    print(f"    fly neurons={fly['n']:,}  placed controller units={len(placement)}  "
          f"on-wiring={rep['on_wiring_pct']:.1f}%  ({time.time()-t0:.1f}s)")

    # --- build the JOINED VM (fly-routed ALU + spatial world memory) with the log on. ---
    import examples.coreutils_on_minflop_cpu as CU
    from examples.coreutils_on_minflop_cpu import (compile_util, ref_trace_compiler_abi,
                                                   gcc_run, STACK_TOP, _sp_of_fp64, _run_to_halt)
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM, SortedWholeCAMMemory

    case = {x[0]: x for x in CU.CASES}[args.util]
    _, argv, stdin = case
    code, mem_init, n_ops, has_dm, op_counts = compile_util(args.util, argv=argv)
    print(f"[2] util={args.util}  {n_ops} ops  DIV/MOD={'yes' if has_dm else 'no'}  "
          f"stdin={stdin!r}")

    B = 1
    vm, wm = FIE.build_fly_in_env_vm(rc, "spatial", code, B, stdin, mem_init,
                                     STACK_TOP, keep_log=True, arena_w=args.arena_w)
    assert not isinstance(vm.mem, SortedWholeCAMMemory)
    seed_log_len = len(wm.log)                       # data-seed accesses = setup
    seed_dist = wm._agents[0].total_distance

    # ---- tag each flight record with the CURRENT PC (so we can caption the op). ----
    # Wrap the agent's read/write to snapshot vm.PC just before the record appends.
    agent = wm._agents[0]
    OPNAMES = _opcode_names()
    pc_tags = []                                     # parallel to wm.log (post-seed)
    _orig_read, _orig_write = agent.read, agent.write

    def _pc_now():
        try:
            return int(vm.PC[0].round().item()) & _MASK32
        except Exception:
            return -1

    def read_tagged(addr):
        pc = _pc_now(); r = _orig_read(addr)
        pc_tags.append(pc); return r

    def write_tagged(addr, value):
        pc = _pc_now(); _orig_write(addr, value)
        pc_tags.append(pc); return

    agent.read = read_tagged
    agent.write = write_tagged

    print("[3] running the joined byte-exact VM (this logs every world access) ...")
    t0 = time.time()
    steps = _run_to_halt(vm, args.max_steps, _sp_of_fp64)
    wall = time.time() - t0

    # ---- BYTE-EXACT gate ----
    vm_stdout = bytes(vm.io.stdout)
    map_res = verify_maps(rc)
    maps_linf = max(il for (_fl, il) in map_res.values())
    shim = Fp64WholeFullISAVM._CAMemShim(vm)
    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(code, args.max_steps, stdin,
                                                           mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    vm_ax = int(vm.AX[0].round().item()) & _MASK32
    reg_linf = max(abs(vm_ax - (ref_regs["ax"] & _MASK32)),
                   abs(int(vm.SP[0].round().item()) - ref_regs["sp"]),
                   abs(int(vm.BP[0].round().item()) - ref_regs["bp"]))
    mem_linf = 0
    for addr in sorted(ref_mem.keys()):
        gv = shim.load_int(addr, 4)
        if gv != (ref_mem[addr] & _MASK32):
            mem_linf = max(mem_linf, abs(int(gv) - int(ref_mem[addr] & _MASK32)))
    gcc_stdout = gcc_run(args.util, argv, stdin)
    byte_exact = (reg_linf == 0 and mem_linf == 0 and maps_linf == 0
                  and vm_stdout == ref_stdout and vm_stdout == gcc_stdout)

    print(f"    steps={steps}  wall={wall:.1f}s  stdout={vm_stdout!r}")
    print(f"    BYTE-EXACT gate: reg_linf={reg_linf} mem_linf={mem_linf} "
          f"fly_maps_linf={maps_linf} stdout==ref={vm_stdout==ref_stdout} "
          f"stdout==gcc={vm_stdout==gcc_stdout}  => {'PASS' if byte_exact else 'FAIL'}")
    assert byte_exact, "NOT byte-exact — refusing to dump a non-exact run"

    # ---- extract the PROGRAM flight log (drop the data-seed prefix). ----
    prog_log = wm.log[seed_log_len:]
    tags = pc_tags[-len(prog_log):] if len(pc_tags) >= len(prog_log) else \
        ([-1] * (len(prog_log) - len(pc_tags)) + pc_tags)
    aw = args.arena_w

    ops, addrs, vals, fx, fy, tx, ty, dist, pcs, opname_idx = ([] for _ in range(10))
    opname_list = []
    for fr, pc in zip(prog_log, tags):
        ops.append(0 if fr.op == "READ" else 1)
        addrs.append(int(fr.addr))
        vals.append(int(fr.value))
        fx.append(int(fr.from_pos) % aw); fy.append(int(fr.from_pos) // aw)
        tx.append(int(fr.to_pos) % aw);   ty.append(int(fr.to_pos) // aw)
        dist.append(float(fr.distance))
        pcs.append(int(pc))
        opn = OPNAMES.get(_op_at_pc(code, pc), "?")
        if opn not in opname_list:
            opname_list.append(opn)
        opname_idx.append(opname_list.index(opn))

    print(f"[4] program flight log: {len(prog_log)} accesses "
          f"(reads={ops.count(0)} writes={ops.count(1)}), "
          f"total dist={wm._agents[0].total_distance - seed_dist:,.0f} tiles, "
          f"occupied world cells={wm._world.occupied(0)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        op=np.array(ops, np.int8), addr=np.array(addrs, np.int64),
        val=np.array(vals, np.int64),
        fx=np.array(fx, np.int32), fy=np.array(fy, np.int32),
        tx=np.array(tx, np.int32), ty=np.array(ty, np.int32),
        dist=np.array(dist, np.float64), pc=np.array(pcs, np.int64),
        opname_idx=np.array(opname_idx, np.int32),
        opname_list=np.array(opname_list, dtype=object),
        arena_w=np.int64(aw), util=np.str_(args.util), steps=np.int64(steps),
        on_wiring_pct=np.float64(rep["on_wiring_pct"]),
        n_placed=np.int64(len(placement)), n_fly=np.int64(fly["n"]),
        byte_exact=np.bool_(byte_exact), stdout=np.bytes_(vm_stdout),
    )
    print(f"[5] wrote {args.out}")


def _opcode_names():
    """Map c4 opcode int -> mnemonic, from the authoritative c4_min.isa (the SAME
    module the coupled VM compiles/decodes through — PC indexes code[pc].op)."""
    from c4_min import isa
    order = ("LEA IMM JMP JSR BZ BNZ ENT ADJ LEV LI LC SI SC PSH OR XOR AND EQ NE "
             "LT GT LE GE SHL SHR ADD SUB MUL DIV MOD OPEN READ CLOS PRTF MALC "
             "FREE MSET MCMP").split()
    names = {}
    for nm in order:
        v = getattr(isa, nm, None)
        if v is not None:
            names[int(v)] = nm
    return names


def _op_at_pc(code, pc):
    """Return the opcode int at program counter pc. PC indexes the instruction
    stream directly (ref tracer: ``ins = code[pc]; op = ins.op``)."""
    try:
        if 0 <= pc < len(code):
            e = code[pc]
            if hasattr(e, "op"):
                return int(e.op)
            return int(e[0]) if isinstance(e, (tuple, list)) else int(e)
    except Exception:
        pass
    return -1


if __name__ == "__main__":
    main()
