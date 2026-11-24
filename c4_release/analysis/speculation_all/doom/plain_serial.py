#!/usr/bin/env python3
"""Plain baseline: the shipped fp64 machine + the driver-side shim (B=1, CPU, 1 thread),
restored from the same machine checkpoint, stepping with ``vm.step()`` exactly as the
continuous run does (no reference interpreter in the timed loop).  Prints steps/s and
compares the end registers with the draft (sanity only)."""
import json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
sys.path.insert(0, HERE)
import torch
torch.set_num_threads(1)
import run_machine_bc as RB
import doom_draft as D
from doom_verify import host_state
n = int(sys.argv[1]); ck_path = sys.argv[2]; out = sys.argv[3]
RB.use_machine("fp64")
tcode, _src, data = D.load_program()
cwd = os.getcwd(); os.chdir(D.WAD_DIR)                       # checkpoint fds are './doom1.wad'
vm, _ref = RB.build(tcode, data, mem="shim")
ck = RB.load_checkpoint(ck_path, vm)                          # asserts the machine digest
h0 = host_state()
t0 = time.perf_counter()
for _ in range(n):
    vm.io._cur_sp = RB.ADAPTER.regs(vm)[2]
    vm.step()
dt = time.perf_counter() - t0
os.chdir(cwd)
dr = D.seed_draft(D.make_draft_class(), tcode, data, ck)
for _ in range(n):
    dr.step(None)
regs = RB.ADAPTER.regs(vm)
rep = dict(path="plain: shipped fp64 machine + shim, B=1, CPU 1 thread, vm.step() per step",
           checkpoint=ck_path, tsteps_abs=ck["tsteps_abs"], steps=n, seconds=dt,
           steps_per_s=n / dt, end_regs=regs,
           end_regs_equal_draft=tuple(regs) == (dr.pc, dr.ax & D.MASK, dr.sp, dr.bp),
           host_start=h0, host_end=host_state())
print(json.dumps(rep, indent=1))
json.dump(rep, open(out, "w"), indent=1)
