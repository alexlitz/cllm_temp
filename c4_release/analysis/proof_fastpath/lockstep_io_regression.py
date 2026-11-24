#!/usr/bin/env python3
"""Regression gate for the lock-step I/O defect (PROOF_OPTIMIZATIONS O2,
``opt-minparam-lockstep-io-cex``), fp64 and fp32 shipped machines.

Program: a 3-iteration printf loop.  Lane 0 boots; lane 1 is seeded with the serial
state k steps ahead (registers + its own memory), exactly as a checkpoint harness
seeds lanes.  Serial truth: the shipped step() at B=1.

  (a) UNGUARDED lock-step (the shipped step, B=2): records the first per-step
      divergence from the serial traces.  This is the defect, kept as a record; on fp64 it
      is the queue counterexample (lane 1's PRTF runs as a no-op).
  (b) GUARDED (analysis/specdecode/lockstep_guard.install_io_guard): must raise
      MixedIOBatch before committing the first step at which a live lane fetches an
      I/O op.  Every state committed before that must equal serial.  The lanes are then
      split into B=1 machines (split_lanes) and run to HALT.  The full per-step traces
      and each lane's stdout must equal the serial run.

PASS = (b) exact for every k.  (a) is reported but does not affect the verdict (it is
expected to diverge).

    python analysis/proof_fastpath/lockstep_io_regression.py --machine fp64|fp32
"""
import argparse
import copy
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "specdecode"))
import lockstep_guard as LG  # noqa: E402
import run_tier2 as RT  # noqa: E402

SRC = r'''
int main() {
  int i; int s;
  i = 0; s = 0;
  while (i < 3) { printf("%d\n", i); s = s + i * 7; i = i + 1; }
  return s;
}
'''
M = 0xFFFFFFFF


def machine(kind):
    api = RT.pkg(kind)
    if kind == "fp64":
        from c4vm_minflop import isa
        from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM as VM
        from c4vm_minflop import abi
    else:
        from c4vm_minflop_fp32 import isa
        from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM as VM
        from c4vm_minflop_fp32 import abi
    assert (isa.OPEN, isa.READ, isa.CLOS, isa.PRTF) == LG.IO_OPS
    code, mem_init = api.compile_c(SRC)

    def new(B):
        vm = VM(code, B=B, device="cpu", mask=abi._MASK32, files={}, stdin_bytes=b"",
                mem_init=mem_init)
        abi._install_compiler_abi(vm)
        if kind == "fp64":
            z = lambda v: torch.full((B,), float(v), dtype=vm.dtype)  # noqa: E731
            vm.PC = z(0); vm.SP = z(abi.STACK_TOP); vm.BP = z(abi.STACK_TOP); vm.AX = z(0)
        else:
            from c4vm_minflop_fp32.fp32_limb import _split32
            vm.PChi, vm.PClo = _split32(0, B, vm.device)
            vm.SPhi, vm.SPlo = _split32(abi.STACK_TOP, B, vm.device)
            vm.BPhi, vm.BPlo = _split32(abi.STACK_TOP, B, vm.device)
            vm.AXhi, vm.AXlo = _split32(0, B, vm.device)
        return vm
    return new


def regs(vm, b):
    if hasattr(vm, "PChi"):
        j = lambda r: (int(getattr(vm, r + "hi")[b].round()) & 0xFFFF) * 65536 + \
            (int(getattr(vm, r + "lo")[b].round()) & 0xFFFF)  # noqa: E731
        return tuple(j(r) & M for r in ("PC", "SP", "BP", "AX"))
    return tuple(int(getattr(vm, r)[b].round().item()) & M for r in ("PC", "SP", "BP", "AX"))


def set_lane(vm, b, st, mem_src):
    """Seed lane b with serial registers st=(pc,sp,bp,ax) and the memory of B=1 vm."""
    if hasattr(vm, "PChi"):
        for r, v in zip(("PC", "SP", "BP", "AX"), st):
            for half, x in (("hi", (v >> 16) & 0xFFFF), ("lo", v & 0xFFFF)):
                t = getattr(vm, r + half).clone(); t[b] = float(x); setattr(vm, r + half, t)
        m, s = vm.mem, mem_src
        m._srt_key[b] = list(s._srt_key[0]); m._srt_vhi[b] = list(s._srt_vhi[0])
        m._srt_vlo[b] = list(s._srt_vlo[0]); m._key_t[b] = None; m._key_dirty[b] = True
    else:
        for r, v in zip(("PC", "SP", "BP", "AX"), st):
            t = getattr(vm, r).clone(); t[b] = float(v); setattr(vm, r, t)
        vm.mem._map[b] = dict(mem_src._map[0]); vm.mem._dirty[b] = True


def drive(vm):
    vm.io._cur_sp = regs(vm, 0)[1]            # the shipped driver line (api.run_c)
    vm.step()


def stdout_of(vm):
    for name in ("stdout", "_stdout", "out"):
        v = getattr(vm.io, name, None)
        if isinstance(v, (bytes, bytearray, list, str)):
            return bytes(v) if not isinstance(v, (list, str)) else str(v)
    return None


def run(kind, k, lead=1):
    new = machine(kind)
    ser = new(1)
    trace, snaps = [regs(ser, 0)], [copy.deepcopy(ser.mem)]
    while not bool(ser.halted[0]) and len(trace) < 5000:
        drive(ser)
        trace.append(regs(ser, 0)); snaps.append(copy.deepcopy(ser.mem))
    ser_out = stdout_of(ser)
    n = len(trace) - 1
    rec = dict(machine=kind, k=k, lane_ahead=lead, serial_steps=n)
    offs = (0, k) if lead == 1 else (k, 0)
    # (a) unguarded
    vm = new(2)
    set_lane(vm, lead, trace[k], snaps[k])
    first = None
    for t in range(n - k):
        drive(vm)
        if (regs(vm, 0), regs(vm, 1)) != (trace[t + 1 + offs[0]], trace[t + 1 + offs[1]]):
            first = dict(step=t, batched=(regs(vm, 0), regs(vm, 1)),
                         serial=(trace[t + 1 + offs[0]], trace[t + 1 + offs[1]]))
            break
    rec["unguarded_first_divergence"] = first
    # (b) guarded + serial fallback
    vm = LG.install_io_guard(new(2))
    set_lane(vm, lead, trace[k], snaps[k])
    lanes_trace = [[], []]
    raised = None
    t = 0
    ok_before = True
    while t < n - k:
        try:
            drive(vm)
        except LG.MixedIOBatch as e:
            raised = dict(step=t, lanes=e.lanes, ops=e.ops)
            break
        for b, off in ((0, offs[0]), (1, offs[1])):
            lanes_trace[b].append(regs(vm, b))
            ok_before &= regs(vm, b) == trace[t + 1 + off]
        t += 1
    rec["guard_raised"] = raised
    rec["guarded_states_before_raise_equal_serial"] = bool(ok_before)
    full_ok = ok_before and raised is not None
    if raised is not None:
        singles = LG.split_lanes(vm, lambda: new(1))
        for b, (v1, off) in enumerate(zip(singles, offs)):
            while not bool(v1.halted[0]) and len(lanes_trace[b]) + off < n + 10:
                drive(v1)
                lanes_trace[b].append(regs(v1, 0))
            want = trace[1 + off:]
            got = lanes_trace[b]
            full_ok &= got[:len(want)] == want and bool(v1.halted[0])
            rec[f"lane{b}_final_trace_equal_serial"] = got[:len(want)] == want
            o = stdout_of(v1)
            rec[f"lane{b}_stdout"] = None if o is None else str(o)[-40:]
            full_ok &= (o == ser_out)
    rec["serial_stdout"] = None if ser_out is None else str(ser_out)[-40:]
    rec["guarded_ok"] = bool(full_ok)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="fp64", choices=["fp64", "fp32"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 5])
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = [run(a.machine, k, lead) for k in a.k for lead in (1, 0)]
    for r in res:
        print(json.dumps(r, default=str))
    json.dump(res, open(os.path.join(HERE, f"results_lockstep_io_{a.machine}.json"), "w"),
              indent=1, default=str)
    unguarded = [r["k"] for r in res if r["unguarded_first_divergence"]]
    if all(r["guarded_ok"] for r in res):
        print(f"PROOF_RESULT: PROVEN [{a.machine}] guarded lock-step (install_io_guard + "
              f"split_lanes) equals the serial B=1 runs per step to HALT for k={a.k} "
              f"(guard raised before every I/O step: {[r['guard_raised'] for r in res]}); "
              f"the unguarded shipped step diverges silently for k={unguarded}")
        return 0
    print(f"PROOF_RESULT: REFUTED [{a.machine}] guarded run != serial: "
          f"{[(r['k'], r['guard_raised'], r['guarded_states_before_raise_equal_serial']) for r in res if not r['guarded_ok']]}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
