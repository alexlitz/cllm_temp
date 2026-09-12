#!/usr/bin/env python3
"""gen_doom_journal.py — a DOOM BYTECODE SLICE journal for the WGSL verifier.

Runs the GENUINE python min-flop fp32 runtime (Fp32LimbFullISAVM) on the real
doom bytecode snapshot (552,351 instrs, compiler-ABI syscalls, SP_INIT=0x10000,
stdin "q", pow2 DIV/MOD->SHR/AND strength reduction) for N steps, journaling
per-step post-state. This is the byte-exactness gate for the WGSL cell on the
actual doom instruction mix (BSP walks, fixed-point MUL/SHR, LI/SI pointer
traffic, deep JSR/ENT/LEV).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch
from c4_min import isa
import examples.clever_vm_fullisa as FI
from examples.clever_minflop_fp32_runtime import (
    Fp32LimbFullISAVM, _split32, _join32_int, _MASK32)
from examples.coreutils_on_minflop_cpu import CompilerABINeuralIO, _install_compiler_abi

N_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30000


def _pow2_reduce(ops, imms):
    IMM_OP, DIV_OP, MOD_OP, SHR_OP, AND_OP = 1, 28, 29, 24, 16
    npow = 0
    for i in range(len(ops) - 1):
        o0, m0, o1 = int(ops[i]), int(imms[i]), int(ops[i + 1])
        if o0 == IMM_OP and m0 > 0 and (m0 & (m0 - 1)) == 0:
            if o1 == DIV_OP:
                imms[i] = m0.bit_length() - 1; ops[i + 1] = SHR_OP; npow += 1
            elif o1 == MOD_OP:
                imms[i] = m0 - 1; ops[i + 1] = AND_OP; npow += 1
    return npow


def main():
    from c4_min import nibble_filesys as NFS
    from c4_min.coreutil_selfemu_abi import install_compiler_abi_file_dispatcher
    from c4_min.run_coreutil_selfemu import tag_compiler_syscalls_raw \
        as tag_compiler_syscalls

    def data_segment(data_bytes):
        # value-per-slot byte cells (matches the limb VM memory model)
        return {0x10000 + i: int(b) & 0xFF for i, b in enumerate(data_bytes)}
    # SP_INIT for doom
    import c4_min.nibble_pure_forward as _PF
    import c4_min.nibble_pure_forward_complete as _PFC
    import c4_min.nibble_pure_forward_cached as _PFCa
    sp_init = 0x10000
    _PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = sp_init
    import examples.clever_vm_runtime as _RT
    _RT.SP_INIT = sp_init

    snap = np.load(os.path.join(ROOT, "_doom_bytecode_snapshot.npz"))
    ops, imms, data = list(snap["ops"]), list(snap["imms"]), snap["data"]
    npow = _pow2_reduce(ops, imms)
    install_compiler_abi_file_dispatcher()
    n = len(ops)
    # the snapshot is ALREADY in isa convention (run_doom_checkpoint builds
    # isa.Instr(op, imm) directly from it) — no slot scaling / argc tagging.
    code = [isa.Instr(int(ops[i]), int(imms[i]) & 0xFFFFFFFF) for i in range(n)]
    print(f"[doom] code_len={len(code)} pow2-reduced={npow}", flush=True)

    # data segment as byte cells (value-per-slot model)
    mem_init = {a: int(b) & 0xFF for a, b in enumerate(int(x) for x in data)}

    vm = Fp32LimbFullISAVM(code, B=1, device="cpu", mask=_MASK32,
                           files={}, stdin_bytes=b"q",
                           mem_init=mem_init, neural_stdin=True)
    _install_compiler_abi(vm)
    vm.PChi, vm.PClo = _split32(0, 1, vm.device)
    vm.SPhi, vm.SPlo = _split32(sp_init, 1, vm.device)
    vm.BPhi, vm.BPlo = _split32(sp_init, 1, vm.device)
    vm.AXhi, vm.AXlo = _split32(0, 1, vm.device)

    HOST_OPS = set(FI.IO_SYSCALL_OPS) | {isa.MALC, isa.FREE, isa.MSET, isa.MCMP, 64, 65}
    targets = []
    stdout = []
    steps = 0
    import time
    t0 = time.time()
    while steps < N_STEPS and not bool(vm.halted[0]):
        _pc0 = _join32_int(vm.PChi, vm.PClo)
        op_i = int(vm.code_op[_pc0].item()) if 0 <= _pc0 < len(code) else -1
        host = op_i in HOST_OPS
        if host:
            vm.io._cur_sp = _join32_int(vm.SPhi, vm.SPlo)
        vm.step()
        steps += 1
        stdout.extend(int(b) for b in vm.io.stdout[len(stdout):])
        targets.append([_join32_int(vm.PChi, vm.PClo) & _MASK32,
                        _join32_int(vm.AXhi, vm.AXlo) & _MASK32,
                        _join32_int(vm.SPhi, vm.SPlo) & _MASK32,
                        _join32_int(vm.BPhi, vm.BPlo) & _MASK32,
                        1 if host else 0])
        if steps % 5000 == 0:
            print(f"  {steps} steps, {time.time()-t0:.0f}s, stdout={len(stdout)}",
                  flush=True)
    code_arr = []
    for ins in code:
        v = int(ins.imm) & _MASK32
        code_arr += [int(ins.op) & 0xFF, (v >> 16) & 0xFFFF, v & 0xFFFF]
    # NOTE: code arrays of 552K*3 = 1.66M u32 -> JSON would be huge; split the
    # journal: code goes to a binary .bin (u32 LE), targets to .json.
    import struct
    with open(os.path.join(HERE, "journal", "doom_code.bin"), "wb") as f:
        f.write(struct.pack("<III", len(code), 0, sp_init))
        f.write(np.asarray(code_arr, dtype=np.uint32).tobytes())
    j = {
        "name": f"doom{N_STEPS}",
        "code_len": len(code),
        "pc0": 0, "sp0": sp_init,
        "targets": targets,
        "mem_init": {str(k): v for k, v in mem_init.items()},
        "stdout": stdout,
        "n_steps": len(targets),
        "code_bin": "doom_code.bin",
    }
    with open(os.path.join(HERE, "journal", f"doom{N_STEPS}.json"), "w") as f:
        json.dump(j, f)
    print(f"wrote doom{N_STEPS}.json steps={len(targets)} stdout={len(stdout)} "
          f"host_steps={sum(1 for t in targets if t[4])}", flush=True)


if __name__ == "__main__":
    main()
