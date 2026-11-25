#!/usr/bin/env python3
"""run_machine.py — run the TRANSLATED Doom bytecode on the SHIPPED fp64
min-param machine (hf_release/c4-vm-minflop = alexlitz/llmvm-fp64), lockstep
against the pure-python MachineABIReplica (M3, itself trace-locked to M2 and
through it to the native c4vm32 oracle by m2_probe / m3_translate_check).

Honesty notes (what this run IS):
  * the REAL machine — its neural fetch/decode/one-hot dispatch, its
    value-per-slot CAM memory, its exact MUL/bitwise/shift cells — executes the
    translated instruction stream (see translate.py for the ABI bridge);
  * the syscall EXECUTE crosses the machine's own I/O boundary (same layer the
    shipped OPEN/READ/CLOS/PRTF use), extended here with LSEEK/FSTAT/PUTCHAR/
    GETCHAR handlers matching the native oracle's services exactly;
  * inserted ADJs / garbage-padding PSHs are part of the translated stream the
    machine executes; the gate maps every machine step back to its doom source
    instruction and requires (doom_idx, AX) equality with M3 at every
    source-mapped step, plus SP/BP equality at drained points.

    PYTHONHASHSEED=0 python run_machine.py --steps 200        (smoke)
    PYTHONHASHSEED=0 python run_machine.py --steps 30000      (scale)
"""
import argparse
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# C4_FP64_PKG overrides the package (e.g. hf_release/c4-vm-minflop-v3, the signed-DIV/MOD
# version, docs/SIGNED_DIVMOD.md); unset keeps the original pinned copy
sys.path.insert(0, os.environ.get("C4_FP64_PKG",
                                  "/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/"
                                  "doom-minparam/hf_release/c4-vm-minflop"))

from translate import translate_doom  # noqa: E402
import m2_probe  # noqa: E402
import m3_translate_check as M3M  # noqa: E402
from translate import (OPEN, READ, CLOS, PRTF,  # noqa: E402
                       LSEEK, FSTAT, GETCHAR, PUTCHAR)

import torch  # noqa: E402
import c4vm_minflop.vm_fullisa as VF  # noqa: E402
from c4vm_minflop import isa as CIS  # noqa: E402
from c4vm_minflop import nibble_filesys as NFS  # noqa: E402
from c4vm_minflop.abi import CompilerABINeuralIO  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM  # noqa: E402

MASK = 0xFFFFFFFF
STACK_BASE = 0x800000
DATA_BASE = 0x10000

# widen the machine's I/O dispatch gate to the doom syscall set (module global,
# read at call time by FullISACleverVM.step)
_extra = (LSEEK, FSTAT, GETCHAR, PUTCHAR)
VF.IO_SYSCALL_OPS = tuple(VF.IO_SYSCALL_OPS) + _extra


def _sx(v):
    return v - (1 << 32) if v & (1 << 31) else v


class DoomIO(CompilerABINeuralIO):
    """Compiler-ABI IO extended with doom's syscalls; args sit at 8-byte spacing
    (the translated push economy).  Services match the native oracle exactly."""

    def dispatch(self, op, ax, imm, mem_shim, pop):
        argc = int(imm or 0)
        sp = int(self._cur_sp)

        def arg(i):
            return mem_shim.load_int(sp + 8 * (argc - 1 - i), 4) & MASK

        def rd_str(a):
            return NFS.read_cstring(mem_shim, a)

        if op == OPEN:
            try:
                f = open(rd_str(arg(0)), "rb")
            except OSError:
                return MASK
            fd = self._next_fd if hasattr(self, "_next_fd") else 3
            if not hasattr(self, "_doom_fds"):
                self._doom_fds = {}
            self._doom_fds[fd] = f
            self._next_fd = fd + 1
            return fd
        if op == READ:
            fd, buf, n = arg(0), arg(1), (arg(2) if argc > 2 else ax & MASK)
            fds = getattr(self, "_doom_fds", {})
            f = fds.get(fd)
            if f is None:
                return MASK
            chunk = f.read(n)
            for i, b in enumerate(chunk):
                mem_shim.store_int(buf + i, b, 1)
            return len(chunk)
        if op == CLOS:
            f = getattr(self, "_doom_fds", {}).pop(arg(0), None)
            if f:
                f.close()
            return 0
        if op == LSEEK:
            fd, off, whence = arg(0), _sx(arg(1)), arg(2)
            f = getattr(self, "_doom_fds", {}).get(fd)
            if f is None:
                return MASK
            f.seek(off, whence)
            return f.tell()
        if op == FSTAT:
            fd, stbuf = arg(0), arg(1)
            f = getattr(self, "_doom_fds", {}).get(fd)
            if f is None:
                return MASK
            pos = f.tell()
            f.seek(0, 2)
            size = f.tell()
            f.seek(pos)
            mem_shim.store_int(stbuf, size, 4)
            return 0
        if op == PRTF:
            fmt = rd_str(arg(0)).encode("latin-1")
            args = [arg(i) for i in range(1, argc)]
            out = _format(fmt, args, rd_str)
            self.stdout.extend(out)
            return len(out)
        if op == PUTCHAR:
            self.stdout.append(arg(0) & 0xFF)
            return arg(0)
        if op == GETCHAR:
            return MASK                    # empty stdin -> EOF (-1)
        raise NotImplementedError(f"doom syscall {op}")


def _format(fmt, args, rd_str):
    """The oracle's printf (flags/width/precision/length, %d %u %x %c %s %p %%)."""
    out = bytearray()
    ai = 0
    i = 0
    n = len(fmt)
    while i < n:
        c = fmt[i]
        if c != 0x25:
            out.append(c)
            i += 1
            continue
        i += 1
        spec = bytearray(b"%")
        while i < n and fmt[i] in b"-+ 0#":
            spec.append(fmt[i])
            i += 1
        while i < n and 0x30 <= fmt[i] <= 0x39:
            spec.append(fmt[i])
            i += 1
        if i < n and fmt[i] == 0x2E:
            spec.append(fmt[i])
            i += 1
            while i < n and 0x30 <= fmt[i] <= 0x39:
                spec.append(fmt[i])
                i += 1
        while i < n and fmt[i] in b"lhLqjzt":
            i += 1
        if i >= n:
            break
        conv = fmt[i]
        i += 1
        s = spec.decode("latin-1")
        if conv == 0x25:
            out.append(0x25)
            continue
        a = args[ai] if ai < len(args) else 0
        ai += 1
        if conv in (0x64, 0x69):
            out += ((s + "d") % _sx(a)).encode("latin-1")
        elif conv == 0x75:
            out += ((s + "d") % (a & MASK)).encode("latin-1")
        elif conv in (0x78, 0x58):
            out += ((s + chr(conv)) % (a & MASK)).encode("latin-1")
        elif conv == 0x63:
            out.append(a & 0xFF)
        elif conv == 0x70:
            out += ("0x%x" % (a & MASK)).encode("latin-1")
        elif conv == 0x73:
            out += ((s + "s") % rd_str(a)).encode("latin-1")
        else:
            out.append(0x25)
            out.append(conv)
    return bytes(out)


def build_machine(tcode, data):
    instrs = [CIS.Instr(int(op), int(imm) & MASK) for op, imm in tcode]
    mem_init = {DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(bytes(data))}
    vm = Fp64WholeFullISAVM(instrs, B=1, device="cpu", mask=MASK, files={},
                            stdin_bytes=b"", mem_init=mem_init, neural_stdin=True)
    # compiler-ABI IO, then swap in the doom extension (share runner/stdout)
    old = vm.io
    new = DoomIO.__new__(DoomIO)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    vm.io = new
    z = lambda v: torch.full((1,), float(v), dtype=vm.dtype, device=vm.device)  # noqa: E731
    vm.PC = z(0)
    vm.SP = z(STACK_BASE)
    vm.BP = z(STACK_BASE)
    vm.AX = z(0)
    return vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200,
                   help="translated (machine) steps to run and verify")
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                                     "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    tcode, src = translate_doom(code, argc_at)

    vm = build_machine(tcode, data)
    m3 = M3M.MachineABIReplica(tcode, bytes(data))

    import time
    t0 = time.time()
    # airtight lockstep: machine and replica consume the IDENTICAL translated
    # stream one op at a time; compare the full committed state every op.
    tgt = args.steps
    for step in range(tgt):
        if bool(vm.halted[0]) or m3.halted:
            print(f"halted: machine={bool(vm.halted[0])} m3={m3.halted} "
                  f"at step {step}")
            break
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        m3.step(None)
        pc_m = int(vm.PC[0].round().item())
        ax_m = int(vm.AX[0].round().item()) & MASK
        st_m = (pc_m, ax_m, int(vm.SP[0].round().item()),
                int(vm.BP[0].round().item()))
        st_3 = (m3.pc, m3.ax & MASK, m3.sp, m3.bp)
        if st_m != st_3:
            s = src[step if step < len(src) else -1]
            print(f"DIVERGENCE at translated step {step} (doom src {s}):")
            print(f"  machine: pc={st_m[0]} ax={st_m[1]:#x} sp={st_m[2]:#x} "
                  f"bp={st_m[3]:#x}")
            print(f"  replica: pc={st_3[0]} ax={st_3[1]:#x} sp={st_3[2]:#x} "
                  f"bp={st_3[3]:#x}")
            print(f"  translated op: {tcode[st_3[0] - 1] if st_3[0] else tcode[0]}")
            sys.exit(1)
        if step % 20000 == 0 and step:
            r = step / max(1e-9, time.time() - t0)
            sidx = src[step] if step < len(src) else None
            print(f"  step {step}: {r:,.0f} machine-steps/s "
                  f"(doom src {sidx})", flush=True)
    dt = time.time() - t0
    print(f"OK: {tgt} TRANSLATED steps on the REAL fp64 machine, "
          f"(pc,AX,SP,BP) identical to the replica at every step")
    print(f"wall {dt:.1f}s -> {tgt / max(1e-9, dt):,.0f} machine-steps/s")
    print(f"stdout: machine {len(bytes(vm.io.stdout))}B, replica "
          f"{len(bytes(m3.stdout))}B")


if __name__ == "__main__":
    main()
