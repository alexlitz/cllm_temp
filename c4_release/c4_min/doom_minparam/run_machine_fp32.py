#!/usr/bin/env python3
"""run_machine_fp32.py — run the TRANSLATED Doom bytecode on the SHIPPED fp32
min-param machine (hf_release/c4-vm-minflop-fp32 = alexlitz/llmvm-fp32), in
airtight lockstep against the same MachineABIReplica (M3) the fp64 run used.

Mirrors run_machine.py (the fp64 twin, 500K steps byte-exact at 646 steps/s)
with the limb-machine adapter:
  * registers are SPLIT hi/lo 16-bit halves (PChi/PClo, SPhi/SPlo, BPhi/BPlo,
    AXhi/AXlo) — seeded via _split32, read back via _join32_int;
  * the IO_SYSCALL_OPS widening (LSEEK/FSTAT/GETCHAR/PUTCHAR) patches the name
    fp32_limb imported from vm_fullisa (a module-global read at call time);
  * the rd_str double-decode bug that killed the fp64 long run is fixed here
    from birth: read_cstring returns str; PRTF formats encode("latin-1") once
    so the bytes-based _format works.

Honesty scope (same as fp64): the REAL machine executes the translated stream
with its neural fetch/decode/one-hot dispatch, limb-split fp32 datapath and
HalfLimbCAMMemory; syscalls cross the machine's own I/O boundary.  The gate
requires (pc, AX, SP, BP), halt status and stdout equality with the replica at
EVERY step. It does not compare every memory cell or produce a framebuffer.

    PYTHONHASHSEED=0 python run_machine_fp32.py --steps 200
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE_ROOT = Path(__file__).resolve().parents[3]
_common_dir = subprocess.check_output(
    ['git', '-C', str(WORKTREE_ROOT), 'rev-parse', '--git-common-dir'], text=True).strip()
REPO_ROOT = (WORKTREE_ROOT / _common_dir).resolve().parent
PACKAGE_ROOT = Path(os.environ.get('LLMVM_FP32_PACKAGE',
    str(WORKTREE_ROOT / 'hf_release/c4-vm-minflop-fp32')))
if not PACKAGE_ROOT.is_dir() and 'LLMVM_FP32_PACKAGE' not in os.environ:
    PACKAGE_ROOT = REPO_ROOT / '.claude/worktrees/pkg-fp32/hf_release/c4-vm-minflop-fp32'
# llmvm-mixed (docs/LLMVM_MIXED.md): LLMVM_RUNTIME=mixed runs the local variant package
# hf_release/c4-vm-minflop-mixed (fp32 limbs + the fp64 package's MUL/SHR/DIV/MOD cells).  Its
# module c4vm_minflop_mixed is registered under the fp32 package's module name, and
# Fp32LimbFullISAVM is bound to its MixedFullISAVM (exactly what the package's api.py does).
RUNTIME = os.environ.get('LLMVM_RUNTIME', 'fp32')
if RUNTIME == 'mixed':
    PACKAGE_ROOT = Path(os.environ.get('LLMVM_MIXED_PACKAGE',
        str(WORKTREE_ROOT / 'hf_release/c4-vm-minflop-mixed')))
sys.path.insert(0, HERE)
sys.path.insert(0, str(PACKAGE_ROOT))
if RUNTIME == 'mixed':
    import importlib as _il
    _mx = _il.import_module('c4vm_minflop_mixed')
    sys.modules['c4vm_minflop_fp32'] = _mx
    for _m in ('fp32_limb', 'isa', 'nibble_filesys', 'abi', 'vm_fullisa', 'mixed'):
        sys.modules['c4vm_minflop_fp32.' + _m] = _il.import_module('c4vm_minflop_mixed.' + _m)
    sys.modules['c4vm_minflop_fp32.fp32_limb'].Fp32LimbFullISAVM = \
        sys.modules['c4vm_minflop_fp32.mixed'].MixedFullISAVM

from translate import translate_doom  # noqa: E402
import m3_translate_check as M3M      # noqa: E402
from translate import (OPEN, READ, CLOS, PRTF,  # noqa: E402
                       LSEEK, FSTAT, GETCHAR, PUTCHAR)

import torch                         # noqa: E402
import c4vm_minflop_fp32.fp32_limb as FL   # noqa: E402
from c4vm_minflop_fp32 import isa as CIS   # noqa: E402
from c4vm_minflop_fp32 import nibble_filesys as NFS  # noqa: E402
from c4vm_minflop_fp32.abi import CompilerABINeuralIO  # noqa: E402
from c4vm_minflop_fp32.fp32_limb import (  # noqa: E402
    Fp32LimbFullISAVM, _split32, _join32_int)

MASK = 0xFFFFFFFF
STACK_BASE = 0x800000
DATA_BASE = 0x10000

# widen the machine's I/O dispatch gate (fp32_limb imported the tuple by NAME
# from vm_fullisa, and step() reads the module global at call time)
_extra = (LSEEK, FSTAT, GETCHAR, PUTCHAR)
FL.IO_SYSCALL_OPS = tuple(dict.fromkeys((*FL.IO_SYSCALL_OPS, *_extra)))


def _sx(v):
    return v - (1 << 32) if v & (1 << 31) else v


class DoomIO(CompilerABINeuralIO):
    """Compiler-ABI IO extended with doom's syscalls; args at 8-byte spacing
    (the translated push economy).  Services match the native oracle exactly."""

    def dispatch(self, op, ax, imm, mem_shim, pop):
        argc = int(imm or 0)
        sp = int(self._cur_sp)

        def arg(i):
            return mem_shim.load_int(sp + 8 * (argc - 1 - i), 4) & MASK

        def rd_str(a):
            return NFS.read_cstring(mem_shim, a)   # returns str (latin-1)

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
            f = getattr(self, "_doom_fds", {}).get(fd)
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
            fmt = rd_str(arg(0)).encode("latin-1")   # bytes for _format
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
    vm = Fp32LimbFullISAVM(instrs, B=1, device="cpu", mask=MASK, files={},
                           stdin_bytes=b"", mem_init=mem_init, neural_stdin=True)
    # compiler-ABI IO, then swap in the doom extension (shared stdout state)
    old = vm.io
    new = DoomIO.__new__(DoomIO)
    new.__dict__.update(old.__dict__)
    new._doom_fds = {}
    new._next_fd = 3
    vm.io = new
    vm.PChi, vm.PClo = _split32(0, vm.B, vm.device)
    vm.SPhi, vm.SPlo = _split32(STACK_BASE, vm.B, vm.device)
    vm.BPhi, vm.BPlo = _split32(STACK_BASE, vm.B, vm.device)
    vm.AXhi, vm.AXlo = _split32(0, vm.B, vm.device)
    return vm


def _st(vm):
    return (_join32_int(vm.PChi, vm.PClo),
            _join32_int(vm.AXhi, vm.AXlo) & MASK,
            _join32_int(vm.SPhi, vm.SPlo),
            _join32_int(vm.BPhi, vm.BPlo))


def validate_steps(vm, replica, tcode, source_map, steps, *, state_of=_st,
                   progress_every=2000, checkpoint=None):
    """Compare every executed transition, including halt and stdout.

    Source indices refer to the PC before the transition, not the execution
    count: branches and translator-inserted instructions make those differ.
    Injection of state_of permits small harness regression tests, not alternate
    datapaths in the real-machine CLI.
    """
    if steps < 0:
        raise ValueError('steps must be nonnegative')
    counts = Counter()
    result = dict(ok=True, complete=False, requested_steps=steps, executed_steps=0,
                  verified_steps=0, source_steps=0, inserted_steps=0,
                  first_divergence=None)
    started = time.perf_counter()

    def compare(before_pc=None):
        state = state_of(vm)
        expected = (replica.pc, replica.ax & MASK, replica.sp, replica.bp)
        machine_halted = bool(vm.halted[0])
        if (state == expected and machine_halted == bool(replica.halted)
                and bytes(vm.io.stdout) == bytes(replica.stdout)):
            return True
        result['ok'] = False
        result['first_divergence'] = dict(
            executed_steps=result['executed_steps'], before_pc=before_pc,
            source_pc=source_map[before_pc] if before_pc is not None else None,
            instruction=tcode[before_pc] if before_pc is not None else None,
            machine_state=state, replica_state=expected,
            machine_halted=machine_halted, replica_halted=bool(replica.halted),
            machine_stdout_hex=bytes(vm.io.stdout).hex(),
            replica_stdout_hex=bytes(replica.stdout).hex())
        return False

    if compare():
        for _ in range(steps):
            if bool(vm.halted[0]):
                break
            before_pc = int(replica.pc)
            vm.io._cur_sp = state_of(vm)[2]
            vm.step()
            replica.step(None)
            result['executed_steps'] += 1
            if not compare(before_pc):
                break
            result['verified_steps'] += 1
            counts[str(tcode[before_pc][0])] += 1
            result['source_steps' if source_map[before_pc] is not None
                   else 'inserted_steps'] += 1
            if progress_every and result['verified_steps'] % progress_every == 0:
                elapsed = time.perf_counter() - started
                print(f"  step {result['verified_steps']}: "
                      f"{result['verified_steps']/elapsed:,.1f} machine-steps/s "
                      f"(translated pc {before_pc}, doom src {source_map[before_pc]})",
                      flush=True)
                if checkpoint:
                    checkpoint({**result, 'run_seconds': elapsed,
                                'opcode_counts': dict(counts)})
    elapsed = time.perf_counter() - started
    result.update(complete=True, run_seconds=elapsed,
                  verified_steps_per_second=result['verified_steps']/max(1e-9, elapsed),
                  machine_state=state_of(vm),
                  replica_state=(replica.pc, replica.ax & MASK, replica.sp, replica.bp),
                  halted=bool(vm.halted[0]), stdout_bytes=len(bytes(vm.io.stdout)),
                  stdout_equal=bytes(vm.io.stdout) == bytes(replica.stdout),
                  opcode_counts=dict(counts),
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--pkl', type=Path, default=REPO_ROOT /
                    'c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl')
    ap.add_argument('--report', type=Path)
    args = ap.parse_args()
    if args.steps < 0:
        ap.error('--steps must be nonnegative')
    with args.pkl.open('rb') as handle:
        d = pickle.load(handle)
    code, data, argc_at = d['code'], d['data'], d['argc_at']
    tcode, src = translate_doom(code, argc_at)
    started = time.perf_counter()
    vm = build_machine(tcode, data)
    replica = M3M.MachineABIReplica(tcode, bytes(data))
    metadata = dict(
        scope='Real fp32 limb machine versus translated-ABI replica; no framebuffer gate',
        device='cpu', torch_threads=torch.get_num_threads(),
        input_sha256=hashlib.sha256(args.pkl.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fp32_limb_sha256=hashlib.sha256(Path(FL.__file__).read_bytes()).hexdigest(),
        package_path=str(PACKAGE_ROOT), translated_code_words=len(tcode),
        build_seconds=time.perf_counter()-started)

    def save(result):
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({**metadata, **result}, indent=2)+'\n')

    result = validate_steps(vm, replica, tcode, src, args.steps, checkpoint=save)
    save(result)
    print(json.dumps(result, indent=2))
    return 0 if result['ok'] else 1


if __name__ == "__main__":
    raise SystemExit(main())
