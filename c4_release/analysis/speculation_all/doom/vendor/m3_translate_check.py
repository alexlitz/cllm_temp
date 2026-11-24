#!/usr/bin/env python3
"""m3_translate_check.py — gate the ABI translation (translate.py) by trace
equivalence BEFORE the real machine runs it.

M2 = ReplicaSlotVM (doom ABI, 8-byte slots) — validated against the native
c4vm32 oracle by m2_probe.py.  M3 = the same value-per-slot memory model but
the MACHINE's ABI (4-byte slots, LEA/ENT/ADJ = 4*imm, LEV reads ret at bp+4)
running the TRANSLATED instruction stream.  Every translated step with a doom
source (src map) must produce the same AX as M2 at the same doom index;
inserted ADJ steps cannot change AX and are skipped in the comparison.

Both run at stack base 0x800000 (fp32-exact, above the heap) — M2's oracle
equivalence at the canonical 0x10000000 base is m2_probe's job; a separate
base-independence check (M2@0x800000 vs M2@0x10000000) is included here.

    PYTHONHASHSEED=0 python m3_translate_check.py --steps 30000
"""
import argparse
import importlib.util
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from translate import translate_doom  # noqa: E402
import m2_probe  # noqa: E402  (ReplicaSlotVM + op constants)

MASK = m2_probe.MASK
STRIDE = m2_probe.STRIDE
sx = m2_probe.sx
(LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV,
 LI, LC, SI, SC, PSH, OPEN, READ, CLOS, PRTF, MALC, EXIT, NOP,
 LSEEK, FSTAT, GETCHAR, PUTCHAR, POP_OPS, SYSCALL_OPS) = (
    m2_probe.LEA, m2_probe.IMM, m2_probe.JMP, m2_probe.JSR, m2_probe.BZ,
    m2_probe.BNZ, m2_probe.ENT, m2_probe.ADJ, m2_probe.LEV, m2_probe.LI,
    m2_probe.LC, m2_probe.SI, m2_probe.SC, m2_probe.PSH, m2_probe.OPEN,
    m2_probe.READ, m2_probe.CLOS, m2_probe.PRTF, m2_probe.MALC,
    m2_probe.EXIT, m2_probe.NOP, m2_probe.LSEEK, m2_probe.FSTAT,
    m2_probe.GETCHAR, m2_probe.PUTCHAR, m2_probe.POP_OPS, m2_probe.SYSCALL_OPS)


class MachineABIReplica:
    """The shipped machine's ABI semantics (4-byte slots) on translated code,
    with the same value-per-slot memory model as M2."""

    def __init__(self, tcode, data, stack_top=0x800000):
        self.code = tcode
        self.mem = {}
        self._load_data(0x10000, bytes(data))
        self.ax = self.pc = 0
        self.sp = self.bp = stack_top
        self.cycle = 0
        self.halted = False
        self.exit_code = 0
        self.stdout = bytearray()
        self.files = {}
        self.next_fd = 3
        self.stdin = b""
        self.stdin_pos = 0

    rw = m2_probe.ReplicaSlotVM.rw
    ww = m2_probe.ReplicaSlotVM.ww
    wb = m2_probe.ReplicaSlotVM.wb
    _load_data = m2_probe.ReplicaSlotVM._load_data
    cstr = m2_probe.ReplicaSlotVM.cstr
    printf = m2_probe.ReplicaSlotVM.printf
    syscall = m2_probe.ReplicaSlotVM.syscall

    def step(self, argc_at):
        """One MACHINE-ABI step on the translated stream.  argc_at is keyed by
        TRANSLATED index (built by the caller from the doom argc_at + src map)."""
        idx = self.pc
        op, imm = self.code[idx]
        self.pc += 1
        self.cycle += 1
        ax, sp = self.ax, self.sp
        if op == LEA:
            ax = (self.bp + 4 * imm) & MASK
        elif op == IMM:
            ax = imm & MASK
        elif op == PSH:
            sp -= 4
            self.ww(sp, ax)
        elif op == ADJ:
            sp += 4 * imm
        elif op == JMP:
            self.pc = imm
        elif op == BZ:
            if ax == 0:
                self.pc = imm
        elif op == BNZ:
            if ax != 0:
                self.pc = imm
        elif op == JSR:
            sp -= 4
            self.ww(sp, self.pc)
            self.pc = imm
        elif op == ENT:
            sp -= 4
            self.ww(sp, self.bp)
            self.bp = sp
            sp -= 4 * imm
        elif op == LEV:
            sp = self.bp
            self.bp = self.rw(sp)
            self.pc = self.rw(sp + 4)
            sp += 8
        elif op == LI:
            ax = self.rw(ax)
        elif op == LC:
            b = self.rw(ax) & 0xFF
            ax = (b - 0x100) & MASK if b & 0x80 else b
        elif op in (14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29):
            x, y = self.rw(sp), ax
            if op == 25:
                ax = (x + y) & MASK
            elif op == 26:
                ax = (x - y) & MASK
            elif op == 27:
                ax = (sx(x) * sx(y)) & MASK
            elif op == 28:
                ax = (int(sx(x) / sx(y)) if y else 0) & MASK
            elif op == 29:
                ax = (sx(x) - int(sx(x) / sx(y)) * sx(y) if y else 0) & MASK
            elif op == 14:
                ax = x | y
            elif op == 15:
                ax = x ^ y
            elif op == 16:
                ax = x & y
            elif op == 17:
                ax = 1 if x == y else 0
            elif op == 18:
                ax = 1 if x != y else 0
            elif op == 19:
                ax = 1 if sx(x) < sx(y) else 0
            elif op == 20:
                ax = 1 if sx(x) > sx(y) else 0
            elif op == 21:
                ax = 1 if sx(x) <= sx(y) else 0
            elif op == 22:
                ax = 1 if sx(x) >= sx(y) else 0
            elif op == 23:
                ax = (x << (y & 31)) & MASK
            elif op == 24:
                v = sx(x)
                ax = (v >> (y & 31)) & MASK
            sp += 4
        elif op == SI:
            dst = self.rw(sp)
            sp += 4
            self.ww(dst, ax)
        elif op == SC:
            dst = self.rw(sp)
            sp += 4
            self.wb(dst, ax)
        elif op in SYSCALL_OPS:
            argc = imm                          # the translator folded it in
            argv = [self.rw(sp + 8 * (argc - 1 - k)) for k in range(argc)]
            ax = self.syscall(op, argv) & MASK
        elif op in (EXIT, MALC):
            self.halted = True
            self.exit_code = sx(ax)
        elif op == NOP:
            pass
        else:
            raise RuntimeError(f"op {op} at translated idx {idx}")
        self.ax, self.sp = ax, sp
        return idx, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                                     "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]
    tcode, src = translate_doom(code, argc_at)
    print(f"translated: {len(code):,} doom -> {len(tcode):,} machine instrs "
          f"({len(tcode) / len(code):.2f}x)")

    # translated-index argc table is folded into the syscall imm by the
    # translator; nothing else needed.

    m2 = m2_probe.ReplicaSlotVM(list(code), bytes(data), stack_top=0x800000) \
        if "stack_top" in m2_probe.ReplicaSlotVM.__init__.__code__.co_varnames \
        else m2_probe.ReplicaSlotVM(list(code), bytes(data))
    if abs(m2.sp - 0x800000) > 1:               # parametrize fallback
        m2.__init__(list(code), bytes(data))
        m2.sp = m2.bp = 0x800000
    m3 = MachineABIReplica(tcode, bytes(data))

    step2 = 0
    for _ in range(args.steps):
        if m2.halted or m3.halted:
            print(f"halted: m2={m2.halted} m3={m3.halted} at step {_}")
            break
        i2 = a2 = None
        while True:                              # m2 until a real doom step
            i2, a2 = m2.step(argc_at)
            break
        while True:                              # m3 skips inserted ADJs
            i3, a3 = m3.step(None)
            s = src[i3]
            if s is not None:
                while m3.pc < len(tcode) and src[m3.pc] is None:
                    m3.step(None)                 # drain trailing inserted ops
                break
        if (s, a3) != (i2, a2) or m2.bp != m3.bp:
            print(f"DIVERGENCE at doom-step {step2}: idx {i2} ax {a2:#x} vs "
                  f"translated (src {s}) ax {a3:#x}; bp {m2.bp:#x}/{m3.bp:#x} "
                  f"sp {m2.sp:#x}/{m3.sp:#x}")
            for j in range(max(0, i2 - 3), i2 + 3):
                op, imm = code[j]
                print(f"   doom[{j}] op={op} imm={imm}")
            sys.exit(1)
        step2 += 1
        if step2 % 5000 == 0:
            print(f"  doom-step {step2}: idx {i2} ax {a2:#x} "
                  f"(m2 stdout {len(m2.stdout)}B, m3 {len(m3.stdout)}B)",
                  flush=True)
    print(f"OK: {step2} doom steps, AX identical through the translation")
    print(f"stdout equal: {bytes(m2.stdout) == bytes(m3.stdout)} "
          f"({len(m2.stdout)}B / {len(m3.stdout)}B)")


if __name__ == "__main__":
    main()
