#!/usr/bin/env python3
"""m2_probe.py — does the min-param machine's VALUE-PER-SLOT memory model run the
Doom bytecode?  (Stage 0 probe for test/doom-on-minparam.)

Two pure-python interpreters run the SAME doom bytecode (c4vm32 ABI, 8-byte stack
slots) with IDENTICAL syscall services; the ONLY difference is the memory model:

  M1 = c4vm32.C4VM32       — one flat bytearray; words are 4 little-endian bytes
                             at a byte address (the gcc-like oracle).
  M2 = ReplicaSlotVM       — the shipped machines' model: a dict[address] -> word
                             cell; SI/word writes store the full 32-bit word at
                             the address; READ/SC store a byte-valued cell; LI
                             reads the word cell; LC reads its low byte.

They are compared step-by-step on (pc-index, AX).  If M1 == M2 for N steps, the
byte-write-then-word-read hazard (READ lays bytes, then `header[4]` LI-loads a
word) does not bite for this program, and the real-machine run can proceed.
First divergence is reported with the faulting instruction.

Run from a directory containing doom1.wad:
    PYTHONHASHSEED=0 python c4_min/doom_minparam/m2_probe.py --steps 20000
"""
import argparse
import os
import pickle
import sys

ID_PORT = "/home/alexlitz/Documents/misc/c4_doom/id_port"
sys.path.insert(0, ID_PORT)
import c4vm32 as O  # noqa: E402  (the native oracle)

MASK = 0xFFFFFFFF
SIGN = 1 << 31
STRIDE = 8

# op numbers (shared by c4vm32 and the c4_min isa)
LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
ADD, SUB, MUL, DIV, MOD = 25, 26, 27, 28, 29
OPEN, READ, CLOS, PRTF, MALC, FREE, MSET, MCMP, EXIT, NOP = range(30, 40)
LSEEK, FSTAT = 40, 41
GETCHAR, PUTCHAR = 64, 65

POP_OPS = set(range(14, 30)) | {SI, SC}      # OR..MOD pop one operand; SI/SC pop addr
SYSCALL_OPS = {OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR, PUTCHAR}


def sx(v):
    return v - (1 << 32) if v & SIGN else v


class ReplicaSlotVM:
    """c4vm32-ABI interpreter over the shipped machines' value-per-slot memory."""

    def __init__(self, code, data, stack_top=None):
        self.code = code
        self.mem = {}                       # addr -> 32-bit word cell
        self._load_data(O.DATA_BASE, bytes(data))
        self.ax = self.pc = 0
        _top = stack_top if stack_top is not None else O.STACK_TOP
        self.sp = self.bp = _top
        self.cycle = 0
        self.halted = False
        self.exit_code = 0
        self.stdout = bytearray()
        self.files = {}
        self.next_fd = 3
        self.stdin = b""
        self.stdin_pos = 0

    # -- memory helpers (the model under test) --
    def rw(self, a):
        return self.mem.get(a & MASK, 0) & MASK

    def ww(self, a, v):
        self.mem[a & MASK] = v & MASK

    def wb(self, a, b):
        """BYTE store (SC / READ / data init).  In the value-per-slot model a
        byte store is a byte-valued cell; byte-coherent memory models
        (bytecam.py) override rw/ww/wb."""
        self.ww(a, b & 0xFF)

    def _load_data(self, base, data):
        for i, b in enumerate(data):
            self.wb(base + i, b)            # byte-valued cells (strings)

    def cstr(self, a):
        out = bytearray()
        while True:
            b = self.rw(a) & 0xFF
            if not b:
                return bytes(out)
            out.append(b)
            a += 1

    # -- printf: same formatting as the oracle's _printf, reading M2 cells --
    def printf(self, argv):
        fmt = self.cstr(argv[0])
        out = bytearray()
        ai = 1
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
            arg = argv[ai] if ai < len(argv) else 0
            ai += 1
            if conv in (0x64, 0x69):
                out += ((s + "d") % sx(arg)).encode("latin-1")
            elif conv == 0x75:
                out += ((s + "d") % (arg & MASK)).encode("latin-1")
            elif conv in (0x78, 0x58):
                out += ((s + chr(conv)) % (arg & MASK)).encode("latin-1")
            elif conv == 0x63:
                out.append(arg & 0xFF)
            elif conv == 0x70:
                out += ("0x%x" % (arg & MASK)).encode("latin-1")
            elif conv == 0x73:
                out += ((s + "s") % self.cstr(arg).decode("latin-1")).encode("latin-1")
            else:
                out.append(0x25)
                out.append(conv)
        self.stdout += out
        return len(out)

    # -- syscalls: mirror c4vm32 exactly (real files, cwd-relative) --
    def syscall(self, op, argv):
        if op == OPEN:
            try:
                f = open(self.cstr(argv[0]).decode("latin-1"), "rb")
            except OSError:
                return MASK - (1 << 32) + 1 - 1 if False else (MASK)  # -1 & MASK
            fd = self.next_fd
            self.next_fd += 1
            self.files[fd] = f
            return fd
        if op == READ:
            fd, buf, n = argv[0], argv[1], argv[2]
            if fd == 0:
                chunk = self.stdin[self.stdin_pos:self.stdin_pos + n]
                self.stdin_pos += len(chunk)
            else:
                f = self.files.get(fd)
                if f is None:
                    return MASK
                chunk = f.read(n)
            for i, b in enumerate(chunk):     # BYTE stores (the model)
                self.wb(buf + i, b)
            return len(chunk)
        if op == CLOS:
            f = self.files.pop(argv[0], None)
            if f:
                f.close()
            return 0
        if op == PRTF:
            return self.printf(argv)
        if op == LSEEK:
            fd, off, whence = argv[0], sx(argv[1]), argv[2]
            f = self.files.get(fd)
            if f is None:
                return MASK
            f.seek(off, whence)
            return f.tell()
        if op == FSTAT:
            fd, stbuf = argv[0], argv[1]
            f = self.files.get(fd)
            if f is None:
                return MASK
            pos = f.tell()
            f.seek(0, 2)
            size = f.tell()
            f.seek(pos)
            self.ww(stbuf, size)             # word cell (doom LI-loads it)
            return 0
        if op == PUTCHAR:
            self.stdout.append(argv[0] & 0xFF)
            return argv[0]
        if op == GETCHAR:
            if self.stdin_pos < len(self.stdin):
                b = self.stdin[self.stdin_pos]
                self.stdin_pos += 1
                return b
            return MASK
        raise RuntimeError(f"unknown syscall {op}")

    def step(self, argc_at):
        code = self.code
        idx = self.pc
        op, imm = code[idx]
        self.pc += 1
        self.cycle += 1
        ax, sp = self.ax, self.sp
        if op == LEA:
            ax = (self.bp + imm) & MASK
        elif op == IMM:
            ax = imm & MASK
        elif op == PSH:
            sp -= STRIDE
            self.ww(sp, ax)
        elif op == ADD:
            ax = (self.rw(sp) + ax) & MASK
            sp += STRIDE
        elif op == SUB:
            ax = (self.rw(sp) - ax) & MASK
            sp += STRIDE
        elif op == SI:
            dst = self.rw(sp)
            sp += STRIDE
            self.ww(dst, ax)
        elif op == LC:
            b = self.rw(ax) & 0xFF
            ax = (b - 0x100) & MASK if b & 0x80 else b
        elif op == SC:
            dst = self.rw(sp)
            sp += STRIDE
            self.wb(dst, ax)
        elif op == JMP:
            self.pc = imm
        elif op == BZ:
            if ax == 0:
                self.pc = imm
        elif op == BNZ:
            if ax != 0:
                self.pc = imm
        elif op == JSR:
            sp -= STRIDE
            self.ww(sp, self.pc)
            self.pc = imm
        elif op == ENT:
            sp -= STRIDE
            self.ww(sp, self.bp)
            self.bp = sp
            sp -= imm
        elif op == ADJ:
            sp += imm
        elif op == LEV:
            sp = self.bp                      # sp = bp FIRST (c4 LEV semantics)
            self.bp = self.rw(sp)
            self.pc = self.rw(sp + STRIDE)
            sp += 2 * STRIDE
        elif op == LI:
            ax = self.rw(ax)
        elif op in (14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29):
            x, y = self.rw(sp), ax
            if op == ADD:
                ax = (x + y) & MASK
            elif op == SUB:
                ax = (x - y) & MASK
            elif op == MUL:
                ax = (sx(x) * sx(y)) & MASK
            elif op == DIV:
                ax = (int(sx(x) / sx(y)) if y else 0) & MASK
            elif op == MOD:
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
            sp += STRIDE
        elif op in (OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, PUTCHAR, GETCHAR):
            argc = argc_at.get(idx, 0)
            argv = [self.rw(sp + STRIDE * (argc - 1 - k)) for k in range(argc)]
            ax = self.syscall(op, argv) & MASK
        elif op in (EXIT, MALC):
            self.halted = True
            self.exit_code = sx(ax)
        elif op == NOP:
            pass
        elif op in (FREE, MSET, MCMP):
            raise RuntimeError(f"op {op} present in doom bytecode but unserviced")
        self.ax, self.sp = ax, sp
        return idx, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/"
                                     "c4_release/c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    code, data, argc_at = d["code"], d["data"], d["argc_at"]

    m1 = O.C4VM32(list(code), bytes(data))
    m2 = ReplicaSlotVM(list(code), bytes(data))

    for step in range(args.steps):
        if m1.halted and m2.halted:
            print(f"both halted at step {step} (exit {m1.exit_code}/{m2.exit_code})")
            break
        i1 = a1 = i2 = a2 = None
        if not m1.halted:
            i1 = m1.pc >> 3
            O_ax0 = m1.ax
            # step M1 with its own loop: use run(1)? too slow; inline one step:
            stop = m1.run(max_cycles=m1.cycle + 1, syscall_argc=argc_at)
            a1 = m1.ax
        if not m2.halted:
            i2, a2 = m2.step(argc_at)
        if (i1, a1) != (i2, a2):
            print(f"DIVERGENCE at step {step}: oracle (idx {i1}, ax {a1:#x}) "
                  f"vs slot-model (idx {i2}, ax {a2:#x})")
            lo = max(0, (i2 or 0) - 3)
            for j in range(lo, lo + 6):
                if 0 <= j < len(code):
                    op, imm = code[j]
                    print(f"   [{j}] op={op} imm={imm}")
            sys.exit(1)
        if step % 2000 == 0:
            print(f"  step {step}: idx {i2} ax {a2:#x} "
                  f"(stdout {len(m1.stdout)}/{len(m2.stdout)})", flush=True)
    import hashlib, time as _t
    t0 = _t.time()
    so1, so2 = bytes(m1.stdout), bytes(m2.stdout)
    print(f"OK: {args.steps} steps, (pc,ax) identical every step "
          f"({args.steps / max(1.0, _t.time() - t0 + 1):.0f} steps/s-ish)")
    print(f"stdout: oracle {len(so1)}B, slot-model {len(so2)}B, "
          f"equal={so1 == so2}")
    for name, so in (("oracle", so1), ("slot-model", so2)):
        for ln in so.split(b"\n"):
            if len(ln) >= 100000:            # the 128000-hex-char framebuffer line
                fb = bytes.fromhex(ln.decode())
                print(f"  {name} framebuffer: {len(fb)} bytes, "
                      f"sha256 {hashlib.sha256(fb).hexdigest()[:8]}")
                break


if __name__ == "__main__":
    main()
