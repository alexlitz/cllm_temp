"""Doom on the 35-byte frame networks: program, reference VM, tool runner, prompt.
*[draft — AI-written, pending review]*  Opt-in variant (docs/FRAMES_DOOM.md); the owner has not
approved this design change.

Program.  The Doom bytecode (c4vm32 ABI, `_doom_bytecode.pkl`) goes through the same mechanical
ABI translation as test/doom-on-minparam (translate.py: PSH doubling, JSR as PSH;PSH;JSR;ADJ,
word-scaled LEA/ENT/ADJ, MALC -> EXIT, syscall argc folded into the immediate) with ONE change
for the frame I/O protocol: every syscall that returns a value through the tool protocol is
followed by a `JSR` to a result stub (appended after the program; no Doom address moves except
by the inserted JSRs, which the translator accounts for):

  OPEN / CLOS / PRTF / LSEEK / GETCHAR  ->  op argc ; JSR RES      AX = result word
  READ                                  ->  op argc ; JSR RD       AX = n; n bytes copied to buf
  FSTAT                                 ->  op argc ; JSR FST      AX = r; size word to stbuf if r == 0
  PUTCHAR                               ->  op argc                output frame, AX = mem[SP]

The request frame itself is a NOP frame ending in TOOL_CALL (the 0.5B tool protocol).  The host
answers by appending input rows T_IS(v) -- 4 bytes result (little endian), then the READ bytes /
the FSTAT size word -- at the positions the input section reserves for them (mid-run input
without re-prefill, the v5i rule: `input_start + n_input + j`; see FRAMES_DOOM.md section 2).
Row i of the input section is memory byte 0xC00000 + i (the model computes i itself); the stubs
read the result at 0xC00000 + n_data + CUR, where CUR is a word the stubs keep at CUR_ADDR.

Reference.  `Ref` is the frame protocol's reference VM for this program: byte memory, the
frames' ISA (signed DIV/MOD), PUTCHAR as an output event, requests answered by a `DoomTool`
that reads the arguments from its own memory.  Its stdout must equal the c4vm32 run's
(sha256 f2a03561..., title line 2e883404...), which `check_reference` verifies.
"""
from __future__ import annotations

import hashlib
import os
import pickle
from collections import namedtuple
from pathlib import Path
from typing import Dict, List, Optional

from . import codec as C
from ..byte_memory_oracle_divmod import divmod_word

Ins = namedtuple("Ins", "op imm")
M32 = 0xFFFFFFFF

LEA, IMM, JMP, JSR, BZ, BNZ, ENT, ADJ, LEV = 0, 1, 2, 3, 4, 5, 6, 7, 8
LI, LC, SI, SC, PSH = 9, 10, 11, 12, 13
OR, XOR, AND, EQ, NE, LT, GT, LE, GE, SHL, SHR, ADD, SUB, MUL, DIV, MOD = range(14, 30)
OPEN, READ, CLOS, PRTF, MALC, EXIT, NOP = 30, 31, 32, 33, 34, 38, 39
LSEEK, FSTAT, GETCHAR, PUTCHAR = 40, 41, 64, 65
POP_OPS = set(range(14, 30)) | {SI, SC}
SYSCALL_OPS = {OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR, PUTCHAR}
REQ_OPS = {OPEN, READ, CLOS, PRTF, LSEEK, FSTAT, GETCHAR}

STACK_TOP = 0x10000000          # the c4vm32 oracle's (FlatM3 in doom-on-minparam)
CUR_ADDR = 0x00D00000           # the stubs' cursor word (Doom never touches 0xC00000..0xDFFFFF:
                                # checked on every reference step, see Ref.guard)
GAP_ROWS_FP32 = (1 << 21) - 1   # input-section rows reserved in total (fp32 index < 2^21)

HERE = Path(__file__).resolve()
DEF_PKL = Path("/home/alexlitz/Documents/misc/c4_release/c4_release/c4_min/doom_nameeq_work/"
               "_doom_bytecode.pkl")
DEF_WAD = Path("/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/minflop-doom-native/"
               "c4_release/web/programs/doom1.wad")
WAD_SHA = "1d7d43be501e67d927e415e0b8f3e29c3bf33075e859721816f652a526cac771"
TITLE_STDOUT_SHA16 = "f2a03561113d068a"
TITLE_LINE_SHA8 = "2e883404"


# ------------------------------------------------------------------------------ program --
def translate(code, argc_at, compact=False):
    """doom (op, imm) list -> frame-ISA (op, imm) list + src map (see module docstring).
    compact (opt-in, lean E1M1 image, docs/FRAMES_E1M1_MOE.md): no stack-slot padding -- one
    4-byte slot per c4vm32 8-byte slot: PSH -> PSH, pop ops keep no ADJ, JSR -> JSR, and
    LEA/ENT/ADJ immediates are slot counts (imm // 8).  Valid for code whose stack objects are
    all single scalars (the compiler allocates every local/parameter as one slot)."""
    n = len(code)

    def tlen(i):
        op = code[i][0]
        if compact:
            return 2 if op in REQ_OPS else 1
        if op == PSH:
            return 2
        if op == JSR:
            return 4
        if op in POP_OPS:
            return 2
        if op in REQ_OPS:
            return 2
        return 1

    start = [0] * (n + 1)
    for i in range(n):
        start[i + 1] = start[i] + tlen(i)
    out, src, sites = [], [], []

    def emit(op, imm, s):
        out.append((op, imm))
        src.append(s)

    for i, (op, imm) in enumerate(code):
        if op == PSH:
            if not compact:
                emit(PSH, 0, None)
            emit(PSH, 0, i)
        elif op == JSR:
            if compact:
                emit(JSR, start[imm], i)
                continue
            emit(PSH, 0, None)
            emit(PSH, 0, None)
            emit(JSR, start[imm], i)
            emit(ADJ, 2, None)
        elif op in (LEA, ENT, ADJ):
            assert imm % 8 == 0, (i, op, imm)
            emit(op, imm // 8 if compact else imm // 4, i)
        elif op in POP_OPS:
            emit(op, imm, i)
            if not compact:
                emit(ADJ, 1, None)
        elif op in (JMP, BZ, BNZ):
            emit(op, start[imm], i)
        elif op in SYSCALL_OPS:
            emit(op, argc_at.get(i, 0), i)
            if op in REQ_OPS:
                sites.append(len(out))
                emit(JSR, -1 - op, None)        # patched to the stub address below
        elif op == MALC:
            emit(EXIT, imm, i)
        else:
            emit(op, imm, i)
    assert len(out) == start[n]
    return out, src, sites


class _Asm:
    def __init__(self, base):
        self.base, self.code, self.lab, self.fix = base, [], {}, []

    def __call__(self, *ins):
        for op, imm in ins:
            if isinstance(imm, str):
                self.fix.append((len(self.code), imm))
                imm = 0
            self.code.append((op, imm))

    def label(self, name):
        self.lab[name] = self.base + len(self.code)

    def done(self):
        for k, name in self.fix:
            self.code[k] = (self.code[k][0], self.lab[name])
        return self.code


def stubs(base_index, BASE, CUR=CUR_ADDR, slot=8):
    """The result stubs (frame ISA: 4-byte slots).  BASE = 0xC00000 + n_data = the address of
    the first mid-run input byte; CUR = cursor word (bytes consumed so far)."""
    a = _Asm(base_index)
    L = lambda k: (LEA, k)
    cur_plus = lambda what: a((IMM, CUR), (PSH, 0), (IMM, CUR), (LI, 0), (PSH, 0)) or a(*what) or \
        a((ADD, 0), (SI, 0))
    # RES: AX = word at BASE+cur; cur += 4
    a.label("RES")
    a((ENT, 1), L(-1), (PSH, 0), (IMM, CUR), (LI, 0), (PSH, 0), (IMM, BASE), (ADD, 0), (LI, 0),
      (SI, 0))
    cur_plus([(IMM, 4)])
    a(L(-1), (LI, 0), (LEV, 0))
    # RD: r = RES(); if r > 0: copy r bytes BASE+cur -> buf (doom arg 1 at sp_sys+8 = bp+16)
    a.label("RD")
    a((ENT, 4), L(-1), (PSH, 0), (JSR, "RES"), (SI, 0))
    a(L(-1), (LI, 0), (PSH, 0), (IMM, 0), (GT, 0), (BZ, "RD_DONE"))
    a(L(-2), (PSH, 0), (IMM, CUR), (LI, 0), (PSH, 0), (IMM, BASE), (ADD, 0), (SI, 0))   # s
    a(L(-3), (PSH, 0), L(4 if slot == 8 else 3), (LI, 0), (SI, 0))   # d = buf (doom arg 1)

    def set_end(mask):          # e = BASE + cur + (r & mask)
        a(L(-4), (PSH, 0), (IMM, CUR), (LI, 0), (PSH, 0), (IMM, BASE), (ADD, 0), (PSH, 0),
          L(-1), (LI, 0))
        if mask is not None:
            a((PSH, 0), (IMM, mask & M32), (AND, 0))
        a((ADD, 0), (SI, 0))

    def bump(k):
        a(L(-3), (PSH, 0), (LI, 0), (PSH, 0), (IMM, k), (ADD, 0), (SI, 0))
        a(L(-2), (PSH, 0), (LI, 0), (PSH, 0), (IMM, k), (ADD, 0), (SI, 0))

    for name, step, mask in (("W16", 16, -16), ("W4", 4, -4), ("W1", 1, None)):
        set_end(mask)
        a.label(name)
        a(L(-2), (LI, 0), (PSH, 0), L(-4), (LI, 0), (LT, 0), (BZ, name + "_END"))
        if step == 1:
            a(L(-3), (LI, 0), (PSH, 0), L(-2), (LI, 0), (LC, 0), (SC, 0))
        else:
            for j in range(step // 4):
                if j == 0:
                    a(L(-3), (LI, 0), (PSH, 0), L(-2), (LI, 0), (LI, 0), (SI, 0))
                else:
                    a(L(-3), (LI, 0), (PSH, 0), (IMM, 4 * j), (ADD, 0), (PSH, 0), L(-2), (LI, 0),
                      (PSH, 0), (IMM, 4 * j), (ADD, 0), (LI, 0), (SI, 0))
        bump(step)
        a((JMP, name))
        a.label(name + "_END")
    cur_plus([L(-1), (LI, 0)])
    a.label("RD_DONE")
    a(L(-1), (LI, 0), (LEV, 0))
    # FST: r = RES(); size = word at BASE+cur; cur += 4; if r == 0: mem[stbuf] = size
    # (doom arg 1 of FSTAT(fd, stbuf) is at sp_sys + 0 = bp + 8)
    a.label("FST")
    a((ENT, 1), L(-1), (PSH, 0), (JSR, "RES"), (SI, 0))
    a(L(-1), (LI, 0), (BNZ, "FST_SKIP"))
    a(L(2), (LI, 0), (PSH, 0), (IMM, CUR), (LI, 0), (PSH, 0), (IMM, BASE), (ADD, 0), (LI, 0), (SI, 0))
    a.label("FST_SKIP")
    cur_plus([(IMM, 4)])
    a(L(-1), (LI, 0), (LEV, 0))
    code = a.done()
    return code, {k: v for k, v in a.lab.items() if k in ("RES", "RD", "FST")}


def load_program(pkl: Path = DEF_PKL):
    d = pickle.load(open(pkl, "rb"))
    return prepare(d["code"], d["data"], d["argc_at"])


def prepare(doom_code, data, argc_at, cur=CUR_ADDR, compact=False):
    """c4vm32-ABI program (DoomCompiler output: (op, imm) list, data bytes, argc table) ->
    the frame program (translated stream + result stubs).  cur: the stubs' cursor word (the
    title program keeps CUR_ADDR; it must lie outside the input rows actually delivered)."""
    tr, src, sites = translate(doom_code, argc_at, compact=compact)
    data = bytes(data)
    base = C.STDIN_BASE + len(data)
    st, lab = stubs(len(tr), base, cur, slot=4 if compact else 8)
    for k in sites:
        op = -1 - tr[k][1]
        tr[k] = (JSR, lab["RD"] if op == READ else lab["FST"] if op == FSTAT else lab["RES"])
    tr = tr + st
    src = src + [None] * len(st)
    code = [Ins(op, imm & M32 if imm >= 0 else imm) for op, imm in tr]
    h = hashlib.sha256(repr([(i.op, i.imm & M32) for i in code]).encode()).hexdigest()
    out = dict(code=code, data=data, src=src, n_doom=len(doom_code), base=base, stubs=lab,
               translation_sha256=h)
    if cur != CUR_ADDR:
        out["cur"] = cur
    if compact:
        out["slot"] = 4                 # syscall arguments are 4 bytes apart
    return out


# ------------------------------------------------------------------------------ prompt --
def prompt_layout(prog, gap_rows: int = GAP_ROWS_FP32):
    """Local ids of [BOS, 9-token entries, data rows] (positions 0..), the number of reserved
    input positions, and the seed part [SEED, seed frame] placed after them."""
    code, data = prog["code"], prog["data"]
    head = [t - C.VBASE for t in C.program_ids(code, fetch24=True)]
    head += [C.L_IB0 + b for b in data]
    reserve = gap_rows - len(data)
    assert reserve > 0
    seed = [C.L_SEED] + [t - C.VBASE for t in C.seed_frame_ids(STACK_TOP)]
    return dict(head=head, gap_start=len(head), gap_len=reserve, seed_pos=len(head) + reserve,
                seed=seed)


# ------------------------------------------------------------------------------ memory --
class Mem:
    """Sparse little-endian byte memory, 64 KiB pages (what c4vm32's bytearray is)."""
    __slots__ = ("pages",)

    def __init__(self):
        self.pages: Dict[int, bytearray] = {}

    def rb(self, a):
        a &= M32
        p = self.pages.get(a >> 16)
        return p[a & 0xFFFF] if p is not None else 0

    def wb(self, a, b):
        a &= M32
        p = self.pages.get(a >> 16)
        if p is None:
            p = self.pages[a >> 16] = bytearray(65536)
        p[a & 0xFFFF] = b & 255

    def rw(self, a):
        a &= M32
        o = a & 0xFFFF
        if o <= 65532:
            p = self.pages.get(a >> 16)
            return int.from_bytes(p[o:o + 4], "little") if p is not None else 0
        return self.rb(a) | (self.rb(a + 1) << 8) | (self.rb(a + 2) << 16) | (self.rb(a + 3) << 24)

    def ww(self, a, v):
        a &= M32
        o = a & 0xFFFF
        if o <= 65532:
            p = self.pages.get(a >> 16)
            if p is None:
                p = self.pages[a >> 16] = bytearray(65536)
            p[o:o + 4] = (v & M32).to_bytes(4, "little")
        else:
            for j in range(4):
                self.wb(a + j, v >> (8 * j))

    def cstr(self, a, limit=1 << 16):
        out = bytearray()
        while len(out) < limit:
            b = self.rb(a + len(out))
            if not b:
                break
            out.append(b)
        return bytes(out)

    def digest(self):
        h = hashlib.sha256()
        for k in sorted(self.pages):
            p = self.pages[k]
            if any(p):
                h.update(k.to_bytes(4, "little") + bytes(p))
        return h.hexdigest()


def sx(v):
    return v - (1 << 32) if v & 0x80000000 else v


# ------------------------------------------------------------------------------ tool --
class DoomTool:
    """The external runner for the Doom program: c4vm32's syscall services (m2_probe.syscall,
    doom-on-minparam), with arguments read at the doom 8-byte push spacing from the memory the
    caller passes (the host: memory written by the model's own tokens).  Returns the bytes to
    deliver as input rows: 4 bytes result, then the READ bytes / the FSTAT size word."""

    slot = 8                            # syscall argument spacing (4: compact translation)

    def __init__(self, wad: bytes = b"", stdin: bytes = b"", files: Optional[Dict[str, bytes]] = None):
        self.files = dict(files) if files is not None else {"doom1.wad": wad}
        self.fds: Dict[int, list] = {}
        self.next_fd = 3
        self.stdin, self.stdin_pos = stdin, 0
        self.stdout = bytearray()
        self.n_calls = 0

    def state(self):
        return dict(fds={k: list(v) for k, v in self.fds.items()}, next_fd=self.next_fd,
                    stdin_pos=self.stdin_pos, stdout=bytes(self.stdout), n_calls=self.n_calls)

    def load(self, st):
        self.fds = {int(k): list(v) for k, v in st["fds"].items()}
        self.next_fd, self.stdin_pos = st["next_fd"], st["stdin_pos"]
        self.stdout = bytearray(st["stdout"])
        self.n_calls = st["n_calls"]

    def handle(self, op, argc, sp, mem: Mem) -> bytes:
        argv = [mem.rw(sp + self.slot * (argc - 1 - k)) for k in range(argc)]
        self.n_calls += 1
        extra = b""
        if op == OPEN:
            path = os.path.basename(mem.cstr(argv[0]).decode("latin-1"))
            if path in self.files:
                r = self.next_fd
                self.fds[r] = [0, path]
                self.next_fd += 1
            else:
                r = -1
        elif op == READ:
            fd, buf, n = argv
            if fd == 0:
                extra = self.stdin[self.stdin_pos:self.stdin_pos + n]
                self.stdin_pos += len(extra)
                r = len(extra)
            elif fd in self.fds:
                pos = self.fds[fd][0]
                extra = self.files[self.fds[fd][1]][pos:pos + n]
                self.fds[fd][0] += len(extra)
                r = len(extra)
            else:
                r = -1
        elif op == CLOS:
            self.fds.pop(argv[0], None)
            r = 0
        elif op == PRTF:
            out = printf(mem, argv)
            self.stdout += out
            r = len(out)
        elif op == LSEEK:
            fd, off, whence = argv[0], sx(argv[1]), argv[2]
            if fd in self.fds:
                base = {0: 0, 1: self.fds[fd][0], 2: len(self.files[self.fds[fd][1]])}[whence]
                self.fds[fd][0] = max(0, base + off)
                r = self.fds[fd][0]
            else:
                r = -1
        elif op == FSTAT:
            fd = argv[0]
            r, size = (0, len(self.files[self.fds[fd][1]])) if fd in self.fds else (-1, 0)
            extra = (size & M32).to_bytes(4, "little")
        elif op == GETCHAR:
            if self.stdin_pos < len(self.stdin):
                r = self.stdin[self.stdin_pos]
                self.stdin_pos += 1
            else:
                r = -1
        else:
            raise ValueError(op)
        return (r & M32).to_bytes(4, "little") + bytes(extra)


def printf(mem: Mem, argv) -> bytes:
    """printf as c4vm32 formats it (m2_probe.ReplicaSlotVM.printf, verbatim logic)."""
    fmt = mem.cstr(argv[0])
    out = bytearray()
    ai, i, n = 1, 0, len(fmt)
    while i < n:
        c = fmt[i]
        if c != 0x25:
            out.append(c)
            i += 1
            continue
        i += 1
        spec = bytearray(b"%")
        while i < n and fmt[i] in b"-+ 0#":
            spec.append(fmt[i]); i += 1
        while i < n and 0x30 <= fmt[i] <= 0x39:
            spec.append(fmt[i]); i += 1
        if i < n and fmt[i] == 0x2E:
            spec.append(fmt[i]); i += 1
            while i < n and 0x30 <= fmt[i] <= 0x39:
                spec.append(fmt[i]); i += 1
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
            out += ((s + "d") % (arg & M32)).encode("latin-1")
        elif conv in (0x78, 0x58):
            out += ((s + chr(conv)) % (arg & M32)).encode("latin-1")
        elif conv == 0x63:
            out.append(arg & 0xFF)
        elif conv == 0x70:
            out += ("0x%x" % (arg & M32)).encode("latin-1")
        elif conv == 0x73:
            out += ((s + "s") % mem.cstr(arg).decode("latin-1")).encode("latin-1")
        else:
            out.append(0x25)
            out.append(conv)
    return bytes(out)


# ------------------------------------------------------------------------------ reference --
class Ref:
    """Reference VM of the frame protocol for the Doom program (see module docstring).
    step() -> (frame local ids, event) where event is None | ("out", byte) | ("req", bytes
    delivered) | ("halt",)."""

    def __init__(self, prog, tool: DoomTool, guard=True):
        self.code, self.base = prog["code"], prog["base"]
        self.mem = Mem()
        for i, b in enumerate(prog["data"]):
            if b:
                self.mem.wb(C.IN_BASE + i, b)
        self.n_input = len(prog["data"])
        self.pc = self.ax = 0
        self.sp = self.bp = STACK_TOP
        self.halted = False
        self.steps = 0
        self.stdout = tool.stdout           # one stdout: PUTCHAR bytes and the tool's printf text
        self.tool = tool
        self.guard = guard
        self.guard_lo = min(0x00C00000, prog.get("cur", CUR_ADDR))
        self.n_req = 0

    def state(self):
        return dict(pc=self.pc, ax=self.ax, sp=self.sp, bp=self.bp, halted=self.halted,
                    steps=self.steps, n_input=self.n_input,
                    n_req=self.n_req, pages={k: bytes(p) for k, p in self.mem.pages.items()},
                    tool=self.tool.state())

    def load(self, st):
        self.pc, self.ax, self.sp, self.bp = st["pc"], st["ax"], st["sp"], st["bp"]
        self.halted, self.steps, self.n_input = st["halted"], st["steps"], st["n_input"]
        self.n_req = st["n_req"]
        self.mem.pages = {k: bytearray(p) for k, p in st["pages"].items()}
        self.tool.load(st["tool"])
        self.stdout = self.tool.stdout

    def _g(self, a):
        if self.guard and self.guard_lo <= (a & M32) < 0x00E00000:
            raise AssertionError(f"Doom code touches the reserved I/O region at {a:#x}, pc {self.pc}")

    def step(self):
        i = self.pc
        op, imm = self.code[i]
        mem = self.mem
        pc = i + 1
        ax, sp, bp = self.ax, self.sp, self.bp
        mrow = None
        ev = None
        if op == IMM:
            ax = imm & M32
        elif op == LEA:
            ax = (bp + 4 * imm) & M32
        elif op == PSH:
            sp = (sp - 4) & M32
            mem.ww(sp, ax)
            mrow = (sp, ax)
        elif 14 <= op <= 29:
            v = mem.rw(sp)
            sp = (sp + 4) & M32
            if op == ADD:
                ax = (v + ax) & M32
            elif op == SUB:
                ax = (v - ax) & M32
            elif op == MUL:
                ax = (v * ax) & M32
            elif op in (DIV, MOD):
                ax = divmod_word(op, v, ax, signed=True)
            elif op == SHL:
                assert ax < 32, f"SHL count {ax} at {i}: frame and c4vm32 semantics differ"
                ax = (v << ax) & M32
            elif op == SHR:
                assert ax < 32, f"SHR count {ax} at {i}: frame and c4vm32 semantics differ"
                ax = (sx(v) >> ax) & M32
            elif op == OR:
                ax = v | ax
            elif op == XOR:
                ax = v ^ ax
            elif op == AND:
                ax = v & ax
            else:
                a, b = sx(v), sx(ax)
                ax = int({EQ: v == ax, NE: v != ax, LT: a < b, GT: a > b, LE: a <= b,
                          GE: a >= b}[op])
        elif op == LI:
            if self.guard and not self._in_stub(i):
                self._g(ax)
            ax = mem.rw(ax)
        elif op == LC:
            if self.guard and not self._in_stub(i):
                self._g(ax)
            b = mem.rb(ax)
            ax = (b - 256 if b >= 128 else b) & M32
        elif op == SI or op == SC:
            addr = mem.rw(sp)
            sp = (sp + 4) & M32
            if self.guard and not self._in_stub(i):
                self._g(addr)
            if op == SI:
                mem.ww(addr, ax)
                mrow = (addr, ax)
            else:
                mem.wb(addr, ax)
                mrow = (addr, ax & 255)
        elif op == JMP:
            pc = imm
        elif op == BZ:
            pc = imm if ax == 0 else pc
        elif op == BNZ:
            pc = imm if ax != 0 else pc
        elif op == JSR:
            sp = (sp - 4) & M32
            mem.ww(sp, i + 1)
            mrow = (sp, i + 1)
            pc = imm
        elif op == ENT:
            sp = (sp - 4) & M32
            mem.ww(sp, bp)
            mrow = (sp, bp)
            bp = sp
            sp = (sp - 4 * imm) & M32
        elif op == ADJ:
            sp = (sp + 4 * imm) & M32
        elif op == LEV:
            sp = bp
            bp = mem.rw(sp)
            pc = mem.rw(sp + 4)
            sp = (sp + 8) & M32
        elif op == NOP:
            pass
        elif op == EXIT:
            self.halted = True
        elif op == PUTCHAR:
            ax = mem.rw(sp)
            self.stdout.append(ax & 255)
            ev = ("out", ax & 255)
        elif op in REQ_OPS:
            add = self.tool.handle(op, imm, sp, mem)
            if C.STDIN_BASE + self.n_input + len(add) > self.cur_addr >= C.STDIN_BASE + self.n_input:
                raise AssertionError("delivered input rows reach the stubs' cursor word")
            for j, b in enumerate(add):
                mem.wb(C.STDIN_BASE + self.n_input + j, b)
            self.n_input += len(add)
            self.n_req += 1
            ev = ("req", add)
        else:
            raise NotImplementedError(f"op {op} at {i}")
        self.pc, self.ax, self.sp, self.bp = pc & M32, ax & M32, sp & M32, bp & M32
        self.steps += 1
        st = dict(pc=self.pc, ax=self.ax, sp=self.sp, bp=self.bp, stk=mem.rw(self.sp), mrow=mrow)
        f = frame_local(st, ev)
        if self.halted:
            ev = ("halt",)
        return f, ev

    def _in_stub(self, i):
        return i >= self.stub_start

    stub_start = 1 << 62
    cur_addr = CUR_ADDR


_B = list(range(256))


def frame_local(st, ev=None) -> List[int]:
    """the 35 local ids of a frame (codec.frame_tokens - VBASE, plus the I/O variants)."""
    out = []
    for name, key in (("PC", "pc"), ("AX", "ax"), ("SP", "sp"), ("BP", "bp"), ("STK", "stk")):
        v = st[key]
        out += [C.L_REG[name], v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24]
    m = st["mrow"]
    if m is None:
        out += [C.L_MNP, 0, 0, 0, 0, 0, 0, 0, 0, C.L_END]
    else:
        a, v = m[0] & M32, m[1] & M32
        out += [C.L_MST, a & 255, (a >> 8) & 255, (a >> 16) & 255, a >> 24,
                v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24, C.L_END]
    if ev is not None:
        if ev[0] == "out":
            out[25], out[26], out[27] = C.L_THEND, ev[1], C.L_THSTART
        elif ev[0] == "req":
            out[34] = C.L_TOOL
    return out


def make_ref(prog, wad: bytes = b"", tool=None):
    r = Ref(prog, tool if tool is not None else DoomTool(wad))
    r.tool.slot = prog.get("slot", 8)
    r.stub_start = min(prog["stubs"].values())
    r.cur_addr = prog.get("cur", CUR_ADDR)
    return r


def read_wad(path: Path = DEF_WAD) -> bytes:
    b = Path(path).read_bytes()
    assert hashlib.sha256(b).hexdigest() == WAD_SHA, "unexpected doom1.wad"
    return b


def title_line_sha(stdout: bytes) -> Optional[str]:
    """sha256 (with the trailing newline) of the 128,000-hex-char framebuffer line, if present."""
    for line in bytes(stdout).split(b"\n"):
        if len(line) == 128000:
            return hashlib.sha256(line + b"\n").hexdigest()
    return None


def check_reference(out_json: Optional[Path] = None, max_steps: int = 2 * 10 ** 8):
    """Run the reference to HALT; its stdout must be the c4vm32 title run's."""
    import json
    import time
    prog = load_program()
    r = make_ref(prog, read_wad())
    t0 = time.time()
    ops: Dict[str, int] = {}
    delivered = 0
    max_n = 0
    while not r.halted and r.steps < max_steps:
        op = r.code[r.pc][0]
        f, ev = r.step()
        if ev is not None and ev[0] == "req":
            ops[str(op)] = ops.get(str(op), 0) + 1
            delivered += len(ev[1])
        elif ev is not None and ev[0] == "out":
            ops["65"] = ops.get("65", 0) + 1
    so = bytes(r.stdout)
    res = dict(halted=r.halted, steps=r.steps, tokens=35 * r.steps + 1, exit_ax=r.ax,
               stdout_bytes=len(so), stdout_sha256=hashlib.sha256(so).hexdigest(),
               title_line_sha256=title_line_sha(so), io_events=ops, delivered_bytes=delivered,
               input_rows_total=r.n_input, translated_instructions=len(prog["code"]),
               translation_sha256=prog["translation_sha256"], seconds=round(time.time() - t0, 1))
    res["stdout_matches_c4vm32"] = res["stdout_sha256"].startswith(TITLE_STDOUT_SHA16)
    res["title_matches"] = (res["title_line_sha256"] or "").startswith(TITLE_LINE_SHA8)
    print(json.dumps(res, indent=1))
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys
    check_reference(Path(sys.argv[1]) if len(sys.argv) > 1 else None)


def entry_len_rows(prog) -> int:
    """position of the last program-entry row (role (MIN,8)): BOS + 9 rows per instruction."""
    return 9 * len(prog["code"])
