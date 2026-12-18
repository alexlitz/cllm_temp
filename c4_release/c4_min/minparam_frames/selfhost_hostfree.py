"""A self-contained compiler source for the frame networks: no host link step.
*[draft — AI-written, pending review]*  docs/SELFHOST_LEVELS.md §12.

The frame path used to run the compiler through ``io05b_link.compile_io``: compiler32 compiles
compiler + neural libc, then the host rewrites the READ/PRTF sites to the libc using
compiler32's SYMBOL TABLE and patches the data length into the libc.  A machine-made compiler
(a listing: words + data, no symbols) cannot be linked that way without the host compiler.

This module writes ONE C source, ``selfhost_hostfree.c``, that needs no link step at all:

* the compiler (``system_prompt.c``) calls ``__lib_read`` (C, below) instead of the ``read``
  syscall; on the frame network ``READ`` is an input REQUEST, not a read;
* its two output sites ``printf("%c", x)`` become ``printf(x)``: on the frame network PRTF is the
  raw output primitive (one visible byte = AX & 255), and AX holds x at the PRTF;
* ``IMM24 = 16777215`` becomes ``65535 * 256 + 255`` (computed at run time), so no immediate
  outside c4's signed 24-bit field exists and every generation decodes to the same program;
* the neural libc's read section (constants written as shifts) is appended, with
  ``__raw_inreq`` as a plain C function that executes READ (``read(0, 0, 0)``, the request);
* the stdlib (``stdlib/memory.c4``: malloc, free, memset, memcmp) is appended as text of the
  source itself, so no host text link is needed either;
* the input cursor's start, the data length DLEN (the input section's first DLEN rows are the
  data segment, stdin follows), is computed by the program from the address of its LAST global
  ``__data_end``.  c4 (compiler32 and this compiler) puts every string first, then globals in
  declaration order, each global at DATA_BASE + 4 * (data length so far) followed by 4 zero
  bytes, so DLEN = (&__data_end - 0x10000) / 4 + 4.  Asserted against the listing by the driver.

Everything after the seed therefore is: the listing (code words + data bytes) decoded by the
c4 loader (signed 24-bit imm, ``abi.tag_syscalls``), data bytes as T_IB rows, source as stdin
rows + EOF.  No symbol, address or length from a host compiler is used.
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SYSTEM_PROMPT = ROOT / "hf_release/c4-vm-minflop/handwritten/system_prompt.c"
MEMORY_C4 = ROOT / "hf_release/c4-vm-minflop/c4vm_minflop/stdlib/memory.c4"
SOURCE = HERE / "selfhost_hostfree.c"

LIBC = r"""
// ---- neural-mode input library (io05b_libc_neural.c, read section), host-link free --------------
// Input section row i: data byte at 0x10000 + i (T_IB), stdin byte at 0xC00000 + i (T_IS),
// flag at 0xE00000 + i (1 = T_IE, 2 = T_IEOF).  Rows 0 .. DLEN-1 are the data segment.
int __io_cur;
int __io_ready;

// the input request: READ on the frame network ends the frame with TOOL_CALL
int __raw_inreq() { read(0, 0, 0); return 0; }

// DLEN = __dlen(), from the address of the last global (end of the source)
int __io_start() {
    if (__io_ready == 0) { __io_cur = __dlen(); __io_ready = 1; }
    return 0;
}

// read(0, buf, n): the bytes already delivered (at least one, requesting more if none),
// 0 at EOF; other fds -1.
int __lib_read(int fd, char *buf, int n) {
    int k; int i; int f; int go;
    if (fd != 0) return 0 - 1;
    __io_start();
    k = 0; go = 1;
    while (go && k < n) {
        i = __io_cur;
        f = *(char *)((7 << 21) + i);
        if (f == 2) { go = 0; }
        else if (f == 1) {
            if (k > 0) { go = 0; }
            else { __io_cur = i + 1; __raw_inreq(); }
        }
        else { *(buf + k) = *(char *)((3 << 22) + i); __io_cur = i + 1; k = k + 1; }
    }
    return k;
}
"""

TAIL = """
// ---- the last global: its address gives the data length (selfhost_hostfree.py) ------------------
int __data_end;
int __dlen() { return (((int)&__data_end - 65536) >> 2) + 4; }
"""

SUBS = (
    ("r = read(0, SRC + i, 65535);", "r = __lib_read(0, SRC + i, 65535);"),
    ("r = read(0, SRC + i, 65535 - i);", "r = __lib_read(0, SRC + i, 65535 - i);"),
    ('printf("%c", t[j]);', "printf(t[j]);"),
    ('printf("%c", 10);', "printf(10);"),
    ("IMM24 = 16777215;", "IMM24 = 65535 * 256 + 255;"),
)


def source() -> str:
    s = SYSTEM_PROMPT.read_text()
    for a, b in SUBS:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    return s + LIBC + "\n" + MEMORY_C4.read_text() + TAIL


def load_listing(words, data):
    """the c4 loader on a listing (the host role kept, as in the R form): signed 24-bit imm,
    abi.tag_syscalls (syscall argc fold, LEA/ENT/ADJ / 4).  -> (code instrs, input data tokens)"""
    from c4vm_minflop import abi as ABI
    from c4_min import isa
    from c4_min import autonomous_qwen05b_io as IO
    ops, imms = [], []
    for w in words:
        w = int(w) & 0xFFFFFFFF
        imm = (w >> 8) & 0xFFFFFF
        ops.append(w & 255)
        imms.append(imm - (1 << 24) if imm & 0x800000 else imm)
    code = ABI.tag_syscalls(ops, imms, len(words))
    return [isa.Instr(i.op, i.imm) for i in code], IO.data_tokens([int(b) & 255 for b in data])


def seed():
    """C0 = compiler32's compile of the source (the seed; no stdlib append: it is in the source)."""
    from c4vm_minflop import compiler32 as C32
    w, d = C32.compile_c(source(), link_stdlib=False)
    return [int(x) & 0xFFFFFFFF for x in w], [int(x) & 255 for x in (d or [])]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "c4_release"))
    sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
    SOURCE.write_text(source())
    w, d = seed()
    print(f"wrote {SOURCE} ({len(source())} bytes); seed: {len(w)} words, {len(d)} data bytes")
