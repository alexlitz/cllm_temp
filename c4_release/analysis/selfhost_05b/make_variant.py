"""Derive the 0.5B self-host compiler variant from the shipped system-prompt compiler.

hf_release/c4-vm-minflop/c4vm_minflop/system_prompt.c  ->  system_prompt_mem.c

Mechanical edits (nothing else changes; the emitted bytecode for a given source is the same):
  1. input: the read(0, ...) loop is replaced by a scan of the NUL-terminated source placed
     in the initial-memory section at SRC_IN (0x1C000); SRC points there.
  2. output: the printf listing (out_word) is replaced by a 4-word header
     {NCODE, CODE, NDATA, DATA} stored at OUT_HDR (0x1F000).  No I/O opcode executes.
  3. (--inline-opcodes, default on) the 36 opcode-number globals (LEA=0 ... NOP=39) are
     replaced by their integer literals.  They are constants the compiler assigns once at
     start-up; on the 0.5B each one is a live memory word for the whole run, i.e. two
     35-token frames that compaction must keep (docs/SELFHOST_05B.md, live-set budget).

    python3 make_variant.py [--no-inline-opcodes]
"""
import argparse, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "hf_release/c4-vm-minflop/c4vm_minflop/system_prompt.c"
OUT = HERE / "system_prompt_mem.c"
OPS = dict(LEA=0, IMM=1, JMP=2, JSR=3, BZ=4, BNZ=5, ENT=6, ADJ=7, LEV=8, LI=9, LC=10, SI=11,
           SC=12, PSH=13, OR=14, XOR=15, AND=16, EQ=17, NE=18, LT=19, GT=20, LE=21, GE=22,
           SHL=23, SHR=24, ADD=25, SUB=26, MUL=27, DIV=28, MOD=29, OPEN=30, READ=31, CLOS=32,
           PRTF=33, EXIT=38, NOP=39)


def subst_code(text, fn):
    """Apply fn to code segments only (not string / char literals or comments)."""
    out, i = [], 0
    pat = re.compile(r'"(\\.|[^"\\])*"|\'(\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S)
    for m in pat.finditer(text):
        out.append(fn(text[i:m.start()]))
        out.append(m.group(0))
        i = m.end()
    out.append(fn(text[i:]))
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-inline-opcodes", action="store_true")
    a = ap.parse_args()
    src = SRC.read_text()
    # 1. drop out_word (the only printf user)
    i0 = src.index("/* emit one packed word as its UNSIGNED")
    i1 = src.index("int main() {")
    src = src[:i0] + src[i1:]
    # 2. source from initial memory
    old = src[src.index("    /* slurp stdin -> SRC */"):src.index("    SN = i; SRC[SN] = 0;")]
    src = src.replace(old, "    /* source text from the initial-memory section (NUL-terminated at SRC_IN);\n"
                           "     * replaces the read(0, ...) loop: no I/O opcode is executed. */\n"
                           "    SRC = (char *)SRC_IN;\n    i = 0;\n    while (SRC[i] != 0) { i = i + 1; }\n")
    src = src.replace("    SN = i; SRC[SN] = 0;", "    SN = i;")
    src = src.replace("    SRC = malloc(65536);\n", "")
    # 3. result header in memory
    i0 = src.index("    /* emit the program: NCODE, the packed code words")
    i1 = src.index("    return 0;\n}", i0)
    src = (src[:i0] + "    /* return the program via memory: header {NCODE, CODE, NDATA, DATA} at OUT_HDR\n"
           "     * (replaces the printf listing: no I/O opcode is executed). */\n"
           "    hdr = (int *)OUT_HDR;\n"
           "    hdr[0] = NCODE; hdr[1] = (int)CODE; hdr[2] = NDATA; hdr[3] = (int)DATA;\n" + src[i1:])
    src = src.replace("    int base_type; int decl_type;\n", "    int base_type; int decl_type;\n    int *hdr;\n", 1)
    src = src.replace("char *malloc();\n", "char *malloc();\n\n/* memory-I/O variant (0.5B self-host): "
                      "source at SRC_IN, result header at OUT_HDR */\nint SRC_IN;\nint OUT_HDR;\n", 1)
    src = src.replace("    WORD = 4; FRAME_BASE = 8;",
                      "    SRC_IN = 114688; OUT_HDR = 126976;   /* 0x1C000, 0x1F000 */\n    WORD = 4; FRAME_BASE = 8;", 1)
    if not a.no_inline_opcodes:
        # remove the declarations and the start-up assignments, then inline the literals
        decl0 = src.index("int LEA; int IMM;")
        decl1 = src.index("int OPEN; int READ; int CLOS; int PRTF; int EXIT; int NOP;\n") + \
            len("int OPEN; int READ; int CLOS; int PRTF; int EXIT; int NOP;\n")
        src = src[:decl0] + "/* opcode numbers are inlined as literals (0.5B variant) */\n" + src[decl1:]
        as0 = src.index("    LEA = 0; IMM = 1;")
        as1 = src.index("EXIT = 38; NOP = 39;\n", as0) + len("EXIT = 38; NOP = 39;\n")
        src = src[:as0] + src[as1:]
        names = sorted(OPS, key=len, reverse=True)
        rx = re.compile(r"\b(" + "|".join(names) + r")\b")
        src = subst_code(src, lambda s: rx.sub(lambda m: str(OPS[m.group(1)]), s))
    assert "printf(" not in src.split("int main()")[1]
    code_only = re.sub(r'/\*.*?\*/', '', src, flags=re.S)
    assert re.search(r"\bread\(", code_only.split("int main()")[1]) is None
    OUT.write_text(src)
    print(f"wrote {OUT} ({len(src)} bytes)")


if __name__ == "__main__":
    main()
