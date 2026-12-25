#!/usr/bin/env python3
"""Compile a c4-subset C source to a C4IMG32 image in the Doom images' format and ABI.
*[draft -- AI-written, pending review]*  docs/GENERALITY_2026_12_24.md

The same route as analysis/browser_doom/build_interactive_image.py (compile_doom / compute_argc /
write_image) without its Doom-specific paths: src/compiler.py's Compiler (the c4 subset), the stdlib
src/stdlib/memory.c4 appended, the heap base set above the globals (rounded to 64 KiB, at least 0x100000),
header data_base 0x10000 (codec.IN_BASE), stack_top 0x10000000 (doom_frames.STACK_TOP), mem_size 0x10100000.
Optional: the base-ISA bytecode optimizer (src/c4opt.py) at --optimize LEVEL.

    python analysis/doom_generality/tools/build_image.py --src SRC.c --out IMG.c4img [--optimize 0] [--json X.json]
"""
import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.compiler import Compiler, Op, Symbol, INT  # noqa: E402

LSEEK, FSTAT = 40, 41
SYSCALL_OPS = {30, 31, 32, 33, 40, 41, 64, 65}      # OPEN READ CLOS PRTF LSEEK FSTAT GETCHAR PUTCHAR
DATA_BASE, STACK_TOP, MEM_SIZE = 0x10000, 0x10000000, 0x10100000


def _register_op(value):
    if value in Op._value2member_map_:
        return
    pseudo = int.__new__(Op, value)
    pseudo._name_ = f"SYS{value}"
    pseudo._value_ = value
    Op._value2member_map_[value] = pseudo


_register_op(LSEEK)
_register_op(FSTAT)


class ProgCompiler(Compiler):
    def __init__(self):
        super().__init__()
        self.symbols['lseek'] = Symbol('lseek', 'Sys', INT, LSEEK)
        self.symbols['fstat'] = Symbol('fstat', 'Sys', INT, FSTAT)


def decode(bytecode):
    code = []
    for instr in bytecode:
        op = instr & 0xFF
        imm = instr >> 8
        if imm >= (1 << 55):
            imm -= (1 << 56)
        code.append((op, imm))
    return code


def compute_argc(code):
    argc_at = {}
    for i, (op, imm) in enumerate(code):
        if op in SYSCALL_OPS and i + 1 < len(code) and code[i + 1][0] == 7:
            argc_at[i] = code[i + 1][1] // 8
    return argc_at


def compile_program(src_path, optimize=0):
    src = Path(src_path).read_text()
    stdlib = (ROOT / "src" / "stdlib" / "memory.c4").read_text()
    sys.setrecursionlimit(1_000_000)
    t0 = time.time()
    probe = ProgCompiler()
    probe.compile(src + "\n" + stdlib)
    gtop = max((s.value for s in probe.symbols.values() if getattr(s, "sclass", "") == "Glo"), default=0x20000)
    heap_base = ((gtop + 0x10000) + 0xFFFF) & ~0xFFFF
    heap_base = max(heap_base, 0x100000)
    stdlib2 = stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
    bytecode, data = ProgCompiler().compile(src + "\n" + stdlib2)
    if optimize:
        import importlib.util
        spec = importlib.util.spec_from_file_location("c4opt", ROOT / "src" / "c4opt.py")
        c4opt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(c4opt)
        bytecode = c4opt.optimize_words(bytecode, level=int(optimize), adj_unit=8)
    code = decode(bytecode)
    argc_at = compute_argc(code)
    return code, data, argc_at, dict(globals_top=gtop, heap_base=heap_base, compile_s=round(time.time() - t0, 1),
                                     n_req_sites=len(argc_at))


def write_image(path, code, data, argc_at):
    with open(path, "wb") as f:
        f.write(b"C4IMG32\0")
        f.write(struct.pack("<IIIIII", len(code), len(data), DATA_BASE, STACK_TOP, MEM_SIZE, len(argc_at)))
        for op, imm in code:
            f.write(struct.pack("<bq", op if op < 128 else op - 256, imm))
        f.write(bytes(data))
        for idx, ac in sorted(argc_at.items()):
            f.write(struct.pack("<II", idx, ac))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--optimize", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    code, data, argc_at, info = compile_program(a.src, a.optimize)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sha = write_image(a.out, code, data, argc_at)
    ops = {}
    for op, _ in code:
        ops[op] = ops.get(op, 0) + 1
    info.update(src=str(Path(a.src)), src_sha256=hashlib.sha256(Path(a.src).read_bytes()).hexdigest(),
                image=str(Path(a.out)), image_sha256=sha, n_code=len(code), n_data=len(data), optimize=a.optimize,
                static_opcode_counts={str(k): v for k, v in sorted(ops.items())})
    print(json.dumps({k: v for k, v in info.items() if k != "static_opcode_counts"}))
    if a.json:
        Path(a.json).write_text(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
