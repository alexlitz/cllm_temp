#!/usr/bin/env python3
"""build_doom_image.py -- compile the ported Doom (doom_run.c) with the
c4_release compile_c Compiler and emit a compact binary image ("C4IMG64")
that the Rust/WASM c4 VM loads.  Also runs the c4vm.py (64-bit) REFERENCE to
the title frame and records the exact cycle count + framebuffer SHA so the Rust
VM can be gated byte-exact against it.

Image format (little-endian, header 40 bytes):
  [0:8]   magic  b"C4IMG64\0"
  [8:12]  n_code   u32   number of (op,imm) records
  [12:16] n_data   u32   data-segment length in bytes
  [16:24] data_base u64  load address of the data segment
  [24:32] stack_top u64  initial SP/BP
  [32:40] mem_size  u64  total linear-memory size (bytes)
  then n_code records, each 9 bytes: op:u8, imm:i64 (LE)
  then n_data bytes of the data segment
  then a u32 n_argc, then n_argc pairs (idx:u32, argc:u32) for syscall sites

The WAD is NOT embedded here; the frontend supplies doom1.wad as a byte array
that backs the open/read/lseek/close/fstat syscalls in the VM.
"""
import sys, os, struct, time, hashlib, argparse
from pathlib import Path

ID_PORT = Path("/home/alexlitz/Documents/misc/c4_doom/id_port")
C4_RELEASE = Path("/home/alexlitz/Documents/misc/c4_release/c4_release")
sys.path.insert(0, str(C4_RELEASE))
sys.path.insert(0, str(ID_PORT))

from src.compiler import Compiler, Op, Symbol, INT  # noqa: E402
import c4vm  # noqa: E402  (the 64-bit reference)

LSEEK, FSTAT = 40, 41
SYSCALL_OPS = {c4vm.OPEN, c4vm.READ, c4vm.CLOS, c4vm.PRTF, LSEEK, FSTAT,
               c4vm.PUTCHAR, c4vm.GETCHAR}


def _register_op(value):
    if value in Op._value2member_map_:
        return
    pseudo = int.__new__(Op, value)
    pseudo._name_ = f"SYS{value}"
    pseudo._value_ = value
    Op._value2member_map_[value] = pseudo


_register_op(LSEEK)
_register_op(FSTAT)


class DoomCompiler(Compiler):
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


def compile_doom():
    src = (ID_PORT / "interactive" / "doom_interactive.c").read_text()
    stdlib_path = C4_RELEASE / "src" / "compiler" / "stdlib" / "memory.c4"
    if not stdlib_path.exists():
        stdlib_path = C4_RELEASE / "src" / "stdlib" / "memory.c4"
    stdlib = stdlib_path.read_text()
    sys.setrecursionlimit(1_000_000)

    print("compiling doom_run.c ...", flush=True)
    t0 = time.time()
    probe = DoomCompiler()
    probe.compile(src + "\n" + stdlib)
    gtop = max((s.value for s in probe.symbols.values()
                if getattr(s, "sclass", "") == "Glo"), default=0x20000)
    heap_base = ((gtop + 0x10000) + 0xFFFF) & ~0xFFFF
    heap_base = max(heap_base, 0x100000)
    stdlib2 = stdlib.replace("__heap_ptr = 0x20000;",
                             f"__heap_ptr = {hex(heap_base)};")
    print(f"  globals top {hex(gtop)} -> heap base {hex(heap_base)}", flush=True)
    bytecode, data = DoomCompiler().compile(src + "\n" + stdlib2)
    print(f"  compiled: {len(bytecode):,} instrs, {len(data):,} data bytes "
          f"({time.time()-t0:.1f}s)", flush=True)
    code = decode(bytecode)
    argc_at = compute_argc(code)
    return code, data, argc_at


def write_image(path, code, data, argc_at):
    with open(path, "wb") as f:
        f.write(b"C4IMG64\0")
        f.write(struct.pack("<I", len(code)))
        f.write(struct.pack("<I", len(data)))
        f.write(struct.pack("<Q", c4vm.DATA_BASE))
        f.write(struct.pack("<Q", c4vm.STACK_TOP))
        f.write(struct.pack("<Q", c4vm.MEM_SIZE))
        for op, imm in code:
            f.write(struct.pack("<b", op if op < 128 else op - 256))
            f.write(struct.pack("<q", imm))
        f.write(bytes(data))
        f.write(struct.pack("<I", len(argc_at)))
        for idx, ac in sorted(argc_at.items()):
            f.write(struct.pack("<II", idx, ac))
    print(f"  wrote image -> {path} ({os.path.getsize(path):,} bytes)", flush=True)


def run_reference(code, data, argc_at, max_cycles):
    os.chdir(str(ID_PORT))  # so open("./doom1.wad") resolves
    vm = c4vm.C4VM(code, data)
    vm.progress_every = 0
    print(f"running c4vm.py (64-bit) reference to title frame "
          f"(max {max_cycles:,} cycles) ...", flush=True)
    t0 = time.time()
    vm.run(max_cycles=max_cycles, syscall_argc=argc_at)
    dt = time.time() - t0
    out = bytes(vm.stdout)
    print(f"  ran {vm.cycle:,} cycles in {dt:.1f}s ({vm.cycle/dt/1e6:.3f}M/s); "
          f"halted={vm.halted} exit={vm.exit_code} stdout={len(out):,}", flush=True)
    # extract framebuffer hex line
    frame = None
    for ln in out.split(b"\n"):
        if len(ln) >= 100000 and all(c in b"0123456789abcdef" for c in ln[:64]):
            frame = ln
    ref = {
        "cycle": vm.cycle, "halted": vm.halted, "exit_code": vm.exit_code,
        "pc": vm.pc, "ax": vm.ax, "sp": vm.sp, "bp": vm.bp,
        "stdout_len": len(out),
        "stdout_sha256": hashlib.sha256(out).hexdigest(),
    }
    if frame is not None:
        fb = bytes.fromhex(frame.decode("ascii"))
        ref["frame_len"] = len(fb)
        ref["frame_sha256"] = hashlib.sha256(fb).hexdigest()
        ref["frame_line_sha256"] = hashlib.sha256(frame + b"\n").hexdigest()
        print(f"  TITLE FRAME: {len(fb):,} px sha256={ref['frame_sha256'][:16]}",
              flush=True)
    else:
        print("  (no full frame emitted within max cycles)", flush=True)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "doom64.c4img"))
    ap.add_argument("--ref-out", default=str(Path(__file__).parent / "doom64_ref.json"))
    ap.add_argument("--max-cycles", type=int, default=2_000_000_000)
    ap.add_argument("--skip-ref", action="store_true")
    args = ap.parse_args()

    code, data, argc_at = compile_doom()
    write_image(args.out, code, data, argc_at)
    if not args.skip_ref:
        import json
        ref = run_reference(code, data, argc_at, args.max_cycles)
        Path(args.ref_out).write_text(json.dumps(ref, indent=2))
        print(f"  wrote reference -> {args.ref_out}", flush=True)


if __name__ == "__main__":
    main()
