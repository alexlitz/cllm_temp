#!/usr/bin/env python3
"""build_interactive_image.py -- build the PLAYABLE E1M1 LEVEL-BOOT Doom image
for the browser/WASM c4 VM.

The interactive_full E1M1 gameplay port (id_port/interactive_full/doom_interactive.c,
produced by assemble_interactive.py with C4_DOOM_BOOT=level: real G_ driver + full
play sim, input un-stubbed via fd0, wipe=0, singletics=1) is byte-exact on the
**32-bit-VALUE** c4 stack (c4vm32.py <-> native c4draft; DEMO1 whole-run byte-exact).
Under 64-bit VALUES it computes a wild char* (a latent 32<->64 pointer-width bug in
the port) that both c4vm.py (64-bit) and native x86_64 c4draft FAULT on -- only a
wasm32 usize truncation would paper over it (non-byte-exact).  So the browser runs
this image in the c4 VM's **32-bit VALUE mode** (C4IMG32; src/vm.rs WordCfg=W32),
staying byte-exact to the proven c4vm32.py reference (first E1M1 frame SHA 615cc11b).

This script emits a C4IMG32 image (same format the native c4vm32.py / c4draft load)
and records a c4vm32.py per-frame reference (scripted turn/forward/fire input) so
the Rust/WASM VM can be gated byte-exact.

Image format C4IMG32 (little-endian): 8-byte magic "C4IMG32\0" then six u32
(n_code, n_data, data_base, stack_top, mem_size, n_argc); then n_code 9-byte
(op:i8, imm:i64) records; then n_data data bytes; then n_argc (idx:u32, argc:u32)
pairs.  The WAD is NOT embedded; the frontend supplies doom1.wad.
"""
import sys, os, struct, time, hashlib, json, argparse
from pathlib import Path

# The E1M1 level-boot source + the 32-bit build path both live in c4_doom's
# interactive_full.  Prefer the dedicated task-playdoom-e1m1 worktree.
IF_DIRS = [
    Path("/home/alexlitz/Documents/misc/c4_doom/.wt-playdoom-e1m1/id_port/"
         "interactive_full"),
    Path("/home/alexlitz/Documents/misc/c4_doom/id_port/interactive_full"),
]
ID_PORT = Path("/home/alexlitz/Documents/misc/c4_doom/id_port")
C4_RELEASE = Path("/home/alexlitz/Documents/misc/c4_release/c4_release")
sys.path.insert(0, str(C4_RELEASE))
sys.path.insert(0, str(ID_PORT))

from src.compiler import Compiler, Op, Symbol, INT  # noqa: E402
import c4vm32  # noqa: E402  (the 32-bit reference the E1M1 port is byte-exact to)

LSEEK, FSTAT = 40, 41
SYSCALL_OPS = {c4vm32.OPEN, c4vm32.READ, c4vm32.CLOS, c4vm32.PRTF, LSEEK, FSTAT,
               c4vm32.PUTCHAR, c4vm32.GETCHAR}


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


def _find_src():
    for d in IF_DIRS:
        p = d / "doom_interactive.c"
        if p.exists():
            return p
    raise SystemExit(
        "no interactive_full/doom_interactive.c found -- build it in c4_doom "
        "first: C4_DOOM_BOOT=level python3 assemble_interactive.py")


# --free lifo (opt-in; the default stays the bump allocator whose free() is a no-op): free(p)
# reclaims p when p is the most recent allocation not yet reclaimed, so the port's per-call
# temporaries (malloc ... free in the same function: __dbg_emit_dec, c4_fmt_int, the sprintfN
# argument blocks, W_CheckNumForName, I_PostKey) stop growing the heap every frame.
# Diagnostic only: frames differ from the bump image (even a 512-byte heap shift alone changes
# frames: the port reads memory that depends on the heap layout).
# A 64-entry stack of allocation starts; when it is full it is emptied (older blocks are then
# never reclaimed -- never reclaimed early).  Reclaiming p releases everything above p: all of
# it was allocated after p, and every such block is above p on the stack, so p is the top only
# when each of them has already been freed.
LIFO_MALLOC = """
int __heap_ptr;
int *__lifo;
int __lifo_n;

int malloc(int size) {
    int aligned_size;
    int ptr;
    if (size <= 0) {
        return 0;
    }
    if (__heap_ptr == 0) {
        __heap_ptr = 0x20000;
    }
    if (__lifo == 0) {
        __lifo = (int *) __heap_ptr;
        __heap_ptr = __heap_ptr + 64 * 8;
    }
    aligned_size = ((size + 7) / 8) * 8;
    ptr = __heap_ptr;
    __heap_ptr = __heap_ptr + aligned_size;
    if (__lifo_n >= 64) {
        __lifo_n = 0;
    }
    __lifo[__lifo_n] = ptr;
    __lifo_n = __lifo_n + 1;
    return ptr;
}

int free(int ptr) {
    char *q;
    if (ptr != 0 && __lifo_n > 0 && __lifo[__lifo_n - 1] == ptr) {
        __lifo_n = __lifo_n - 1;
        // re-zero the reclaimed bytes: a bump heap hands out zeroed memory, and the port
        // may read a fresh block before writing it
        q = (char *) ptr;
        while ((int) q < __heap_ptr) {
            *q = 0;
            q = q + 1;
        }
        __heap_ptr = ptr;
    }
    return 0;
}
"""


def _lifo_stdlib(stdlib):
    a = stdlib.index("// Global heap pointer")
    b = stdlib.index("// memset")
    return stdlib[:a] + LIFO_MALLOC + "\n" + stdlib[b:]


FREE_MODE = "bump"


def compile_doom(src_path):
    src = Path(src_path).read_text()
    stdlib_path = C4_RELEASE / "src" / "compiler" / "stdlib" / "memory.c4"
    if not stdlib_path.exists():
        stdlib_path = C4_RELEASE / "src" / "stdlib" / "memory.c4"
    stdlib = stdlib_path.read_text()
    if FREE_MODE == "lifo":
        stdlib = _lifo_stdlib(stdlib)
    sys.setrecursionlimit(1_000_000)

    print(f"compiling {src_path} (E1M1 level-boot, 32-bit) ...", flush=True)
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
        f.write(b"C4IMG32\0")
        f.write(struct.pack("<IIIIII", len(code), len(data), c4vm32.DATA_BASE,
                            c4vm32.STACK_TOP, c4vm32.MEM_SIZE, len(argc_at)))
        for op, imm in code:
            f.write(struct.pack("<bq", op if op < 128 else op - 256, imm))
        f.write(bytes(data))
        for idx, ac in sorted(argc_at.items()):
            f.write(struct.pack("<II", idx, ac))
    print(f"  wrote image -> {path} ({os.path.getsize(path):,} bytes)", flush=True)


# scripted input (doom keycodes): idle to boot, then turn-right, forward,
# turn-left, fire.  frame_index -> [(type, keycode), ...] fed BEFORE that tic.
RIGHT, LEFT, UP, FIRE = 0xae, 0xac, 0xad, 157
DEFAULT_INPUT = [
    (8,  [(0, RIGHT)]), (12, [(1, RIGHT)]),
    (13, [(0, UP)]),    (17, [(1, UP)]),
    (18, [(0, LEFT)]),  (21, [(1, LEFT)]),
    (22, [(0, FIRE)]),  (23, [(1, FIRE)]),
]


def run_reference(code, data, argc_at, n_frames, max_cycles):
    os.chdir(str(ID_PORT))  # so open("./doom1.wad") resolves
    sched = {}
    for fidx, evs in DEFAULT_INPUT:
        sched.setdefault(fidx, []).extend(evs)

    vm = c4vm32.C4VM32(code, stdin=bytearray(), data=data)
    vm.progress_every = 0
    print(f"running c4vm32.py reference for {n_frames} E1M1 frames "
          f"(scripted input; max {max_cycles:,} cycles) ...", flush=True)
    t0 = time.time()
    scanned = 0
    prev_cycle = 0
    frames = []
    for fidx in range(n_frames):
        for ty, code_k in sched.get(fidx, []):
            vm.stdin += bytes([ty, code_k])
        vm.stdin += b"\xff\x00"
        got = None
        while not vm.halted and vm.cycle < max_cycles:
            vm.run(max_cycles=min(vm.cycle + 5_000_000, max_cycles),
                   syscall_argc=argc_at)
            out = bytes(vm.stdout)
            nl = out.find(b"\n", scanned)
            while nl != -1:
                line = out[scanned:nl]
                if len(line) >= 100000 and all(
                        c in b"0123456789abcdef" for c in line[:64]):
                    got = bytes.fromhex(line.decode("ascii"))
                    scanned = nl + 1
                    break
                scanned = nl + 1
                nl = out.find(b"\n", scanned)
            if got is not None:
                break
        if got is None:
            print(f"  (no frame {fidx} within budget; halted={vm.halted})",
                  flush=True)
            break
        dcyc = vm.cycle - prev_cycle
        prev_cycle = vm.cycle
        sha = hashlib.sha256(got).hexdigest()
        frames.append({"frame": fidx, "cycle": vm.cycle, "dcycle": dcyc,
                       "sha256": sha})
        print(f"  FRAME {fidx:2d} cycle={vm.cycle:,} dcycle={dcyc:,} "
              f"sha256={sha[:16]}", flush=True)
    dt = time.time() - t0
    print(f"  reference: {len(frames)} frames, {vm.cycle:,} cycles in {dt:.1f}s "
          f"({vm.cycle/dt/1e6:.3f}M/s)", flush=True)
    return {"n_frames": len(frames), "frames": frames, "input": DEFAULT_INPUT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None,
                    help="interactive_full E1M1 level-boot doom_interactive.c")
    ap.add_argument("--out", default=str(
        Path(__file__).parent / "doom_interactive_level32.c4img"))
    ap.add_argument("--ref-out", default=str(
        Path(__file__).parent / "doom_interactive_level32_ref.json"))
    ap.add_argument("--frames", type=int, default=26)
    ap.add_argument("--max-cycles", type=int, default=4_000_000_000)
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--free", choices=["bump", "lifo"], default="bump",
                    help="lifo: free() reclaims the most recent allocation (diagnostic opt-in image; NOT "
                         "frame-identical: the port's frames depend on the heap layout, see "
                         "docs/DOOM_MIRROR_DRAFT.md section 16)")
    args = ap.parse_args()
    global FREE_MODE
    FREE_MODE = args.free

    src = Path(args.src) if args.src else _find_src()
    code, data, argc_at = compile_doom(src)
    write_image(args.out, code, data, argc_at)
    if not args.skip_ref:
        ref = run_reference(code, data, argc_at, args.frames, args.max_cycles)
        ref["src"] = str(src)
        Path(args.ref_out).write_text(json.dumps(ref, indent=2))
        print(f"  wrote reference -> {args.ref_out}", flush=True)


if __name__ == "__main__":
    main()
