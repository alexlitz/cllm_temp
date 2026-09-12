#!/usr/bin/env python3
"""Rerun the c4vm32.py 26-frame scripted-input reference from the existing
C4IMG32 image, printing per-frame cycle+sha, to compare against the WASM
interpreter/AOT (frame 8 divergence investigation)."""
import sys, os, struct, time, hashlib
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
import c4vm32

IMG = "doom_interactive_level32.c4img"
raw = open(IMG, "rb").read()
assert raw[:8] == b"C4IMG32\0"
n_code, n_data, data_base, stack_top, mem_size, n_argc = struct.unpack("<IIIIII", raw[8:32])
off = 32
code = []
for _ in range(n_code):
    op = raw[off]; imm = struct.unpack("<q", raw[off+1:off+9])[0]; off += 9
    code.append((op if op < 128 else op - 256, imm))
data = raw[off:off+n_data]; off += n_data
argc_at = {}
for _ in range(n_argc):
    idx, ac = struct.unpack("<II", raw[off:off+8]); off += 8
    argc_at[idx] = ac

os.chdir("/home/alexlitz/Documents/misc/c4_release/.wt-aot/c4_release/analysis/browser_doom/web")
vm = c4vm32.C4VM32(code, stdin=bytearray(), data=data)
vm.progress_every = 0

RIGHT, LEFT, UP, FIRE = 0xae, 0xac, 0xad, 157
SCHED = {
    8: [(0, RIGHT)], 12: [(1, RIGHT)],
    13: [(0, UP)], 17: [(1, UP)],
    18: [(0, LEFT)], 21: [(1, LEFT)],
    22: [(0, FIRE)], 23: [(1, FIRE)],
}
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 26
scanned = 0
prev_cycle = 0
for fidx in range(NF):
    for ty, c in SCHED.get(fidx, []):
        vm.stdin += bytes([ty, c])
    vm.stdin += b"\xff\x00"
    got = None
    while not vm.halted and vm.cycle < 4_000_000_000:
        vm.run(max_cycles=min(vm.cycle + 5_000_000, 4_000_000_000), syscall_argc=argc_at)
        out = bytes(vm.stdout)
        nl = out.find(b"\n", scanned)
        while nl != -1:
            line = out[scanned:nl]
            if len(line) >= 100000 and all(c in b"0123456789abcdef" for c in line[:64]):
                got = bytes.fromhex(line.decode("ascii")); scanned = nl + 1; break
            scanned = nl + 1
            nl = out.find(b"\n", scanned)
        if got is not None:
            break
    if got is None:
        print(f"(no frame {fidx})"); break
    d = vm.cycle - prev_cycle; prev_cycle = vm.cycle
    print(f"FRAME {fidx:2d} cycle={vm.cycle} dcycle={d} sha256={hashlib.sha256(got).hexdigest()[:16]}")
