#!/usr/bin/env python3
"""End-to-end baseline: compile a plain hello-world with compiler32, run it on
(a) the native c4-VM reference (ref_trace_compiler_abi), (b) the CPU min-flop
Fp32LimbFullISAVM backend, gate stdout byte-exact vs the native `gcc` reference,
and confirm ZERO putchar/getchar (op 64/65).

This proves the compiler32 -> c4-bytecode -> {native VM, CPU transformer backend}
chain is sound for a hello-world; the musl SUBSTITUTION is what is blocked (see
probe_musl_frontier.py), NOT this chain.
"""
import os, sys, subprocess
REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4_musl_cache")
os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import compiler32 as C
from c4_min import isa
import examples.coreutils_on_minflop_cpu as CU
from examples.clever_minflop_fp32_runtime import _MASK32, _join32_int

HELLO = 'int main(){ printf("hello, world\\n"); return 0; }'

# ---- native gcc reference ----
gcc_out = None
try:
    with open("/tmp/_hello_ref.c", "w") as f:
        f.write('#include <stdio.h>\nint main(void){ printf("hello, world\\n"); return 0; }\n')
    subprocess.run(["gcc", "-static", "-o", "/tmp/_hello_ref", "/tmp/_hello_ref.c"], check=True,
                   stderr=subprocess.DEVNULL)
    gcc_out = subprocess.run(["/tmp/_hello_ref"], capture_output=True).stdout
except Exception as e:
    print("  (gcc unavailable, using literal reference):", e)
    gcc_out = b"hello, world\n"
print("native reference stdout:", repr(gcc_out))

# ---- compile with compiler32 ----
bytecode, data = C.compile_c(HELLO, link_stdlib=False)
ops = [int(w) & 0xFF for w in bytecode]
imms = [int(w) >> 8 for w in bytecode]
op64 = ops.count(64); op65 = ops.count(65)
code = CU.tag_syscalls(ops, imms, len(ops))
mem_init = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
print(f"compiled: {len(ops)} ops, putchar(op65)={op65}, getchar(op64)={op64}")

# ---- (a) native c4-VM reference trace ----
ref_regs, ref_mem, ref_runner = CU.ref_trace_compiler_abi(code, 2000, b"", dict(mem_init))
native_stdout = bytes(ref_runner.stdout)
print("native c4-VM stdout:", repr(native_stdout))
native_ok = native_stdout == gcc_out

# ---- (b) CPU min-flop transformer backend ----
B = 4
vm = CU._build_limb(code, B, b"", dict(mem_init))
CU._run_to_halt(vm, 2000, CU._sp_of_limb)
cpu_stdout = bytes(vm.io.runner.stdout)
print("CPU min-flop backend stdout:", repr(cpu_stdout))
# all-lanes-identical is asserted inside the limb VM; register L-inf vs ref:
cpu_ok = cpu_stdout == gcc_out

print("\n=== BASELINE HELLO-WORLD (no musl) ===")
print(f"  native c4-VM == gcc : {native_ok}")
print(f"  CPU backend  == gcc : {cpu_ok}")
print(f"  putchar/getchar     : {op65}/{op64}  (op64=0 op65=0 required)")
print(f"  VERDICT: chain {'SOUND' if (native_ok and cpu_ok and op64==0 and op65==0) else 'BROKEN'}")
