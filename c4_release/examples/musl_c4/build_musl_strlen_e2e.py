#!/usr/bin/env python3
"""STEP 1 (de-risk): a no-varargs hello that LINKS a real musl TU (strlen.c),
compiled through the CORRECT pipeline: gcc -E (c4 include tree) -> normalize
(cpp-noise pre-pass, Doom-untouched) -> transpile.py -> compiler32, then run on
the native c4-VM AND the CPU min-flop transformer backend, byte-exact vs gcc.
Emits the c4 bytecode as a .npz-free plain list for the GPU runner too.
"""
import os
import subprocess
import sys

MUSL = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release/third_party/musl"
REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4_musl_cache")
os.environ.setdefault("PYTHONHASHSEED", "0")

import cpp_normalize as N
import transpile as T
import compiler32 as C
from c4_min import isa  # noqa
import examples.coreutils_on_minflop_cpu as CU


def cpp(src_path):
    """Preprocess with the real c4-target musl include tree, __GNUC__ UNDEFINED
    (forces musl's scalar byte paths -> byte-exact on the c4 32-bit word)."""
    cmd = ["gcc", "-E", "-std=c90", "-nostdinc", "-U__GNUC__", "-D_XOPEN_SOURCE=700",
           "-I" + MUSL + "/arch/c4", "-I" + MUSL + "/arch/generic",
           "-I" + MUSL + "/obj/src/internal", "-I" + MUSL + "/src/include",
           "-I" + MUSL + "/src/internal", "-I" + MUSL + "/obj/include",
           "-I" + MUSL + "/include", src_path]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


_HERE = os.path.dirname(os.path.abspath(__file__))
_WORK = "/media/data/musl_c4_work"
os.makedirs(_WORK, exist_ok=True)

# --- the program TU + the real musl strlen.c TU (concatenated after lowering) ---
prog_i = cpp(os.path.join(_HERE, "hello_musl_strlen.c"))
strlen_i = cpp(MUSL + "/src/string/strlen.c")

import re
prog_c = T.transpile(N.normalize(prog_i))
strlen_c = T.transpile(N.normalize(strlen_i))


def _strip_empty_static_init(s):
    # each transpiled TU emits its own `int c4_static_init(){...}`; multi-TU link
    # keeps exactly ONE.  Drop the (empty) one from the library TU.
    return re.sub(r'int\s+c4_static_init\s*\(\s*\)\s*\{[^}]*\}', '', s)


# strlen.c's own transpiled output defines strlen(); the program TU references it.
# Concatenate (callee first so the classic-c4 forward-ref rule is satisfied).
combined = _strip_empty_static_init(strlen_c) + "\n" + prog_c
# The transpiler defers every GLOBAL initializer into `c4_static_init()`; a real
# link (link_doom_transpiled.py:266) calls it from the startup BEFORE main's body.
# Rename the program's `main` to `__c4_user_main` and synthesize a driver `main`
# that runs c4_static_init() first, exactly like the Doom link driver.
combined = re.sub(r'\bint\s+main\s*\(\s*\)', 'int __c4_user_main()', combined, count=1)
combined += "\nint main(){ c4_static_init(); return __c4_user_main(); }\n"
open(os.path.join(_WORK, "hello_musl_strlen.combined.c"), "w").write(combined)

bc, data = C.compile_c(combined, link_stdlib=False)
ops = [int(w) & 0xFF for w in bc]
imms = [int(w) >> 8 for w in bc]
op64, op65 = ops.count(64), ops.count(65)
print("COMPILED: %d ops  op64(getchar)=%d op65(putchar)=%d" % (len(bc), op64, op65))

# --- native gcc reference ---
with open("/tmp/_hms_ref.c", "w") as f:
    f.write('#include <string.h>\n#include <stdio.h>\n'
            'int main(void){const char*m="hello, world\\n";size_t n=strlen(m);'
            'printf("%s",m);return (int)(n-13);}\n')
subprocess.run(["gcc", "-static", "-O0", "-o", "/tmp/_hms_ref", "/tmp/_hms_ref.c"],
               check=True, stderr=subprocess.DEVNULL)
gcc_out = subprocess.run(["/tmp/_hms_ref"], capture_output=True).stdout
print("gcc reference stdout:", repr(gcc_out))

# --- run on the native c4-VM (compiler-ABI trace) ---
code = CU.tag_syscalls(ops, imms, len(ops))
mem_init = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
ref_regs, ref_mem, ref_runner = CU.ref_trace_compiler_abi(code, 20000, b"", dict(mem_init))
c4vm_out = bytes(ref_runner.stdout)
print("c4-VM stdout:", repr(c4vm_out))

# --- run on the CPU min-flop transformer backend ---
B = 4
vm = CU._build_limb(code, B, b"", dict(mem_init))
CU._run_to_halt(vm, 20000, CU._sp_of_limb)
cpu_out = bytes(vm.io.runner.stdout)
print("CPU min-flop backend stdout:", repr(cpu_out))

native_ok = (c4vm_out == gcc_out)
cpu_ok = (cpu_out == gcc_out)
print("\n=== STEP 1: no-varargs hello LINKING real musl strlen.c ===")
print("  gcc -E (c4 tree) -> normalize -> transpile.py -> compiler32 : OK")
print("  c4-VM       == gcc : %s" % native_ok)
print("  CPU backend == gcc : %s" % cpu_ok)
print("  op64/op65          : %d/%d" % (op64, op65))
print("  VERDICT: %s" % ("CHAIN SOUND (byte-exact)"
                         if (native_ok and cpu_ok and op64 == 0 and op65 == 0)
                         else "BROKEN"))

# persist the bytecode for the GPU runner (STEP 1 second backend)
import json
json.dump({"ops": ops, "imms": imms, "data": [int(b) & 0xFF for b in (data or [])]},
          open(os.path.join(_WORK,"hello_musl_strlen.bc.json"),"w"))
