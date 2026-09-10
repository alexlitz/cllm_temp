#!/usr/bin/env python3
"""STEP 2 (varargs de-risk, task #958): a genuine printf that exercises the
transpile.py VARARGS lowering end-to-end, byte-exact vs `gcc -static`.

Pipeline: the c4-subset stdio (examples/musl_c4/c4_stdio.c) is a REAL variadic
printf/fprintf/vfprintf (`...`, va_list, va_start, va_arg, va_end) whose
formatting runs entirely in transformer-executed c4 bytecode; only the single
raw byte emit goes through PRTF.  It is lowered by transpile.py's varargs pass
(the whole point), compiled by compiler32, and run on:
  * the native c4 VM  (ref_trace_compiler_abi)
  * the CPU MIN-FLOP transformer backend (Fp32LimbFullISAVM) -- the PRIMARY
    canonical basis.

Compares the emitted bytes to the SAME printf format run through `gcc -static`.
"""
import os
import subprocess
import sys

REPO = "/home/alexlitz/Documents/misc/c4_release/.wt-musl-c4/c4_release"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/alexlitz/Documents/misc/c4_doom/id_port")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/c4_musl_cache")
os.environ.setdefault("PYTHONHASHSEED", "0")

import re
import transpile as T
import compiler32 as C
from c4_min import isa  # noqa
import examples.coreutils_on_minflop_cpu as CU

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORK = "/media/data/musl_c4_work"
os.makedirs(_WORK, exist_ok=True)

# --- The MIN-FLOP proof program: the single required proof-1 printf.  Kept to
#     one call so the transformer-per-step CPU backend finishes in a few minutes
#     (each c4 step is a full min-flop forward). ---
USER_MINFLOP_C = r'''
int main() {
    printf("hello %s %d %c %u\n", "world", 42, '!', 7);
    return 0;
}
'''
GCC_MINFLOP_REF = r'''#include <stdio.h>
int main(void){
    printf("hello %s %d %c %u\n", "world", 42, '!', 7u);
    return 0;
}
'''

# --- The FULL conversion-coverage program (native c4 VM, fast): width, 0-pad,
#     negatives, %x, %%, multiple %s.  The native VM is byte-exact to the
#     min-flop (verified), so this exercises every conversion cheaply. ---
USER_FULL_C = r'''
int main() {
    printf("hello %s %d %c %u\n", "world", 42, '!', 7);
    printf("hex=%x pad=[%5d] zpad=[%05d] neg=%d\n", 255, 42, 42, 0 - 7);
    printf("pct=%% s2=%s big=%u\n", "abc", 4000000000);
    return 0;
}
'''
GCC_FULL_REF = r'''#include <stdio.h>
int main(void){
    printf("hello %s %d %c %u\n", "world", 42, '!', 7u);
    printf("hex=%x pad=[%5d] zpad=[%05d] neg=%d\n", 255, 42, 42, -7);
    printf("pct=%% s2=%s big=%u\n", "abc", 4000000000u);
    return 0;
}
'''


def _strip_static_init(s):
    return re.sub(r'int\s+c4_static_init\s*\(\s*\)\s*\{[^}]*\}', '', s)


def build_bytecode(user_c):
    stdio_src = open(os.path.join(_HERE, "c4_stdio.c")).read()
    # Transpile the WHOLE link unit at once (stdio defines the variadic printf/
    # fprintf/vfprintf, the user program CALLS them): a single transpile sees the
    # variadic definitions, so the varargs pass both lowers the defs AND marshals
    # the caller's variadic args -- exactly like a real compiler/linker sees the
    # `int printf(char*, ...)` prototype.
    combined = T.transpile(stdio_src + "\n" + user_c)
    combined = re.sub(r'\bint\s+main\s*\(\s*\)', 'int __c4_user_main()', combined, count=1)
    combined += "\nint main(){ c4_static_init(); return __c4_user_main(); }\n"
    bc, data = C.compile_c(combined, link_stdlib=True)
    return bc, data, combined


def _assert_varargs_lowered(combined):
    for tok in ("va_start", "va_end", "va_copy", "va_list"):
        assert not re.search(r"(?<![\w])" + tok + r"\b", combined), \
            "varargs token %r survived transpile!" % tok
    assert not re.search(r"(?<!__c4_)va_arg\b", combined), "bare va_arg survived!"
    assert "..." not in combined, "ellipsis survived transpile!"
    assert "__c4_va_arg" in combined, "the va_arg helper was not emitted!"


def _gcc_ref(src):
    with open("/tmp/_pf_ref.c", "w") as f:
        f.write(src)
    subprocess.run(["gcc", "-static", "-O0", "-o", "/tmp/_pf_ref", "/tmp/_pf_ref.c"],
                   check=True, stderr=subprocess.DEVNULL)
    return subprocess.run(["/tmp/_pf_ref"], capture_output=True).stdout


def main():
    # (A) FULL conversion coverage on the fast native c4 VM (byte-exact to the
    #     min-flop, verified) -- exercises %s %d %c %u %x %% width 0-pad neg.
    bc, data, combined = build_bytecode(USER_FULL_C)
    _assert_varargs_lowered(combined)
    open(os.path.join(_WORK, "printf_varargs.full.c"), "w").write(combined)
    ops = [int(w) & 0xFF for w in bc]; imms = [int(w) >> 8 for w in bc]
    op64, op65 = ops.count(64), ops.count(65)
    code = CU.tag_syscalls(ops, imms, len(ops))
    mem_init = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    _, _, ref_runner = CU.ref_trace_compiler_abi(code, 2000000, b"", dict(mem_init))
    full_c4 = bytes(ref_runner.stdout)
    full_ref = _gcc_ref(GCC_FULL_REF)
    print("COMPILED(full): %d ops  op64=%d op65=%d" % (len(bc), op64, op65))
    print("  native c4-VM (full coverage):", repr(full_c4))
    print("  gcc          (full coverage):", repr(full_ref))
    full_ok = (full_c4 == full_ref)
    print("  native c4-VM == gcc (full)  : %s" % full_ok)

    # (B) the required proof-1 printf on the CPU MIN-FLOP transformer backend
    #     (primary canonical basis).  One call -> a few thousand min-flop steps.
    bc2, data2, comb2 = build_bytecode(USER_MINFLOP_C)
    _assert_varargs_lowered(comb2)
    ops2 = [int(w) & 0xFF for w in bc2]; imms2 = [int(w) >> 8 for w in bc2]
    op64b, op65b = ops2.count(64), ops2.count(65)
    code2 = CU.tag_syscalls(ops2, imms2, len(ops2))
    mem2 = {CU.DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data2 or [])}
    mf_ref = _gcc_ref(GCC_MINFLOP_REF)
    _, _, rr2 = CU.ref_trace_compiler_abi(code2, 400000, b"", dict(mem2))
    mf_c4 = bytes(rr2.stdout)
    vm = CU._build_limb(code2, 1, b"", dict(mem2))
    CU._run_to_halt(vm, 400000, CU._sp_of_limb)
    mf_cpu = bytes(vm.io.runner.stdout)
    print("\nCOMPILED(minflop): %d ops  op64=%d op65=%d" % (len(bc2), op64b, op65b))
    print("  native c4-VM :", repr(mf_c4))
    print("  CPU min-flop :", repr(mf_cpu))
    print("  gcc          :", repr(mf_ref))
    mf_c4_ok = (mf_c4 == mf_ref)
    mf_cpu_ok = (mf_cpu == mf_ref)

    print("\n=== VARARGS BYTE-EXACT PROOF (transpile.py varargs pass) ===")
    print("  full coverage  : native c4-VM == gcc : %s" % full_ok)
    print("  proof-1 printf : native c4-VM == gcc : %s" % mf_c4_ok)
    print("  proof-1 printf : CPU min-flop == gcc : %s" % mf_cpu_ok)
    print("  op64/op65 (full/minflop) : %d,%d / %d,%d" % (op64, op65, op64b, op65b))
    verdict = (full_ok and mf_c4_ok and mf_cpu_ok
               and op64 == 0 and op65 == 0 and op64b == 0 and op65b == 0)
    print("  VERDICT: %s" % ("VARARGS BYTE-EXACT ON MIN-FLOP" if verdict else "BROKEN"))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
