#!/usr/bin/env python3
"""STEP 1 second backend: run the SAME musl-strlen hello bytecode on the GPU
verify_blocks self-emulation runtime, byte-exact.

Reuses c4_min/run_coreutil_selfemu.py's build_model (install_local_attention
drop_local_kv=True content_bound_global=True) + verify_blocks(fast=True) +
fused_megablock (via env), NO C4_PRECOMPUTED_SCHEDULE, NO direct-CAM.  The C is
compiled through the CORRECT musl pipeline (cpp c4-tree -> normalize ->
transpile.py -> compiler32), identical to the CPU run.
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
os.environ.setdefault("C4_FUSED_MEGABLOCK", "1")   # the throughput lever (byte-exact)

import re
import torch
import cpp_normalize as N
import transpile as T
import compiler32 as C
import c4_min.nibble_pure_forward as _PF
import c4_min.nibble_pure_forward_complete as PFC
import c4_min.nibble_pure_forward_cached as _PFCa
_PF.SP_INIT = PFC.SP_INIT = _PFCa.SP_INIT = 0x10000
from c4_min import isa
from c4_min import nibble_filesys as FS
from c4_min.pf_speculative import draft_pf_program, verify_blocks
import c4_min.run_coreutil_selfemu as RS
from c4_min.coreutil_selfemu_abi import (install_coreutil_selfemu_abi,
                                         install_compiler_abi_file_dispatcher)


def cpp(path):
    cmd = ["gcc", "-E", "-std=c90", "-nostdinc", "-U__GNUC__", "-D_XOPEN_SOURCE=700",
           "-I" + MUSL + "/arch/c4", "-I" + MUSL + "/arch/generic",
           "-I" + MUSL + "/obj/src/internal", "-I" + MUSL + "/src/include",
           "-I" + MUSL + "/src/internal", "-I" + MUSL + "/obj/include",
           "-I" + MUSL + "/include", path]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _strip_empty_static_init(s):
    return re.sub(r'int\s+c4_static_init\s*\(\s*\)\s*\{[^}]*\}', '', s)


# --- build the combined C (identical to the CPU build) ---
prog_c = T.transpile(N.normalize(cpp(os.path.join(os.path.dirname(os.path.abspath(__file__)),"hello_musl_strlen.c"))))
strlen_c = T.transpile(N.normalize(cpp(MUSL + "/src/string/strlen.c")))
combined = _strip_empty_static_init(strlen_c) + "\n" + prog_c
combined = re.sub(r'\bint\s+main\s*\(\s*\)', 'int __c4_user_main()', combined, count=1)
combined += "\nint main(){ c4_static_init(); return __c4_user_main(); }\n"

bytecode, data = C.compile_c(combined, link_stdlib=True)
ops = [int(w) & 0xFF for w in bytecode]
imms = [int(w) >> 8 for w in bytecode]
op64, op65 = ops.count(64), ops.count(65)
RS._apply_pow2(ops, imms)


def _tag(ops, imms, n):
    """Same as RS.tag_compiler_syscalls_raw but folds the syscall argc as a WORD
    COUNT (imm//WORD), which is what the selfemu compiler-ABI PRTF dispatcher
    (arg(i)=load(sp+4*(argc-1-i))) expects — matching the proven CPU path."""
    out = []
    for i in range(n):
        op, imm = int(ops[i]), int(imms[i])
        if op in RS.SYSCALL_ARGC_OPS and i + 1 < n and int(ops[i + 1]) == RS.ADJ:
            imm = int(imms[i + 1]) // 4          # argc as a COUNT (words)
        if op in (0, 6, 7):                      # LEA, ENT, ADJ byte->slot
            simm = imm if imm < (1 << 23) else imm - (1 << 24)
            assert simm % 4 == 0
            out.append(isa.Instr(op, simm // 4))
        else:
            out.append(isa.Instr(op, imm & 0xFFFFFFFF))
    return out


code = _tag(ops, imms, len(ops))
data_seg = {0x10000 + i: int(b) & 0xFF for i, b in enumerate(data or [])}
print("compiled: %d ops op64=%d op65=%d" % (len(ops), op64, op65))

# --- gcc reference ---
gcc_out = b"hello, world\n"

# --- draft (reference ISA transition) ---
install_compiler_abi_file_dispatcher()
install_coreutil_selfemu_abi()
fio = FS.FileOpState(runner=FS.FileRunner(
    fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(b"", neural=True)))
draft = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF,
                         data_seg=data_seg, fio=fio)
print("draft: %d steps halted=%s ref_stdout=%r"
      % (draft.step_count, draft.halted, bytes(fio.runner.stdout)))

# --- GPU model + verify_blocks (the second transformer backend) ---
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
cs = max(len(code) + 2, 64)
sparse, L = RS.build_model(dev, cs)
stats = {}
vr = verify_blocks(sparse, L, code, draft, block_steps=1000, device=dev,
                   evict=True, mask=0xFFFFFFFF, stats=stats, fast=True,
                   oom_backoff=True, min_block_steps=4, prime_chunk=2048)
gpu_out = bytes(fio.runner.stdout)
import resource
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print("\n=== STEP 1 GPU verify_blocks (self-emu runtime) ===")
print("  all_matched : %s  accepted=%d/%d  forwards=%d"
      % (bool(vr.all_matched), vr.accepted_steps, vr.total_steps, vr.forwards))
print("  first_mismatch: %s" % (vr.first_mismatch,))
print("  GPU stdout  : %r" % gpu_out)
print("  == gcc      : %s" % (gpu_out == gcc_out))
print("  peak_vram_gb: %.3f  peak_rss_gb: %.2f"
      % (stats.get("peak_vram_gb", 0.0), rss))
print("  op64/op65   : %d/%d" % (op64, op65))
print("  fused_megablock=%s local_window=%s bounded_KV=drop_local+content_bound"
      % (os.environ.get("C4_FUSED_MEGABLOCK"), os.environ.get("C4_LOCAL_WINDOW", "96")))
ok = bool(vr.all_matched) and (gpu_out == gcc_out) and op64 == 0 and op65 == 0
print("  VERDICT: %s" % ("BYTE-EXACT ON GPU TRANSFORMER" if ok else "FAIL"))
