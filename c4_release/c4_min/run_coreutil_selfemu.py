#!/usr/bin/env python3
r"""run_coreutil_selfemu.py — run the 10 c4-subset coreutils on the CANONICAL
optimized SELF-EMULATION runtime (generic-runtime-v2 / the ``verify_blocks`` path),
byte-exact vs ``gcc -m32 -std=c90``.

This is the SAME genuine-transformer-math runtime doom/quine use:
  * ``draft_pf_program``  — the free CPU logical-VM draft-ahead (§Speculation).
  * ``verify_blocks(... fast=True)`` — the GENUINE per-block argmax softmax1
    transformer forward; ``all_matched`` proves the model's argmax register state
    == the draft at EVERY step-query row (the transformer computed every op).
  * ``install_local_attention(window=96, drop_local_kv=True,
    content_bound_global=True)`` — the BOUNDED-KV lever that closed the quine OOM
    (24.1GB -> 0.33GB byte-exact).  Standard-technique KV, NOT direct-CAM.
  * ``C4_FUSED_MEGABLOCK=1`` (+ dead-block fusion) — the throughput lever that
    composes byte-exact into ``verify_blocks``.

VANILLA / HONESTY:  fast=True genuine softmax1.  NO ``C4_PRECOMPUTED_SCHEDULE``,
NO ``C4_SELFEMU_DIRECT_CAM`` / any direct-CAM shortcut (the standing NO-DIRECT-CAM
rule).  The byte-exact gate is ``all_matched==True`` AND decoded stdout == gcc.

The coreutils are compiled UNCHANGED from ``examples/coreutils/*.c`` by the same
``compiler32`` the existing harness uses.  Their ``putchar``/``getchar`` (opcodes
65/64) are serviced through the driver's OS-boundary via
``coreutil_selfemu_abi.install_coreutil_selfemu_abi`` — the SAME ``fio.runner``
stdout / neural-input-KV channel PRTF/READ use (see that module's docstring).
The genuine transformer still computes every ALU/cmp/branch/PSH/LI/SI/LC op.
"""
from __future__ import annotations
import os, sys, time, subprocess, json, resource

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["C4_PF_CFM"] = "1"
# wide (32-bit) config — coreutils use full-word pointer/index arithmetic + 32-bit
# cmp (getchar() != -1) exactly like doom's wide build.
os.environ.setdefault("C4_DRAFT_CMP32", "1")
os.environ.setdefault("C4_CMP32", "1")
os.environ.setdefault("C4_CMP32_ORDER", "1")
os.environ.setdefault("C4_SHIFT32", "1")
os.environ.setdefault("C4_PC_WIDE", "1")
os.environ.setdefault("C4_CODE_ADDR_BITS", "20")
# FULL 32-bit immediates (8 nibbles): coreutils load the -1 (0xFFFFFFFF) EOF literal
# for ``getchar() != -1``; a 6-nibble (24-bit) band truncates it to 0x00FFFFFF and the
# EOF comparison never matches (infinite PUTCHAR loop).  8 = the model's max IMM band
# (compile_imm_ax_nibbles writes min(8, IMM_NIBS)).
os.environ.setdefault("C4_IMM_NIBS", "8")
os.environ.setdefault("C4_MEM_ADDR_BITS", "18")
os.environ.setdefault("C4_EXACT_EVICT", "1")
os.environ.setdefault("C4_MEM_EFF", "2000000")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
# throughput lever (composes byte-exact into verify_blocks):
os.environ.setdefault("C4_DEAD_BLOCK_FUSION", "1")
os.environ.setdefault("C4_FUSED_MEGABLOCK", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))

import numpy as np
import torch
import c4_min.nibble_pure_forward as _PF
import c4_min.nibble_pure_forward_complete as PFC
import c4_min.nibble_pure_forward_cached as _PFCa
_PF.SP_INIT = PFC.SP_INIT = _PFCa.SP_INIT = 0x10000
from c4_min import isa
from c4_min import nibble_filesys as FS
from c4_min.pf_speculative import draft_pf_program, verify_blocks
from c4_min.local_attention import install_local_attention
from c4_min.live_head_attention import install_dead_block_fusion
from c4_min.coreutil_selfemu_abi import (install_coreutil_selfemu_abi,
                                         install_compiler_abi_file_dispatcher)

UTIL_DIR = os.path.join(_ROOT, "examples", "coreutils")
TMP = "/media/data/tmp_coreutils_selfemu"
os.makedirs(TMP, exist_ok=True)

IMM_OP, DIV_OP, MOD_OP, SHR_OP, AND_OP = 1, 28, 29, 24, 16

# tiny representative inputs per util (same fixtures the genuine-Qwen suite uses).
CASES = [
    ("rev",    ["rev"],                       b"abc\ndef\n"),
    ("head",   ["head", "-n", "2"],           b"l1\nl2\nl3\nl4\n"),
    ("tail",   ["tail", "-n", "2"],           b"l1\nl2\nl3\nl4\n"),
    ("tr",     ["tr", "abc", "xyz"],          b"cab\n"),
    ("cut",    ["cut", "-f", "2", "-d", ":"], b"a:b:c\n"),
    ("seq",    ["seq", "1", "5"],             b""),
    ("tee",    ["tee"],                       b"hi!\n"),
    ("od",     ["od"],                        b"Hi"),
    ("base64", ["base64"],                    b"Cat"),
    ("sort",   ["sort"],                      b"pear\nfig\nkiwi\n"),
]


def _apply_pow2(ops, imms):
    """Fold IMM(pow2);DIV -> SHR and IMM(pow2);MOD -> AND (byte-exact), so a
    pow2 divisor never needs the serial divmod span (same as the doom runner)."""
    n = len(ops); npow = 0
    for i in range(n - 1):
        o0, m0, o1 = int(ops[i]), int(imms[i]), int(ops[i + 1])
        if o0 == IMM_OP and m0 > 0 and (m0 & (m0 - 1)) == 0:
            if o1 == DIV_OP:
                imms[i] = m0.bit_length() - 1; ops[i + 1] = SHR_OP; npow += 1
            elif o1 == MOD_OP:
                imms[i] = m0 - 1; ops[i + 1] = AND_OP; npow += 1
    return npow


# opcodes whose immediate is an ABSOLUTE instruction index (relocated when we
# prepend the argv prologue): JMP / JSR / BZ / BNZ.
_BRANCH_OPS = {2, 3, 4, 5}
LEA_OP, IMM_OP_C, PSH_OP, JSR_OP = 0, 1, 13, 3
# argv strings + the argv pointer-array live in read-only data at a high base,
# clear of the 0x10000 data segment and the 0x20000 bump-heap (matches the
# C4Machine._setup_argv layout region, SP_INIT - 0x8000).
ARGV_BASE = PFC.SP_INIT - 0x8000  # 0x8000


def _argv_data_and_pushes(argv_bytes):
    """Lay the argv C-strings + pointer array into the draft's WORD-CELL memory
    model and return (data, argv_arr_ptr, argc) so the prologue can
    ``PSH argc ; PSH argv_arr_ptr``.

    The c4_min self-emu memory is WORD-CELL addressed (LI/LC both read the single
    cell keyed by the EXACT address — there is no byte sub-addressing in the draft
    `mem`/store_log).  So each STRING byte is its own 1-byte cell (LC(str+k) reads
    cell str+k) and each argv POINTER is ONE word cell at arr+4*i (LI reads the
    full pointer).  Byte-identical to how the program's own data-segment literals
    are seeded + read."""
    data = {}
    ptr = ARGV_BASE
    argv_ptrs = []
    for a in argv_bytes:
        for i, b in enumerate(a):
            data[ptr + i] = b & 0xFF       # one cell per string byte (LC reads it)
        data[ptr + len(a)] = 0             # NUL terminator cell
        argv_ptrs.append(ptr)
        ptr += len(a) + 1
    arr = (ptr + 3) & ~3                    # word-align the pointer array
    for i, p in enumerate(argv_ptrs):
        data[arr + i * 4] = p & 0xFFFFFFFF  # ONE word cell per pointer (LI reads it)
    return data, arr, len(argv_ptrs)


def compile_util(util, argv=None):
    """Compile examples/coreutils/<util>.c UNCHANGED with the same compiler32 the
    existing coreutils harness uses, injecting an argv startup prologue (PSH argc ;
    PSH argv) + the argv strings into read-only data so ``main(argc, argv)`` reads
    them exactly as on gcc.  Returns (code:[isa.Instr], data_seg dict, n_ops,
    has_divmod)."""
    from compiler32 import compile_c
    src = open(os.path.join(UTIL_DIR, util + ".c")).read()
    bytecode, data = compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    _apply_pow2(ops, imms)
    n = len(ops)
    code = tag_compiler_syscalls_raw(ops, imms, n)
    has_dm = any(o in (DIV_OP, MOD_OP) for o in ops)
    data_seg = {0x10000 + i: int(b) & 0xFF for i, b in enumerate(data or [])}

    # --- argv startup prologue (c4 convention: caller PSHes argc then argv) -------
    argv = argv or [util]
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in argv]
    argv_data, argv_arr_ptr, argc = _argv_data_and_pushes(argv_bytes)
    data_seg.update(argv_data)
    # 4-instruction prologue: IMM argc; PSH; IMM argv_arr_ptr; PSH; then the ORIGINAL
    # program (its entry is `JSR main; EXIT; NOP` at 0,1,2 — already does JSR main).
    PRO = 4
    prologue = [isa.Instr(IMM_OP_C, argc & 0xFFFFFFFF), isa.Instr(PSH_OP, 0),
                isa.Instr(IMM_OP_C, argv_arr_ptr & 0xFFFFFFFF), isa.Instr(PSH_OP, 0)]
    # relocate absolute branch/call targets by PRO.
    reloc = []
    for ins in code:
        if ins.op in _BRANCH_OPS:
            reloc.append(isa.Instr(ins.op, (int(ins.imm) + PRO) & 0xFFFFFFFF))
        else:
            reloc.append(ins)
    code = prologue + reloc
    return code, data_seg, n, has_dm


# c4-compiler ADJ argc folding for the syscalls the self-emu ABI services
# (OPEN/READ/CLOS/PRTF carry argc in imm; PUTCHAR/GETCHAR need none).
ADJ, SYSCALL_ARGC_OPS = 7, {30, 31, 32, 33}


def tag_compiler_syscalls_raw(ops, imms, n):
    out = []
    for i in range(n):
        op, imm = int(ops[i]), int(imms[i])
        if op in SYSCALL_ARGC_OPS and i + 1 < n and int(ops[i + 1]) == ADJ:
            imm = int(imms[i + 1])
        # sign-extend + slot-scale LEA/ENT/ADJ (bytecode_to_isa contract).
        if op in (0, 6, 7):  # LEA, ENT, ADJ use byte offsets -> slot units
            simm = imm if imm < (1 << 23) else imm - (1 << 24)
            assert simm % 4 == 0, f"unaligned {isa.NAMES.get(op)} imm {simm}"
            out.append(isa.Instr(op, simm // 4))
        else:
            out.append(isa.Instr(op, imm & 0xFFFFFFFF))
    return out


def gcc_run(util, argv, stdin):
    cpath = os.path.join(UTIL_DIR, util + ".c")
    exe = os.path.join(TMP, util + ".gccbin")
    r = subprocess.run(["gcc", "-m32", "-std=c90", "-w", cpath, "-o", exe],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(util + " gcc fail: " + r.stderr.decode())
    env = dict(os.environ); env["LD_PRELOAD"] = ""
    p = subprocess.run([exe] + argv[1:], input=stdin, capture_output=True, env=env)
    return p.stdout


def build_model(device, code_size):
    from c4_min.lib_neural import build_lib_model_streaming
    sparse, L, _ = build_lib_model_streaming(
        code_size=code_size, recurrent_divmod=True, addr32=True,
        compute_mode="dense_kernel")
    if device != "cpu":
        sparse = sparse.to(device)
    install_local_attention(sparse, window=int(os.environ.get("C4_LOCAL_WINDOW", "96")),
                            drop_local_kv=True, content_bound_global=True, verbose=False)
    # install_dead_block_fusion swaps SparseAttn.forward for a live-head-only forward
    # that bypasses dead blocks' attention — but its past_kv handler assumes a plain
    # 3-tuple and cannot unpack the ``_SplitPastKV`` the content_bound bounded-KV cache
    # hands back on multi-span programs.  windowed_forward (from install_local_attention)
    # DOES handle _SplitPastKV and computes every dead block's windowed attention (its
    # W_o on the zero-value heads contributes ~0 -> byte-exact).  So we keep the windowed
    # forward and the C4_DEAD_BLOCK_FUSION / C4_FUSED_MEGABLOCK *flags* (the dead-FFN
    # megablock still composes via verify_blocks), and only opt into the attention-bypass
    # forward for single-span programs via C4_INSTALL_DEAD_BLOCK_FUSION=1.
    if os.environ.get("C4_INSTALL_DEAD_BLOCK_FUSION", "0") not in ("0", "", "false"):
        install_dead_block_fusion(sparse, verbose=False)
    return sparse, L


def run_util(util, argv, stdin, device, max_steps, K):
    # Install the compiler-ABI PRTF/OPEN/READ/CLOS dispatcher, THEN the
    # PUTCHAR/GETCHAR self-emu bridge on top (order matters).
    install_compiler_abi_file_dispatcher()
    install_coreutil_selfemu_abi()

    code, data_seg, n_ops, has_dm = compile_util(util, argv=argv)
    fio = FS.FileOpState(runner=FS.FileRunner(
        fs=FS.StubFilesystem({}), stdin=FS.InputKVStream(stdin, neural=True)))

    t0 = time.time()
    draft = draft_pf_program(code, max_steps=max_steps, mask=0xFFFFFFFF,
                             data_seg=data_seg, fio=fio)
    draft_wall = time.time() - t0
    drafted = draft.step_count
    dm_steps = sum(1 for i in range(drafted)
                   if draft.frames[i].get("op") in ("DIV", "MOD"))

    # ONE model per program size (built by caller and passed in via closure would
    # be nicer, but code_size depends on len(code); we rebuild lean per-util — the
    # sparse-resident load is ~1GB, safe).
    cs = max(len(code) + 2, 64)
    tb = time.time()
    sparse, L = build_model(device, cs)
    build_wall = time.time() - tb

    stats = {}
    t0 = time.time()
    vr = verify_blocks(sparse, L, code, draft, block_steps=K, device=device,
                       evict=True, mask=0xFFFFFFFF, stats=stats, fast=True,
                       oom_backoff=True, min_block_steps=4,
                       prime_chunk=int(os.environ.get("PRIME_CHUNK", "2048")))
    verify_wall = time.time() - t0

    # output is the driver-serviced fio.runner.stdout (PUTCHAR/PRTF bytes) — the
    # SAME channel doom reads.  The genuine transformer computed the byte VALUES
    # (all_matched); the driver moved them to stdout across the OS boundary.
    vm_out = bytes(fio.runner.stdout)
    del sparse
    if device != "cpu":
        torch.cuda.empty_cache()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    return {
        "util": util, "n_ops": n_ops, "drafted_steps": drafted,
        "dm_steps": dm_steps, "has_divmod": has_dm,
        "forwards": vr.forwards, "all_matched": bool(vr.all_matched),
        "accepted": vr.accepted_steps, "total": vr.total_steps,
        "first_mismatch": vr.first_mismatch,
        "eff_K": stats.get("effective_block_steps", K),
        "peak_vram_gb": round(stats.get("peak_vram_gb", 0.0), 3),
        "peak_rss_gb": round(rss, 2),
        "verify_wall_s": round(verify_wall, 2),
        "build_wall_s": round(build_wall, 1),
        "draft_wall_s": round(draft_wall, 3),
        "steps_per_s": round(drafted / verify_wall, 1) if verify_wall > 0 else 0,
        "vm_out": vm_out,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", default=None, help="single util (default: all 10)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--json", default=os.path.join(TMP, "selfemu_suite.json"))
    a = ap.parse_args()
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"

    cases = CASES if a.util is None else [c for c in CASES if c[0] == a.util]
    print(f"[selfemu] device={dev} K={a.K} n_utils={len(cases)} "
          f"local_window={os.environ.get('C4_LOCAL_WINDOW', '96')} "
          f"bounded_KV=drop_local+content_bound fused_megablock="
          f"{os.environ.get('C4_FUSED_MEGABLOCK')}", flush=True)

    results = []
    for util, argv, stdin in cases:
        gcc_out = gcc_run(util, argv, stdin)
        try:
            r = run_util(util, argv, stdin, dev, a.max_steps, a.K)
        except Exception as e:
            import traceback
            print(f"  [ERROR] {util}: {e}")
            traceback.print_exc()
            results.append({"util": util, "error": repr(e)})
            continue
        exact = (r["vm_out"] == gcc_out)
        r["exact_vs_gcc"] = exact
        r["gcc_len"] = len(gcc_out)
        r["vm_len"] = len(r["vm_out"])
        tag = "PASS" if (r["all_matched"] and exact) else "FAIL"
        print(f"  [{tag}] {util:7s} matched={r['all_matched']} exact_vs_gcc={exact} "
              f"ops={r['n_ops']} steps={r['drafted_steps']} dm={r['dm_steps']} "
              f"fwds={r['forwards']} effK={r['eff_K']} "
              f"steps/s={r['steps_per_s']} verify={r['verify_wall_s']}s "
              f"vram={r['peak_vram_gb']}GB rss={r['peak_rss_gb']}GB", flush=True)
        if not (r["all_matched"] and exact):
            print(f"       gcc={gcc_out[:60]!r}\n       vm ={r['vm_out'][:60]!r}")
            if r["first_mismatch"]:
                print(f"       first_mismatch={r['first_mismatch']}")
        r.pop("vm_out", None)
        results.append(r)

    n_pass = sum(1 for r in results
                 if r.get("all_matched") and r.get("exact_vs_gcc"))
    print(f"\n[SUMMARY] {n_pass}/{len(cases)} coreutils byte-exact on the SELF-EMULATION "
          f"verify_blocks runtime (generic-runtime-v2, bounded-KV + fused_megablock, "
          f"vanilla fast=True genuine softmax)")
    json.dump({"device": dev, "K": a.K,
               "flags": {k: os.environ.get(k) for k in
                         ("C4_FUSED_MEGABLOCK", "C4_DEAD_BLOCK_FUSION",
                          "C4_LOCAL_WINDOW", "C4_DRAFT_CMP32", "C4_PF_CFM")},
               "results": results, "n_pass": n_pass, "n_utils": len(cases)},
              open(a.json, "w"), indent=1)
    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
