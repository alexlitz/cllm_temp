#!/usr/bin/env python3
r"""roundtrip.py — the DECOMPILER ROUND-TRIP GATE + the honest BYTECODE EXTRACTION.

(1) EXTRACTION (running model -> c4 program).  For a LIVE execution of a coreutil
on the fp64 whole-value min-flop VM (Fp64WholeFullISAVM) we recover the program
from the model's own state, from three places:

  * the CODE-CAM      : ``vm.code`` holds the program as DATA (the universal
    interpreter: the program IS the input stream).  We read back the (op, imm)
    pairs from the fetched code tensors — the same place the VM's fetch-decode
    reads every step.
  * the FETCH-DECODE STREAM : we wrap ``vm.step`` and record every (pc, op, imm)
    the model actually fetches+decodes (the honest "prompt": what the model
    SAW).  This also gives coverage (which basic blocks executed).
  * the DATA SEGMENT + ARGV : read back byte-by-byte from the VM's CAM memory
    (vm.mem) over the DATA_BASE..ARGV region — string literals, globals, argv
    C-strings + pointer array.

(2) DECOMPILE (c4_decompiler.C4Decompiler).

(3) RECOMPILE via compiler32.compile_c + the SAME tag_syscalls/argv-prologue
driver path (examples/coreutils_on_minflop_cpu), then GATE:
  (a) BEHAVIORAL: run ORIGINAL and RECOMPILED bytecode on the same reference VM
      (ref_trace_compiler_abi) with identical argv/stdin -> identical stdout +
      final regs (PC/SP/BP/AX).  Optionally also on the real fp64-whole VM.
  (b) BYTE: report bytecode byte-identity ratio (decompilers rarely regenerate
      identical bytes; behavioral identity is the gate).

Run:
    PYTHONHASHSEED=0 python analysis/decompiler/roundtrip.py --all
    PYTHONHASHSEED=0 python analysis/decompiler/roundtrip.py --prog echo
    PYTHONHASHSEED=0 python analysis/decompiler/roundtrip.py --prog selfhost --vm
"""
from __future__ import annotations

import argparse
import io
import os
import sys

Repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (Repo, os.path.join(Repo, "src"), os.path.join(Repo, "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)

import compiler32 as C  # noqa: E402
from c4_min import isa  # noqa: E402
from analysis.decompiler.c4_decompiler import C4Decompiler, untag_code  # noqa: E402

from examples.coreutils_on_minflop_cpu import (  # noqa: E402
    compile_util, ref_trace_compiler_abi, _argv_data, tag_syscalls, DATA_BASE,
    ARGV_BASE, STACK_TOP, _install_compiler_abi, _run_to_halt, _build_fp64_whole,
    _sp_of_fp64, CASES)
from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM  # noqa: E402

UTIL_DIR = os.path.join(Repo, "examples", "coreutils")
TMP = os.environ.get("C4_DECOMP_TMP", "/tmp/c4_decomp")
os.makedirs(TMP, exist_ok=True)


# --------------------------------------------------------------------------- #
# (1) EXTRACTION from a LIVE model execution
# --------------------------------------------------------------------------- #
class FetchRecorder:
    """Wrap vm.step to record every (pc, op, imm) the model fetches+decodes."""

    def __init__(self, vm):
        self.vm = vm
        self.trace = []          # (step, pc, op, imm)
        self.orig_step = vm.step
        vm.step = self._step

    def _step(self):
        op_f, imm_f, in_range = self.vm.code.fetch(self.vm.PC)
        self.trace.append((len(self.trace), int(self.vm.PC[0].round().item()),
                           int(op_f[0].round().item()),
                           int(imm_f[0].round().item()) & 0xFFFFFFFF))
        return self.orig_step()


def extract_program_from_vm(util, argv, stdin, B=1, max_steps=2_000_000):
    """Run a util LIVE on the fp64 whole-value min-flop VM and extract the c4
    program (code + data + argv) from the model's state.  Returns everything
    the decompiler + recompile-driver need."""
    code, mem_init, n_ops, _, _ = compile_util(util, argv=argv)
    vm = _build_fp64_whole(code, B, stdin, mem_init)
    rec = FetchRecorder(vm)
    steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    # --- extract CODE from the VM's code CAM (program-as-data) ---
    ops_cam = [int(v) for v in vm.code.op.tolist()]
    imms_cam = [int(v) & 0xFFFFFFFF for v in vm.code.imm.tolist()]
    tagged = [isa.Instr(o, i) for o, i in zip(ops_cam, imms_cam)]
    # --- extract DATA SEGMENT + ARGV from the CAM memory ---
    shim = Fp64WholeFullISAVM._CAMemShim(vm)
    data_bytes = bytearray()
    a = DATA_BASE
    while a < ARGV_BASE:
        b = shim.load_int(a, 1) & 0xFF
        data_bytes.append(b)
        a += 1
    data_bytes = bytes(data_bytes)
    # argv: from the prologue instrs (IMM argc; PSH; IMM argvptr; PSH)
    argc = tagged[0].imm
    argv_ptr = tagged[2].imm
    argv_extracted = []
    for i in range(argc):
        p = shim.load_int(argv_ptr + 4 * i, 4) & 0xFFFFFFFF
        bs = bytearray()
        while True:
            c = shim.load_int(p, 1) & 0xFF
            if c == 0:
                break
            bs.append(c)
            p += 1
        argv_extracted.append(bytes(bs))
    # coverage from the fetch-decode stream
    covered = {t[1] for t in rec.trace}
    return {"tagged": tagged, "data_bytes": data_bytes, "argc": argc,
            "argv_extracted": [a.decode("latin-1") for a in argv_extracted],
            "fetch_trace": rec.trace, "covered_pcs": covered, "steps": steps,
            "vm_stdout": bytes(vm.io.stdout), "vm_regs": {
                "pc": int(vm.PC[0].round().item()), "sp": int(vm.SP[0].round().item()),
                "bp": int(vm.BP[0].round().item()),
                "ax": int(vm.AX[0].round().item()) & 0xFFFFFFFF}}


# --------------------------------------------------------------------------- #
# (3) RECOMPILE + GATES
# --------------------------------------------------------------------------- #
def compile_source_like_driver(src, argv):
    """Recompile decompiled C through the SAME driver path as compile_util."""
    bytecode, data = C.compile_c(src, link_stdlib=True)
    ops = [int(w) & 0xFF for w in bytecode]
    imms = [int(w) >> 8 for w in bytecode]
    code = tag_syscalls(ops, imms, len(ops))
    mem_init = {DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
    argv_bytes = [a.encode() if isinstance(a, str) else a for a in (argv or [])]
    argv_mem, argv_arr_ptr, argc = _argv_data(argv_bytes)
    mem_init.update(argv_mem)
    PRO = 4
    prologue = [isa.Instr(int(isa.IMM), argc & 0xFFFFFFFF), isa.Instr(int(isa.PSH), 0),
                isa.Instr(int(isa.IMM), argv_arr_ptr & 0xFFFFFFFF),
                isa.Instr(int(isa.PSH), 0)]
    reloc = [isa.Instr(i.op, (int(i.imm) + PRO) & 0xFFFFFFFF) if i.op in
             (int(isa.JMP), int(isa.JSR), int(isa.BZ), int(isa.BNZ)) else i
             for i in code]
    return prologue + reloc, mem_init, bytecode


def run_ref(code, mem_init, stdin, max_steps=2_000_000):
    regs, mem, runner = ref_trace_compiler_abi(code, max_steps, stdin, mem_init,
                                               sp_init=STACK_TOP)
    return regs, bytes(runner.stdout)


def roundtrip(util_or_src, argv, stdin, name=None, run_vm=False, max_steps=2_000_000,
              extract_live=True):
    """Full loop: [live VM extract OR direct compile] -> decompile -> recompile
    -> behavioral + byte gates."""
    name = name or util_or_src
    if extract_live and os.path.isfile(util_or_src) is False and \
       os.path.exists(os.path.join(UTIL_DIR, util_or_src + ".c")):
        # coreutil: EXTRACT from a LIVE fp64-whole model execution
        ex = extract_program_from_vm(util_or_src, argv, stdin)
        tagged, data_bytes, argc = ex["tagged"], ex["data_bytes"], ex["argc"]
        orig_stdout_vm = ex["vm_stdout"]
    else:
        path = util_or_src if os.path.isfile(util_or_src) else \
            os.path.join(UTIL_DIR, util_or_src + ".c")
        src = open(path).read()
        bytecode, data = C.compile_c(src, link_stdlib=True)
        ops = [int(w) & 0xFF for w in bytecode]
        imms = [int(w) >> 8 for w in bytecode]
        tagged = tag_syscalls(ops, imms, len(ops))
        argv_b = [a.encode() for a in argv]
        argv_mem, argv_arr, argc = _argv_data(argv_b)
        data_bytes = bytes(data or [])
        mem0 = {DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data or [])}
        mem0.update(argv_mem)
        PRO = 4
        pro = [isa.Instr(int(isa.IMM), argc), isa.Instr(int(isa.PSH), 0),
               isa.Instr(int(isa.IMM), argv_arr), isa.Instr(int(isa.PSH), 0)]
        tagged = pro + [isa.Instr(i.op, (i.imm + PRO) & 0xFFFFFFFF) if i.op in
                        (int(isa.JMP), int(isa.JSR), int(isa.BZ), int(isa.BNZ))
                        else i for i in tagged]
        orig_stdout_vm = None
        mem_init = mem0
    # reference run of ORIGINAL
    mem_init = None
    # rebuild mem_init for the ref run from the extraction (data + argv)
    # (the ref trace needs mem_init; rebuild from data_bytes + extracted argv)
    argv_list = argv if argv else [name]
    mem_init = {DATA_BASE + i: int(b) & 0xFF for i, b in enumerate(data_bytes)}
    argv_mem, argv_arr, _ = _argv_data([a.encode() for a in argv_list])
    mem_init.update(argv_mem)
    ref_regs_o, ref_out_o = run_ref(tagged, mem_init, stdin, max_steps)

    # ---- decompile ----
    ops_raw, imms_raw, xargc, _ = untag_code(tagged)
    dec = C4Decompiler(ops_raw, imms_raw, data_bytes=data_bytes,
                       main_argc=xargc or 0)
    src_dec = dec.decompile()
    src_path = os.path.join(TMP, name + ".decompiled.c")
    open(src_path, "w").write(src_dec)

    # ---- recompile ----
    try:
        re_code, re_mem, re_bytecode = compile_source_like_driver(src_dec, argv_list)
    except Exception as e:
        return {"name": name, "stage": "recompile", "error": repr(e),
                "src_path": src_path, "src": src_dec}

    # ---- gates ----
    ref_regs_r, ref_out_r = run_ref(re_code, re_mem, stdin, max_steps)
    beh_stdout = ref_out_o == ref_out_r
    # NOTE: final PC is program-length dependent (EXIT lands past the end) —
    # the behavioral register gate is AX/SP/BP (the machine state that matters).
    beh_regs = all((ref_regs_o[k] & 0xFFFFFFFF) == (ref_regs_r[k] & 0xFFFFFFFF)
                   for k in ("sp", "bp", "ax"))
    n_unrec = src_dec.count("@@@")
    # byte-identity ratio vs the ORIGINAL compiler output
    bc_o = [int(w) for w in orig_bc(tagged)]
    bc_r = [int(w) for w in re_bytecode]
    byte_ident = (bc_o == bc_r)
    same_len = len(bc_o) == len(bc_r)
    res = {"name": name, "n_ops_orig": len(bc_o), "n_ops_recomp": len(bc_r),
           "same_len": same_len, "byte_identical": byte_ident,
           "byte_match_pct": (100.0 * sum(1 for a, b in zip(bc_o, bc_r) if a == b)
                              / max(len(bc_o), len(bc_r), 1)),
           "behavioral_stdout": beh_stdout, "behavioral_regs": beh_regs,
           "behavioral_pass": beh_stdout and beh_regs,
           "unrecognized": n_unrec, "folds": dec.stats["folds"],
           "src_path": src_path, "stdout_len": len(ref_out_o)}
    if orig_stdout_vm is not None:
        res["extract_steps"] = ex.get("steps")
        res["extract_coverage"] = len(ex["covered_pcs"]) / len(tagged)
        res["vm_original_stdout_matches_ref"] = (orig_stdout_vm == ref_out_o)
    if run_vm:
        vmr = _build_fp64_whole(re_code, 1, stdin, re_mem)
        _run_to_halt(vmr, max_steps, _sp_of_fp64)
        res["recompiled_on_fp64_vm_stdout_eq"] = bytes(vmr.io.stdout) == ref_out_o
        res["recompiled_on_fp64_vm"] = True
    return res


def orig_bc(tagged):
    """Raw compiler-space words of the (prologue-stripped) original."""
    ops, imms, _, _ = untag_code(tagged)
    return [o + (i << 8) for o, i in zip(ops, imms)]


CASES_D = {c[0]: c for c in CASES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog", default=None,
                    help="coreutil name, or path to a .c file")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--vm", action="store_true",
                    help="also run the RECOMPILED bytecode on the fp64-whole VM")
    ap.add_argument("--no-extract", action="store_true",
                    help="skip live extraction; compile directly (fast)")
    ap.add_argument("--stdin", default=None)
    ap.add_argument("--argv", nargs="*", default=None)
    a = ap.parse_args()
    progs = []
    if a.all:
        progs = ["echo", "cat", "seq", "wc", "rev", "head", "tail", "tr", "cut",
                 "tee", "od", "base64", "sort", "selfhost"]
    elif a.prog:
        progs = [a.prog]
    else:
        progs = ["echo"]
    results = []
    for pr in progs:
        if pr == "cat":
            argv, stdin = ["cat"], b"miao\nwuf\n"
        elif pr == "selfhost":
            argv, stdin = None, None   # handled below
        elif pr.endswith(".c") or os.path.isfile(pr):
            argv = a.argv if a.argv else [os.path.basename(pr)[:-2]]
            stdin = a.stdin.encode() if a.stdin else b""
        else:
            c = CASES_D[pr]
            argv, stdin = list(c[1]), c[2]
            if a.argv is not None:
                argv = a.argv
            if a.stdin is not None:
                stdin = a.stdin.encode()
        if pr == "selfhost":
            r = selfhost_roundtrip(run_vm=a.vm)
        else:
            pr_arg = os.path.join(Repo, "analysis", "decompiler", "fixtures",
                                  "cat.c") if pr == "cat" else pr
            try:
                r = roundtrip(pr_arg, argv, stdin,
                              name=os.path.basename(pr).replace(".c", ""),
                              run_vm=a.vm, extract_live=not a.no_extract)
            except Exception as e:
                import traceback
                traceback.print_exc()
                r = {"name": pr, "stage": "crash", "error": repr(e)}
        ok = r.get("behavioral_pass") or (r.get("recompiled_compiler_works")
                                          and r.get("behavioral_pass"))
        print(f"[{'PASS' if ok else 'FAIL'}] {r['name']}: "
              f"behavioral(stdout={r.get('behavioral_stdout')} regs={r.get('behavioral_regs')}) "
              f"byte={r.get('byte_identical')} ({r.get('byte_match_pct', 0):.1f}%) "
              f"unrec={r.get('unrecognized')} ops {r.get('n_ops_orig')}->{r.get('n_ops_recomp')} "
              f"{('ERR=' + str(r.get('error'))) if r.get('error') else ''}", flush=True)
        results.append(r)
    import json
    with open(os.path.join(TMP, "roundtrip_results.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    n_pass = sum(1 for r in results
                 if r.get("behavioral_pass") or r.get("recompiled_compiler_works"))
    print(f"\nSUMMARY: {n_pass}/{len(results)} round-trip PASS")
    return 0 if n_pass == len(results) else 1


def selfhost_roundtrip(run_vm=False):
    """The big prize: decompile the SELF-HOSTING compiler's own bytecode and
    check the DECOMPILED compiler still compiles."""
    from examples.transpiler_m5.run_selfhost_on_transformer import compile_source_file
    from examples.transpiler_m5.make_self_input import build_self_input
    sh = os.path.join(Repo, "examples", "transpiler_m5", "selfhost.c")
    src = open(sh).read()
    argv = ["selfhost", "self_input.c"]
    # compile original
    code, mem_init, n_ops, _ = compile_source_file(sh, argv)
    # decompile
    ops_raw, imms_raw, xargc, _ = untag_code(code)
    data_bytes = bytes(mem_init.get(DATA_BASE + i, 0) & 0xFF
                       for i in range(ARGV_BASE - DATA_BASE)
                       if DATA_BASE + i in mem_init)
    # dense data: build byte array
    db = bytearray(ARGV_BASE - DATA_BASE)
    for k, v in mem_init.items():
        if DATA_BASE <= k < ARGV_BASE:
            db[k - DATA_BASE] = v & 0xFF
    dec = C4Decompiler(ops_raw, imms_raw, data_bytes=bytes(db), main_argc=2)
    src_dec = dec.decompile()
    open(os.path.join(TMP, "selfhost.decompiled.c"), "w").write(src_dec)
    res = {"name": "selfhost", "n_ops_orig": n_ops,
           "unrecognized": src_dec.count("@@@"), "folds": dec.stats["folds"],
           "src_path": os.path.join(TMP, "selfhost.decompiled.c")}
    # recompile the DECOMPILED compiler
    try:
        re_code, re_mem, re_bc = compile_source_like_driver(src_dec, argv)
    except Exception as e:
        res["error"] = "recompile: " + repr(e)
        return res
    res["n_ops_recomp"] = len(re_bc)
    # THE GATE: the decompiled selfhost compiles a test program to the SAME
    # bytecode as the original selfhost (drive both on the ref VM with the
    # self-input program on stdin, compare the emitted compiler output).
    self_in = build_self_input() if callable(getattr(build_self_input, "__call__", None)) else None
    # run ORIGINAL selfhost on the ref VM
    try:
        regs_o, mem_o, runner_o = ref_trace_selfhost(code, mem_init)
        regs_r, mem_r, runner_r = ref_trace_selfhost(re_code, re_mem)
        so, sr = bytes(runner_o.stdout), bytes(runner_r.stdout)
        res["behavioral_stdout"] = so == sr
        res["behavioral_regs"] = all((regs_o[k] & 0xFFFFFFFF) ==
                                     (regs_r[k] & 0xFFFFFFFF)
                                     for k in ("sp", "bp", "ax"))
        res["behavioral_pass"] = res["behavioral_stdout"] and res["behavioral_regs"]
        res["stdout_len"] = len(so)
    except Exception as e:
        import traceback
        traceback.print_exc()
        res["error"] = "selfhost run: " + repr(e)
    return res


def ref_trace_selfhost(code, mem_init, max_steps=40_000_000):
    """Run the selfhost compiler ON the ref VM with the SELF-INPUT program on
    stdin (make_self_input: selfhost.c with the malloc prototype replaced by
    an inline malloc) — the compiler compiles ITSELF."""
    from examples.coreutils_on_minflop_cpu import ref_trace_compiler_abi
    from examples.transpiler_m5.make_self_input import build_self_input
    stdin = build_self_input().encode()
    return ref_trace_compiler_abi(code, max_steps, stdin, mem_init,
                                  sp_init=STACK_TOP)


if __name__ == "__main__":
    raise SystemExit(main())
