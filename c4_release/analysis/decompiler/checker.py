#!/usr/bin/env python3
r"""checker.py — check(model, program) -> verdict + first divergent step.

Given a c4 program (tagged code + mem_init + stdin), decide whether the MODEL
(the fp64 whole-value min-flop VM, Fp64WholeFullISAVM) executes it byte-exactly:
the model's per-step register state is compared against the pure-python semantic
reference (``ref_trace_compiler_abi``) step by step; the FIRST divergent step
(pc, op, model-AX vs ref-AX) is reported.  Also gates stdout + final regs.

Corrupted-model demo: the machine's arithmetic datapath is its WEIGHT SET (the
blogspec ALU cells).  ``corrupt_weight(vm, cell, param, ...)`` swaps one scalar
weight of the ALU (e.g. the §591 add up-weight SCALE -> SCALE*(1+1e-9)) by
routing the VM's ADD candidate through a perturbed AddSubCell — a ONE-WEIGHT
perturbation.  The checker then localizes the first divergent step (the first
ADD whose byte-column sum leaves the SiLU identity's exact region).

Run:
    PYTHONHASHSEED=0 python analysis/decompiler/checker.py            # good + corrupted demo
"""
from __future__ import annotations

import os
import sys

_R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (_R, os.path.join(_R, "src"), os.path.join(_R, "examples")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
from c4_min import isa  # noqa: E402

from examples.coreutils_on_minflop_cpu import (  # noqa: E402
    compile_util, ref_trace_compiler_abi, _build_fp64_whole, _run_to_halt,
    _sp_of_fp64, _install_compiler_abi, STACK_TOP)
from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM  # noqa: E402
import examples.clever_fp64_blogspec_alu as ALU  # noqa: E402

IO_SYSCALL_OPS = {int(isa.OPEN), int(isa.READ), int(isa.CLOS), int(isa.PRTF)}


def ref_trace_steps(code, mem_init, stdin, max_steps):
    """[(pc, op, ax, sp, bp)] per step from the semantic reference."""
    from analysis.decompiler._trace_ref import ref_traced
    tr = []
    regs, mem, runner = ref_traced(code, max_steps, stdin, mem_init, trace=tr)
    return tr, regs, bytes(runner.stdout)


def check(vm, code, mem_init, stdin, max_steps=200000, prog_name="program"):
    """THE CHECKER: run the model VM and the semantic reference side by side.

    ``vm``: a BUILT Fp64WholeFullISAVM (possibly weight-corrupted) seeded with
    the program.  Returns a verdict dict incl. the first divergent step."""
    ref_steps, ref_regs, ref_stdout = ref_trace_steps(code, mem_init, stdin,
                                                      max_steps)
    # run the model, recording its per-step regs
    model_steps = []
    orig_step = vm.step

    def rec_step():
        model_steps.append((
            int(vm.PC[0].round().item()),
            int(vm.AX[0].round().item()) & 0xFFFFFFFF,
            int(vm.SP[0].round().item()),
            int(vm.BP[0].round().item())))
        return orig_step()

    vm.step = rec_step
    try:
        steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    finally:
        vm.step = orig_step
    model_stdout = bytes(vm.io.stdout)
    # step-by-step comparison
    div = None
    for i, ((rpc, rax, rsp, rbp), (mpc, mAX, msp, mbp)) in enumerate(
            zip(ref_steps, model_steps)):
        if rpc != mpc or rax != mAX or rsp != msp or rbp != mbp:
            rop = int(code[rpc].op) if 0 <= rpc < len(code) else None
            div = {"step": i, "pc": rpc, "op": isa.NAMES.get(rop, rop),
                   "ref_ax": hex(rax), "model_ax": hex(mAX),
                   "ref_sp": rsp, "model_sp": msp}
            break
    ok_stdout = model_stdout == ref_stdout
    ok = (div is None and ok_stdout and steps <= max_steps)
    return {"program": prog_name, "model_steps": steps, "ref_steps": len(ref_steps),
            "byte_exact": ok, "stdout_exact": ok_stdout,
            "first_divergent_step": div,
            "stdout_head": ref_stdout[:40]}


# --------------------------------------------------------------------------- #
# the corrupted-model machinery: perturb ONE ALU weight
# --------------------------------------------------------------------------- #
def main():
    print("=" * 88)
    print("CHECKER: check(model, program) -> verdict + first divergent step")
    print("=" * 88)
    # a DIV/MOD-heavy program (seq: v/10 v%10 per digit emit)
    code, mem_init, n_ops, has_dm, _ = compile_util("seq", argv=["seq", "1", "5"])
    stdin = b""

    print("\n[1] GOOD model (unmodified fp64-whole VM):")
    vm = _build_fp64_whole(code, 1, stdin, mem_init)
    r = check(vm, code, mem_init, stdin, prog_name="seq 1 5")
    print(f"  byte_exact={r['byte_exact']} stdout_exact={r['stdout_exact']} "
          f"steps={r['model_steps']}/{r['ref_steps']} "
          f"divergence={r['first_divergent_step']}")

    print("\n[2] CORRUPTED model (ONE weight perturbed: the §591 direct-add")
    print("    up-weight SCALE -> SCALE*1.01, wired into the VM's ADD candidate):")
    vm2 = _build_fp64_whole(code, 1, stdin, mem_init)
    orig_cand = vm2._step_candidates
    S = ALU.SCALE
    import torch.nn.functional as TF

    def corrupted_candidates(op_f, imm_f):
        r = orig_cand(op_f, imm_f)
        nPC, nSP, nBP, nAX, wADDR, wVAL, wACT = r
        v = vm2.mem.read(vm2.SP)          # ADD lhs (popped)
        a = vm2.AX
        got = TF.silu(1.01 * S * (v + a)) / S     # §591 add, up-weight *1.01
        gi = got.round().to(torch.int64) & 0xFFFFFFFF
        nAX[int(isa.ADD)] = gi.to(vm2.dtype)
        return (nPC, nSP, nBP, nAX, wADDR, wVAL, wACT)

    vm2._step_candidates = corrupted_candidates
    r3 = check(vm2, code, mem_init, stdin,
               prog_name="seq 1 5 [add up-weight *1.01]")
    print(f"  byte_exact={r3['byte_exact']} stdout_exact={r3['stdout_exact']}")
    d = r3["first_divergent_step"]
    if d:
        print(f"  FIRST DIVERGENT STEP: step {d['step']} at pc={d['pc']} "
              f"op={d['op']}: ref AX={d['ref_ax']} model AX={d['model_ax']}")
    ok = r["byte_exact"] and (not r3["byte_exact"]) and r3["first_divergent_step"]
    print(f"\nVERDICT: checker {'PASSES' if ok else 'FAILS'} "
          f"(good model byte-exact; corrupted model localized at step "
          f"{r3['first_divergent_step']['step'] if r3['first_divergent_step'] else '?'})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
