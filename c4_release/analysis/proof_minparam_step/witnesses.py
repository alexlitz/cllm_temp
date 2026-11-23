#!/usr/bin/env python3
r"""witnesses.py — executed witnesses on the SHIPPED packages for every boundary
of the composed-step theorem (docs/PROOF_MINPARAM_COMPOSED_STEP.md §"Out of
domain").  Each witness runs the real machine and the real reference.

  X1  opcodes 34..37 (MALC/FREE/MSET/MCMP): reference = intrinsics, machines = NOP
  X2  opcode ids >= 40 / unassigned: reference raises, machines zero every register
  X3  fp64: SP/BP/PC are NOT wrapped to 32 bits (congruent, not equal, to the reference)
  X4  fp64: the exactness limit — SP beyond 2^53 after adversarial ADJ; first divergence
  X5  the wide-MUL defect (G5): does it exist in the shipped package?
  X6  negative branch immediates (ill-formed code): final PC differs, both halt
  X7  the 2^19-step SP bound is attained (growth per step is exactly 2^34-4)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proof_step as PS                                  # noqa: E402

M32, W32 = PS.M32, PS.W32
OUT = {}


def mk64(p64, code, sp=None, bp=None, ax=None, pc=None):
    FW = p64["fp64_whole"]
    vm = FW.Fp64WholeFullISAVM(code, B=1, device="cpu", mask=M32, files={}, stdin_bytes=b"",
                               mem_init={}, neural_stdin=True)
    p64["abi"]._install_compiler_abi(vm)
    z = lambda v: torch.full((1,), float(v), dtype=torch.float64)     # noqa: E731
    vm.PC, vm.SP, vm.BP, vm.AX = z(pc or 0), z(p64["abi"].STACK_TOP if sp is None else sp), \
        z(p64["abi"].STACK_TOP if bp is None else bp), z(ax or 0)
    return vm


def mk32(p32, code):
    FL = p32["fp32_limb"]
    vm = FL.Fp32LimbFullISAVM(code, B=1, device="cpu", mask=M32, files={}, stdin_bytes=b"",
                              mem_init={}, neural_stdin=True)
    p32["abi"]._install_compiler_abi(vm)
    T = p32["abi"].STACK_TOP
    vm.SPhi, vm.SPlo = FL._split32(T, 1, vm.device)
    vm.BPhi, vm.BPlo = FL._split32(T, 1, vm.device)
    return vm


def run64(vm, n):
    k = 0
    while k < n and not bool(vm.halted[0]):
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        k += 1
    return {"pc": int(vm.PC[0].item()), "sp": int(vm.SP[0].item()), "bp": int(vm.BP[0].item()),
            "ax": int(vm.AX[0].item()), "steps": k, "halted": bool(vm.halted[0])}


def run32(p32, vm, n):
    FL = p32["fp32_limb"]
    k = 0
    while k < n and not bool(vm.halted[0]):
        vm.io._cur_sp = FL._join32_int(vm.SPhi, vm.SPlo)
        vm.step()
        k += 1
    s = vm.snapshot()
    s.update(steps=k, halted=bool(vm.halted[0]))
    return s


def ref(pk, code, n):
    try:
        regs, mem, _ = pk["abi"].ref_trace_compiler_abi(code, n, b"", {}, sp_init=pk["abi"].STACK_TOP)
        return regs
    except Exception as e:
        return {"raised": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true", help="run X4 end to end from boot (~4.2M steps)")
    ap.add_argument("--json", default=os.path.join(HERE, "results", "witnesses.json"))
    args = ap.parse_args()
    p64, p32 = PS.load_packages()
    isa = p64["isa"]
    I = isa.Instr

    # X1 ---------------------------------------------------------------------
    code = [I(isa.IMM, 24), I(isa.PSH, 0), I(isa.MALC, 0), I(isa.HALT, 0)]
    OUT["X1_lib_intrinsic_opcode"] = {
        "program": "IMM 24; PSH; MALC(34); HALT",
        "reference": ref(p64, code, 100), "fp64": run64(mk64(p64, code), 100),
        "fp32": run32(p32, mk32(p32, code), 100),
        "note": "reference executes MALC as an intrinsic (AX=heap base, pops); both machines treat "
                "ops 34..37 as NOP.  The shipped compile path (compiler32 link_stdlib) never emits them."}
    # X2 ---------------------------------------------------------------------
    code = [I(isa.IMM, 7), I(41, 0), I(isa.HALT, 0)]
    OUT["X2_unassigned_opcode"] = {
        "program": "IMM 7; op41; HALT",
        "reference": ref(p64, code, 100), "fp64_after_2_steps": run64(mk64(p64, code), 2),
        "fp64_after_50_steps": run64(mk64(p64, code), 50),
        "fp32_after_2_steps": run32(p32, mk32(p32, code), 2),
        "note": "an opcode id outside 0..39 has an all-zero one-hot: the commit zeroes PC, SP, BP, AX "
                "(the machine restarts at PC 0 and never halts); the reference raises."}
    # X3 ---------------------------------------------------------------------
    code = [I(isa.IMM, 5), I(isa.PSH, 0), I(isa.HALT, 0)]
    vm = mk64(p64, code, sp=0, bp=0)
    m = run64(vm, 10)
    regs, mem, _ = p64["abi"].ref_trace_compiler_abi(code, 10, b"", {}, sp_init=0)
    OUT["X3_fp64_sp_not_wrapped"] = {
        "program": "SP=0: IMM 5; PSH; HALT", "fp64": m, "reference": regs,
        "fp64_mem_at_0xFFFFFFFC": int(vm.mem.read(torch.tensor([float(M32 - 3)], dtype=torch.float64)).item()),
        "reference_mem_at_0xFFFFFFFC": mem.get(M32 - 3),
        "congruent": (m["sp"] % W32) == regs["sp"],
        "note": "raw SP register is -4 on the fp64 machine, 0xFFFFFFFC on the reference; equal mod 2^32 "
                "and the memory cell agrees (the CAM masks keys) — covered by the theorem's alpha."}
    # X5 ---------------------------------------------------------------------
    FW, VF = p64["fp64_whole"], p64["vm_fullisa"]
    a = torch.tensor([float(M32)], dtype=torch.float64)
    vmw = FW.Fp64WholeFullISAVM.__new__(FW.Fp64WholeFullISAVM)
    vmw.mask = M32
    shipped = int(FW.Fp64WholeFullISAVM._mul_candidate(vmw, a, a).item())
    base = VF.FullISACleverVM.__new__(VF.FullISACleverVM)
    base.mask, base.dtype, base.device = M32, torch.float64, "cpu"
    based = int(VF.FullISACleverVM._mul_candidate(base, a, a).item())
    code = [I(isa.IMM, M32), I(isa.PSH, 0), I(isa.IMM, M32), I(isa.MUL, 0), I(isa.HALT, 0)]
    OUT["X5_wide_mul_G5"] = {
        "MUL(0xFFFFFFFF,0xFFFFFFFF)": {"exact": 1, "Fp64WholeFullISAVM._mul_candidate": shipped,
                                       "FullISACleverVM._mul_candidate (base, unused by the shipped class)": based},
        "end_to_end_fp64": run64(mk64(p64, code), 10)["ax"],
        "end_to_end_fp32": run32(p32, mk32(p32, code), 10)["ax"],
        "reference": ref(p64, code, 10)["ax"],
        "defect_present_in_shipped_package": shipped != 1 or based != 1}
    # X6 ---------------------------------------------------------------------
    code = [I(isa.JMP, -1), I(isa.HALT, 0)]
    OUT["X6_negative_branch_imm"] = {
        "program": "JMP -1 (raw Instr imm, not masked)", "reference": ref(p64, code, 10),
        "fp64": run64(mk64(p64, code), 10), "fp32": run32(p32, mk32(p32, code), 10),
        "note": "ill-formed code (the shipped loaders mask branch immediates): both halt out of range; "
                "final PC is -1 on the reference and 2^32-1 on the machines."}
    # X7 / X4 ----------------------------------------------------------------
    T = p64["abi"].STACK_TOP
    d = 4 * (W32 - 1)                                          # ADJ -1 on the machine: SP += 4*(2^32-1)
    code = [I(isa.ADJ, -1), I(isa.JMP, 0)]
    vm = mk64(p64, code)
    r = run64(vm, 2)
    OUT["X7_sp_growth_per_step"] = {"program": "ADJ -1; JMP 0", "sp_after_one_iteration": r["sp"],
                                    "expected_T_plus_2^34-4": T + d, "match": r["sp"] == T + d}
    # predicted first inexact iteration: SP_k = T + k*d is not representable in binary64
    k = 1
    import math
    # jump close, then scan
    k = ((1 << 53) - T) // d
    while float(T + k * d) == T + k * d or True:
        exact = T + k * d
        prev = T + (k - 1) * d
        # fp64 computes fl(fl(prev) + d); stays exact while representable
        if float(exact) != exact and int(float(exact)) != exact:
            break
        if int(float(exact)) != exact:
            break
        k += 1
    OUT["X4_fp64_exactness_limit"] = {
        "program": "ADJ -1; JMP 0   (reference: SP -= 4 per iteration, mod 2^32)",
        "proven_safe_steps_from_boot": ((PS.SP_BOUND_64 - T) // PS.SP_GROWTH_64),
        "first_unrepresentable_iteration_k": k,
        "predicted_first_divergent_step": 2 * k - 1,
        "SP_k_exact": T + k * d, "SP_k_as_float64": int(float(T + k * d))}
    # state-injection witness: start one iteration before the predicted failure
    vm = mk64(p64, code, sp=T + (k - 1) * d, bp=T)
    r1 = run64(vm, 1)
    ref_sp = (T - 4 * k) % W32
    OUT["X4_fp64_exactness_limit"]["injected_state_one_step"] = {
        "machine_sp": r1["sp"], "machine_sp_mod_2^32": r1["sp"] % W32, "reference_sp": ref_sp,
        "diverged": (r1["sp"] % W32) != ref_sp,
        "pre_state_reachable": "SP = T + (k-1)(2^34-4) is the exact machine SP after k-1 iterations "
                               "(every earlier SP is representable — checked below)"}
    okrep = all(int(float(T + j * d)) == T + j * d for j in
                list(range(0, 4096)) + list(range(k - 200000, k)))
    OUT["X4_fp64_exactness_limit"]["earlier_iterations_representable_spotcheck"] = okrep
    if args.long:
        t0 = time.time()
        vm = mk64(p64, code)
        first = None
        steps = 0
        target = 2 * k + 8
        while steps < target:
            vm.step()
            steps += 1
            if steps % 2 == 1:                               # after the ADJ of iteration (steps+1)/2
                it = (steps + 1) // 2
                if int(vm.SP[0].item()) % W32 != (T - 4 * it) % W32:
                    first = steps
                    break
        OUT["X4_fp64_exactness_limit"]["end_to_end_from_boot"] = {
            "first_divergent_step": first, "steps_run": steps, "wall_s": round(time.time() - t0, 1),
            "machine_sp": int(vm.SP[0].item()), "reference_sp": (T - 4 * ((steps + 1) // 2)) % W32}
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(OUT, f, indent=1, default=str)
    print(json.dumps(OUT, indent=1, default=str))
    x4 = OUT["X4_fp64_exactness_limit"]
    e2e = x4.get("end_to_end_from_boot")
    if e2e is not None:
        if e2e["first_divergent_step"] == x4["predicted_first_divergent_step"]:
            print(f"PROOF_RESULT: REFUTED claim 'fp64 machine == reference for every program at every step': "
                  f"ADJ -1; JMP 0 from boot diverges (SP mod 2^32) first at step {e2e['first_divergent_step']}"
                  f" exactly as predicted; every earlier step agrees")
            return 1
        print(f"PROOF_RESULT: INCONCLUSIVE end-to-end divergence {e2e} != prediction "
              f"{x4['predicted_first_divergent_step']}")
        return 2
    print("PROOF_RESULT: INCONCLUSIVE witnesses only (run --long for the X4 end-to-end counterexample)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
