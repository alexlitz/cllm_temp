#!/usr/bin/env python3
r"""fp64_horizon_v2.py — the X4 counterexample program on the v2 fp64 package
(SP/BP pointer-wrap cell, branch fix/fp64-horizon), run end to end from boot.

Program ``ADJ -1; JMP 0`` (raw ADJ imm 0xFFFFFFFF).  On the shipped v1 machine it
diverges from the reference first at step 4,194,305 (queue job minparam-x4-long,
REFUTED).  Here the machine (C4_FP64_PKG, default hf_release/c4-vm-minflop-v2) is
stepped ``--steps`` times from boot (SP = BP = STACK_TOP) and, at EVERY step,
(PC, SP, BP, AX) is compared for EXACT equality (not mod 2^32) with the reference
state, which is the closed form of the reference loop body for this program:
after step s, iteration i = ceil(s/2) ADJs have run, SP = (STACK_TOP - 4 i) mod 2^32,
PC = 1 after an ADJ, 0 after a JMP, BP = STACK_TOP, AX = 0.  The closed form is
itself checked against the shipped reference interpreter
(abi.ref_trace_compiler_abi) at --ref-checks evenly spaced step counts and at the
final step (each a full run of the reference from boot).  SP passes through 0
(the 2^32 wrap) at iteration 2^20 (step 2,097,151) and the run continues past the
v1 divergence step 4,194,305.

This is a TEST (one program, many steps), not a proof; the per-step theorem for
all programs is proof_step.py with C4_FP64_INV=wrapped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
os.environ.setdefault("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop-v2"))
sys.path.insert(0, HERE)
import proof_step as PS                                  # noqa: E402

W32 = 1 << 32
V1_FIRST_DIVERGENT = 4_194_305


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4_400_000)
    ap.add_argument("--ref-checks", type=int, default=4)
    ap.add_argument("--json", default=os.path.join(HERE, "results", "fp64_horizon_v2.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    p64, _ = PS.load_packages()
    FW, abi, isa = p64["fp64_whole"], p64["abi"], p64["isa"]
    has_cell = hasattr(FW.Fp64WholeFullISAVM, "_wrap_ptr_candidates")
    code = [isa.Instr(int(isa.ADJ), 0xFFFFFFFF), isa.Instr(int(isa.JMP), 0)]
    T = abi.STACK_TOP
    vm = FW.Fp64WholeFullISAVM(code, B=1, device="cpu", mask=W32 - 1, files={}, stdin_bytes=b"",
                               mem_init={}, neural_stdin=True)
    abi._install_compiler_abi(vm)
    z = lambda v: torch.full((1,), float(v), dtype=torch.float64)       # noqa: E731
    vm.PC, vm.SP, vm.BP, vm.AX = z(0), z(T), z(T), z(0)

    def ref_closed(s):
        it = (s + 1) // 2
        return {"pc": 1 if s % 2 else 0, "sp": (T - 4 * it) % W32, "bp": T, "ax": 0}

    checks = sorted({max(1, (a.steps * j) // a.ref_checks) for j in range(1, a.ref_checks + 1)}
                    | {a.steps})
    ref_cmp = []
    for s in checks:                      # closed form == the shipped reference interpreter
        regs, _, _ = abi.ref_trace_compiler_abi(code, s, b"", {}, sp_init=T)
        rc = ref_closed(s)
        ref_cmp.append({"step": s, "ref": {k: regs[k] for k in ("pc", "sp", "bp", "ax")},
                        "closed_form": rc,
                        "equal": all(regs[k] == rc[k] for k in rc)})
    t0 = time.time()
    first_bad, s, sp_min, sp_max, wrapped_through_zero = None, 0, W32, -1, False
    prev_sp = T
    while s < a.steps:
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        s += 1
        st = {"pc": vm.PC[0].item(), "sp": vm.SP[0].item(), "bp": vm.BP[0].item(),
              "ax": vm.AX[0].item()}
        rc = ref_closed(s)
        if any(float(st[k]) != float(rc[k]) or st[k] != int(st[k]) for k in rc):
            first_bad = {"step": s, "machine": st, "reference": rc}
            break
        sp_min, sp_max = min(sp_min, st["sp"]), max(sp_max, st["sp"])
        if st["sp"] > prev_sp:
            wrapped_through_zero = True
        prev_sp = st["sp"]
        if s % 500_000 == 0:
            print(f"  step {s:,}  SP={int(st['sp'])}  {s / (time.time() - t0):.0f} steps/s", flush=True)
    wall = time.time() - t0
    out = {"package": os.environ["C4_FP64_PKG"], "has_pointer_wrap_cell": has_cell,
           "program": "ADJ -1 (imm 0xFFFFFFFF); JMP 0", "steps_run": s, "target": a.steps,
           "first_mismatch": first_bad, "sp_range": [sp_min, sp_max],
           "sp_wrapped_through_zero": wrapped_through_zero,
           "past_v1_divergence_step": s > V1_FIRST_DIVERGENT,
           "closed_form_vs_reference": ref_cmp, "wall_s": round(wall, 1),
           "steps_per_s": round(s / wall, 1) if wall else None}
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps(out, indent=1))
    ok = (has_cell and first_bad is None and s == a.steps and all(r["equal"] for r in ref_cmp))
    if ok:
        print(f"PROOF_RESULT: PROVEN (TEST) ADJ -1; JMP 0 from boot on {os.path.basename(out['package'])}: "
              f"{s:,} steps, (PC,SP,BP,AX) exactly equal to the reference at every step "
              f"(v1 diverged at {V1_FIRST_DIVERGENT:,}); SP wrapped through 0: {wrapped_through_zero}; "
              f"closed form == ref_trace_compiler_abi at {len(ref_cmp)} step counts")
        return 0
    if first_bad is not None:
        print(f"PROOF_RESULT: REFUTED first mismatch {first_bad}")
        return 1
    print(f"PROOF_RESULT: INCONCLUSIVE has_cell={has_cell} steps={s} ref_cmp_ok="
          f"{all(r['equal'] for r in ref_cmp)}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
