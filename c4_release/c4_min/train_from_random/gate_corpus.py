#!/usr/bin/env python3
r"""gate_corpus.py — the full 1,096-program corpus on the TRAINED twin machine,
per step, in lockstep with the shipped llmvm-fp64 machine.
*[draft — AI-written, pending review]*

Per-step criterion: (PC, AX, SP, BP, halted) equal after EVERY step (SP/BP compared
mod 2^32 is NOT used: both machines keep them unwrapped, compared exactly).
Per-program: both halt, exit == the corpus' expected value, stdout equal.
Same harness shape as c4_min/bytecell/gate2_corpus.py.

    python gate_corpus.py --theta results/rung1_masked_seed0.json [--shard i/n]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T  # noqa: E402
from c4vm_minflop import api  # noqa: E402
from c4vm_minflop.abi import _install_compiler_abi, STACK_TOP  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, DT  # noqa: E402

MASK = 0xFFFFFFFF
sys.path.insert(0, os.path.join(T.C4R, "tests"))


def boot(VM, instrs, mem):
    vm = VM(instrs, B=1, device="cpu", mask=MASK, files={}, mem_init=mem, neural_stdin=True)
    _install_compiler_abi(vm)
    z = lambda v: torch.full((1,), float(v), dtype=DT)  # noqa: E731
    vm.PC = z(0); vm.SP = z(STACK_TOP); vm.BP = z(STACK_TOP); vm.AX = z(0)
    return vm


def state(vm):
    return (vm.PC[0].item(), vm.AX[0].item(), vm.SP[0].item(), vm.BP[0].item(),
            bool(vm.halted[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--json", default=None)
    ap.add_argument("--max-steps", type=int, default=400_000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    rep = json.load(open(args.theta))
    theta = {k: np.asarray(v) for k, v in rep["theta"].items()}
    mask = None
    if rep.get("arm", "masked") == "masked":
        mask = {k: np.asarray(v) for k, v in
                json.load(open(os.path.join(HERE, "results", "route_mask.json"))).items()}
    VM = T.make_trained_vm_class(theta, mask)
    from test_suite_1000 import generate_test_programs
    progs = list(enumerate(generate_test_programs()))
    i, n = map(int, args.shard.split("/"))
    progs = progs[i::n]
    t0 = time.time()
    tot = dict(programs=len(progs), ok=0, steps=0, steps_exact=0, cam_cell_ok=VM.CAM_CELL_OK)
    fails = []
    for pi, (src, expected, desc) in progs:
        instrs, mem = api.compile_c(src)
        a = boot(Fp64WholeFullISAVM, instrs, mem)
        b = boot(VM, instrs, mem)
        k = 0
        div = None
        while k < args.max_steps and not (bool(a.halted[0]) and bool(b.halted[0])):
            a.io._cur_sp = int(a.SP[0].round().item())
            b.io._cur_sp = int(b.SP[0].round().item())
            a.step(); b.step()
            k += 1
            sa, sb = state(a), state(b)
            if sa != sb:
                div = dict(step=k - 1, shipped=sa, trained=sb)
                break
            tot["steps_exact"] += 1
        tot["steps"] += k
        exit_b = int(b.AX[0].round().item()) & MASK
        good = (div is None and bool(a.halted[0]) and bool(b.halted[0])
                and exit_b == (int(expected) & MASK) and bytes(a.io.stdout) == bytes(b.io.stdout))
        if good:
            tot["ok"] += 1
        else:
            fails.append(dict(idx=pi, desc=desc, divergence=div, exit=exit_b,
                              expected=int(expected) & MASK))
        if len(fails) and len(fails) % 50 == 0:
            pass
    tot.update(wall_s=round(time.time() - t0, 1), fails=fails[:30], n_fails=len(fails),
               PASS=bool(tot["ok"] == len(progs) and tot["steps_exact"] == tot["steps"]),
               theta=os.path.basename(args.theta), shard=args.shard)
    print(json.dumps({k: v for k, v in tot.items() if k != "fails"}))
    if args.json:
        json.dump(tot, open(args.json, "w"), indent=1)
    if tot["PASS"]:
        print(f"PROOF_RESULT: PROVEN {tot['ok']}/{len(progs)} programs (shard {args.shard}), "
              f"{tot['steps_exact']}/{tot['steps']} steps equal to the shipped fp64 machine")
        return 0
    print(f"PROOF_RESULT: REFUTED {tot['ok']}/{len(progs)} programs, first fail {fails[:1]}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
