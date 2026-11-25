#!/usr/bin/env python3
r"""corpus_perstep.py — full 1,096-program corpus through an fp64 package machine,
compared with the package's own reference interpreter at EVERY step.

For each program (tests/test_suite_1000.generate_test_programs, compiled with the
package's host compiler ``api.compile_c`` exactly as ``run_c`` does):

  * the reference ``abi.ref_trace_compiler_abi`` is run once with a recorder
    inserted (by an AST rewrite of its shipped source, nothing else changed) at the
    top of its loop body, giving the state (PC, AX, SP, BP) before every step,
    plus its final state, memory, stdout;
  * the machine (``Fp64WholeFullISAVM`` from C4_FP64_PKG, booted as ``run_c`` does)
    is stepped; after every step its (PC, AX, SP, BP) must EQUAL the reference's
    next state exactly -- raw fp64 values, no mod 2^32 -- so an unwrapped SP/BP
    would count as a mismatch;
  * at the end: same step count, both halted, stdout equal, exit code == the
    corpus's expected value, and every reference memory cell == the machine's CAM.

    python corpus_perstep.py --shard 0/4 --json results/corpus_v2_s0.json
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import sys
import textwrap
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PKG = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop-v2"))
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(REPO, "c4_release", "tests"))
sys.path.insert(0, os.path.join(REPO, "c4_release"))

from c4vm_minflop import abi, api  # noqa: E402
from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM, _MASK32  # noqa: E402

M32 = 0xFFFFFFFF


def traced_reference():
    """ref_trace_compiler_abi with ``_TRACE.append((pc, ax, sp, bp))`` as the first
    statement of its main ``while`` loop body (pre-state of every step)."""
    src = textwrap.dedent(inspect.getsource(abi.ref_trace_compiler_abi))
    tree = ast.parse(src)
    fn = tree.body[0]
    loops = [n for n in fn.body if isinstance(n, ast.While)]
    assert len(loops) == 1, "expected exactly one top-level while loop"
    rec = ast.parse("_TRACE.append((pc, ax, sp, bp))").body[0]
    loops[0].body.insert(0, rec)
    ast.fix_missing_locations(tree)
    g = dict(vars(abi))
    trace = []
    g["_TRACE"] = trace
    exec(compile(tree, abi.__file__, "exec"), g)
    return g[fn.name], trace


def run_one(src, expected, max_steps):
    code, mem_init = api.compile_c(src)
    ref_fn, trace = traced_reference()
    regs, rmem, runner = ref_fn(code, max_steps, b"", dict(mem_init), sp_init=abi.STACK_TOP)
    ref_states = trace[1:] + [(regs["pc"], regs["ax"], regs["sp"], regs["bp"])]
    n_ref = len(trace)

    vm = Fp64WholeFullISAVM(code, B=1, device="cpu", mask=_MASK32, files={}, stdin_bytes=b"",
                            mem_init=mem_init, neural_stdin=True)
    abi._install_compiler_abi(vm)
    z = lambda v: torch.full((1,), float(v), dtype=vm.dtype)  # noqa: E731
    vm.PC = z(0); vm.SP = z(abi.STACK_TOP); vm.BP = z(abi.STACK_TOP); vm.AX = z(0)
    first = None
    t = 0
    while t < max_steps and not bool(vm.halted[0]):
        vm.io._cur_sp = int(vm.SP[0].round().item())
        vm.step()
        if t >= n_ref:
            first = {"step": t + 1, "why": "machine ran past the reference"}
            break
        ms = tuple(float(getattr(vm, r)[0].item()) for r in ("PC", "AX", "SP", "BP"))
        rs = ref_states[t]
        # the machine's PC after HALT is not advanced the same way; HALT freezes it --
        # compare PC only while both are running (the reference stops its loop on HALT
        # with pc = index+1, the machine sets halted with PC = index+1 too).
        if any(m != float(r) for m, r in zip(ms, rs)):
            first = {"step": t + 1, "machine": ms, "reference": rs}
            break
        t += 1
    shim = Fp64WholeFullISAVM._CAMemShim(vm)
    mem_bad = [a for a in sorted(rmem) if shim.load_int(a, 4) != (rmem[a] & M32)][:5]
    exitc = int(vm.AX[0].item()) & M32
    out = bytes(vm.io.stdout)
    ok = (first is None and t == n_ref and not mem_bad and out == bytes(runner.stdout)
          and exitc == (expected & M32) == (regs["ax"] & M32))
    return ok, {"steps": t, "ref_steps": n_ref, "first_mismatch": first, "mem_bad": mem_bad,
                "stdout_equal": out == bytes(runner.stdout), "exit": exitc,
                "expected": expected & M32, "machine_halted": bool(vm.halted[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=2_000_000)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    i, n = (int(x) for x in a.shard.split("/"))
    idx = [k for k in range(len(progs)) if k % n == i][:a.limit]
    t0 = time.time()
    recs, steps = [], 0
    for c, k in enumerate(idx):
        src, expected, desc = progs[k]
        ok, r = run_one(src, int(expected), a.max_steps)
        r.update(idx=k, desc=desc, ok=ok)
        recs.append(r)
        steps += r["steps"]
        if not ok:
            print("FAIL", k, desc, json.dumps(r)[:600], flush=True)
        if c % 50 == 49:
            print(f"  {c + 1}/{len(idx)} programs, {steps} steps, "
                  f"{sum(x['ok'] for x in recs)} ok, {time.time() - t0:.0f}s", flush=True)
    nok = sum(x["ok"] for x in recs)
    summ = {"package": PKG, "shard": a.shard, "programs": len(recs), "ok": nok,
            "total_steps_compared": steps, "wall_s": round(time.time() - t0, 1),
            "criterion": "every step (PC,AX,SP,BP) raw fp64 == reference; same step count; "
                         "stdout, exit == expected, all reference memory cells equal"}
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump({"summary": summ, "programs": recs}, open(a.json, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    if nok == len(recs) and recs:
        print(f"PROOF_RESULT: PROVEN (TEST) corpus shard {a.shard}: {nok}/{len(recs)} programs, "
              f"{steps} steps, every step exact vs reference, on {os.path.basename(PKG)}")
        return 0
    print(f"PROOF_RESULT: REFUTED corpus shard {a.shard}: {len(recs) - nok} failing programs")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
