#!/usr/bin/env python3
r"""measure_minflop_scaling.py — MEASURED single-run latency + ops/byte scaling of
the coreutils on the GENUINE min-flop ``Fp32LimbFullISAVM`` cell (fp32 half-limb,
dim-64, radix-4096, weight-tied cell), device=cpu.

For each (util, input) it:
  * compiles the util (examples/coreutils/<util>.c) via the SAME driver path,
  * builds the min-flop LIMB VM on CPU (build time measured separately),
  * runs to HALT/EXIT at B (default B=1 for the single-run latency that matters),
    timing ONLY the run loop (NOT the build),
  * enforces BOTH byte-exact gates on the bigger input:
      (i)  register_linf==0 AND memory_linf==0 vs the pure-python reference trace,
      (ii) bytes(vm.io.stdout) == gcc -m32 -std=c90 on the SAME input,
    plus all_lanes_identical / all fp32 / zero fp64-tripwire hits, and reports the
    first-diff as a FAIL if a bigger input breaks byte-exactness (no papering over).
  * records: input bytes, c4-ops (steps), ops/byte, B=1 run-wall s, per-op ms.

This reuses the driver's compile / build / reference / gcc functions verbatim; it
adds ONLY the build-vs-run split timing + variable-size inputs + one batched point.
It is off every model build path (a measurement harness in examples/).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = _HERE if os.path.exists(os.path.join(_HERE, "examples")) else os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402

import examples.coreutils_on_minflop_cpu as D  # noqa: E402
from examples.clever_minflop_fp32_runtime import (  # noqa: E402
    Fp32LimbFullISAVM, _split32, _join32_int, _MASK32, _Fp64Tripwire)


def _run_and_time(vm, max_steps):
    """Run to halt, timing ONLY the step loop (build excluded)."""
    steps = 0
    t0 = time.perf_counter()
    while steps < max_steps and not bool(vm.halted[0]):
        if isinstance(vm.io, D.CompilerABINeuralIO):
            vm.io._cur_sp = D._sp_of_limb(vm)
        vm.step()
        steps += 1
    run_wall = time.perf_counter() - t0
    return steps, run_wall


def measure(util, argv, stdin, B, max_steps):
    """One measured (util,input,B) point.  Returns a dict; run wall excludes build."""
    code, mem_init, n_ops, has_dm, op_counts = D.compile_util(util, argv=argv)

    trip = _Fp64Tripwire()
    with trip:
        tb0 = time.perf_counter()
        limb = D._build_limb(code, B, stdin, mem_init)
        build_wall = time.perf_counter() - tb0
        steps, run_wall = _run_and_time(limb, max_steps)

    limb_stdout = bytes(limb.io.stdout)
    limb_ax = _join32_int(limb.AXhi, limb.AXlo) & _MASK32
    limb_sp = _join32_int(limb.SPhi, limb.SPlo)
    limb_bp = _join32_int(limb.BPhi, limb.BPlo)
    all_fp32 = all(t.dtype == torch.float32 for t in
                   (limb.PChi, limb.PClo, limb.SPhi, limb.SPlo, limb.BPhi,
                    limb.BPlo, limb.AXhi, limb.AXlo))
    lanes_identical = all(bool((t == t[0]).all()) for t in
                          (limb.PChi, limb.PClo, limb.SPhi, limb.SPlo,
                           limb.BPhi, limb.BPlo, limb.AXhi, limb.AXlo))
    limb_shim = Fp32LimbFullISAVM._CAMemShim(limb)

    # pure-python reference (compiler ABI) — the exactness oracle
    ref_regs, ref_mem, ref_runner = D.ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=D.STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)

    reg_linf = max(abs(limb_ax - (ref_regs["ax"] & _MASK32)),
                   abs(limb_sp - ref_regs["sp"]), abs(limb_bp - ref_regs["bp"]))
    mem_linf = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = limb_shim.load_int(addr, 4)
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    stdout_ref_ok = (limb_stdout == ref_stdout)

    gcc_out = D.gcc_run(util, argv, stdin)
    exact_gcc = (limb_stdout == gcc_out)

    math_ok = (reg_linf == 0 and mem_linf == 0 and stdout_ref_ok
               and lanes_identical and all_fp32 and trip.hits == 0)
    no_bypass = (op_counts["op64_getchar"] == 0 and op_counts["op65_putchar"] == 0)
    ok = math_ok and exact_gcc and no_bypass

    first_diff = None
    if not exact_gcc:
        first_diff = D._first_diff(limb_stdout, gcc_out)

    in_bytes = len(stdin)
    return {
        "util": util, "argv": argv, "input_bytes": in_bytes, "batch": B,
        "c4_ops": steps, "ops_per_byte": (steps / in_bytes) if in_bytes else None,
        "run_wall_s": run_wall, "build_wall_s": build_wall,
        "per_op_ms": (run_wall / steps * 1e3) if steps else 0.0,
        "us_per_lane_step": (run_wall / (steps * B) * 1e6) if steps else 0.0,
        "lane_steps_per_s": (steps * B / run_wall) if run_wall else 0.0,
        "has_divmod": has_dm, "op_counts": op_counts,
        "register_linf": reg_linf, "memory_linf": mem_linf,
        "all_lanes_identical": lanes_identical, "all_registers_fp32": all_fp32,
        "no_fp64_tripwire_hits": trip.hits,
        "stdout_limb_eq_ref": stdout_ref_ok,
        "exact_vs_gcc": exact_gcc, "math_byte_exact": math_ok,
        "no_op64_65": no_bypass, "overall_ok": ok,
        "gcc_len": len(gcc_out), "out_len": len(limb_stdout),
        "first_diff": first_diff,
    }


# ------------------------------------------------------------------- inputs -- #
def _lines(nbytes, width=7, distinct=True):
    """~nbytes of ASCII text as newline-terminated lines of `width` letters."""
    import string
    out = bytearray()
    i = 0
    alpha = string.ascii_lowercase
    while len(out) < nbytes:
        if distinct:
            # base-26 encode i into `width` letters -> distinct lines
            v = i
            s = bytearray()
            for _ in range(width):
                s.append(ord(alpha[v % 26])); v //= 26
            line = bytes(s)
        else:
            line = (alpha[i % 26] * width).encode()
        out += line + b"\n"
        i += 1
    return bytes(out[:nbytes])


def _rev_input(nbytes):
    # lines of mixed ASCII (letters+digits) so reversal is visible; ~8-char lines
    import string
    pool = (string.ascii_letters + string.digits).encode()
    out = bytearray()
    i = 0
    while len(out) < nbytes:
        w = 8
        line = bytes(pool[(i * 7 + j) % len(pool)] for j in range(w))
        out += line + b"\n"
        i += 1
    return bytes(out[:nbytes])


def _tr_input(nbytes):
    # lowercase letters + spaces + newlines, so 'a-z'->'A-Z' translate is exercised
    import string
    pool = (string.ascii_lowercase + "     ").encode()
    out = bytearray()
    i = 0
    while len(out) < nbytes:
        w = 10
        line = bytes(pool[(i * 5 + j) % len(pool)] for j in range(w))
        out += line + b"\n"
        i += 1
    return bytes(out[:nbytes])


def _sort_input(nbytes):
    # DISTINCT short lines in shuffled order (so selection sort actually sorts)
    return _lines(nbytes, width=6, distinct=True)


# tr needs explicit set args; the c4 tr does LITERAL sets (no ranges), so 'a-z'
# would be the 3 literal chars a,-,z.  To exercise a real translate we pass the
# full 26-char sets (lower/upper) as literal sets.
_LOWER = "abcdefghijklmnopqrstuvwxyz"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

INPUT_BUILDERS = {
    "rev": (["rev"], _rev_input),
    "tr": (["tr", _LOWER, _UPPER], _tr_input),
    "sort": (["sort"], _sort_input),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", required=True, choices=list(INPUT_BUILDERS.keys()))
    ap.add_argument("--bytes", type=int, required=True, help="approx input size in bytes")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=200_000_000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--time-budget-s", type=float, default=None,
                    help="if set, abort BEFORE running if a per-op estimate * projected "
                         "steps would exceed this (safety); informational only")
    a = ap.parse_args()

    argv, builder = INPUT_BUILDERS[a.util]
    stdin = builder(a.bytes)
    print(f"[measure] util={a.util} argv={argv} input_bytes={len(stdin)} B={a.batch}",
          flush=True)
    r = measure(a.util, argv, stdin, a.batch, a.max_steps)
    tag = "PASS" if r["overall_ok"] else "FAIL"
    print(f"[{tag}] {a.util} in={r['input_bytes']}B c4_ops={r['c4_ops']} "
          f"ops/byte={r['ops_per_byte']:.2f} run_wall={r['run_wall_s']:.2f}s "
          f"per_op_ms={r['per_op_ms']:.3f} build={r['build_wall_s']:.2f}s "
          f"us/lane-step={r['us_per_lane_step']:.1f} "
          f"reg_linf={r['register_linf']} mem_linf={r['memory_linf']} "
          f"stdout==gcc={r['exact_vs_gcc']} lanes={r['all_lanes_identical']} "
          f"fp32={r['all_registers_fp32']} trip={r['no_fp64_tripwire_hits']}",
          flush=True)
    if not r["overall_ok"] and r["first_diff"]:
        d = r["first_diff"]
        print(f"   first-diff byte @{d[0]}: vm={d[1]!r} gcc={d[2]!r}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1, default=str)
        print(f"wrote {a.json}", flush=True)
    return 0 if r["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
