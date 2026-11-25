#!/usr/bin/env python3
"""[fix/spec-verifier-soundness] REGRESSION form of analysis/proof_ca_verify/pipeline/
io_stdout_cex.py (branch proof/complete-all-verify, fix 4a2a752c ported here): PROVEN iff
the fixed io_hybrid.run_io of this tree returns only accepted output (and the honest run
is unchanged) while the shipped e825890a code still returns the unverified line
(control).  TEST verdict.

Counterexample: the I/O hybrid (analysis/speculation_all/io_hybrid.py, run_io) returns
the executor's WHOLE stdout, including output of I/O steps that were never accepted.

run_io executes every draft stretch's I/O step with the package's own executor while
PACKING (before any lane verification), on the draft's pre-state registers and the draft's
memory at the I/O op.  Acceptance is decided afterwards and can stop early (C3-END, C0'').
The function then returns ``bytes(ex.stdout)`` -- not truncated to the accepted I/O steps.

Draft: honest except that, in the stretch that ends at the 3rd printf, the stack cells
the printf reads (its argument) are +1 in the draft's memory at the I/O op.  Expected:
acceptance stops at C3_end_memory_at_io with 2 accepted I/O steps, yet the returned
stdout carries 3 lines and the 3rd is the WRONG value ("3" instead of "2").
Scope: the self-host gate is unaffected (it requires halted_verified, where every I/O
step is accepted); any consumer of a partial run's stdout is.
Expected verdict: REFUTED.
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "specdecode"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "speculation_all"))
M = 0xFFFFFFFF
REV = "e825890a"
REL = "c4_release/analysis/speculation_all/io_hybrid.py"


def load_rev():
    src = subprocess.run(["git", "-C", ROOT, "show", f"{REV}:{REL}"], check=True,
                         capture_output=True, text=True).stdout
    d = tempfile.mkdtemp(prefix="ioh_")
    p = os.path.join(d, "io_hybrid_shipped.py")
    open(p, "w").write(src)
    spec = importlib.util.spec_from_file_location("io_hybrid_shipped", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import torch
    torch.set_num_threads(2)
    import run_tier2 as RT
    import io_hybrid as FIXED
    H = load_rev()                                  # the shipped code at e825890a
    api = RT.pkg("fp64")
    SRC = ('int main() { int i; int n; n = 0; i = 0; while (i < 3) { n = n + printf("%d\\n", i); '
           'i = i + 1; } return n; }')
    instrs, mem = api.compile_c(SRC)
    mem = dict(mem or {})
    code = [(int(i.op), int(i.imm)) for i in instrs]
    honest, _ = H.draft_run("fp64", code, mem, 16, api.STACK_TOP, b"", 10 ** 6)
    io_idx = [j for j, d in enumerate(honest) if d.io]
    target = io_idx[2]                                      # stretch ending at the 3rd printf

    def tamper(stretches):
        st = copy.deepcopy(stretches)
        d = st[target]
        sp = int(d.states[-1][2]) if d.nsteps else int(d.cps[0][2])
        for a in range(sp, sp + 32, 4):
            if a in d.final_mem and d.final_mem[a] == 2:   # the loop variable i == 2
                d.final_mem[a] = 3
        return st
    r0, so0 = H.run_io("fp64", instrs, code, mem, api.STACK_TOP, b"", 4, 16, "cpu", "eager")
    r1, so1 = H.run_io("fp64", instrs, code, mem, api.STACK_TOP, b"", 4, 16, "cpu", "eager",
                       tamper=tamper)
    r2, so2 = FIXED.run_io("fp64", instrs, code, mem, api.STACK_TOP, b"", 4, 16, "cpu", "eager",
                           tamper=tamper)
    r3, so3 = FIXED.run_io("fp64", instrs, code, mem, api.STACK_TOP, b"", 4, 16, "cpu", "eager")
    fixed_ok = so2 == b"0\n1\n" and so3 == so0 and r3["stopped"]["why"] == "halted_verified"
    out = dict(fixed=dict(tampered_stdout=so2.decode(errors="replace"),
                          honest_stdout=so3.decode(errors="replace"), ok=fixed_ok),
               honest=dict(stopped=r0["stopped"], io_accepted=r0["io_steps_accepted"],
                           stdout=so0.decode(errors="replace")),
               tampered=dict(stopped=r1["stopped"], io_accepted=r1["io_steps_accepted"],
                             accepted=r1["accepted"], stdout=so1.decode(errors="replace")))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "results_io_stdout.json"), "w"), indent=1)
    lines = so1.decode(errors="replace").split("\n")
    acc_io = r1["io_steps_accepted"]
    extra = len([ln for ln in lines if ln]) > acc_io
    wrong = so1 != so0
    if r0["stopped"]["why"] == "halted_verified" and extra and wrong and fixed_ok:
        print(f"PROOF_RESULT: PROVEN fixed run_io returns only accepted output: tampered run "
              f"{so2!r} (stopped {r1['stopped']['why']}), honest {so3!r} == shipped honest; "
              f"control: shipped e825890a returns {so1!r}")
        return 0
    if False:
        print(f"PROOF_RESULT: REFUTED io_hybrid.run_io returns unverified output: run stopped at "
              f"{r1['stopped']['why']} with {acc_io} I/O steps accepted, but the returned stdout is "
              f"{so1!r} (honest {so0!r}): the 3rd printf ran on the draft's tampered memory and "
              f"its output is returned although never accepted; fixed run_io returns {so2!r} "
              f"(honest still {so3!r}): {'OK' if fixed_ok else 'FIX FAILS'}")
        return 1
    print(f"PROOF_RESULT: REFUTED fixed_ok={fixed_ok} extra={extra} wrong={wrong} stopped={r1['stopped']}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
