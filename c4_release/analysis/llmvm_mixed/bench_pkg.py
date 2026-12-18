"""Plain-loop CPU throughput of a runtime PACKAGE (its own run_c: compile, then the package's step loop
to HALT, B=1), on the program set of analysis/bench_variants/bench_cpu.py.  *[draft — AI-written,
pending review]*  Every row is a measured wall-clock run to HALT, checked against the package's own
reference interpreter (reference_run_c: stdout + exit code).

    PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python analysis/llmvm_mixed/bench_pkg.py \
        --pkg ../hf_release/c4-vm-minflop-mixed --module c4vm_minflop_mixed --json out.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis", "bench_variants"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    src_txt = open(os.path.join(ROOT, "analysis", "bench_variants", "bench_cpu.py")).read()
    # the program set, read from bench_cpu.py without importing its engines
    ns = {}
    exec(src_txt[src_txt.index("PROGRAMS = {"):src_txt.index("def compile_prog")], ns)
    progs = ns["PROGRAMS"]
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    sys.path.insert(0, os.path.abspath(a.pkg))
    m = importlib.import_module(a.module)
    env = dict(cpu=platform.processor() or platform.machine(), torch=torch.__version__,
               threads=torch.get_num_threads(), pkg=os.path.abspath(a.pkg), module=a.module,
               date=time.strftime("%Y-%m-%d %H:%M"))
    rows = []
    out = dict(env=env, rows=rows)
    for name, src in progs.items():
        if a.only and name not in a.only.split(","):
            continue
        ref = m.reference_run_c(src, max_steps=10_000_000)
        t = time.perf_counter()
        r = m.run_c(src, max_steps=10_000_000)
        dt = time.perf_counter() - t
        ok = bool(r.halted and r.exit_code == ref.exit_code and r.stdout == ref.stdout)
        rows.append(dict(program=name, steps=r.steps, wall_s=round(dt, 3),
                         steps_per_s=round(r.steps / dt, 1), matches_reference=ok,
                         stdout=bytes(r.stdout).decode("latin-1")))
        print(json.dumps(rows[-1]), flush=True)
        json.dump(out, open(a.json, "w"), indent=1)
    ok = all(r["matches_reference"] for r in rows)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} package {a.module} plain-loop throughput "
          f"(run_c, B=1, CPU {env['threads']} thread): " +
          ", ".join(f"{r['program']} {r['steps']} steps {r['steps_per_s']} steps/s" for r in rows) +
          f"; every run == reference_run_c: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
