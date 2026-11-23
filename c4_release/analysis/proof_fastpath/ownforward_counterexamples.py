#!/usr/bin/env python3
"""Run the own-forward gate (c4_min/ownforward/gen_emulator.py, unchanged) on the
programs the translation validator (ownforward_tv.py) predicts will FAIL: the
emulator's SHR / SHL / DIV / MOD candidates are not the machine's on these operands.

    OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python analysis/proof_fastpath/ownforward_counterexamples.py
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from c4_min.ownforward import gen_emulator as G  # noqa: E402

CASES = [
    ("shr_negative", "int main() { int x; x = 0 - 8; return x >> 1; }"),
    ("shl_count_ge_2p31", "int main() { int x; x = 5; return x << (0 - 1); }"),
    ("mod_divisor_gt_32768", "int main() { int a; int b; a = 70000; b = 40000; return a % b; }"),
    ("control_shr_positive", "int main() { int x; x = 80; return x >> 3; }"),
]


def main():
    torch.set_num_threads(1)
    only = sys.argv[1:] or None
    out = []
    for name, src in CASES:
        if only and name not in only:
            continue
        instrs, _ = G.compile_c(src)
        t0 = time.time()
        rtrace, rwlog, rsteps = G.run_real(instrs)
        r, etrace, ewlog = G.run_emulator(instrs)
        first = next((i for i, (a, b) in enumerate(zip(rtrace, etrace)) if a != b), None)
        rec = dict(case=name, src=src, real_steps=rsteps, emulator_machine_steps=r.steps,
                   trace_equal=(rtrace == etrace), writelog_equal=(rwlog == ewlog),
                   first_divergent_emulated_step=first,
                   real_row=(None if first is None else rtrace[first]),
                   emulator_row=(None if first is None else etrace[first]),
                   real_final_ax=rtrace[-1][3], emulator_final_ax=(etrace[-1][3] if etrace else None),
                   wall_s=time.time() - t0)
        print(json.dumps(rec), flush=True)
        out.append(rec)
        json.dump(out, open(os.path.join(HERE, "results_ownforward_counterexamples%s.json"
                                         % ("" if not only else "_" + "_".join(only))), "w"), indent=1)
    wrong = [r for r in out if not r["trace_equal"] and not r["case"].startswith("control")]
    ctrl = [r for r in out if r["case"].startswith("control")]
    if wrong and all(r["trace_equal"] for r in ctrl):
        r = wrong[0]
        print(f"PROOF_RESULT: REFUTED own-forward gate (emulator trace == real machine trace) "
              f"fails on {[x['case'] for x in wrong]}; e.g. {r['case']}: {r['src']!r} real AX "
              f"{r['real_final_ax']} emulator AX {r['emulator_final_ax']} (first divergent step "
              f"{r['first_divergent_emulated_step']}); controls equal")
    else:
        print("PROOF_RESULT: INCONCLUSIVE predicted counterexamples did not all reproduce")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
