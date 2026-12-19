"""mixed_mutant_check.py -- does the L5b program for llmvm-mixed (kind mixpu) really evaluate the
fp32 cells in binary32?  *[draft -- AI-written, pending review]*  docs/SELFSIM_L5B.md §6.

A seeded defect in the PLAN, not the weights (as mixed_plan_check --mutant): the MUL wrap cells
(wrap32_id/_q, an fp64 island, values up to 2^48) are put in the fp32 pack.  The generated
program is rebuilt from the mutant plan (hw backend = the named forward) and run on wide-operand
MUL / SHL programs.  Expected: the correct plan's program emits the reference stream; the mutant's
does not (a wrong token).  If the generated program silently ran every cell in binary64 the
mutant would pass too.

    python mixed_mutant_check.py --out results/mixed_mutant_check.json
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "c4_release", ROOT / "hf_release/c4-vm-minflop", ROOT / "c4_release/tests"):
    sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as R, battery as BA, mixed as M
    from c4_min.selfsim_l5b import gen, build_native as B
    from c4_min.selfsim_l5b.native_gate import run_bin
    cases = []
    for op in ("MUL", "SHL"):
        for x, y in ((0xFFFFFFFF, 0xFFFFFFFF), (0x12345678, 0x9ABCDEF1), (0xFFFF, 0xFFFF), (0x7FFFFFFF, 5)):
            cases.append((f"{op}({x:#x},{y:#x})", BA.binprog(op, x, y)))
    rep = dict(mutant="wrap32_id/_q in the fp32 pack", runs={})
    spec, good = gen.get_net("mixpu")
    for tag in ("plan", "mutant"):
        gen._TABLES.clear()
        if tag == "mutant":
            plan = M.cell_plan(spec)
            hit = [u.name for L in spec.sub[1::2] for u in L if u.role in ("wrap32_id", "wrap32_q")]
            assert hit
            for n in hit:
                plan[n] = "fp32"
            R._NETS[("mixed-plan", True, None)] = (spec, spec.compile(plan=plan))
            rep["mutant_cells"] = len(hit)
        exe = B.build("mixpu", "hw", cape=20000, outdir=f"/tmp/l5b_mut_{tag}")
        rows = {}
        for name, code in cases:
            ref, exp = R.reference_tokens(code)
            want = [t - C.VBASE for t in exp]
            prompt = [t - C.VBASE for t in C.build_prompt(code)]
            em, _ = run_bin(exe, prompt, len(want) + 35)
            bad = next((i for i, (u, v) in enumerate(zip(em, want)) if u != v), None)
            if bad is None and len(em) != len(want):
                bad = min(len(em), len(want))
            rows[name] = dict(tokens=len(want), equal=em == want, first_bad=bad)
            print(tag, name, rows[name], flush=True)
        rep["runs"][tag] = dict(rows=rows, equal=sum(r["equal"] for r in rows.values()), n=len(rows))
    R._NETS[("mixed-plan", True, None)] = (spec, good)
    rep["bites"] = rep["runs"]["plan"]["equal"] == len(cases) and rep["runs"]["mutant"]["equal"] < len(cases)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("bites", "mutant_cells")}),
          {t: (r["equal"], r["n"]) for t, r in rep["runs"].items()})


if __name__ == "__main__":
    main()
