"""llmvm-mixed: the frame network evaluated under its dtype plan (fp32 cells in float32) against the
same network evaluated wholly in float64.  *[draft — AI-written, pending review]*  docs/LLMVM_MIXED.md §5.5

Per program (Doom variant build, 9-token entries, signed reference): core.Runner(fast, evict) over
mixed.compile_plan(spec) and over spec.compile() (all fp64), token by token on the network's own
argmax.  Pass = every emitted token == reference in the plan run, AND every residual row of the plan
run bit-identical to the fp64 run (np.array_equal) -- i.e. running the fp32 cells in float32 changes
no bit anywhere in the residual stream.

--mutant MODE: a seeded defect in the PLAN (not the weights), to show the evaluator bites:
  wrap32   the MUL wrap cells (wrap32_id/_q, an fp64 island: P_LL + 2^16*M16 up to 2^48) run in fp32
  split    the fp64 -> halves split cells (split_id/_q) run in fp32
A mutant run is expected to REFUTE (on a program that multiplies / divides).

    python -m c4_min.minparam_frames.mixed_plan_check --shard 0/8 --out x.json
    python -m c4_min.minparam_frames.mixed_plan_check --what battery --mutant wrap32 --out y.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.mixed_plan_check",
                               *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

MUTANTS = {"wrap32": ("wrap32_id", "wrap32_q"), "split": ("split_id", "split_q")}


def run_one(net, prompt, n_max, stop):
    from c4_min.minparam_frames.core import Runner
    R = Runner(net, mode="fast", step_lane="ROLE_END_0", record=True, evict=True)
    nxt = None
    for t in prompt:
        nxt = R.feed(t)
    em = []
    while len(em) < n_max:
        em.append(nxt)
        if nxt == stop:
            break
        nxt = R.feed(nxt)
    return em, np.stack(R.residuals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["corpus", "battery"], default="corpus")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--mutant", choices=sorted(MUTANTS), default=None)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC, battery as BA
    from c4_min.minparam_frames import mixed as M
    from c4_min.minparam_frames.batch_u_check import get
    spec, net64 = get("mixed", "doom")
    plan = M.cell_plan(spec)
    if a.mutant:
        roles = MUTANTS[a.mutant]
        hit = [n for L in spec.sub[1::2] for u in L if u.role in roles for n in [u.name]]
        assert hit, a.mutant
        for n in hit:
            plan[n] = "fp32"
    netp = spec.compile(plan=plan)
    si, sn = map(int, a.shard.split("/"))
    if a.what == "corpus":
        cases = [(str(pid), code) for k, (pid, desc, exp, code, reasons)
                 in enumerate(VC.programs("88")) if k % sn == si and not reasons]
    else:
        cases = []
        for op in ("MUL", "DIV", "MOD", "SHL", "SHR", "ADD", "SUB"):
            for x, y in ((0xFFFFFFFF, 0xFFFFFFFF), (0x12345678, 0x9ABCDEF1), (0xFFFF, 0xFFFF),
                         (0x80000000, 3), (0x7FFFFFFF, 0xFFFFFFFE), (123456789, 1000)):
                cases.append((f"{op}({x:#x},{y:#x})", BA.binprog(op, x, y)))
        cases = [c for i, c in enumerate(cases) if i % sn == si]
    if a.max:
        cases = cases[:a.max]
    rep = dict(what=a.what, shard=a.shard, mutant=a.mutant, fingerprint=spec.fingerprint()[:16],
               fp32_cells=sum(v == "fp32" for v in plan.values()), rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("what", "shard", "mutant", "fingerprint")):
            rep["rows"] = prev["rows"]
    t0 = time.time()
    for name, code in cases:
        if name in rep["rows"]:
            continue
        ref, want = RR.reference_tokens(code)
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
        emp, resp = run_one(netp, prompt, len(want) + 35, C.L_HALT)
        em6, res6 = run_one(net64, prompt, len(want) + 35, C.L_HALT)
        n = min(len(resp), len(res6))
        diff = np.nonzero(np.any(resp[:n] != res6[:n], axis=1))[0]
        row = dict(tokens=len(emp), plan_exact=emp == want, fp64_exact=em6 == want,
                   residuals_equal=bool(resp.shape == res6.shape and len(diff) == 0),
                   rows_differing=int(len(diff)) + abs(len(resp) - len(res6)))
        if len(diff):
            r0 = int(diff[0])
            lanes = np.nonzero(resp[r0] != res6[r0])[0]
            inv = {v: k for k, v in spec.lanes.items()}
            row["first_diff"] = dict(row=r0, lanes=[inv[int(l)] for l in lanes[:8]],
                                     plan=[float(resp[r0, l]) for l in lanes[:4]],
                                     fp64=[float(res6[r0, l]) for l in lanes[:4]])
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        _save(rep, a.out)
    rep["seconds"] = round(time.time() - t0, 1)
    _save(rep, a.out)
    rows = list(rep["rows"].values())
    ok = [r["plan_exact"] and r["residuals_equal"] for r in rows]
    toks = sum(r["tokens"] for r in rows)
    line = (f"llmvm-mixed {spec.fingerprint()[:8]} under the dtype plan ({rep['fp32_cells']} FFN cells "
            f"in float32{', MUTANT ' + a.mutant if a.mutant else ''}) {a.what} shard {a.shard}: "
            f"{sum(ok)}/{len(rows)} programs with every token == reference AND every residual row "
            f"bit-identical to the all-fp64 evaluation, {toks} tokens")
    bad = [k for k, r in rep["rows"].items() if not (r["plan_exact"] and r["residuals_equal"])]
    print(("PROOF_RESULT: PROVEN " if not bad else "PROOF_RESULT: REFUTED ") + line +
          (f"; failing {bad[:5]}" if bad else ""))
    return 0 if not bad else 1


def _save(rep, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
