#!/usr/bin/env python3
"""BatchRunner (chunked-verify evaluator) on the UNBOUNDED frame builds: every emitted token
== the reference stream, at start rows past the fp32 2^24 limit and past a (test) distance
cap; plus negative controls that must fail.  Prints PROOF_RESULT (TEST).

Cases
  corpus:  88-corpus programs on fp64 / fp32 unbounded builds, start rows 0, 2^24-3000, 2^31+5;
           drafts honest and shift1 (a wrong draft: only costs time, tokens must not change)
  cap:     long_run program (40 iters, 391,861 tokens) on the cam_dcap=2048 test builds
           (reads at distances far past the cap) with (D) pruning: exact
  neg-cap: the same with pruning off: must diverge (two cached writes tie past the cap)
  neg-pos: the BOUNDED fp32 build from row 2^24-3000: must diverge

    python3 analysis/selfhost_levels/batch_unbounded_check.py --out results/batch_unbounded_check.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))


def run_batch(net, code, exp, start, draft="honest", prune_every=1 << 16, chunk=35 * 32):
    from c4_min.minparam_frames import codec as C
    from c4_min.minparam_frames.batch import BatchRunner, ListDrafter, speculate
    br = BatchRunner(net, start_pos=start)
    prompt = [t - C.VBASE for t in C.build_prompt(code)]
    d = [t - C.VBASE for t in exp]
    if draft == "shift1":
        d = d[1:]
    try:
        em, _ = speculate(br, prompt, ListDrafter(d), stop_local=(C.L_HALT,),
                          max_tokens=len(exp) + 35, chunk=chunk, prune_every=prune_every)
    except AssertionError as e:      # the fast evaluator's support-flag assertion: the
        # network left its proven domain (a divergence; as the Nov fp32 L2 run past 2^24)
        return dict(exact=False, first_bad=None, error=str(e)[:120], tokens=None,
                    expected=len(exp), max_rows=br.cache_rows(), pruned=br.pruned)
    em = [t + C.VBASE for t in em]
    bad = next((i for i, (a, b) in enumerate(zip(em, exp)) if a != b), None)
    if bad is None and len(em) != len(exp):
        bad = min(len(em), len(exp))
    return dict(exact=bad is None, first_bad=bad, tokens=len(em), expected=len(exp),
                max_rows=br.cache_rows(), pruned=br.pruned)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-prog", type=int, default=12)
    a = ap.parse_args()
    from c4_min.minparam_frames import run as R, validate_corpus as VC, long_run as LR
    from c4_min import run_corpus1096 as RC
    rows = []

    def rec(**kw):
        rows.append(kw)
        print(json.dumps(kw), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1))

    progs = [p for p in VC.programs("88") if p[3] is not None and not p[4]][:a.n_prog]
    refs = {}
    for pid, desc, expd, code, _ in progs:
        ref, exp = R.reference_tokens(code)
        if ref["status"] == "halted":
            refs[pid] = (code, exp)
    for kind in ("fp64", "fp32"):
        net = R.get_net(kind, unbounded=True)[1]
        for start in (0, (1 << 24) - 3000, (1 << 31) + 5):
            for pid, (code, exp) in refs.items():
                for dk in ("honest", "shift1"):
                    t0 = time.time()
                    r = run_batch(net, code, exp, start, dk)
                    rec(case="corpus", kind=kind, start=start, id=pid, draft=dk, expect="exact",
                        ok=r["exact"], s=round(time.time() - t0, 2), **r)
    src = LR.SRC.replace("ITERS", "40")
    code, mp, dl = RC.compile_case(src)
    ref, exp = R.reference_tokens(code, max_steps=10 ** 8)
    for kind in ("fp64", "fp32"):
        net = R.get_net(kind, unbounded=True, cam_dcap=2048)[1]
        t0 = time.time()
        r = run_batch(net, code, exp, 0, prune_every=512)
        rec(case="cap2048_prune", kind=kind, expect="exact", ok=r["exact"],
            s=round(time.time() - t0, 1), **r)
        t0 = time.time()
        r = run_batch(net, code, exp, 0, prune_every=1 << 40)
        rec(case="neg_cap2048_noprune", kind=kind, expect="diverge", ok=not r["exact"],
            s=round(time.time() - t0, 1), **r)
    net = R.get_net("fp32")[1]
    pid, (code, exp) = next(iter(refs.items()))
    src = LR.SRC.replace("ITERS", "10")
    code, mp, dl = RC.compile_case(src)
    ref, exp = R.reference_tokens(code, max_steps=10 ** 8)
    r = run_batch(net, code, exp, (1 << 24) - 3000)
    rec(case="neg_bounded_fp32_r2^24-3000", kind="fp32", expect="diverge", ok=not r["exact"], **r)
    n_ok = sum(r["ok"] for r in rows)
    print(("PROOF_RESULT: PROVEN " if n_ok == len(rows) else "PROOF_RESULT: REFUTED ") +
          f"BatchRunner on unbounded frame builds: {n_ok}/{len(rows)} cases as expected "
          f"(exact cases every token == reference; negative controls diverge)")
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
