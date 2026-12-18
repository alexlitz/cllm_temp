"""Gate: EvictBatchRunner (batched, chunked verify, deferred eviction, shared memory-head caches)
== core.Runner(mode="fast", evict=True) one token at a time, bit for bit.  *[draft — AI-written,
pending review]*

For each corpus88 program: the per-token runner decodes greedily (every emitted token must equal
the reference stream); then EvictBatchRunner decodes the same program by chunked verify with a
draft (honest / every-97th-flipped / empty), rolling back rejected rows.  Pass = identical
emitted tokens AND every residual lane of every row identical (np.array_equal).

Builds: "base" = build(unbounded=True) (no I/O); "doom" = the Doom variant
build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True) on 9-token
program entries (reference with signed DIV/MOD).

    python -m c4_min.minparam_frames.batch_u_check --kind fp64 --variant doom --shard 0/4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.batch_u_check",
                               *sys.argv[1:]], {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402


def get(kind, variant):
    from c4_min.minparam_frames import fp64, fp32
    if kind in ("mixed", "mixed-plan"):  # llmvm-mixed (docs/LLMVM_MIXED.md)
        from c4_min.minparam_frames import mixed as M
    elif kind in ("fp64", "fp32"):
        M = fp64 if kind == "fp64" else fp32
    else:
        raise KeyError(kind)
    if variant in ("doom", "doom-moe"):
        spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
        if variant == "doom-moe":           # MoE organisation, routed evaluation (moe.py)
            from c4_min.minparam_frames.moe import moe_spec
            spec = moe_spec(spec)
    else:
        spec = M.build(unbounded=True, signed_divmod=False)
    if kind == "mixed-plan":            # the mixed build evaluated under its dtype plan (fp32 cells in float32)
        assert variant != "doom-moe"
        return spec, M.compile_plan(spec)
    return spec, spec.compile()


def spec_decode(net, prompt, draft, n_max, chunk=35 * 8, stop=None):
    from c4_min.minparam_frames.batch_u import EvictBatchRunner
    R = EvictBatchRunner(net, record=True)
    R.feed_many(prompt[:-1]); R.commit()
    last = prompt[-1]
    em = []
    cur = chunk
    emittable = set(int(t) for t in net.out_ids)
    while len(em) < n_max:
        base = R.n
        d = list(draft[len(em):len(em) + cur - 1])
        for i, t in enumerate(d):
            if t in stop or t not in emittable:
                d = d[:i]
                break
        preds = R.feed_many([last] + d).tolist()
        j = 0
        while j < len(d) and preds[j] == d[j]:
            j += 1
        new = d[:j] + [preds[j]]
        R.truncate(base + j + 1); R.commit()
        cur = min(2 * cur, chunk) if j == len(d) else max(2, min(cur, 2 * j + 2) // 2)
        em += new
        last = new[-1]
        if last in stop:
            break
    return em, np.stack(R.residuals), R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fp64", "fp32", "mixed", "mixed-plan"), default="fp64")
    ap.add_argument("--variant", choices=("base", "doom", "doom-moe"), default="doom")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--drafts", default="honest,flip97,empty")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-programs", type=int, default=0)
    a = ap.parse_args()
    if a.variant in ("doom", "doom-moe"):
        os.environ["LLMVM_SIGNED_DIVMOD"] = "1"
    from c4_min.minparam_frames import codec as C, validate_corpus as VC
    from c4_min.minparam_frames.core import Runner
    from c4_min.minparam_frames import run as RR
    si, sn = map(int, a.shard.split("/"))
    spec, net = get(a.kind, a.variant)
    fetch24 = a.variant in ("doom", "doom-moe")
    rows = []
    progs = [p for k, p in enumerate(VC.programs("88")) if k % sn == si]
    if a.max_programs:
        progs = progs[:a.max_programs]
    for pid, desc, exp, code, reasons in progs:
        t0 = time.time()
        ref, want = RR.reference_tokens(code)
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=fetch24)]
        run = Runner(net, mode="fast", step_lane="ROLE_END_0", record=True, evict=True)
        nxt = None
        for t in prompt:
            nxt = run.feed(t)
        em = []
        while len(em) < len(want) + 35:
            em.append(nxt)
            if nxt == C.L_HALT:
                break
            nxt = run.feed(nxt)
        plain_ok = em == want
        resid = np.stack(run.residuals)
        row = dict(id=pid, plain_exact=plain_ok, tokens=len(em))
        stop = {C.L_HALT}
        for dname in a.drafts.split(","):
            draft = dict(honest=want, empty=[],
                         flip97=[(t ^ 1) if (i % 97 == 0 and t < 256) else t
                                 for i, t in enumerate(want)])[dname]
            em2, res2, R = spec_decode(net, prompt, draft, len(want) + 35, stop=stop)
            # rows fed by the batched runner: prompt + emitted[:-1]; the per-token runner fed
            # the same rows
            row[dname] = dict(tokens_equal=em2 == em,
                              residuals_equal=bool(res2.shape == resid.shape and
                                                   np.array_equal(res2, resid)),
                              dominated=R.n_dom)
        row["s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    ok = all(r["plain_exact"] and all(r[d]["tokens_equal"] and r[d]["residuals_equal"]
                                      for d in a.drafts.split(",")) for r in rows)
    out = dict(kind=a.kind, variant=a.variant, shard=a.shard, fingerprint=spec.fingerprint()[:16],
               ok=ok, rows=rows)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} EvictBatchRunner == core.Runner(fast, "
          f"evict) bit-identical residuals + tokens == reference, {a.kind} {a.variant} shard "
          f"{a.shard}: {sum(1 for r in rows if r['plain_exact'])}/{len(rows)} programs exact; drafts "
          f"{a.drafts}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
