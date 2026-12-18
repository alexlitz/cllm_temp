"""Long-run gate for the framed machines with the bounded KV cache.

Runs one C program for 10M+ tokens through the plain greedy loop (one forward per token),
compares EVERY emitted token with the reference frame stream as it is produced, and logs
the KV cache size curve next to the number of live (non-zero) memory words of the
reference machine at the same step.

    python -m c4_min.minparam_frames.long_run --kind fp64 --iters 3000 --out x.json
    python -m c4_min.minparam_frames.long_run --kind fp32 --start-pos 12777216 ...

--start-pos r0 starts the row index at r0 (the run's positions are r0 .. r0 + N - 1); the
network sees positions only through r mod 2^22 and integer distances, so this exercises
positions above 2^24 inside one genuine run.  The live-word count is host-side analysis of
the reference stream; it is never fed to the model.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.long_run", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

# Memory churn: a 192-word array at a fixed address (0x20000) is overwritten in a scattered order, every
# 5th iteration also writes a zero (a zero word: evictable), function calls churn the stack,
# MUL/DIV/MOD every iteration; `keep` is written once at the start and read at the very end.
SRC = r"""
int mix(int x, int y) { return (x * 31 + y * 7 + 3) % 1000003; }
int main() {
  int *a;
  int keep; int i; int j; int s; int t;
  a = (int *)131072;
  keep = 777;
  i = 0;
  while (i < 192) { a[i] = i * 3 + 1; i = i + 1; }
  s = 0; j = 0;
  while (j < ITERS) {
    i = (j * 7) % 192;
    t = mix(a[(i + 13) % 192], j);
    a[i] = t;
    if (j % 5 == 0) { a[(i + 1) % 192] = 0; }
    s = (s + t / 3) ^ (j << 2);
    j = j + 1;
  }
  return (s + keep) & 255;
}
"""


def live_words(exp, upto_frames, state):
    """Replay MST frames of the reference stream (host analysis only)."""
    mem, done = state
    from c4_min.minparam_frames import codec as C
    mst = C.T(C.L_MST)
    for f in range(done, upto_frames):
        b = 35 * f
        if exp[b + 25] == mst:
            a = sum(int(exp[b + 26 + j] - C.VBASE) << (8 * j) for j in range(4))
            v = sum(int(exp[b + 30 + j] - C.VBASE) << (8 * j) for j in range(4))
            if v:
                mem[a] = v
            else:
                mem.pop(a, None)
    state[1] = upto_frames
    return len(mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed"])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--start-pos", type=int, default=0)
    ap.add_argument("--no-evict", action="store_true")
    ap.add_argument("--base", action="store_true", help="the pre-unbounded build (negative control)")
    ap.add_argument("--cam-dcap", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=100000)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from c4_min import run_corpus1096 as RC
    from c4_min.minparam_frames import codec as C, run as R
    from c4_min.minparam_frames.core import Runner
    if args.kind == "fp64":
        from c4_min.minparam_frames import fp64 as M
    elif args.kind == "mixed":
        from c4_min.minparam_frames import mixed as M
    else:
        from c4_min.minparam_frames import fp32 as M
    spec = M.build() if args.base else M.build(unbounded=True, cam_dcap=args.cam_dcap)
    comp = spec.compile()
    src = SRC.replace("ITERS", str(args.iters))
    code, mp, dl = RC.compile_case(src)
    assert not RC.classify(code, mp, dl), RC.classify(code, mp, dl)
    t0 = time.time()
    ref, exp = R.reference_tokens(code, max_steps=10 ** 8)
    exp = np.array(exp, dtype=np.int64)
    ref_s = time.time() - t0
    steps, status, exit_code = ref["steps"], ref["status"], ref["exit"]
    del ref
    n_exp = len(exp) if args.max_tokens is None else min(len(exp), args.max_tokens)
    print(f"reference: {steps} steps, {len(exp)} tokens, status {status}, exit {exit_code}, "
          f"{ref_s:.0f}s", flush=True)
    run = Runner(comp, mode="fast", step_lane="ROLE_END_0", evict=not args.no_evict,
                 start_pos=args.start_pos)
    prompt = C.build_prompt(code)
    nxt = None
    for t in prompt:
        nxt = run.feed(t - C.VBASE)
    curve, lw_state = [], [dict(), 0]
    rep = dict(kind=args.kind, fingerprint=spec.fingerprint(), census=spec.census()["unrolled"],
               unbounded=not args.base, evict=not args.no_evict, cam_dcap=args.cam_dcap,
               start_pos=args.start_pos, iters=args.iters, steps=steps, status=status,
               exit=exit_code, expected_tokens=int(len(exp)), prompt_tokens=len(prompt),
               src=src, curve=curve)
    i, bad = 0, None
    t1 = time.time()
    last_write = t1

    def snap():
        cs = run.cache_stats()
        lw = live_words(exp, i // 35, lw_state)
        curve.append(dict(tokens=i, row=run.start + run.n, cache=cs["total"],
                          per_role=cs["per_role"], live_words=lw, dominated=cs["dominated"],
                          zero=cs["zero"], s=round(time.time() - t1, 1),
                          rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))

    while i < n_exp:
        tok = C.VBASE + nxt
        if tok != exp[i]:
            bad = dict(index=i, step=i // 35, offset=i % 35, actual=int(tok), expected=int(exp[i]),
                       row=run.start + run.n)
            break
        i += 1
        if i % args.log_every == 0:
            snap()
            print(json.dumps(curve[-1]), flush=True)
            if time.time() - last_write > 600:
                rep.update(checked_tokens=i, exact=None, first_bad=None, partial=True)
                args.out.write_text(json.dumps(rep, indent=1))
                last_write = time.time()
        if tok == C.T(C.L_HALT) or i >= n_exp:
            break
        nxt = run.feed(nxt)
    snap()
    rep.update(checked_tokens=i, exact=bad is None and i == n_exp, first_bad=bad, partial=False,
               decode_s=time.time() - t1, forwards=run.n, final_row=run.start + run.n,
               ms_per_token=1000 * (time.time() - t1) / max(1, i),
               max_cache=max(c["cache"] for c in curve), max_live_words=max(c["live_words"] for c in curve),
               loadavg=os.getloadavg())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("curve", "src")}), flush=True)
    return 0 if rep["exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
