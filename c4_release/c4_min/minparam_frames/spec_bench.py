"""Plain vs chunked-verify speed on the framed machines (CPU, 1 thread, B = 1).  *[draft — AI-written, pending review]*

Plain = core.Runner(fast), one forward per token (prefill and decode timed separately).
Speculative = batch.speculate with the honest reference draft, timed end to end (prefill
included); median of --repeats runs after one warm-up (the shared machine is noisy).  Both streams are checked equal to the reference.

    python -m c4_min.minparam_frames.spec_bench --kind fp64 [--io neural] --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.spec_bench", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "c4_release"))
sys.path.insert(0, str(ROOT / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "c4_release/tests"))

PIDS = [501, 900, 575]       # corpus88: loop_mul_1 (203 steps), gcd_0 (149), func_add_0 (17)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--io", default=None)
    ap.add_argument("--chunks", type=int, nargs="+", default=[35 * 32])
    ap.add_argument("--extra", type=int, nargs="*", default=[], help="1096 corpus ids (100000+idx)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import run as R, validate_corpus as VC, spec_run as S
    if a.io:
        from c4_min.minparam_frames import io_gate as IG
        net = IG.get_io_net(a.kind, a.io)
    else:
        net = R.get_net(a.kind)
    progs = [p for p in VC.programs("88") if p[0] in PIDS]
    if a.extra:
        progs += [p for p in VC.programs("1096") if p[0] in a.extra]
    rows = []
    for pid, desc, exp, code, reasons in progs:
        ref, want = R.reference_tokens(code)
        g = R.generate(code, net=net, mode="fast", max_tokens=len(want) + 35)
        assert g["emitted"] == want
        row = dict(id=pid, desc=desc, steps=ref["steps"], tokens=len(want), prompt_tokens=g["prompt_tokens"],
                   plain_prefill_s=g["prefill_s"], plain_decode_s=g["decode_s"],
                   plain_tokens_per_s=len(want) / g["decode_s"], spec={})
        for ch in a.chunks:
            S.generate(code, net=net, drafter=S.TokenDrafter(want), chunk=ch)      # warm
            times = []
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                gs = S.generate(code, net=net, drafter=S.TokenDrafter(want), chunk=ch)
                times.append(time.perf_counter() - t0)
                assert gs["emitted"] == want
            dt = sorted(times)[len(times) // 2]                                    # median
            row["spec"][str(ch)] = dict(seconds_incl_prefill=dt, all_seconds=times, tokens_per_s=len(want) / dt,
                                        rounds=gs["stats"]["rounds"],
                                        speedup_vs_plain_decode=g["decode_s"] / dt,
                                        speedup_vs_plain_total=(g["decode_s"] + g["prefill_s"]) / dt)
        rows.append(row)
        print(json.dumps(row), flush=True)
    tot = sum(r["tokens"] for r in rows)
    out = dict(kind=a.kind, io=a.io, fingerprint=net[0].fingerprint(), threads=1, loadavg=os.getloadavg(),
               plain_tokens_per_s=tot / sum(r["plain_decode_s"] for r in rows),
               spec_tokens_per_s={str(ch): tot / sum(r["spec"][str(ch)]["seconds_incl_prefill"] for r in rows)
                                  for ch in a.chunks}, rows=rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    raise SystemExit(main())
