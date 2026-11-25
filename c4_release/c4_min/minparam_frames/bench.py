"""Plain speed of the frame path: one forward per token, CPU, 1 thread, B=1.

    python -m c4_min.minparam_frames.bench --kind fp64 --mode fast --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PIDS = [501, 900, 575]       # corpus88: loop_mul_1 (203 steps), gcd_0 (149), func_add_0 (17)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--mode", default="fast")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from c4_min.minparam_frames import run as R, validate_corpus as VC
    t0 = time.time()
    net = R.get_net(args.kind)
    build_s = time.time() - t0
    rows = []
    for pid, desc, exp, code, reasons in VC.programs("88"):
        if pid not in PIDS:
            continue
        ref, want = R.reference_tokens(code)
        g = R.generate(code, args.kind, args.mode, max_tokens=len(want) + 35, net=net)
        assert g["emitted"] == want
        n = len(g["emitted"])
        rows.append(dict(id=pid, desc=desc, steps=ref["steps"], tokens=n,
                         prompt_tokens=g["prompt_tokens"], decode_s=g["decode_s"],
                         ms_per_token=1000 * g["decode_s"] / n,
                         steps_per_s=ref["steps"] / g["decode_s"],
                         tokens_per_s=n / g["decode_s"]))
        print(rows[-1], flush=True)
    tot_tok = sum(r["tokens"] for r in rows)
    tot_s = sum(r["decode_s"] for r in rows)
    tot_steps = sum(r["steps"] for r in rows)
    out = dict(kind=args.kind, mode=args.mode, build_s=build_s, rows=rows,
               ms_per_token=1000 * tot_s / tot_tok, tokens_per_s=tot_tok / tot_s,
               steps_per_s=tot_steps / tot_s, loadavg=os.getloadavg(),
               fingerprint=net[0].fingerprint(), threads=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    raise SystemExit(main())
