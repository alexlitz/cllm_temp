"""horizons_io.py -- input-row horizons of the I/O frame builds (docs/HORIZONS.md).
*[draft -- AI-written, pending review]*

The io_gate cases (0.5B I/O host loop io05b_run.run_io, every token vs the 0.5B I/O reference,
stdout vs reference) with the frame engine's row index changed:
  --start S       the first prompt row is row S (late start);
  --gap G         G extra rows between the input section and SEED: every input row (stdin bytes,
                  argv, tool results after a re-prefill) and every code row is then >= G rows
                  older than any execution row ("input row read after G rows");
  --wrap-into k   start at the multiple of 2^22 that puts the positional wrap k rows into the
                  input section (S = 2^22*m - (rows before the input section) - ... + k).

    python -m c4_min.minparam_frames.horizons_io --kind fp64 --mode neural --set asm --gap 2**40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.horizons_io", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from c4_min import io05b_run as R  # noqa: E402
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames import io_gate as IG  # noqa: E402
from c4_min.minparam_frames.core import Runner  # noqa: E402

M22 = 2 ** 22


class Engine(IG.FrameEngine):
    def __init__(self, *a, start=0, gap=0, wrap_into=None, **k):
        super().__init__(*a, **k)
        self.start, self.gap, self.wrap_into = start, gap, wrap_into
        self.starts = []

    def generate(self, ctx, n_check, limit):
        if self.doom:
            ctx = IG.to_fetch24(ctx)
        seed_at = ctx.index(C.T(C.L_SEED))
        start = self.start
        if self.wrap_into is not None:
            # rows before the input section: BOS + program entries
            E = 9 if self.doom else 8
            i = 1
            while i < len(ctx) and ctx[i] == C.T(C.L_MIN):
                i += E
            start = M22 * 1024 - i - self.wrap_into
        self.starts.append(start)
        run = Runner(self.net, mode=self.eval_mode, step_lane="ROLE_END_0", evict=self.evict,
                     start_pos=start)
        bad = None
        first = len(ctx) - n_check
        nxt = None
        for p, t in enumerate(ctx):
            if p == seed_at and self.gap:
                run.start += self.gap
            nxt = C.VBASE + run.feed(t - C.VBASE)
            if first - 1 <= p < len(ctx) - 1 and bad is None and nxt != ctx[p + 1]:
                bad = p + 1
        out = [nxt]
        while len(out) < limit and nxt not in IG.STOP:
            nxt = C.VBASE + run.feed(nxt - C.VBASE)
            out.append(nxt)
        self.forwards += run.n
        return out, bad


def main():
    from c4_min import io05b_gate as G
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed"])
    ap.add_argument("--mode", default="neural")
    ap.add_argument("--set", nargs="+", default=["asm"])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--bounded", action="store_true")
    ap.add_argument("--doom", action="store_true")
    ap.add_argument("--no-evict", action="store_true")
    ap.add_argument("--start", type=lambda s: int(eval(s)), default=0)
    ap.add_argument("--gap", type=lambda s: int(eval(s)), default=0)
    ap.add_argument("--wrap-into", type=int, default=None)
    ap.add_argument("--in-wrap", action="store_true",
                    help="the opt-in input-row index wrap (non-Doom unbounded I/O builds)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    eng = Engine(a.kind, a.mode, "fast", not a.bounded, not a.no_evict, doom=a.doom,
                 start=a.start, gap=a.gap, wrap_into=a.wrap_into, in_wrap=a.in_wrap)
    rows = []
    for c in G.cases(a.mode, a.set):
        if a.names and c["name"] not in a.names:
            continue
        mk = (lambda: R.ToolRunner(files=c["runner"][0], stdin=c["runner"][1])) if c["runner"] else (lambda: None)
        ref_runner = mk()
        ref = R.reference(c["code"], a.mode, c["input"], stdin_blocks=c["blocks"], tool_runner=ref_runner)
        run_runner = mk()
        eng.starts = []
        try:
            run = R.run_io(eng, c["code"], a.mode, c["input"], stdin_blocks=c["blocks"], tool_runner=run_runner,
                           max_tokens=len(ref["tokens"]) + 70, compact_tokens=10 ** 9, window=10 ** 9)
            exp, got = ref["tokens"], run["emitted"]
            bad = next((i for i, (x, y) in enumerate(zip(got, exp)) if x != y), None)
            if bad is None and len(got) != len(exp):
                bad = min(len(got), len(exp))
            ref_out = bytes(ref["stdout"]) if a.mode == "neural" else bytes(ref_runner.stdout)
            run_out = run["stdout"] if a.mode == "neural" else bytes(run_runner.stdout)
            row = dict(name=c["name"], input_rows=len(run["input_tokens"]), tokens=len(exp), exact=bad is None,
                       first_bad=bad, stdout_equal=run_out == ref_out, prefills=run["prefills"],
                       starts=sorted(set(eng.starts))[:3])
        except Exception as e:  # noqa
            row = dict(name=c["name"], exact=False, error=repr(e)[:300], starts=sorted(set(eng.starts))[:3])
        row["pass"] = bool(row.get("exact") and row.get("stdout_equal"))
        rows.append(row)
        print(json.dumps(row), flush=True)
    rep = dict(kind=a.kind, mode=a.mode, sets=a.set, bounded=a.bounded, doom=a.doom, in_wrap=a.in_wrap,
               evict=not a.no_evict,
               start=a.start, gap=a.gap, wrap_into=a.wrap_into, fingerprint=eng.spec.fingerprint()[:8],
               passed=sum(r["pass"] for r in rows), programs=len(rows), rows=rows)
    print("SUMMARY", json.dumps({k: v for k, v in rep.items() if k != "rows"}))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1))
    ok = bool(rows) and rep["passed"] == len(rows)
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} horizons_io {a.kind} {a.mode} {'/'.join(a.set)} "
          f"build {rep['fingerprint']} start={a.start} gap={a.gap} wrap_into={a.wrap_into}: "
          f"{rep['passed']}/{len(rows)} programs, every token == 0.5B I/O reference, stdout == reference"
          + ("" if ok else f"; failing {[r['name'] for r in rows if not r['pass']]}"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
