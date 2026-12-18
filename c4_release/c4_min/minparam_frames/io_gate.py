"""I/O gate for the framed fp64 / fp32 machines, run by the 0.5B I/O build's OWN host loop
(c4_min.io05b_run.run_io: input section, re-prefill on TOOL_CALL, tool runner, replay
self-consistency) and compared, token for token, with the same reference stream the 0.5B
I/O build is gated against (io05b_run.reference -> io05b_oracle), plus stdout vs gcc.

    python -m c4_min.minparam_frames.io_gate --kind fp64 --mode neural --set asm print stdin argv
    python -m c4_min.minparam_frames.io_gate --kind fp32 --mode tool --set asm tool argv --queue
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.io_gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from c4_min import autonomous_qwen05b_io as IO  # noqa: E402
from c4_min import io05b_run as R  # noqa: E402
from c4_min.minparam_frames import codec as C  # noqa: E402
from c4_min.minparam_frames.core import Runner  # noqa: E402

STOP = (IO.EP.T_HALT, IO.T_TOOL_CALL)
_NETS = {}


def get_io_net(kind, mode, unbounded=False, doom=False, in_wrap=False):
    key = (kind, mode, unbounded, doom, in_wrap)
    if key not in _NETS:
        if kind == "fp64":
            from c4_min.minparam_frames import fp64 as M
        elif kind in ("mixed", "mixed-plan"):
            from c4_min.minparam_frames import mixed as M
        elif kind == "fp32":
            from c4_min.minparam_frames import fp32 as M
        else:
            raise KeyError(kind)
        if doom:        # the Doom variant (docs/FRAMES_DOOM.md)
            assert mode == "tool"
            spec = M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)
            if doom == "moe":   # MoE organisation, routed evaluation (moe.py)
                from c4_min.minparam_frames.moe import moe_spec
                spec = moe_spec(spec)
        else:
            # in_wrap: opt-in INIDX mod 2^22 for the non-Doom unbounded builds (HORIZONS.md §2.3)
            spec = M.build(io=mode, unbounded=unbounded, in_wrap=True if in_wrap else None)
        if kind == "mixed-plan":    # fp32-designated cells evaluated in float32 (LLMVM_MIXED.md §5.5)
            assert doom != "moe"
            _NETS[key] = (spec, M.compile_plan(spec))
        else:
            _NETS[key] = (spec, spec.compile())
    return _NETS[key]


class FrameEngine:
    """io05b_run engine interface on the framed network: generate(ctx, n_check, limit) prefills
    ctx one token per forward, checks the argmax at the replayed positions, then decodes."""

    def __init__(self, kind, mode, eval_mode="fast", unbounded=False, evict=False, doom=False,
                 in_wrap=False):
        self.spec, self.net = get_io_net(kind, mode, unbounded, doom, in_wrap)
        self.doom = doom
        self.eval_mode = eval_mode
        self.evict = evict
        self.forwards = 0
        self.max_cache = 0

    def generate(self, ctx, n_check, limit):
        if self.doom:
            ctx = to_fetch24(ctx)
        run = Runner(self.net, mode=self.eval_mode, step_lane="ROLE_END_0", evict=self.evict)
        bad = None
        start = len(ctx) - n_check
        nxt = None
        for p, t in enumerate(ctx):
            nxt = C.VBASE + run.feed(t - C.VBASE)
            if start - 1 <= p < len(ctx) - 1 and bad is None and nxt != ctx[p + 1]:
                bad = p + 1
        out = [nxt]
        while len(out) < limit and nxt not in STOP:
            nxt = C.VBASE + run.feed(nxt - C.VBASE)
            out.append(nxt)
        self.forwards += run.n
        if self.eval_mode == "fast":
            self.max_cache = max(self.max_cache, run.cache_stats()["total"])
        return out, bad


def to_fetch24(ctx):
    """the 0.5B prompt (8-token entries [MIN, i0, i1, OP, imm]) -> 9-token fetch24 entries
    [MIN, i0, i1, 0, OP, imm]; everything after the program unchanged."""
    out, i = [ctx[0]], 1
    while i < len(ctx) and ctx[i] == C.T(C.L_MIN):
        out += ctx[i:i + 3] + [C.T(0)] + ctx[i + 3:i + 8]
        i += 8
    return out + list(ctx[i:])


def main():
    from c4_min import io05b_gate as G      # cases() and gcc_run() of the 0.5B gate
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64", choices=["fp64", "fp32", "mixed", "mixed-plan"])
    ap.add_argument("--mode", default="neural", choices=IO.MODES)
    ap.add_argument("--set", nargs="+", default=["asm"])
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--eval", default="fast", choices=["fast", "dense"])
    ap.add_argument("--output", type=Path)
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--unbounded", action="store_true")
    ap.add_argument("--evict", action="store_true")
    ap.add_argument("--doom", action="store_true", help="the Doom variant build (tool mode)")
    ap.add_argument("--moe", action="store_true", help="with --doom: its MoE organisation (routed)")
    ap.add_argument("--in-wrap", action="store_true",
                    help="with --unbounded (non-Doom): the opt-in input-row index wrap mod 2^22")
    a = ap.parse_args()
    if a.doom:
        a.unbounded = True
    eng = FrameEngine(a.kind, a.mode, a.eval, a.unbounded, a.evict,
                      doom=("moe" if a.moe else True) if a.doom else False, in_wrap=a.in_wrap)
    rows = []
    for c in G.cases(a.mode, a.set):
        if a.names and c["name"] not in a.names:
            continue
        mk = (lambda: R.ToolRunner(files=c["runner"][0], stdin=c["runner"][1])) if c["runner"] else (lambda: None)
        ref_runner = mk()
        ref = R.reference(c["code"], a.mode, c["input"], stdin_blocks=c["blocks"], tool_runner=ref_runner)
        run_runner = mk()
        t0 = time.time()
        run = R.run_io(eng, c["code"], a.mode, c["input"], stdin_blocks=c["blocks"], tool_runner=run_runner,
                       max_tokens=len(ref["tokens"]) + 70, compact_tokens=10 ** 9, window=10 ** 9)
        exp, got = ref["tokens"], run["emitted"]
        bad = next((i for i, (x, y) in enumerate(zip(got, exp)) if x != y), None)
        if bad is None and len(got) != len(exp):
            bad = min(len(got), len(exp))
        ref_out = bytes(ref["stdout"]) if a.mode == "neural" else bytes(ref_runner.stdout)
        run_out = run["stdout"] if a.mode == "neural" else bytes(run_runner.stdout)
        row = dict(name=c["name"], set=c["set"], kind=a.kind, mode=a.mode, eval=a.eval,
                   instructions=len(c["code"]), input_rows=len(run["input_tokens"]), steps=ref["steps"],
                   tokens=len(exp), emitted=len(got), exact=bad is None, first_bad=bad,
                   first_bad_detail=None if bad is None else dict(step=bad // 35, offset=bad % 35,
                       got=got[bad] if bad < len(got) else None, want=exp[bad] if bad < len(exp) else None),
                   stream_sha256=hashlib.sha256(json.dumps(got).encode()).hexdigest(),
                   reference_sha256=hashlib.sha256(json.dumps(exp).encode()).hexdigest(),
                   stdout_equals_reference=run_out == ref_out,
                   requests=len(run["events"]), reference_requests=len(ref["appended"]),
                   requests_equal=[e["appended"] for e in run["events"]] == [len(x[1]) for x in ref["appended"]],
                   tool_log_equal=(run_runner.log == ref_runner.log) if run_runner else None,
                   prefills=run["prefills"], termination=run["termination"],
                   replay_inconsistent=run["replay_inconsistent"][:5], seconds=round(time.time() - t0, 1),
                   max_cache_so_far=eng.max_cache)
        if c.get("src"):
            g = G.gcc_run(c["src"], c.get("stdin"), c.get("files"), c.get("argv"))
            row["gcc"] = dict(stdout_equal=g.get("stdout") == ref_out, exit_equal=g.get("exit") == (ref["exit"] & 255),
                              error=g.get("error"))
        row["pass"] = bool(row["exact"] and row["stdout_equals_reference"] and row["requests_equal"]
                           and not row["replay_inconsistent"] and row.get("tool_log_equal") in (None, True)
                           and (not c.get("src") or (row["gcc"]["stdout_equal"] and row["gcc"]["exit_equal"])))
        rows.append(row)
        print(json.dumps(row), flush=True)
    rep = dict(kind=a.kind, mode=a.mode, sets=a.set, eval=a.eval, fingerprint=eng.spec.fingerprint(),
               unbounded=a.unbounded, in_wrap=a.in_wrap, evict=a.evict, max_cache=eng.max_cache,
               programs=len(rows), passed=sum(r["pass"] for r in rows), tokens=sum(r["emitted"] for r in rows),
               forwards=eng.forwards, rows=rows)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(rep, indent=1))
    bad = [r["name"] for r in rows if not r["pass"]]
    line = (f"{a.kind} frames{' Doom variant' if a.doom else ''}{' MoE' if a.moe else ''}{' unbounded' if a.unbounded else ''}{' in_wrap' if a.in_wrap else ''}{' evict' if a.evict else ''}, I/O {a.mode} {'/'.join(a.set)} ({a.eval} evaluator, build "
            f"{rep['fingerprint'][:8]}): {rep['passed']}/{rep['programs']} programs pass, every token "
            f"equal to the 0.5B I/O reference stream, stdout vs reference and gcc; {rep['tokens']} tokens")
    print(("PROOF_RESULT: PROVEN " if rows and not bad else "PROOF_RESULT: REFUTED ") + line
          + (f" failing {bad}" if bad else ""))
    return 0 if rows and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
