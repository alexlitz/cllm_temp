#!/usr/bin/env python3
"""Gates for frame-selection compaction (docs/AUTONOMOUS_VM_LONGRUN.md).

  corpus : the 88-program sample with compaction forced every N frames
  source : one C program (e.g. a long loop) with token-limit compaction
Every emitted token is compared, after generation, against the reference trace
serialised frame by frame (PC, AX, SP, BP, STK, MEM marker/address/value, END)
plus the final HALT -- the same comparison as validate_autonomous_corpus88.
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
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from c4_min import validate_autonomous_corpus88 as V   # noqa: E402
from c4_min import autonomous_longrun as LR            # noqa: E402

LONG_SOURCES = {
    # ~25 steps per iteration; locals live on the stack, so every iteration
    # overwrites the same few words (bounded live memory, unbounded history).
    "loop_sum": "int main() {{ int s; int i; s = 0; i = 1; while (i < {n}) {{ s = s + i; i = i + 1; }} return s; }}",
    # two extra variables rewritten each iteration + a multiply and a modulo
    "loop_mix": ("int main() {{ int s; int i; int a; int b; s = 0; i = 1; a = 3; b = 7; "
                 "while (i < {n}) {{ a = a * 5 + i; b = b + a % 11; s = s + b; i = i + 1; }} return s; }}"),
}


def expected_tokens(A, trace, halted):
    out = [t for state in trace for t in V.frame_tokens(A, state)]
    return out + ([A.T_HALT] if halted else [])


def run_case(A, model, code, ref, args, compact_every, compact_tokens):
    budget = ref["steps"] + 8
    run = LR.run_longrun(A, model, code, max_frames=budget, compact_tokens=compact_tokens,
                         compact_every=compact_every, max_seconds=args.max_seconds,
                         log=(lambda m: print("   ", m, flush=True)) if args.verbose else None)
    expected = expected_tokens(A, ref["trace"], ref["status"] == "halted")
    cmp = V.compare_tokens(run.emitted, expected)
    verdict = ("pass" if run.termination == "halt" and cmp["exact"] else
               "timeout" if run.termination in ("wall_timeout", "frame_budget") and
               cmp["first_bad"] is not None and cmp["first_bad"]["index"] >= len(run.emitted) else
               run.termination if run.termination == "live_set_too_large" else "token_mismatch")
    return dict(verdict=verdict, termination=run.termination, frames=run.frames,
                reference_steps=ref["steps"], emitted_tokens=len(run.emitted),
                expected_tokens=len(expected), first_bad=cmp["first_bad"],
                compactions=run.compactions, forwards=run.forwards,
                prefill_tokens=run.prefill_tokens, max_context_tokens=run.max_context,
                max_kept_frames=run.max_kept_frames, wall_seconds=round(run.wall_seconds, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["corpus", "source"], required=True)
    ap.add_argument("--model-source", type=Path,
                    default=HERE / "autonomous_qwen05b_divmod_endpark.py")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compact-every", type=int)
    ap.add_argument("--compact-tokens", type=int, default=9000)
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--name", default="loop_sum")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--max-seconds", type=float, default=7200)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    A, model_source = V.load_model_source(args.model_source)
    vm = A.build(device=args.device)
    model = vm.model
    report = dict(mode=args.mode, model_source=dict(path=model_source["path"], sha256=model_source["sha256"]),
                  device=args.device, compact_every=args.compact_every,
                  compact_tokens=args.compact_tokens, cases=[])

    def save():
        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        if args.device.startswith("cuda"):
            report["peak_gpu_allocated_mib"] = torch.cuda.max_memory_allocated(args.device) / 2**20
        counts = {}
        for c in report["cases"]:
            counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
        report["summary"] = dict(cases=len(report["cases"]), verdicts=counts,
                                 forwards=sum(c["forwards"] for c in report["cases"]),
                                 emitted_tokens=sum(c["emitted_tokens"] for c in report["cases"]),
                                 compactions=sum(c["compactions"] for c in report["cases"]),
                                 wall_seconds=round(sum(c["wall_seconds"] for c in report["cases"]), 1))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + "\n")

    if args.mode == "corpus":
        samples = json.loads(V.SAMPLE.read_text())
        k, n = (int(x) for x in args.shard.split("/"))
        samples = [s for i, s in enumerate(samples) if i % n == k]
        if args.only:
            samples = [s for s in samples if s["id"] in set(args.only)]
        for s in samples:
            code, _packaged, _mem, row = V.compile_case(s)
            ref = V.reference(code, args.max_steps, A.SP_INIT)
            assert ref["status"] == "halted" and ref["exit"] == row["expected_exit"], s["id"]
            t0 = time.time()
            res = run_case(A, model, code, ref, args, args.compact_every, args.compact_tokens)
            res.update(id=s["id"], desc=s["desc"], instructions=len(code))
            report["cases"].append(res)
            print(f"id {s['id']:5d} {res['verdict']:14s} steps {ref['steps']:5d} "
                  f"compactions {res['compactions']:4d} kept<= {res['max_kept_frames']:3d} "
                  f"ctx<= {res['max_context_tokens']:5d} {time.time()-t0:6.0f}s  {s['desc'][:40]}", flush=True)
            save()
    else:
        src = LONG_SOURCES[args.name].format(n=args.n)
        sample = dict(id=-1, desc=f"{args.name} n={args.n}", src=src, expected=0)
        code, _packaged, _mem, row = V.compile_case(sample)
        ref = V.reference(code, args.max_steps, A.SP_INIT)
        assert ref["status"] == "halted", ref["status"]
        # second, independent reference: the lineage's byte-coherent oracle
        byte_trace = A.ref_steps(code, max_steps=args.max_steps)
        byte_tokens = expected_tokens(A, byte_trace, bool(byte_trace and byte_trace[-1]["halt"]))
        assert byte_tokens == expected_tokens(A, ref["trace"], True), "word and byte references disagree"
        print(f"{args.name} n={args.n}: {len(code)} instructions, {ref['steps']} steps, "
              f"{35*ref['steps']+1} tokens, exit {ref['exit']}", flush=True)
        res = run_case(A, model, code, ref, args, args.compact_every, args.compact_tokens)
        res.update(name=args.name, n=args.n, source=src, instructions=len(code),
                   reference_exit=ref["exit"], prompt_tokens=len(A.build_prompt(code)))
        report["cases"].append(res)
        save()
        print(json.dumps({k: v for k, v in res.items() if k != "source"}, indent=1), flush=True)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
