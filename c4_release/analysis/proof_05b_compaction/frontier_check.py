#!/usr/bin/env python3
"""Do compacted contexts keep every memory read inside the MEM-CAM frontiers proven
by the 0.5B memory-read proof (docs/PROOF_05B_MEMORY_READ_PATH.md, branch
proof/05b-memory-read-path)?

  (a) the winning key's age  < 11,958 tokens (real) / 11,392 (robust)
  (b) latest-wins is proven only when the two newest keys for the byte are
      >= 700 (real) / 1,400 (robust) tokens apart
  (c) an unwritten byte reads zero only while the nearest zero sink is
      < 1,231 (real) / 1,181 (robust) tokens back

The real driver (run_longrun + select_frames) is run with absmachine as the model
(check_programs.AbsLLM).  Every byte read absmachine performs is instrumented on the
context the model actually sees, and the same program is also run uncompacted.
Positions: context frame j (j >= 1) starts at len(prompt) + 35 (j-1); real key byte k
at row 30+k, early key at row 6+k, zero sink at row 33 of a non-store frame, BOS at 0;
the query is placed at the start of the frame being generated (ages are lower bounds
by <= 34 tokens, gaps and sink distances are exact up to the query row).

This is a measurement tool (prints INCONCLUSIVE): it exhibits program shapes.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from c4_min import isa                                     # noqa: E402
import absmachine as AM                                    # noqa: E402
import check_programs as CP                                # noqa: E402

I = isa.Instr
FRONT = dict(age_real=11958, dup_real=700, dup_robust=1400, sink_real=1231, sink_robust=1181)


DUPGAP = ([I(isa.IMM, 0x200), I(isa.PSH), I(isa.IMM, 0x11223344), I(isa.SI)]
          + [I(isa.NOP)] * 20
          + [I(isa.IMM, 0x200), I(isa.PSH), I(isa.IMM, 0xAB), I(isa.SC)]
          + [I(isa.NOP)] * 3 + [I(isa.IMM, 0x200), I(isa.LC), I(isa.HALT)])


def programs():
    nop = [I(isa.NOP)]
    return {
        # (b): word store, >= 700 tokens later a byte overwrite of its low byte, then a
        # long gap (compaction drops the frames between them), then load that byte.
        "dup_gap_shrinks": [I(isa.IMM, 0x200), I(isa.PSH), I(isa.IMM, 0x11223344), I(isa.SI)]
        + nop * 25
        + [I(isa.IMM, 0x200), I(isa.PSH), I(isa.IMM, 0xAB), I(isa.SC)]
        + nop * 280
        + [I(isa.IMM, 0x200), I(isa.LC), I(isa.HALT)],
        # same shape, short enough for a real-weights CPU run with compaction forced
        # every 3 frames (the shape real_model_runs.py case "dupgap" runs)
        "dup_gap_short": DUPGAP,
        # (c) base-model shape from the memory-read proof: 35 consecutive stores, then a
        # load of a never-written byte (no sink within 1,231 tokens, compacted or not)
        "sink_far": [I(isa.IMM, 0x500 - 1)] + [I(isa.PSH)] * 35 + [I(isa.LC), I(isa.HALT)],
        # (c) under compaction: long NOP stretch (sinks everywhere), then the same tail
        "sink_after_compaction": [I(isa.IMM, 0x500 - 1)] + nop * 270 + [I(isa.PSH)] * 10
        + [I(isa.LC), I(isa.HALT)],
    }


class Probe:
    def __init__(self):
        self.ctx = None; self.P = 0
        self.max_age = 0; self.min_dup = None; self.max_sink = 0; self.reads = 0
        self.worst = {}

    def note(self, code, ctx, addr):
        P = self.P
        q = P + 35 * (len(ctx) - 1)                       # start of the generated frame
        keys, sinks = [], [0]                             # BOS at position 0
        for k in range(1, len(ctx)):
            f = ctx[k]; base = P + 35 * (k - 1)
            op = AM.eff_op(code, ctx, k)
            if op in AM.STORE_OPS:
                w = 1 if op == isa.SC else 4
                for j in range(w):
                    if (f.maddr + j) & AM.M32 == addr:
                        keys.append(base + 30 + j)
                    if op in (isa.SI, isa.SC) and (ctx[k - 1].stk + j) & AM.M32 == addr:
                        keys.append(base + 6 + j)
            else:
                sinks.append(base + 33)
        self.reads += 1
        if keys:
            keys.sort()
            age = q - keys[-1]
            if age > self.max_age:
                self.max_age = age; self.worst["age"] = (addr, age, len(ctx))
            # duplicates from DIFFERENT frames (the early+real keys of one SI/SC frame
            # carry the same byte and are 24 tokens apart by construction)
            fr = sorted({(p - P) // 35 for p in keys})
            if len(fr) >= 2:
                gap = 35 * (fr[-1] - fr[-2])
                if self.min_dup is None or gap < self.min_dup:
                    self.min_dup = gap; self.worst["dup"] = (addr, gap, len(ctx))
        else:
            d = q - max(sinks)
            if d > self.max_sink:
                self.max_sink = d; self.worst["sink"] = (addr, d, len(ctx))


PROBE = None
_orig_step, _orig_read = AM.step, AM.read_byte


def _step(code, ctx):
    if PROBE is not None:
        PROBE.ctx = ctx
    return _orig_step(code, ctx)


def _read(code, ctx, addr, early=None):
    if PROBE is not None and ctx is PROBE.ctx and not (early and (addr & AM.M32) in early):
        PROBE.note(code, ctx, addr & AM.M32)
    return _orig_read(code, ctx, addr, early)


AM.step, AM.read_byte = _step, _read


def measure(code, compact_tokens, compact_every=None):
    global PROBE
    PROBE = Probe()
    PROBE.P = len(CP.A.build_prompt(code))
    e = CP.expected(code, 100000)
    assert e is not None
    exp, steps = e
    m = CP.AbsLLM(code)
    r = CP.LR.run_longrun(CP.A, m, code, max_frames=steps + 4, compact_every=compact_every,
                          compact_tokens=compact_tokens)
    p = PROBE; PROBE = None
    return dict(exact=r.emitted == exp, termination=r.termination, compactions=r.compactions,
                max_context=r.max_context, reads=p.reads, max_key_age=p.max_age,
                min_duplicate_gap=p.min_dup, max_unwritten_sink_distance=p.max_sink, worst=p.worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results" / "frontier_check.json")
    a = ap.parse_args()
    out = {}
    for name, body in programs().items():
        code = body
        full = measure(code, 10**9)
        comp = measure(code, 9000, 3 if name == "dup_gap_short" else None)
        out[name] = dict(full_history=full, compacted=comp)
        print(name, "\n  full     ", json.dumps(full), "\n  compacted", json.dumps(comp), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(frontiers=FRONT, programs=out), indent=1) + "\n")
    print("PROOF_RESULT: INCONCLUSIVE measurement of frontier distances on example shapes (not a proof)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
