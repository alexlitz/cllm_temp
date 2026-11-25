#!/usr/bin/env python3
r"""rung2_data.py — 35-byte-token frame sequences for training a stock
Qwen2.5-0.5B-shaped model from random weights.  *[draft — AI-written, pending review]*

Sequences are   prompt(code) ++ frames(reference trace) ++ [HALT],
serialised with the v2 model's own builder module (``build_prompt``) and the
corpus-88 validator's reference + ``frame_tokens`` (the tokens the v2 teacher
emits; the gates check teacher == these tokens on every position).  Loss is taken
on the emitted (frame) positions only.

Splits (disjoint by construction):
  train      random straight-line / branching programs + random-operand ALU
             programs (fresh operands every draw)
  eval88     the corpus-88 sample (compiled C), never trained on
  evalops    a held-out operand battery (other RNG stream): one ALU op on
             uniform 32-bit operands, every op
  evallong   long programs (loops via BNZ, 60-200 steps)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

V2 = Path(os.environ.get("C4_V2_WT", "/home/alexlitz/Documents/misc/c4_release/.claude/"
                                       "worktrees/rebuild-05b-v2/c4_release"))
sys.path.insert(0, str(V2))
os.environ.setdefault("PYTHONHASHSEED", "0")

from c4_min import fast_qwen05b as FQ  # noqa: E402

A, V = FQ.load_A()
isa = A.isa
ALU = ["ADD", "SUB", "MUL", "DIV", "MOD", "OR", "XOR", "AND", "EQ", "NE", "LT", "GT",
       "LE", "GE", "SHL", "SHR"]
SP_INIT = A.SP_INIT


def u32(rng):
    k = rng.integers(0, 4)
    return int([rng.integers(0, 1 << 32), rng.integers(0, 256), rng.integers(0, 1 << 16),
                (1 << 32) - rng.integers(1, 256)][k])


def seq_for(code, max_steps=400):
    prompt, expected, ref = FQ.draft(A, V, code, max_steps)
    if ref["status"] != "halted":
        return None
    return dict(prompt=list(map(int, prompt)), target=list(map(int, expected)),
                steps=len(ref["trace"]))


def alu_prog(rng, op=None):
    op = op or ALU[rng.integers(len(ALU))]
    a, b = u32(rng), u32(rng)
    if op in ("SHL", "SHR"):
        b = int(rng.integers(0, 40))
    return isa.assemble([("IMM", a), ("PSH", 0), ("IMM", b), (op, 0), ("HALT", 0)])


def straight_prog(rng):
    ins = [("IMM", u32(rng))]
    for _ in range(rng.integers(1, 8)):
        k = rng.integers(0, 6)
        if k <= 2:
            op = ALU[rng.integers(len(ALU))]
            b = u32(rng) if op not in ("SHL", "SHR") else int(rng.integers(0, 40))
            ins += [("PSH", 0), ("IMM", b), (op, 0)]
        elif k == 3:                         # store + load through memory
            addr = 0x10000 + 4 * int(rng.integers(0, 64))
            ins += [("PSH", 0), ("IMM", addr), ("PSH", 0), ("IMM", u32(rng)), ("SI", 0),
                    ("IMM", addr), ("LI", 0)]
            ins = ins[:-7] + [("IMM", addr), ("PSH", 0), ("IMM", u32(rng)), ("SI", 0),
                              ("IMM", addr), ("LI", 0)]
        elif k == 4:
            ins += [("ENT", int(rng.integers(0, 4))), ("LEA", int(rng.integers(-4, 4)) & 0xFFFFFFFF),
                    ("ADJ", int(rng.integers(0, 4)))]
        else:
            ins += [("NOP", 0)]
    ins.append(("HALT", 0))
    return isa.assemble(ins)


def loop_prog(rng, n):
    # i = n; do { i = i - 1 } while (i)   (stack-free, BNZ back edge)
    step = int(rng.integers(1, 4))
    return isa.assemble([("IMM", n * step), ("PSH", 0), ("IMM", step), ("SUB", 0),
                         ("BNZ", 1), ("HALT", 0)])


def build(n_train=4000, seed=0, out=None):
    rng = np.random.default_rng(seed)
    data = {"train": [], "eval88": [], "evalops": [], "evallong": []}
    while len(data["train"]) < n_train:
        code = alu_prog(rng) if rng.random() < 0.5 else straight_prog(rng)
        s = seq_for(code)
        if s:
            data["train"].append(s)
    for e in FQ.entries_for(V, "corpus88", A):
        s = seq_for(e["code"], 4000)
        if s and len(s["prompt"]) + len(s["target"]) <= 4096:
            s["id"] = e["id"]
            data["eval88"].append(s)
    r2 = np.random.default_rng(10_000 + seed)
    for op in ALU:
        for _ in range(8):
            s = seq_for(alu_prog(r2, op))
            if s:
                s["id"] = op
                data["evalops"].append(s)
    for n in (20, 40, 60):
        s = seq_for(loop_prog(r2, n), 2000)
        if s:
            data["evallong"].append(s)
    if out:
        json.dump(data, open(out, "w"))
    return data


if __name__ == "__main__":
    import time
    t = time.time()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "rung2_data.json")
    d = build(out=out)
    print({k: (len(v), sum(len(x["target"]) for x in v),
               max((len(x["prompt"]) + len(x["target"]) for x in v), default=0)) for k, v in d.items()},
          f"{time.time()-t:.0f}s")
