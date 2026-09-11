"""FULL-32-BIT per-op battery (fits05b-full32-finish).

Seed a 32-bit register frame (STACK0=a, AX=b) and run ONE op step through the
ASSEMBLED sparse full-ISA forward (``_e2e_inline_bake_916.build_sparse("full")``),
decoding the FULL 32-bit AX result.  Compares vs the authoritative 32-bit references:

  ADD/SUB/MUL      : (a op b) mod 2^32
  DIV/MOD          : unsigned floor, b==0 -> 0  (in-forward log-sink is ~2^16-limited;
                     the token pipeline carries the whole 32-bit range — measured
                     separately in _token_pipeline_whole_isa; here DIV/MOD use the
                     divmod token pipeline directly for the full-range gate)
  AND/OR/XOR       : bitwise on the 32-bit words
  SHL              : (a << b) & 2^32,  b>=32 -> 0                     (logical)
  SHR              : ARITHMETIC (c4 signed >>), b>=32 -> all-sign     (arithmetic)
  EQ/NE            : bit equality
  LT/GT/LE/GE      : SIGNED two's-complement 32-bit order

EVERY op must be L-inf=0 over a large random 32-bit battery + the edge grid.

Run:  PYTHONPATH=<c4_release> OMP_NUM_THREADS=4 C4_LOGSINK_DIV=1 C4_FULL32_K=1 \
      python -u -m c4_min._full32_battery
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

os.environ.setdefault("C4_LOGSINK_DIV", "1")

M = 0xFFFFFFFF


# --------------------------------------------------------------------------- refs
def _ref(op: str, a: int, b: int) -> int:
    a &= M
    b &= M
    if op == "ADD":
        return (a + b) & M
    if op == "SUB":
        return (a - b) & M
    if op == "MUL":
        return (a * b) & M
    if op == "DIV":
        return ((a // b) if b else 0) & M
    if op == "MOD":
        return ((a % b) if b else 0) & M
    if op == "AND":
        return (a & b) & M
    if op == "OR":
        return (a | b) & M
    if op == "XOR":
        return (a ^ b) & M
    if op == "SHL":
        return (a << b) & M if b < 32 else 0
    if op == "SHR":
        # ARITHMETIC (c4 signed >>): sign-extend the popped operand a, then >>.
        sp = a - (1 << 32) if a & 0x80000000 else a
        return (sp >> b) & M if b < 32 else ((sp >> 63) & M)
    # CMP — signed 32-bit order (EQ/NE bit-equal).
    sa = a - (1 << 32) if a & 0x80000000 else a
    sb = b - (1 << 32) if b & 0x80000000 else b
    r = {"EQ": a == b, "NE": a != b, "LT": sa < sb, "GT": sa > sb,
         "LE": sa <= sb, "GE": sa >= sb}[op]
    return 1 if r else 0


# --------------------------------------------------------------------------- cases
_EDGES = [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 255, 256, 0xFFFF, 0x10000,
          0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, M,
          0x01000000, 0x01FFFFFF, 0xDEADBEEF, 0xCAFEBABE, 0x12345678,
          0xFF000000, 0x00FF00FF, 0xAAAAAAAA, 0x55555555]
_POW2 = [1 << k for k in range(32)]
_SHIFT_NS = [0, 1, 2, 4, 7, 8, 15, 16, 24, 31, 32, 33, 63, 64, 255, 256, 0x10000, M]


def _edge_pairs(op: str) -> List[Tuple[int, int]]:
    xs = _EDGES + _POW2
    pairs: List[Tuple[int, int]] = []
    if op in ("SHL", "SHR"):
        # FULL cross product of {edge/pow2 operands} x {edge shift amounts} —
        # exercises every shift count incl >=32, byte-boundary sources, sign bit.
        for x in xs:
            for n in _SHIFT_NS:
                pairs.append((x, n))
    else:
        # curated edge coverage: each edge against a small fixed probe set + the
        # diagonal + a rotation, so every edge is exercised against 0/1/max/sign/
        # byte-boundary without the full O(n^2) blow-up (random covers the interior).
        probes = [0, 1, 2, M, 0x80000000, 0x7FFFFFFF, 0xFFFF, 0x10000, 0x01FFFFFF]
        for a in xs:
            for b in probes:
                pairs.append((a, b))
            pairs.append((a, a))                      # diagonal (EQ/GE equal case)
        for i, a in enumerate(xs):                    # rotated pairing
            pairs.append((a, xs[(i + 7) % len(xs)]))
    return pairs


def _random_pairs(op: str, n: int, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        a = rng.randint(0, M)
        if op in ("SHL", "SHR"):
            b = rng.randint(0, 40) if rng.random() < 0.7 else rng.randint(0, M)
        elif op in ("DIV", "MOD"):
            b = rng.randint(1, M)      # b==0 covered in the edge grid
        else:
            b = rng.randint(0, M)
        pairs.append((a, b))
    return pairs


# --------------------------------------------------------------------------- run
def run(n_random: int = 1000, only_ops=None, edge_only: bool = False):
    import torch  # noqa
    from . import _e2e_inline_bake_916 as E
    from . import _e2e_battery_916 as B
    from . import _token_pipeline_divmod as TPD

    E._rss_watchdog(6000)
    print("=" * 90)
    print("FULL-32-BIT per-op battery (C4_FULL32_K=%s, C4_LOGSINK_DIV=%s, DIVSCRUB=%s)"
          % (os.environ.get("C4_FULL32_K"), os.environ.get("C4_LOGSINK_DIV"),
             os.environ.get("C4_FULL32_DIVSCRUB")))
    print("=" * 90)
    vm, info = E.build_sparse("full")
    print(f"assembled: {info['n_layers']} layers, hidden {info['hidden']}, "
          f"inter {info['intermediate']}, shift_via_mul={vm.shift_via_mul}", flush=True)

    # DIV/MOD full-range go through the divmod token pipeline (the in-forward log-sink
    # is ~2^16-dividend limited; the sliced pipeline is the full-32-bit path).
    Ldiv = TPD.TPLayout(896)
    div_blocks = TPD.build_compact_whole_value_divmod_blocks(Ldiv)

    ALU_OPS = ["ADD", "SUB", "MUL", "AND", "OR", "XOR", "SHL", "SHR",
               "EQ", "NE", "LT", "GT", "LE", "GE"]
    if only_ops:
        ALU_OPS = [o for o in ALU_OPS if o in only_ops]
    nr = 0 if edge_only else n_random
    results = {}
    linf = {}
    for op in ALU_OPS:
        cases = _edge_pairs(op) + _random_pairs(op, nr, seed=0xF00D + hash(op) % 997)
        ok = 0
        worst = 0
        first_fails = []
        for a, b in cases:
            got = B._run_one_op_32bit(vm, op, a, b) & M
            want = _ref(op, a, b) & M
            if got == want:
                ok += 1
            else:
                d = abs(got - want)
                worst = max(worst, d)
                if len(first_fails) < 6:
                    first_fails.append((a, b, got, want))
        results[op] = (ok, len(cases))
        linf[op] = worst
        tag = "L-inf=0" if ok == len(cases) else f"FAIL Linf={worst}"
        print(f"  {op:<4} {ok:>5}/{len(cases):<5} [{tag}]", flush=True)
        for a, b, got, want in first_fails:
            print(f"       a={a:#010x} b={b:#010x} got={got:#010x} want={want:#010x}")

    # DIV / MOD via the divmod token pipeline (full 32-bit).
    dm_ops = ("DIV", "MOD") if (not only_ops or "DIV" in only_ops or "MOD" in only_ops) else ()
    for op in dm_ops:
        cases = _edge_pairs(op) + _random_pairs(op, nr, seed=0xD1F + (0 if op == "DIV" else 1))
        ok = 0
        worst = 0
        first_fails = []
        for a, b in cases:
            q, r, _ = TPD.run_packed_divmod(a & M, b & M, Ldiv, div_blocks, cap=23)
            got = (q if op == "DIV" else r) & M
            want = _ref(op, a, b) & M
            if got == want:
                ok += 1
            else:
                worst = max(worst, abs(got - want))
                if len(first_fails) < 6:
                    first_fails.append((a, b, got, want))
        results[op] = (ok, len(cases))
        linf[op] = worst
        tag = "L-inf=0" if ok == len(cases) else f"FAIL Linf={worst}"
        print(f"  {op:<4} {ok:>5}/{len(cases):<5} [{tag}] (divmod token pipeline)")
        for a, b, got, want in first_fails:
            print(f"       a={a:#010x} b={b:#010x} got={got:#010x} want={want:#010x}")

    print("\n" + "=" * 90)
    allok = all(results[o][0] == results[o][1] for o in results)
    for o in results:
        ok, tot = results[o]
        print(f"  {o:<4}: {ok}/{tot}  L-inf={linf[o]}")
    print(f"\n  ALL TESTED OPS FULL-32-BIT L-inf=0: {allok}")
    print(f"  peak RSS: {E._rss_mb()} MB")
    return allok


if __name__ == "__main__":
    import sys
    _ops = None
    _edge = False
    _nr = 1000
    for arg in sys.argv[1:]:
        if arg == "--edge-only":
            _edge = True
        elif arg.startswith("--ops="):
            _ops = arg.split("=", 1)[1].split(",")
        elif arg.startswith("--n="):
            _nr = int(arg.split("=", 1)[1])
    ok = run(n_random=_nr, only_ops=_ops, edge_only=_edge)
    print(f"\nFULL-32-BIT BATTERY PASS: {ok}")
