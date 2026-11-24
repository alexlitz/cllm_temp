#!/usr/bin/env python3
r"""compose_check.py — the composition theorem, checked mechanically from queue verdicts.

THEOREM (machine X in {fp64, fp32}): for every program (36 machine opcodes; branch
immediates >= 0), every initial state satisfying I_X, the shipped machine's trace
equals the shipped reference's trace under alpha for
   fp32: every number of steps;
   fp64: the first N64 = floor((2^53 - 2^35 - STACK_TOP) / (2^34 + 8)) steps from boot.

COMPOSITION (finite, checked here):
  (1) every per-opcode lemma job minparam-op-X-<OP> is PROVEN (the 36 opcodes are
      exactly 0..39 minus 34..37, recomputed from the shipped isa);
  (2) every unit lemma it cites is PROVEN: minparam-units (U-*), minparam-div64-s0..7
      (DIV64, union of the 8 shards = [1,2^32) checked from the printed ranges);
  (3) step selftest PROVEN (the method rejects seeded defects);
  (4) induction: I_X is preserved by every op (part of (1)); for fp64 the growth
      bound |SP'|,|BP'| <= max(|SP|,|BP|) + 2^34+8 (part of (1)) gives I_fp64 for
      N64 steps from SP = BP = STACK_TOP — the arithmetic is evaluated here.
Lemmas that stay BOUNDED (FETCH, CAM) are reported as assumptions, so the verdict is
PROVEN only "modulo FETCH/CAM"; the summary says so explicitly.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proof_step as PS                                  # noqa: E402

DONE = os.path.expanduser("~/c4_runs/proof_queue/done")


def verdict(jid):
    p = os.path.join(DONE, jid + ".json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    return d.get("verdict"), d


def main():
    p64, p32 = PS.load_packages()
    names = p64["isa"].NAMES
    assert p32["isa"].NAMES == names
    ops = [o for o in range(40) if o not in PS.LIB_INTRINSIC_OPS]
    missing, bad = [], []
    need = [f"minparam-op-{m}-{names.get(o, o)}" for m in ("fp64", "fp32") for o in ops]
    need += ["minparam-units", "minparam-step-selftest"] + [f"minparam-div64-s{i}" for i in range(8)]
    ranges = []
    for jid in need:
        v, d = verdict(jid)
        if v is None:
            missing.append(jid)
        elif v != "PROVEN":
            bad.append(f"{jid}={v}")
        elif jid.startswith("minparam-div64"):
            log = open(d["log"]).read()
            m = re.search(r'"d_range": \[(\d+), (\d+)\]', log)
            ranges.append((int(m.group(1)), int(m.group(2))))
    ranges.sort()
    cover = bool(ranges) and ranges[0][0] == 1 and ranges[-1][1] == 1 << 32 and \
        all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    T = p64["abi"].STACK_TOP
    n64 = (PS.SP_BOUND_64 - T) // PS.SP_GROWTH_64
    res = {"n_required": len(need), "missing": missing, "not_proven": bad,
           "div_shards_cover_[1,2^32)": cover, "fp64_step_horizon": n64}
    print(json.dumps(res, indent=1))
    if bad:
        print(f"PROOF_RESULT: REFUTED composition blocked by non-PROVEN lemmas: {bad[:8]}")
        return 1
    if missing or not cover:
        print(f"PROOF_RESULT: INCONCLUSIVE {len(missing)} required verdicts not yet in done/: {missing[:8]}")
        return 2
    print(f"PROOF_RESULT: PROVEN composed min-param machines == reference trace under alpha: fp32 for "
          f"all steps, fp64 for the first {n64} steps from boot; {len(need)} lemma verdicts PROVEN; "
          f"modulo FETCH/CAM (bounded-exhaustive only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
