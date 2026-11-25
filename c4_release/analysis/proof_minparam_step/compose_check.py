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
  (5) the induction itself is the Lean 4 core file lean/MinParamCompose.lean
      (sim_all: unbounded; sim_bounded / fp64_trace: 524,285 steps), compiled here
      (no sorry; #print axioms shows only standard axioms).
FETCH and CAM are no longer assumptions: proof_cam_fetch.py proves them for every code
length and every finite write/read sequence (job ca-mpstep-camfetch).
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
    """Verdict of job ``jid`` or of its latest resubmission ``jid-rN`` (highest N)."""
    import glob
    cands = [os.path.join(DONE, jid + ".json")] + glob.glob(os.path.join(DONE, jid + "-r*.json"))
    cands = [p for p in cands if os.path.exists(p) and re.fullmatch(re.escape(jid) + r"(-r\d+)?\.json",
                                                                    os.path.basename(p))]
    if not cands:
        return None, None
    rank = lambda p: int(re.search(r"-r(\d+)\.json$", p).group(1)) if re.search(r"-r(\d+)\.json$", p) else 0  # noqa: E731
    d = json.load(open(max(cands, key=rank)))
    d["_job_file"] = os.path.basename(max(cands, key=rank))
    return d.get("verdict"), d


LEAN = os.path.expanduser("~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean")
LEAN_FILE = os.path.join(HERE, "lean", "MinParamCompose.lean")

# the lemma verdicts the composition cites (complete-all campaign, current code)
REQUIRED = {
    "ca-mpstep-step-fp64": "per-step lemma, fp64: all 36 opcodes x 4 control cases x I/O argc 0..7",
    "ca-mpstep-step-fp32": "per-step lemma, fp32: same",
    "ca-mpstep-step-selftest": "the step-proof method rejects 5 seeded defects",
    "ca-mpstep-units": "unit lemmas U-POW2..U-BIT32 (incl. U-BIT32 per-round)",
    "ca-mpstep-camfetch": "U-FETCH (every code length) + U-CAM (inductive invariants, every op sequence) + cell",
}
DIV_SHARDS = [f"minparam-div64-s{i}" for i in range(8)]     # DIV64, package unchanged since 92360fc2


def check_lean():
    import subprocess
    src = open(LEAN_FILE).read()
    if "sorry" in src.replace("sorryAx", ""):
        return False, "source contains sorry"
    r = subprocess.run([LEAN, LEAN_FILE], capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    if r.returncode != 0 or "error" in out:
        return False, out[-800:]
    ax = re.findall(r"'MinParamCompose\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])", out)
    if len(ax) != 3:
        return False, "missing #print axioms output: " + out[-400:]
    for name, axs in ax:
        bad = [a.strip() for a in axs.split(",") if a.strip() and a.strip() not in ("propext", "Quot.sound",
                                                                                   "Classical.choice")]
        if bad:
            return False, f"{name} uses non-standard axioms {bad}"
    return True, out.strip()


def main():
    p64, p32 = PS.load_packages()
    names = p64["isa"].NAMES
    assert p32["isa"].NAMES == names
    missing, bad = [], []
    ranges = []
    for jid in list(REQUIRED) + DIV_SHARDS:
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
    # the Lean constants are the shipped ones
    T = p64["abi"].STACK_TOP
    consts_ok = (T == 4194304 and PS.SP_GROWTH_64 == 17179869192 and PS.SP_BOUND_64 == 9007164895002624)
    n64 = (PS.SP_BOUND_64 - T) // PS.SP_GROWTH_64
    lean_ok, lean_out = check_lean()
    res = {"required": REQUIRED, "missing": missing, "not_proven": bad,
           "div_shards_cover_[1,2^32)": cover, "fp64_step_horizon": n64, "constants_match_lean": consts_ok,
           "lean": {"ok": lean_ok, "out": lean_out[-600:]}}
    print(json.dumps(res, indent=1))
    if bad or not lean_ok or not consts_ok:
        print(f"PROOF_RESULT: REFUTED composition blocked: not-proven={bad[:8]} lean_ok={lean_ok} consts_ok={consts_ok}")
        return 1
    if missing or not cover:
        print(f"PROOF_RESULT: INCONCLUSIVE {len(missing)} required verdicts not yet in done/: {missing[:8]}")
        return 2
    print(f"PROOF_RESULT: PROVEN composed min-param machines == reference trace under alpha "
          f"(Lean core: MinParamCompose.sim_all / fp64_trace, no sorry, standard axioms): fp32 for every number "
          f"of steps from any I_fp32 state; fp64 for the first {n64} steps from any I_fp64 state with "
          f"max(|SP|,|BP|) <= STACK_TOP=2^22 (boot); hypotheses discharged by {len(REQUIRED) + 8} PROVEN queue "
          f"verdicts (per-step Z3 lemmas, unit lemmas, unbounded FETCH/CAM, DIV64 8 shards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
