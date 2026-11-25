#!/usr/bin/env python3
r"""compose_check_v2.py — composition theorem for the v2 fp64 package (SP/BP
pointer-wrap cell; branch fix/fp64-horizon), checked mechanically from queue verdicts.

THEOREM (llmvm-fp64 v2, hf_release/c4-vm-minflop-v2): for every program (36 machine
opcodes; branch immediates >= 0) started from a state with PC, AX, SP, BP in
[0, 2^32) and memory values in [0, 2^32) (boot: SP = BP = STACK_TOP), the machine's
trace EQUALS the reference's trace (PC, AX, SP, BP equal -- not just congruent --
halted flag, every memory write, every I/O request) for EVERY number of steps.

COMPOSITION (finite, checked here):
  (1) every per-opcode lemma job fp64h-op-fp64-<OP> is PROVEN with the WRAPPED
      invariant I'_fp64 = {AX, PC, SP, BP in [0,2^32), memory values in [0,2^32)}
      (proof_step.py, C4_FP64_INV=wrapped, C4_FP64_PKG=v2): exact equality with the
      reference + I'_fp64 preserved + every fp op exact;
  (2) the cited unit lemmas: fp64 units re-run on v2 (fp64h-units-fp64); DIV64 from
      the 8 minparam-div64-s* verdicts, transferred to v2 because the shipped
      divmod sources hash identically in v1 and v2 (checked here, in subprocesses,
      with div64_exh.src_hashes) and the shards tile [1, 2^32);
  (3) the wrapped-mode selftest fp64h-step-selftest is PROVEN (incl. the mutation
      "pointer-wrap cell removed" rejected on ADJ and ENT);
  (4) induction: I'_fp64 holds at boot (STACK_TOP < 2^32) and is preserved by every
      op, so it holds at every step: NO step bound.
FETCH / CAM stay BOUNDED-exhaustive lemmas (as for v1), so PROVEN is "modulo
FETCH/CAM".
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
V1 = os.path.join(REPO, "hf_release", "c4-vm-minflop")
V2 = os.path.join(REPO, "hf_release", "c4-vm-minflop-v2")
DONE = os.path.expanduser("~/c4_runs/proof_queue/done")
FP64_OPS = [o for o in range(40) if o not in (34, 35, 36, 37)]

_HASH_SNIPPET = r"""
import sys, json, inspect, hashlib
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import div64_exh as D
from c4vm_minflop import fp64_whole as FW, vm_runtime as VR, vm_fullisa as VF, isa
h = D.src_hashes(FW)
def sh(o): return hashlib.sha256(inspect.getsource(o).encode()).hexdigest()[:16]
V = FW.Fp64WholeFullISAVM
h.update({n: sh(getattr(V, n)) for n in ("_mul_candidate", "_bitwise_candidates")})
h.update({"mul_direct_halves": sh(FW.mul_direct_halves), "fp_mask": sh(VR.fp_mask),
          "SortedWholeCAMMemory": sh(FW.SortedWholeCAMMemory), "CodeCAM": sh(VR.CodeCAM),
          "FullISACleverVM._shift_candidates": sh(VF.FullISACleverVM._shift_candidates)})
h["has_wrap_cell"] = hasattr(V, "_wrap_ptr_candidates")
h["op_names"] = {str(k): v for k, v in isa.NAMES.items()}
print(json.dumps(h))
"""


def pkg_hashes(pkg):
    env = dict(os.environ, C4_FP64_PKG=pkg)
    out = subprocess.run([sys.executable, "-c", _HASH_SNIPPET, pkg, HERE], env=env,
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def verdict(jid):
    p = os.path.join(DONE, jid + ".json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    return d.get("verdict"), d


def main():
    h1, h2 = pkg_hashes(V1), pkg_hashes(V2)
    names = {int(k): v for k, v in h2.pop("op_names").items()}
    h1.pop("op_names")
    cell_ok = h2.pop("has_wrap_cell") and not h1.pop("has_wrap_cell")
    lemma_src_same = {k: h1[k] == h2[k] for k in h1}
    need = [f"fp64h-op-fp64-{names.get(o, o)}" for o in FP64_OPS]
    need += ["fp64h-step-selftest", "fp64h-units-fp64"] + [f"minparam-div64-s{i}" for i in range(8)]
    missing, bad, ranges = [], [], []
    for jid in need:
        v, d = verdict(jid)
        if v is None:
            missing.append(jid)
        elif v != "PROVEN":
            bad.append(f"{jid}={v}")
        else:
            if jid.startswith("fp64h-op-") and "fp64_invariant=wrapped" not in d.get("detail", ""):
                bad.append(f"{jid}=not-run-with-wrapped-invariant")
            if jid.startswith("minparam-div64"):
                m = re.search(r'"d_range": \[(\d+), (\d+)\]', open(d["log"]).read())
                ranges.append((int(m.group(1)), int(m.group(2))))
    ranges.sort()
    cover = bool(ranges) and ranges[0][0] == 1 and ranges[-1][1] == 1 << 32 and \
        all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    sys.path.insert(0, V2)
    from c4vm_minflop import abi                          # noqa: E402
    base_case = 0 <= abi.STACK_TOP < (1 << 32)
    res = {"n_required": len(need), "missing": missing, "not_proven": bad,
           "div_shards_cover_[1,2^32)": cover, "lemma_sources_identical_v1_v2": lemma_src_same,
           "v2_has_wrap_cell_v1_not": cell_ok, "invariant_base_case_STACK_TOP": abi.STACK_TOP,
           "fp64_step_horizon": "none (I'_fp64 inductive)"}
    print(json.dumps(res, indent=1))
    if bad or not all(lemma_src_same.values()) or not cell_ok:
        print(f"PROOF_RESULT: REFUTED composition blocked: not_proven={bad[:8]} "
              f"src_changed={[k for k, v in lemma_src_same.items() if not v]} cell_ok={cell_ok}")
        return 1
    if missing or not cover or not base_case:
        print(f"PROOF_RESULT: INCONCLUSIVE {len(missing)} required verdicts not yet in done/: {missing[:8]}")
        return 2
    print(f"PROOF_RESULT: PROVEN llmvm-fp64 v2 (c4-vm-minflop-v2) trace == reference trace "
          f"(PC/AX/SP/BP equal, writes, halt, I/O requests) for EVERY number of steps from any state "
          f"in I'_fp64 (incl. boot); {len(need)} lemma verdicts PROVEN; DIV64 transferred by "
          f"source-hash identity; modulo FETCH/CAM (bounded-exhaustive only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
