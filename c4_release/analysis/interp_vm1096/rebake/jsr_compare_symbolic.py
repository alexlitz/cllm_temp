"""Rebake defect 6: compare_symbolic_to_lowered_ffn over every rule of the
flag-ON LOOKAHEAD_PC chain (the changed rule set), per rule, against a
synthetic dim map.  Run with C4_REBAKE_JSR_RA=1 (and =0 for the control)."""

import json
import os
import sys

ROOT = os.environ.get("REBAKE_ROOT",
                      "/home/alexlitz/.claude/jobs/89327063/tmp/rebake_scratch_jsr")
sys.path.insert(0, os.path.join(ROOT, "c4_release"))
sys.path.insert(0, ROOT)

from neural_vm.unified_compiler.ir import compare_symbolic_to_lowered_ffn  # noqa
from neural_vm.unified_compiler.primitives import Primitives  # noqa
from neural_vm.unified_compiler.ops import l5_ops  # noqa
from neural_vm.unified_compiler.ops import l10_ops  # noqa

S = 100.0
tail = [r for r in l10_ops._tail_bit32_result_correction_rules()
        if r.name.startswith("tail_pc_byte0_12_from_initial_jmp_exact")]
assert len(tail) == 1, [r.name for r in tail]
rules = tuple(l5_ops._lookahead_pc8_rules(S)) + tuple(tail)
names = Primitives.ffn_rule_dim_names(rules)
bases = sorted({n.split("+", 1)[0] for n in names})
width = {b: 16 for b in bases}
for b in bases:
    if not b.startswith(("EMBED_", "LOOKAHEAD_", "OUTPUT_", "FETCH_")):
        width[b] = 1
dp, cur = {}, 0
for b in bases:
    dp[b] = cur
    cur += width[b]
dim_map = {}
for n in names:
    b, _, o = n.partition("+")
    dim_map[n] = dp[b] + (int(o) if o else 0)
dim_map.update(dp)
bad = []
for r in rules:
    rep = compare_symbolic_to_lowered_ffn(r, dim_map, dim=cur, S=S)
    if not rep.ok:
        bad.append({"rule": r.name, "issues": [str(i) for i in rep.issues][:3]})
out = {"flag": os.environ.get("C4_REBAKE_JSR_RA", "0"), "n_rules": len(rules),
       "n_fail": len(bad), "fail_sample": bad[:5],
       "first_step_rules": [r.name for r in rules if "first_step" in r.name],
       "tail_rule_has_se_weight": [float(c.weight) for c in tail[0].conditions
                                   if "HAS_SE" in repr(c)]}
print(json.dumps(out, indent=1))
