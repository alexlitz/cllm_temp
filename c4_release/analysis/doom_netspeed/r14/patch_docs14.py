"""(round 14) the mixed parentheticals of docs/FEATURE_MATRIX.md and docs/TODO_2026_12_21.md, from §3.28's 'not caught' to
§3.29's result.  Each replacement must match exactly once; the script fails otherwise.
    patch_docs14.py REPO_ROOT"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
# (file, old, new)
EDITS = [
    ("docs/FEATURE_MATRIX.md",
     "quiet machine, §3.28: one GPU 9.29–9.30 / 10.37–10.38, two GPUs 17.5–17.6 / 19.5–19.6; the gate comparison on both devices, "
     "every static check and 30 of 32 negative controls passed, `fp32_part_cell_removed_imm` not caught) [^fns13]",
     "quiet machine, §3.28: one GPU 9.29–9.30 / 10.37–10.38, two GPUs 17.5–17.6 / 19.5–19.6; the gate comparison on both devices "
     "re-run in round 14, every static check and every negative control passed — 31 of 31 gate controls after the one that §3.28 "
     "found uncaught was shown to be vacuous and replaced by one removed cell per float32 part, §3.29) [^fns13]"),
    ("docs/FEATURE_MATRIX.md",
     "the mixed network's record-mode comparisons,\n  loop controls and 30 of its 32 negative controls passed, its `fp32_part_cell_removed_imm` control was not caught on either device (§3.28,\n  open);",
     "the mixed network's record-mode comparisons,\n  loop controls and all 47 of its negative controls passed (its one uncaught control of §3.28 was vacuous — the removed cell's\n  output is 0 on every IMM row — and is replaced by one removed cell per float32 part, each caught: 25 of the 31 gate controls by the\n"
     "comparison, 6 by a run-time premise only, §3.29);"),
    ("docs/TODO_2026_12_21.md",
     "the float64 kernels costing 2.1–2.5× fp32's per step; the mixed network's `fp32_part_cell_removed_imm` control was not caught (§3.28).",
     "the float64 kernels costing 2.1–2.5× fp32's per step; the mixed network's uncaught control of §3.28 was vacuous and is replaced (§3.29)."),
    ("docs/TODO_2026_12_21.md",
     "the mixed network's `fp32_part_cell_removed_imm` control was not caught on either device (§3.28); its other 30, its record-mode and loop checks passed.",
     "the mixed network's 31 gate controls, its record-mode and loop checks pass (round 14, §3.29: the control not caught in §3.28 removed a cell\n"
     "  whose output is 0 on every IMM row; 6 of the 31 are caught by a run-time premise only, T's step-row lanes are not recorded, sublayer 3's one\n"
     "  float32 cell is never evaluated and uncontrolled)."),
]
for rel, old, new in EDITS:
    p = root / rel
    s = p.read_text()
    assert s.count(old) == 1, (rel, s.count(old), old[:60])
    p.write_text(s.replace(old, new))
    print("patched", rel, "::", new[:70])
