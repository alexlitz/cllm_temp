#!/usr/bin/env bash
# Compile compaction_lean.lean (Lean 4 core, no mathlib) and require: no errors,
# no `sorry`, and no sorryAx in any #print axioms line.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
"$LEAN" --version
out="$("$LEAN" "$HERE/compaction_lean.lean" 2>&1)"; rc=$?
echo "$out"
n=$(echo "$out" | grep -c "depends on axioms")
if [ $rc -eq 0 ] && ! grep -q "sorry" "$HERE/compaction_lean.lean" && ! echo "$out" | grep -q "sorryAx\|error" && [ "$n" -ge 8 ]; then
  echo "PROOF_RESULT: PROVEN Lean (core 4.36.0-rc2): select_preserves, eff_store_eq, store_faithful, last_faithful, read_equiv, append_preserves, base, sink_run_kept compile with no sorry ($n axiom reports, none sorryAx)"
  exit 0
fi
echo "PROOF_RESULT: REFUTED Lean file failed to compile cleanly (rc=$rc)"
exit 1
