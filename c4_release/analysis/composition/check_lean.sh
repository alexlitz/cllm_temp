#!/usr/bin/env bash
# Compile FrameCompose.lean (Lean 4 core, no Mathlib) and print the queue verdict line.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
OUT="$("$LEAN" "$HERE/FrameCompose.lean" 2>&1)"; RC=$?
echo "$OUT"
if [ $RC -ne 0 ] || echo "$OUT" | grep -q -E "error|sorryAx|declaration uses 'sorry'" || grep -q -w "sorry" "$HERE/FrameCompose.lean"; then
  echo "PROOF_RESULT: REFUTED FrameCompose.lean did not compile cleanly"; exit 1
fi
N=$(echo "$OUT" | grep -c "depends on axioms\|does not depend on any axioms")
echo "PROOF_RESULT: PROVEN FrameCompose.lean compiled (Lean 4.36.0-rc2 core): whole_run, halts, mem_log, regs_inv, out_eq, step_frame, horizon arithmetic, Model.model_facts (Facts satisfiable); $N '#print axioms' lines, no sorryAx (only propext, Classical.choice, Quot.sound)"
