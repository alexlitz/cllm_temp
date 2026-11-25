#!/bin/sh
# Compile evict_invariant.lean with the local Lean 4 core toolchain; PROVEN iff no error, no sorry,
# and the axioms printed are only propext / Classical.choice / Quot.sound.
LEAN=${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}
F=$(dirname "$0")/evict_invariant.lean
OUT=$("$LEAN" "$F" 2>&1); RC=$?
echo "$OUT"
if [ $RC -eq 0 ] && ! echo "$OUT" | grep -qi "sorry\|error" && [ $(echo "$OUT" | grep -c "depends on axioms: \[propext, Classical.choice, Quot.sound\]") -eq 2 ]; then
  echo "PROOF_RESULT: PROVEN v5 eviction policy (abstract): at most one cached key per address; the cached key of an address is its last event's row (Lean 4 core, no sorry)"; exit 0
fi
echo "PROOF_RESULT: REFUTED lean rc=$RC"; exit 1
