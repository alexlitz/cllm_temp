#!/bin/bash
# Compile a core-Lean file with the local toolchain; PROVEN iff it compiles, contains no
# `sorry`/`admit`, and every `#print axioms` line lists only propext/Quot.sound/Classical.choice.
f="$1"
L=~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean
out=$("$L" "$f" 2>&1); rc=$?
echo "$out"
if [ $rc -ne 0 ]; then echo "PROOF_RESULT: INCONCLUSIVE lean exit $rc on $f"; exit 1; fi
if grep -nE '\bsorry\b|\badmit\b' "$f" >/dev/null; then echo "PROOF_RESULT: INCONCLUSIVE sorry/admit in source"; exit 1; fi
if echo "$out" | grep -q sorryAx; then echo "PROOF_RESULT: INCONCLUSIVE sorryAx"; exit 1; fi
n=$(echo "$out" | grep -c "depends on axioms\|does not depend on any axioms")
bad=$(echo "$out" | grep "depends on axioms" | grep -vE "^'[^']+' depends on axioms: \[((propext|Quot.sound|Classical.choice)(, )?)+\]$" | wc -l)
if [ "$n" -eq 0 ] || [ "$bad" -ne 0 ]; then echo "PROOF_RESULT: INCONCLUSIVE axioms check ($n printed, $bad nonstandard)"; exit 1; fi
echo "PROOF_RESULT: PROVEN $(basename "$f") compiles (lean v4.36.0-rc2 core), no sorry, $n theorems with standard axioms only"
exit 0
