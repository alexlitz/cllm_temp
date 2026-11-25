#!/usr/bin/env bash
# Compile E1M1Seam.lean with the local core-only Lean; PROVEN iff it compiles with no
# error, no `sorry` in the source and no sorryAx in any #print axioms line.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LEAN="${LEAN:-$HOME/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean}"
F="$HERE/E1M1Seam.lean"
OUT="$("$LEAN" "$F" 2>&1)"; RC=$?
echo "$OUT"
if [ $RC -eq 0 ] && ! grep -qw sorry "$F" && ! echo "$OUT" | grep -q sorryAx \
   && echo "$OUT" | grep -q "'seam_sound' depends on axioms" && ! echo "$OUT" | grep -q "error"; then
  echo "PROOF_RESULT: PROVEN Lean (core): seam_sound -- for any serial step F, lane step G, abstraction abs with G(abs s)=abs(F s) and obsL(abs s)=obsS s, any K,m,p<=K, any draft (seeds, claims): C0 + C1 on segments <m + C1 on the first p steps of segment m + C23 (seed i+1 = lane i after K steps, i<m) imply every claim d t, 1<=t<=mK+p, equals the serial observation; seam_needed: dropping C23 at one seam admits a wrong accepted claim"
  exit 0
fi
echo "PROOF_RESULT: REFUTED Lean compile failed or sorry present (rc=$RC)"
exit 1
