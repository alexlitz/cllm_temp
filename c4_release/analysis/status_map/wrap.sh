#!/usr/bin/env bash
# Wrap a test command for the proof queue (method TEST):
#   wrap.sh "<label>" <cmd...>
# Runs the command; prints PROOF_RESULT: PROVEN (pass) / REFUTED (fail, last output lines)
# and exits 0 only on pass. Records host load and git head of the cwd for provenance.
label="$1"; shift
echo "TEST $label :: cwd $(pwd) :: git $(git rev-parse --short HEAD 2>/dev/null) :: start $(date -Is) :: load $(cut -d' ' -f1 /proc/loadavg)"
echo "CMD: $*"
out=$(mktemp)
"$@" 2>&1 | tee "$out"
rc=${PIPESTATUS[0]}
echo "END $(date -Is) rc=$rc"
if [ "$rc" = 0 ]; then
  echo "PROOF_RESULT: PROVEN $label passed ($(grep -E 'passed|PASS|ok' "$out" | tail -1 | cut -c1-200))"
  rm -f "$out"; exit 0
fi
tailmsg=$(grep -vE '^\s*$' "$out" | tail -3 | tr '\n' ' ' | cut -c1-300)
rm -f "$out"
echo "PROOF_RESULT: REFUTED $label rc=$rc :: $tailmsg"
exit 1
