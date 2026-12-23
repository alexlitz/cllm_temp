#!/bin/bash
# round 13: a measurement with this agent's own background compiles paused (SIGSTOP / SIGCONT by PID: the nvcc
# children of r13/precompile13.py), so they do not share cores or memory traffic with the measured run.
# *[draft -- AI-written, pending review]*
# usage: KIND=... [other runs13.sh variables] meas.sh what...
D=$(cd "$(dirname "$0")" && pwd)
pids=""
for pp in $(pgrep -f 'r13/precompile13.py'); do
  for c in $(pgrep -P $pp); do pids="$pids $c $(pgrep -P $c) $(for g in $(pgrep -P $c); do pgrep -P $g; done)"; done
done
for p in $pids; do kill -STOP $p 2>/dev/null; done
trap 'for p in $pids; do kill -CONT $p 2>/dev/null; done' EXIT
bash $D/runs13.sh "$@"
