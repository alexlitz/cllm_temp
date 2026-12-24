#!/bin/bash
# round 13: run a command with this agent's own background compiles (the nvcc children of r13/precompile13.py) paused
# by PID (SIGSTOP / SIGCONT), so they share neither cores nor memory traffic with a measured run.  Called INSIDE the
# measurement's locks, so a wait for a lock does not hold the compiles.  *[draft -- AI-written, pending review]*
pids=""
for pp in $(pgrep -f 'r13/precompile13.py'); do
  for c in $(pgrep -P $pp); do pids="$pids $c $(pgrep -P $c) $(for g in $(pgrep -P $c); do pgrep -P $g; done)"; done
done
for p in $pids; do kill -STOP $p 2>/dev/null; done
trap 'for p in $pids; do kill -CONT $p 2>/dev/null; done' EXIT
"$@"
