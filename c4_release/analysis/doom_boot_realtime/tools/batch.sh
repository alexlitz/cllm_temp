#!/bin/bash
# (wave 16) several boot1.sh runs under ONE acquisition of the shared bench lock (the lock's queue is long: one wait, a short hold).
# usage: batch.sh "ENV... NAME FR" ...     e.g. batch.sh "NS16_MAX_MERGE=65536 mm64k 3" "FAST=0 old 3"
# *[draft -- AI-written, pending review]*
T=$(cd "$(dirname "$0")" && pwd)
LOCKB=${LOCKB:-$HOME/c4_runs/gpu_bench.lock}
mkdir -p /dev/shm/w16boot
export LOCK=/dev/shm/w16boot/own.lock
if [ -z "$HELD" ]; then exec env HELD=1 flock $LOCKB "$0" "$@"; fi
for spec in "$@"; do
  env $(echo $spec | awk '{for (i = 1; i <= NF - 2; i++) printf "%s ", $i}') $T/boot1.sh $(echo $spec | awk '{print $(NF - 1), $NF}')
done
