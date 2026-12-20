#!/bin/bash
# gpulock.sh CMD...: wait for ~/c4_runs/gpu_bench.lock to be free, hold it while CMD runs
L=~/c4_runs/gpu_bench.lock
while true; do
  if ( set -o noclobber; echo "doom-native-faster $$ $(date +%s)" > $L ) 2>/dev/null; then break; fi
  sleep 5
done
trap 'rm -f $L' EXIT
"$@"
