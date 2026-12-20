#!/bin/bash
# alternate GPU-only benchmarks of evaluators (same chunks, same seed state), one process at a time.
# usage: ab_bench.sh KIND DEV ROUNDS "v2 v3 ..." [extra bench args]   *[draft -- AI-written, pending review]*
KIND=$1; DEV=$2; ROUNDS=$3; EVS=$4; shift 4
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
SEED=/home/alexlitz/c4_runs/wave8_netspeed/seed_fid_$KIND
[ "$KIND" = "mixed-plan" ] && SEED=/home/alexlitz/c4_runs/wave8_netspeed/seed_fid_mixed
cd "$R"
for r in $(seq 1 $ROUNDS); do
  for ev in $EVS; do
    OMP_NUM_THREADS=4 $PY analysis/doom_netspeed/bench_chunks.py --kind $KIND --seed $SEED --ev $ev \
      --chunks 6 --dev $DEV --repeat 2 "$@" 2>/dev/null | tail -1 | \
      $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print('$r', d['ev'], d['kind'], d['tokens'], d['s'], d['tok_s'], d['bad'], d['peak_gib'])"
  done
done
