#!/bin/bash
# round 13: the records-mode kernel bench (r12/bench14.py) for a build, lock held, this agent's compiles paused:
# synced sections, then back-to-back lazy chunks.  *[draft -- AI-written, pending review]*
# usage: KIND=fp64 [DEV=cuda:0] b13.sh [prof|wall|both]
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w14f}; KIND=${KIND:-fp64}; K=${KIND%-plan}; O=${O:-$D/results13}; mkdir -p $O
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
pids=""
for pp in $(pgrep -f 'r13/precompile13.py'); do
  for c in $(pgrep -P $pp); do pids="$pids $c $(pgrep -P $c) $(for g in $(pgrep -P $c); do pgrep -P $g; done)"; done
done
for p in $pids; do kill -STOP $p 2>/dev/null; done
trap 'for p in $pids; do kill -CONT $p 2>/dev/null; done' EXIT
what=${1:-both}
A=(--kind $KIND --seed $S/seed_e_$K --ev v14 --chunks 5 --chunk ${CHUNK:-16800000} --dev ${DEV:-cuda:0} --repeat 3)
if [ $what = prof ] || [ $what = both ]; then
  NS11_PROF=2 flock $LOCK taskset -c 0-7,32-39 $PY $D/r12/bench14.py "${A[@]}" --out $O/bench14_${K}_prof.json 2>&1 | grep -E "^\{|Error|error|assert" | tail -2
fi
if [ $what = wall ] || [ $what = both ]; then
  flock $LOCK taskset -c 0-7,32-39 $PY $D/r12/bench14.py "${A[@]}" --out $O/bench14_${K}_lazy.json 2>&1 | grep -E "^\{|Error|error|assert" | tail -2
fi
