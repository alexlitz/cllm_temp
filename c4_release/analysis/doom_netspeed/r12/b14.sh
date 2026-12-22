#!/bin/bash
# round 12: the records-mode kernel bench (bench14.py), lock held, synced sections then back-to-back lazy chunks.
# *[draft -- AI-written, pending review]*
# usage: [KOPT=tok,fcarry] [EV=v14] [SEED=$S/seed_e_fp32] [CHUNK=16800000] [DEV=cuda:1] b14.sh [prof|wall|both] [extra args]
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w14}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${KOPT+x}" ] && export NS14_KOPT="$KOPT"
what=${1:-both}; shift
A=(--seed ${SEED:-$S/seed_e_fp32} --ev ${EV:-v14} --chunks 5 --chunk ${CHUNK:-16800000} --dev ${DEV:-cuda:1} --repeat 3 "$@")
if [ $what = prof ] || [ $what = both ]; then
  NS11_PROF=2 flock $LOCK taskset -c 0-7,32-39 $PY $D/r12/bench14.py "${A[@]}" 2>&1 | grep -E "^\{|Error|error|assert" | tail -2
fi
if [ $what = wall ] || [ $what = both ]; then
  flock $LOCK taskset -c 0-7,32-39 $PY $D/r12/bench14.py "${A[@]}" 2>&1 | grep -E "^\{|Error|error|assert" | tail -2
fi
