#!/bin/bash
# round 5: GPU-only benchmarks on the e8d9b910 image (bench_chunks.py), lock held.  *[draft -- AI-written, pending review]*
#   solo DEV   one process, REP repetitions
#   prof DEV   --torchprof (chunk 4) then --cprof (chunk 4); trace + tables under $S/seed_e_$KIND
# usage: [EV=v6] [KIND=fp32] [CH=8400000] [REP=3] round5_bench.sh what [DEV] [extra bench args...]
what=$1; DEV=${2:-cuda:1}; shift 2
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=${S:-/dev/shm/w8ns5}
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
EV=${EV:-v6}; KIND=${KIND:-fp32}; CH=${CH:-8400000}; REP=${REP:-3}
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B=($PY analysis/doom_netspeed/bench_chunks.py --kind $KIND --seed $S/seed_e_$KIND --img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img
   --compact --wordhex --ev $EV --chunk $CH)
case $what in
  solo) flock $LOCK "${B[@]}" --dev $DEV --chunks 5 --repeat $REP "$@" ;;
  prof) flock $LOCK "${B[@]}" --dev $DEV --torchprof --repeat 1 --chunks 5 "$@"
        flock $LOCK "${B[@]}" --dev $DEV --cprof --repeat 1 --chunks 5 "$@" ;;
esac
