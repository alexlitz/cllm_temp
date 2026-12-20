#!/bin/bash
# round 4: GPU-only benchmarks on the e8d9b910 image (bench_chunks.py), lock held.  *[draft -- AI-written, pending review]*
#   solo DEV        one process
#   prof DEV        --torchprof and --cprof (chunk 4)
#   pair            two processes at once, cuda:1 + cuda:0 (no pinning)
#   pairpin         the same with each process pinned to its own CCD (taskset)
#   same DEV        two processes on the SAME GPU
# usage: [EV=v5] [KIND=fp32] [CH=4200000] round4_bench.sh what [DEV]
what=$1; DEV=${2:-cuda:1}
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=/dev/shm/w8ns4; W=/home/alexlitz/c4_runs/wave8_netspeed4
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
EV=${EV:-v5}; KIND=${KIND:-fp32}; CH=${CH:-4200000}; REP=${REP:-3}
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B=($PY analysis/doom_netspeed/bench_chunks.py --kind $KIND --seed $S/seed_e_$KIND --img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img
   --compact --wordhex --ev $EV --chunks 3 --chunk $CH --repeat $REP)
case $what in
  solo) flock $LOCK "${B[@]}" --dev $DEV ;;
  prof) flock $LOCK "${B[@]}" --dev $DEV --torchprof --repeat 1 --chunks 5; flock $LOCK "${B[@]}" --dev $DEV --cprof --repeat 1 --chunks 5 ;;
  sync) flock $LOCK "${B[@]}" --dev $DEV --syncdebug --repeat 1 --chunks 5 ;;
  pair) flock $LOCK bash -c "${B[*]} --dev cuda:1 > $W/pair1.out 2>&1 & ${B[*]} --dev cuda:0 > $W/pair0.out 2>&1; wait"
        grep tok_s $W/pair1.out $W/pair0.out | cut -c1-200 ;;
  pairpin) flock $LOCK bash -c "taskset -c 0-7,32-39 ${B[*]} --dev cuda:1 > $W/pairpin1.out 2>&1 & taskset -c 8-15,40-47 ${B[*]} --dev cuda:0 > $W/pairpin0.out 2>&1; wait"
        grep tok_s $W/pairpin1.out $W/pairpin0.out | cut -c1-200 ;;
  same) flock $LOCK bash -c "${B[*]} --dev $DEV > $W/same_a.out 2>&1 & ${B[*]} --dev $DEV > $W/same_b.out 2>&1; wait"
        grep tok_s $W/same_a.out $W/same_b.out | cut -c1-200 ;;
esac
