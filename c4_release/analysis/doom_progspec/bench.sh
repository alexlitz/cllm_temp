#!/bin/bash
# GPU-only bench of an evaluator on e8d9b910 chunks (lock held).  *[draft — AI-written, pending review]*
# usage: EV=v8 DEV=cuda:1 REP=3 bench.sh [extra bench_chunks args...]
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=${S:-/dev/shm/progspec}
exec timeout ${TMO:-900} flock /home/alexlitz/c4_runs/gpu_bench.lock /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 \
  analysis/doom_netspeed/bench_chunks.py --kind ${KIND:-fp32} --seed $S/seed_e_${KIND:-fp32} \
  --img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img --compact --wordhex --ev ${EV:-v8} --chunk ${CH:-8400000} \
  --chunks ${CHUNKS:-5} --dev ${DEV:-cuda:1} --repeat ${REP:-3} "$@"
