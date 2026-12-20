#!/bin/bash
# usage: prof.sh EV [KIND] [CHUNK]
cd /home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aaed552136d2fb677/c4_release
S=/dev/shm/w8ns7; PY=~/.pyenv/versions/3.12.6/bin/python3; export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K=${2:-fp32}; CH=${3:-8400000}
flock ~/c4_runs/gpu_bench.lock $PY analysis/doom_netspeed/bench_chunks.py --kind $K --seed $S/seed_e_$K --img $HOME/c4_runs/steps_opt/r2_e_o2.c4img --compact --wordhex --ev $1 --chunk $CH --dev cuda:1 --chunks 5 --repeat 1 --torchprof > /dev/null 2>&1
$PY analysis/doom_netspeed/gaps.py $S/seed_e_$K/trace_$1.json | head -12
$PY analysis/doom_netspeed/torch_callers.py $S/seed_e_$K/trace_$1.json 2>&1 | head -${N:-40}
