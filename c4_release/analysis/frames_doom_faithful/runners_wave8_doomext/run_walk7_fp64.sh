#!/bin/bash
# wave8 doom-ext: fp64 cc937c27, faithful image, walk_7 key trace, vs refvm (resumable from OUT/ckpt.pkl)
# usage: run_walk7_fp64.sh FRAMES   (re-run with a larger FRAMES to extend the same stream)
R=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a623db82707488fc1/c4_release
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=/home/alexlitz/c4_runs/wave8_doomext
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nice -n 10 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --dev cuda:0 \
  --ckpt /home/alexlitz/c4_runs/wave8_fp32frames/refck_walk7/frame00_read.pkl --keys walk_7 \
  --want /home/alexlitz/c4_runs/frames_doom_faithful/traces/refvm_faithful_walk_7.json \
  --out $W/walk7_fp64 --frames ${1:-80} >> $W/walk7_fp64.out 2>&1
