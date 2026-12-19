#!/bin/bash
# wave8 doom-ext: generic resumable runner (re-run the same command to resume from OUT/ckpt.pkl;
# re-run with a larger FRAMES to extend the same stream).
# usage: run_gpu.sh KIND KEYS CKPT(frame-0 pkl | boot) NAME FRAMES
R=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-a623db82707488fc1/c4_release
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=/home/alexlitz/c4_runs/wave8_doomext
KIND=$1; KEYS=$2; CK=$3; NAME=$4; FR=$5
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nice -n 10 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev ${DEV:-cuda:0} \
  --ckpt $CK --keys $KEYS \
  --want /home/alexlitz/c4_runs/frames_doom_faithful/traces/refvm_faithful_$KEYS.json \
  --out $W/$NAME --frames $FR $6 >> $W/$NAME.out 2>&1
