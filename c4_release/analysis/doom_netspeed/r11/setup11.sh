#!/bin/bash
# round 11: reference checkpoints + seed in $S (scratch, rebuilt from scratch: refvm is native, seconds per run).
# *[draft -- AI-written, pending review]*
set -e
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w11}; W=${W:-/home/alexlitz/c4_runs/wave11_netspeed13}; mkdir -p $S $W
WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
EI=/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img; FI=/home/alexlitz/c4_runs/steps_opt/r3_o3.c4img
ref() {  # IMG DIR FRAMES CKF ARGS
  i=$1; d=$2; f=$3; c=$4; shift 4
  [ -f $S/$d/frame00_read.pkl ] && return 0
  $PY -m c4_min.minparam_frames.e1m1_faithful ref --img $i --expect "" --compact --wordhex --frames $f \
      --ckpt-dir $S/$d --ckpt-frames $c --out $W/ref_$d.json "$@" > $W/ref_$d.out 2>&1
}
ref $EI refck_e 25 0,5,10,12,20,24 --want ""
ref $FI refck_r3 25 0,5,10,12,20,24 --want ""
ref $EI refck_e_walk7 111 0,28,55,83 --keys walk_7 --want $WANT7
ref $FI refck_r3_walk7 111 0,28,55,83 --keys walk_7 --want $WANT7
if [ ! -f $S/seed_e_fp32/ckpt.pkl ]; then
  flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev cuda:1 --ckpt $S/refck_e/frame00_read.pkl \
      --img $EI --expect "" --compact --wordhex --frames 0 --ev v6 --out $S/seed_e_fp32 > $W/seed_e.out 2>&1
fi
ls -la $S $S/*
