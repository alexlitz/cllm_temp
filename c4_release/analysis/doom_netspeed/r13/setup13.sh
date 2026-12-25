#!/bin/bash
# round 13: reference checkpoints + per-build seeds in $S (scratch; refvm is native, seconds per run).
# *[draft -- AI-written, pending review]*
# usage: [S=/dev/shm/w14f] [W=~/c4_runs/wave14_netspeed_fp64_mixed] [DEV=cuda:1] setup13.sh [kind ...]   (kinds: fp64 mixed-plan fp32)
set -e
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=${PY:-$([ -x /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 ] && echo /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}; LOCK=${LOCKQ:-${LOCKDIR:-/home/alexlitz/c4_runs}/gpu_bench.lock}
S=${S:-/dev/shm/w14f}; W=${W:-/home/alexlitz/c4_runs/wave14_netspeed_fp64_mixed}; DEV=${DEV:-cuda:1}; mkdir -p $S $W
WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
IMGDIR=${IMGDIR:-$R/analysis/doom_steps_opt/images}; EI=$IMGDIR/r2_e_o2.c4img; FI=$IMGDIR/r3_o3.c4img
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
for k in "$@"; do
  t=${k%-plan}
  if [ ! -f $S/seed_e_$t/ckpt.pkl ]; then
    flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $k --dev $DEV --ckpt $S/refck_e/frame00_read.pkl \
        --img $EI --expect "" --compact --wordhex --frames 0 --ev v6 --out $S/seed_e_$t > $W/seed_e_$t.out 2>&1
  fi
done
ls $S
