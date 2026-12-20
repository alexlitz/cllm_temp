#!/bin/bash
# clean timing of the faithful E1M1 frames, before (v2, serial loop) and after (v3, pipelined loop), one
# GPU, from the seeded frame-0 checkpoints; frames 1-NF.  usage: timing.sh KIND DEV NF [CHUNK]
# *[draft -- AI-written, pending review]*
KIND=$1; DEV=$2; NF=$3; CHUNK=${4:-2100000}
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=/home/alexlitz/c4_runs/wave8_netspeed          # small logs only (disk)
S=/dev/shm/w8ns                                   # seeds and run checkpoints (tmpfs)
SEED=$S/seed_fid_$KIND
[ "$KIND" = "mixed-plan" ] && SEED=$S/seed_fid_mixed
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for mode in v2 v3; do
  if [ $mode = v2 ]; then EX='{}'; else EX='{"evaluator":"v3","pipe":true}'; fi
  $PY analysis/doom_netspeed/profile_frame.py --kind $KIND --seed $SEED --out $S/timing_${KIND}_$mode \
      --frames $NF --dev $DEV --prof 0 --chunk $CHUNK --extra "$EX" > $W/timing_${KIND}_$mode.out 2>&1
  rm -f $S/timing_${KIND}_$mode/ckpt.pkl
  mkdir -p $W/timing_${KIND}_$mode && cp $S/timing_${KIND}_$mode/*.json* $W/timing_${KIND}_$mode/ 2>/dev/null
  tail -1 $W/timing_${KIND}_$mode.out | cut -c1-400
done
