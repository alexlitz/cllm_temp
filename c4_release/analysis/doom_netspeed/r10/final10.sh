#!/bin/bash
# round 10 final measurements (v12): per-chunk bench (sections synced / plain), scripted frames one GPU, two GPUs, walk_7
# 1-110 one and two GPUs.  *[draft -- AI-written, pending review]*
# usage: final10.sh TAG
T=${1:-fin}
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3; LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w10}; O=${O:-$D/results10}; W=/home/alexlitz/c4_runs/wave10_netspeed12
mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
for C in 8400000 16800000; do
  [ -f $S/seed_e_fp32/tokens_2x$C.npy ] || [ $C != 16800000 ] || $PY - <<EOF
import numpy as np
t = np.load("$S/seed_e_fp32/tokens_5x8400000.npy"); np.save("$S/seed_e_fp32/tokens_2x16800000.npy", t[:2 * 16800000])
EOF
  K=$([ $C = 8400000 ] && echo 5 || echo 2)
  NS11_PROF=2 flock $LOCK $PY $D/r9/bench11.py --seed $S/seed_e_fp32 --ev v12 --chunks $K --chunk $C --dev cuda:1 --repeat 3 \
      2>&1 | grep '^{' | tail -1 > $O/bench12_prof_$C.json
  flock $LOCK $PY $D/r9/bench11.py --seed $S/seed_e_fp32 --ev v12 --chunks $K --chunk $C --dev cuda:1 --repeat 3 \
      2>&1 | grep '^{' | tail -1 > $O/bench12_wall_$C.json
  NS11_PROF=2 flock $LOCK $PY $D/r9/bench11.py --seed $S/seed_e_fp32 --ev v11 --chunks $K --chunk $C --dev cuda:1 --repeat 3 \
      2>&1 | grep '^{' | tail -1 > $O/bench11_prof_$C.json
done
CHUNK=16800000 TAG=$T bash $D/r10/runs10.sh cuda:1 e10 f10 walk
CHUNK=16800000 TAG=$T BOUNDS=0,12,24 bash $D/r10/runs10.sh cuda:1 two_e
CHUNK=16800000 TAG=$T bash $D/r10/runs10.sh cuda:1 walk2
echo done
