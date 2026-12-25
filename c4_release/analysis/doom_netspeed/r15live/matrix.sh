#!/bin/bash
# wave 15: the one-GPU milestone matrix with fresh worker processes: per image the non-live baseline (walk_7 replay), the
# busy player (poisson:250) and the slow player (poisson:1000) at lead 1 / 2 / 3, SECONDS each, and the baseline again.
# usage: matrix.sh TAG DEV SECONDS [e|f|ef]      -> sessions /dev/shm/llmvm_live/w15/<TAG>_<name>, table on stdout
TAG=$1; DEV=$2; SECS=$3; IMS=${4:-ef}
R15=$(cd "$(dirname "$0")" && pwd)
L=$HOME/c4_runs/wave15_live_input/logs
rm -f $L/rc_$TAG.txt
for im in $(echo "$IMS" | fold -w1); do
  F=""; [ "$im" = f ] && F="--f"
  $R15/base.sh ${TAG}_${im}_base0 $DEV $SECS $F
  for pl in 250 1000; do
    for d in 1 2 3; do
      $R15/live.sh ${TAG}_${im}_p${pl}_l$d $DEV $d $SECS $F poisson:$pl:1
    done
  done
  $R15/base.sh ${TAG}_${im}_base1 $DEV $SECS $F
done
${PY:-/home/alexlitz/.pyenv/versions/3.12.6/bin/python3} $R15/table.py $TAG
