#!/bin/bash
# round 13: the remaining measurement runs, strictly one after another (the served-worker job directories
# $S/serve_N are shared by every `two` run: two series must never overlap).  *[draft -- AI-written, pending review]*
#   stage A  (cuda:0 only; the bench lock per run): the warm-worker runs of mixed, fp32 on the faithful image (one
#            GPU, 110 frames), the recorded scripted streams (faithful 1-25, e8d9b910 1-10) on fp64 and mixed;
#   stage B  every two-GPU run inside ONE hold of cuda:1's lock (other agents' long runs queue on it in pieces of up
#            to 45 minutes; a lock wait per run would put each run behind all of them): fp64, mixed, fp32-faithful.
# usage: master13.sh [A] [B]
D=$(cd "$(dirname "$0")" && pwd)
R=$D/runs13.sh
OWN=/dev/shm/w14f/own.lock
for st in "$@"; do
  if [ $st = A ]; then
    KIND=mixed-plan TAG=fin1 DEVS=cuda:0 LOCK1=$OWN bash $R walk1 walk1f
    KIND=fp32 TAG=fin1 FR=110 DEV1=cuda:0 bash $R fa20
    KIND=fp64 TAG=fin1 DEV1=cuda:0 bash $R fs25 e10
    KIND=mixed-plan TAG=fin1 DEV1=cuda:0 bash $R fs25 e10
  elif [ $st = B ]; then
    flock /home/alexlitz/c4_runs/gpu1_long.lock bash $0 Bin
  elif [ $st = Bin ]; then
    export LOCK1=$OWN
    date
    KIND=fp64 TAG=fin2 bash $R walk2
    KIND=mixed-plan TAG=fin1 bash $R walk2
    KIND=fp64 TAG=fin1 bash $R walk2f
    KIND=mixed-plan TAG=fin1 bash $R walk2f
    KIND=fp32 TAG=fin1 bash $R fa2
    KIND=fp64 TAG=fin3 bash $R walk2
    KIND=mixed-plan TAG=fin2 bash $R walk2
    KIND=fp64 TAG=fin2 bash $R walk2f
    KIND=mixed-plan TAG=fin2 bash $R walk2f
    KIND=mixed-plan TAG=fin3 bash $R walk2
    KIND=fp32 TAG=fin2 bash $R fa2
    date
  fi
done
echo master13 done "$@"
