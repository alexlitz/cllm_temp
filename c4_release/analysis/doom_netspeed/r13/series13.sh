#!/bin/bash
# round 13: the measurement series of one build: walk_7 frames 1-110 on e8d9b910 and ff751b71, one GPU (N1 runs each),
# one served (warm) worker (start-up separate), two GPUs (N2 runs each; cuda:1's lock taken as well).
# *[draft -- AI-written, pending review]*
# usage: KIND=fp64 [N1=2] [N2=3] [DEV1=cuda:0] [P=fin] series13.sh [one] [warm] [two]
D=$(cd "$(dirname "$0")" && pwd)
P=${P:-fin}
for what in "$@"; do
  case $what in
    one) for i in $(seq 1 ${N1:-2}); do TAG=${P}$i bash $D/runs13.sh walk walkf; done ;;
    warm) TAG=${P}1 DEVS=${DEV1:-cuda:0} LOCK1=/dev/shm/w14f/own.lock bash $D/runs13.sh walk1 walk1f ;;
    two) for i in $(seq 1 ${N2:-3}); do TAG=${P}$i bash $D/runs13.sh walk2 walk2f; done ;;
  esac
done
