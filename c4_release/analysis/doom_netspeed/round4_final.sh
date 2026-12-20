#!/bin/bash
# round 4: the final measurements (evaluator v6 + verify loop v3), lock held per run.  *[draft -- AI-written, pending review]*
#   one   : e8d9b910 scripted frames 1-10, one GPU (cuda:1), per build; then v5 + loop v1 (round 3) in the same session
#   two   : two GPUs, segment-parallel, one process per segment (0,5,10) and long-lived workers (0,5,10,15,20)
#   walk  : walk_7 frames 1-110, fp32, one GPU
#   hashes: the recorded stream hashes (faithful script 1-25, lean 1-10, steps-opt 1-10), every build
#   ctl   : tampered seam (long-lived workers), wrong draft token
# usage: round4_final.sh what...
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
A=analysis/doom_netspeed
ch() { case $1 in fp32) echo 8400000 ;; *) echo 4200000 ;; esac; }
for what in "$@"; do
  case $what in
    one)
      for k in fp32 fp64 mixed-plan; do CHUNK=$(ch $k) EV=v6 TAG=F6 KINDS=$k NS_LOOP=3 $A/round4_partA.sh cuda:1 one; done
      for k in fp32 fp64 mixed-plan; do EV=v5 TAG=F5 KINDS=$k $A/round4_partA.sh cuda:1 one; done ;;
    two)
      for k in fp32 fp64 mixed-plan; do CHUNK=$(ch $k) EV=v6 TAG=F6 KINDS=$k NS_LOOP=3 $A/round4_partA.sh cuda:1 segPP segLL; done ;;
    walk) CHUNK=8400000 EV=v6 TAG=F6 NS_LOOP=3 WALK_KIND=fp32 $A/round4_partA.sh cuda:1 walk ;;
    hashes)
      for k in fp32 fp64 mixed-plan; do c=$(ch $k); $A/round4_runs.sh cuda:1 $k:o2:$c $k:lean10:$c $k:s25:$c; done ;;
    ctl)
      CHUNK=8400000 EV=v6 TAG=F6ctl KINDS=fp32 NS_LOOP=3 $A/round4_partA.sh cuda:1 segLL_tamper
      CHUNK=8400000 EV=v6 TAG=F6ctl KINDS=fp32 NS_LOOP=3 NS_TAMPER_DRAFT=50000000 $A/round4_partA.sh cuda:1 one ;;
  esac
done
