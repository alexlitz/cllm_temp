#!/bin/bash
# round 5: the final measurements (evaluator v7 + verify loop v3 with the drafter process, numpy seeding), lock held per
# run.  *[draft -- AI-written, pending review]*
#   one   : e8d9b910 scripted frames 1-10, one GPU (cuda:1), per build: v7 (round 5), then v6 + loop v3 (round 4) same session
#   two   : two GPUs, per build: long-lived workers started by the run (cold) and persistent workers (warm), frames 1-20
#   walk  : walk_7 frames 1-110, fp32: one GPU; two GPUs through persistent workers; two GPUs long-lived (cold)
#   hashes: the recorded stream hashes (faithful script 1-25, lean 1-10, steps-opt 1-10), every build
#   ctl   : tampered seam through persistent workers, wrong draft token with the drafter process
# usage: round5_final.sh what...
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
A=analysis/doom_netspeed
R5=(NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_LOOP=3)
ch() { case $1 in fp32) echo 8400000 ;; *) echo 4200000 ;; esac; }
serve() {   # KIND start|stop
  if [ "$2" = start ]; then
    env "${R5[@]}" NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 EV=v7 KINDS=$1 $A/round5_runs.sh cuda:1 serve_start
  else
    KINDS=$1 $A/round5_runs.sh cuda:1 serve_stop; sleep 3
  fi
}
for what in "$@"; do
  case $what in
    one)
      for k in fp32 fp64 mixed-plan; do env "${R5[@]}" CHUNK=$(ch $k) EV=v7 TAG=F7 KINDS=$k $A/round5_runs.sh cuda:1 one; done
      for k in fp32 fp64 mixed-plan; do CHUNK=$(ch $k) EV=v6 TAG=F6 KINDS=$k NS_LOOP=3 $A/round5_runs.sh cuda:1 one; done ;;
    two)
      for k in fp32 fp64 mixed-plan; do
        env "${R5[@]}" CHUNK=$(ch $k) EV=v7 TAG=F7 KINDS=$k $A/round5_runs.sh cuda:1 segLL
        serve $k start
        CHUNK=$(ch $k) EV=v7 TAG=F7 KINDS=$k $A/round5_runs.sh cuda:1 segSV
        serve $k stop
      done ;;
    walk)
      env "${R5[@]}" CHUNK=8400000 EV=v7 TAG=F7 WALK_KIND=fp32 $A/round5_runs.sh cuda:1 walk
      serve fp32 start
      CHUNK=8400000 EV=v7 TAG=F7 KINDS=fp32 $A/round5_runs.sh cuda:1 walk2SV
      serve fp32 stop
      env "${R5[@]}" CHUNK=8400000 EV=v7 TAG=F7 KINDS=fp32 $A/round5_runs.sh cuda:1 walk2LL ;;
    hashes)
      for k in fp32 fp64 mixed-plan; do c=$(ch $k); $A/round5_hash.sh cuda:1 $k:o2:$c $k:lean10:$c $k:s25:$c; done ;;
    ctl)
      serve fp32 start
      CHUNK=8400000 EV=v7 TAG=F7ctl KINDS=fp32 $A/round5_runs.sh cuda:1 segSV_tamper
      serve fp32 stop
      env "${R5[@]}" CHUNK=8400000 EV=v7 TAG=F7ctl KINDS=fp32 NS_TAMPER_DRAFT=50000000 $A/round5_runs.sh cuda:1 one ;;
  esac
done
