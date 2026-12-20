#!/bin/bash
# round 6: the final measurements (evaluator v8 + loop v3, drafter process with native slots, native host decode),
# lock held per run.  *[draft -- AI-written, pending review]*
#   one   : e8d9b910 scripted frames 1-10, one GPU (cuda:1), per build: v8 (round 6), then v7 with round 5's loop
#           (same session)
#   two   : two GPUs, persistent workers (frames 0,5,10,15,20 segments), per build
#   walk  : walk_7 frames 1-110, fp32: one GPU; two GPUs through persistent workers
#   hashes: the recorded stream hashes (faithful script 1-25, lean 1-10, steps-opt 1-10), every build
#   ctl   : wrong draft token in the drafter process (native slots); tampered seam through persistent workers
# usage: round6_final.sh what...
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
A=analysis/doom_netspeed
R6=(NS_DRAFT_PROC=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_FAST_SEED=1 NS_LOOP=3)
R5=(NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_LOOP=3)
ch() { case $1 in fp32) echo 8400000 ;; *) echo 4200000 ;; esac; }
serve() {   # KIND start|stop
  if [ "$2" = start ]; then
    env "${R6[@]}" NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 EV=v8 KINDS=$1 $A/round6_runs.sh cuda:1 serve_start
  else
    KINDS=$1 $A/round6_runs.sh cuda:1 serve_stop; sleep 3
  fi
}
for what in "$@"; do
  case $what in
    one)
      for k in fp32 fp64 mixed-plan; do env "${R6[@]}" CHUNK=$(ch $k) EV=v8 TAG=F8 KINDS=$k $A/round6_runs.sh cuda:1 one; done
      for k in fp32 fp64 mixed-plan; do env "${R5[@]}" CHUNK=$(ch $k) EV=v7 TAG=F7 KINDS=$k $A/round6_runs.sh cuda:1 one; done ;;
    two)
      for k in fp32 fp64 mixed-plan; do
        serve $k start
        CHUNK=$(ch $k) EV=v8 TAG=F8 KINDS=$k $A/round6_runs.sh cuda:1 segSV
        serve $k stop
      done ;;
    walk)
      env "${R6[@]}" CHUNK=8400000 EV=v8 TAG=F8 WALK_KIND=fp32 $A/round6_runs.sh cuda:1 walk
      serve fp32 start
      CHUNK=8400000 EV=v8 TAG=F8 KINDS=fp32 $A/round6_runs.sh cuda:1 walk2SV
      serve fp32 stop ;;
    hashes)
      for k in fp32 fp64 mixed-plan; do c=$(ch $k); $A/round6_hash.sh cuda:1 $k:o2:$c $k:lean10:$c $k:s25:$c; done ;;
    ctl)
      env "${R6[@]}" CHUNK=8400000 EV=v8 TAG=F8ctl KINDS=fp32 NS_TAMPER_DRAFT=50000000 $A/round6_runs.sh cuda:1 one
      serve fp32 start
      CHUNK=8400000 EV=v8 TAG=F8ctl KINDS=fp32 $A/round6_runs.sh cuda:1 segSV_tamper
      serve fp32 stop ;;
  esac
done
