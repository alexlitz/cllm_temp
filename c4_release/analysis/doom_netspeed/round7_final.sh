#!/bin/bash
# round 7: the final measurements (evaluator v9 + loop v3, drafter process with native slots, native host decode,
# threaded stream hash), lock held per run.  *[draft -- AI-written, pending review]*
#   one   : e8d9b910 scripted frames 1-10, one GPU (cuda:1), per build: v9 (round 7), then v8 with round 6's loop (same session)
#   two   : two GPUs, persistent workers (frames 0,5,10,15,20 segments), per build
#   hashes: the recorded stream hashes (faithful script 1-25, lean 1-10, steps-opt 1-10), every build
#   ctl   : wrong draft token in the drafter process; tampered seam through persistent workers
# usage: round7_final.sh what...
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
A=analysis/doom_netspeed
export S=/dev/shm/w8ns7 W=/home/alexlitz/c4_runs/wave8_netspeed7 O=$R/$A/results7
R6=(NS_DRAFT_PROC=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_FAST_SEED=1 NS_LOOP=3)
R7=("${R6[@]}" NS_HASH_THREADS=4)
ch() { case $1 in fp32) echo 8400000 ;; *) echo 4200000 ;; esac; }
serve() {   # KIND start|stop
  if [ "$2" = start ]; then
    env "${R7[@]}" NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 EV=v9 KINDS=$1 $A/round6_runs.sh cuda:1 serve_start
  else
    KINDS=$1 $A/round6_runs.sh cuda:1 serve_stop; sleep 3
  fi
}
for what in "$@"; do
  case $what in
    one)
      for k in fp32 fp64 mixed-plan; do env "${R7[@]}" CHUNK=$(ch $k) EV=v9 TAG=F9 KINDS=$k $A/round6_runs.sh cuda:1 one; done
      for k in fp32 fp64 mixed-plan; do env "${R6[@]}" CHUNK=$(ch $k) EV=v8 TAG=F8 KINDS=$k $A/round6_runs.sh cuda:1 one; done ;;
    two)
      for k in fp32 fp64 mixed-plan; do
        serve $k start
        CHUNK=$(ch $k) EV=v9 TAG=F9 KINDS=$k $A/round6_runs.sh cuda:1 segSV
        serve $k stop
      done ;;
    hashes)
      for k in fp32 fp64 mixed-plan; do c=$(ch $k); env "${R7[@]}" EV=v9 $A/round6_hash.sh cuda:1 $k:o2:$c $k:lean10:$c $k:s25:$c; done ;;
    ctl)
      env "${R7[@]}" CHUNK=8400000 EV=v9 TAG=F9ctl KINDS=fp32 NS_TAMPER_DRAFT=50000000 $A/round6_runs.sh cuda:1 one
      serve fp32 start
      CHUNK=8400000 EV=v9 TAG=F9ctl KINDS=fp32 $A/round6_runs.sh cuda:1 segSV_tamper
      serve fp32 stop ;;
  esac
done
