#!/bin/bash
# round 5 (copy of round4_partA.sh with round-5 paths): the round-2 fewer-steps image e8d9b910 (DOOM_STEPS_OPT.md §8, word-hex frame line) through
# evaluator EV (default v5) with the pipelined loop; every token checked.  *[draft -- AI-written, pending review]*
#   one:    scripted frames 1-10, one GPU (DEV), per build
#   segPP / segLL: two GPUs, segment-parallel, one process per segment (0,5,10) / long-lived workers (0,5,10,15,20)
#   walk:   walk_7 frames 1-110 on KIND (WALK_KIND, default fp32), one GPU (DEV); frames == the faithful image's
# usage: [EV=v5] [TAG=a] [KINDS="fp32 fp64 mixed-plan"] round5_runs.sh DEV what...
DEV=$1; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=${S:-/dev/shm/w8ns5}; W=/home/alexlitz/c4_runs/wave8_netspeed5; O=$R/analysis/doom_netspeed/results5
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
IMG=/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img
EV=${EV:-v5}; TAG=${TAG:-$EV}; KINDS=${KINDS:-"fp32 fp64 mixed-plan"}
mkdir -p $O $W
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
chunk() { if [ -n "$CHUNK" ]; then echo $CHUNK; else case $1 in fp32) echo 4200000 ;; *) echo 3150000 ;; esac; fi; }
COM=(--img $IMG --expect "" --compact --wordhex)
seg() {   # KIND BOUNDS NAME EXTRA...
  k=$1; b=$2; n=$3; shift 3
  rm -rf $S/seg_$n
  flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind $k --bounds $b --devs cuda:1,cuda:0 --ev $EV \
      --chunk $(chunk $k) "${COM[@]}" --refck $S/refck_e --prefix-cache $S/prefix_e_$k.pkl \
      --out $S/seg_$n "$@" > $W/seg_$n.out 2>&1
  cp $S/seg_$n/result.json $O/segments_$n.json 2>/dev/null
  for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; done
  rm -rf $S/seg_$n
  tail -c 600 $W/seg_$n.out; echo
}
for what in "$@"; do
  case $what in
    one)
      for k in $KINDS; do
        n=e10_${TAG}_$k
        rm -rf $S/$n
        flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $k --dev $DEV --ckpt $S/refck_e/frame00_read.pkl \
            "${COM[@]}" --frames 10 --ev $EV --pipe --need-gib 8 --chunk $(chunk $k) \
            --prefix-cache $S/prefix_e_$k.pkl --out $S/$n > $W/$n.out 2>&1
        cp $S/$n/result.json $O/$n.json; cp $S/$n/log.jsonl $O/${n}_log.jsonl; rm -rf $S/$n
        tail -c 400 $W/$n.out; echo
      done ;;
    segPP) for k in $KINDS; do seg $k 0,5,10 PP_${TAG}_$k; done ;;
    segLL) for k in $KINDS; do seg $k 0,5,10,15,20 LL_${TAG}_$k --long-lived; done ;;
    segLL_tamper) for k in $KINDS; do seg $k 0,5,10 LLtamper_${TAG}_$k --long-lived --tamper-seam 1; done ;;
    walk)
      k=${WALK_KIND:-fp32}; n=walk110_${TAG}_$k
      rm -rf $S/$n
      flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $k --dev $DEV --ckpt $S/refck_e_walk7/frame00_read.pkl \
          "${COM[@]}" --keys walk_7 --want $R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json --frames 110 \
          --ev $EV --pipe --need-gib 8 --chunk $(chunk $k) --prefix-cache $S/prefix_e_$k.pkl --out $S/$n > $W/$n.out 2>&1
      cp $S/$n/result.json $O/$n.json; cp $S/$n/log.jsonl $O/${n}_log.jsonl; rm -rf $S/$n
      tail -c 400 $W/$n.out; echo ;;
  esac
done
