#!/bin/bash
# round 3 (evaluator v5): clean timing runs, lock held per run.  *[draft -- AI-written, pending review]*
#   o2:   steps-opt image frames 1-10, one GPU (DEV), per build
#   segLL / segPP: two GPUs, segment-parallel, long-lived workers (0,5,10,15,20) / one process per segment (0,5,10)
#   ctl:  negative controls on the Doom path (tampered seam, long-lived; wrong draft token)
# usage: round3_timing.sh DEV what...   (what: o2 segLL segPP ctl)
DEV=$1; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=/dev/shm/w8ns3; W=/home/alexlitz/c4_runs/wave8_netspeed3; O=$R/analysis/doom_netspeed/results3
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
IMG=/home/alexlitz/c4_runs/steps_opt/lean_hot2_o2.c4img
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
chunk() { case $1 in fp32) echo 4200000 ;; *) echo 3150000 ;; esac; }
seg() {   # KIND BOUNDS TAG EXTRA...
  k=$1; b=$2; tag=$3; shift 3
  rm -rf $S/seg_$tag
  flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind $k --bounds $b --devs cuda:1,cuda:0 --ev v5 \
      --chunk $(chunk $k) --img $IMG --expect "" --compact --planar --refck $S/refck_o2 --prefix-cache $S/prefix_o2_$k.pkl \
      --out $S/seg_$tag "$@" > $W/seg_$tag.out 2>&1
  cp $S/seg_$tag/result.json $O/segments_$tag.json 2>/dev/null
  for f in $S/seg_$tag/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${tag}_$i.json; done
  rm -rf $S/seg_$tag
  tail -c 400 $W/seg_$tag.out
}
for what in "$@"; do
  case $what in
    o2)
      for k in fp32 fp64 mixed-plan; do
        n=o2v5_$k
        rm -rf $S/$n
        flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $k --dev $DEV --ckpt $S/refck_o2/frame00_read.pkl \
            --img $IMG --expect "" --planar --compact --frames 10 --ev v5 --pipe --need-gib 8 --chunk $(chunk $k) \
            --prefix-cache $S/prefix_o2_$k.pkl --out $S/$n > $W/$n.out 2>&1
        cp $S/$n/result.json $O/o2_${k}_v5pipe.json; cp $S/$n/log.jsonl $O/o2_${k}_v5pipe_log.jsonl; rm -rf $S/$n
        tail -c 300 $W/$n.out
      done ;;
    segLL) for k in fp32 fp64 mixed-plan; do seg $k 0,5,10,15,20 LL_$k --long-lived; done ;;
    segPP) for k in fp32 fp64 mixed-plan; do seg $k 0,5,10 PP_$k; done ;;
    ctl)
      seg fp32 0,5,10 LLtamper_fp32 --long-lived --tamper-seam 1
      n=draftctl_fp32; rm -rf $S/$n
      NS_TAMPER_DRAFT=50000000 flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV \
          --ckpt $S/refck_o2/frame00_read.pkl --img $IMG --expect "" --planar --compact --frames 1 --ev v5 --pipe \
          --need-gib 8 --chunk 4200000 --prefix-cache $S/prefix_o2_fp32.pkl --out $S/$n > $W/$n.out 2>&1
      cp $S/$n/result.json $O/${n}.json; rm -rf $S/$n
      tail -c 300 $W/$n.out ;;
  esac
done
