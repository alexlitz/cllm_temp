#!/bin/bash
# round 3 (evaluator v5): Doom runs through the networks, one GPU each, holding the bench lock per run.
# usage: [NOLOCK=1] round3_runs.sh DEV KIND:WHAT:CHUNK ...   WHAT = o2 (steps-opt frames 1-10) | s25 (faithful
# script 1-25) | lean10.  NOLOCK=1: do not hold the bench lock (correctness runs sharing the GPU; rates not clean)
# *[draft -- AI-written, pending review]*
DEV=$1; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=/dev/shm/w8ns3; W=/home/alexlitz/c4_runs/wave8_netspeed3; O=$R/analysis/doom_netspeed/results3
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for spec in "$@"; do
  IFS=: read KIND WHAT CHUNK <<< "$spec"
  name=${WHAT}v5_$KIND
  case $WHAT in
    o2) A=(--ckpt /home/alexlitz/c4_runs/steps_opt/refck_hot2_o2/frame00_read.pkl --img /home/alexlitz/c4_runs/steps_opt/lean_hot2_o2.c4img
           --expect "" --planar --compact --frames 10 --prefix-cache $S/prefix_o2_$KIND.pkl) ;;
    s25) A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl --frames 25 --prefix-cache $S/prefix_s25_$KIND.pkl) ;;
    lean10) A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck_oml_compact/frame00_read.pkl
               --img /home/alexlitz/c4_runs/frames_doom_faithful/lean/fid_out_mem_loop.c4img --expect "" --planar --compact --frames 10
               --prefix-cache $S/prefix_lean_$KIND.pkl) ;;
  esac
  rm -rf $S/$name
  $( [ "$NOLOCK" = 1 ] || echo flock $LOCK ) $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev $DEV "${A[@]}" --ev v5 --pipe --need-gib 8 \
      --chunk $CHUNK --out $S/$name > $W/$name.out 2>&1
  cp $S/$name/result.json $O/e1m1_${name}.json 2>/dev/null
  cp $S/$name/log.jsonl $O/e1m1_${name}_log.jsonl 2>/dev/null
  rm -rf $S/$name
  tail -c 300 $W/$name.out
done
