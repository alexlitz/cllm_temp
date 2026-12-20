#!/bin/bash
# round 6 (evaluator v8 + loop v3, drafter process with native slots, native host decode): Doom stream-hash reproductions through the networks, one GPU each.
# usage: [NOLOCK=1] [EV=v6] [LOOP=3] round5_hash.sh DEV KIND:WHAT:CHUNK ...
#   WHAT = o2 (steps-opt dd7124e4 frames 1-10, recorded c86a3753...) | s25 (faithful script 1-25, 8c883187...) |
#          lean10 (lean frames 1-10, 05749b3d...)
# *[draft -- AI-written, pending review]*
DEV=$1; shift
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=${S:-/dev/shm/w8ns6}; W=${W:-/home/alexlitz/c4_runs/wave8_netspeed6}; O=${O:-$R/analysis/doom_netspeed/results6}
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
EV=${EV:-v8}; LOOP=${LOOP:-3}
mkdir -p $O $W
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NS_LOOP=$LOOP NS_DRAFT_PROC=${NS_DRAFT_PROC:-1} NS_FAST_SEED=${NS_FAST_SEED:-1} NS_DRAFT_NATIVE=${NS_DRAFT_NATIVE:-1} NS_HOST_NATIVE=${NS_HOST_NATIVE:-1}
for spec in "$@"; do
  IFS=: read KIND WHAT CHUNK <<< "$spec"
  name=${WHAT}${EV}l${LOOP}_$KIND
  case $WHAT in
    o2) A=(--ckpt /home/alexlitz/c4_runs/steps_opt/refck_hot2_o2/frame00_read.pkl --img /home/alexlitz/c4_runs/steps_opt/lean_hot2_o2.c4img
           --expect "" --planar --compact --frames 10 --prefix-cache $S/prefix_o2_$KIND.pkl) ;;
    s25) A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl --frames 25 --prefix-cache $S/prefix_s25_$KIND.pkl) ;;
    lean10) A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck_oml_compact/frame00_read.pkl
               --img /home/alexlitz/c4_runs/frames_doom_faithful/lean/fid_out_mem_loop.c4img --expect "" --planar --compact --frames 10
               --prefix-cache $S/prefix_lean_$KIND.pkl) ;;
  esac
  rm -rf $S/$name
  $( [ "$NOLOCK" = 1 ] || echo flock $LOCK ) $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev $DEV "${A[@]}" --ev $EV --pipe \
      --need-gib 8 --chunk $CHUNK --out $S/$name > $W/$name.out 2>&1
  cp $S/$name/result.json $O/e1m1_${name}.json 2>/dev/null
  cp $S/$name/log.jsonl $O/e1m1_${name}_log.jsonl 2>/dev/null
  rm -rf $S/$name
  tail -c 300 $W/$name.out; echo
done
