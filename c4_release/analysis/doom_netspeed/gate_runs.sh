#!/bin/bash
# gate (c) runs for an evaluator, one GPU, in sequence: KIND:WHAT:CHUNK ... (WHAT = s25 | lean10)
# usage: gate_runs.sh EV DEV KIND:WHAT:CHUNK...   (checkpoints on tmpfs; result JSONs + logs copied to results2)
# *[draft -- AI-written, pending review]*
EV=$1; DEV=$2; shift 2
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=/dev/shm/w8ns2; W=/home/alexlitz/c4_runs/wave8_netspeed2; O=$R/analysis/doom_netspeed/results2
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for spec in "$@"; do
  IFS=: read KIND WHAT CHUNK <<< "$spec"
  name=${WHAT}${EV}_$KIND
  if [ $WHAT = s25 ]; then
    A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl --frames 25)
  else
    A=(--ckpt /home/alexlitz/c4_runs/frames_doom_faithful/refck_oml_compact/frame00_read.pkl
       --img /home/alexlitz/c4_runs/frames_doom_faithful/lean/fid_out_mem_loop.c4img --expect "" --planar --compact --frames 10)
  fi
  $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev $DEV "${A[@]}" --ev $EV --pipe --need-gib 8 \
      --chunk $CHUNK --out $S/$name > $W/$name.out 2>&1
  cp $S/$name/result.json $O/e1m1_${name}.json 2>/dev/null
  cp $S/$name/log.jsonl $O/e1m1_${name}_log.jsonl 2>/dev/null
  rm -f $S/$name/ckpt.pkl
  tail -c 300 $W/$name.out
done
