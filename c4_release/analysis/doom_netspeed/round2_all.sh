#!/bin/bash
# round 2, final evaluator: steps-opt image timing (one GPU per build), two-GPU segments, then the gate runs.
# *[draft -- AI-written, pending review]*
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
S=/dev/shm/w8ns2; W=/home/alexlitz/c4_runs/wave8_netspeed2; O=$R/analysis/doom_netspeed/results2
IMG=/home/alexlitz/c4_runs/steps_opt/lean_hot2_o2.c4img
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
o2() {   # KIND DEV CHUNK
  n=o2v4_$1
  $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $1 --dev $2 --ckpt $S/refck_o2/frame00_read.pkl --img $IMG \
      --expect "" --planar --compact --frames 10 --ev v4 --pipe --need-gib 8 --chunk $3 --prefix-cache $S/prefix_o2_$1.pkl \
      --out $S/$n > $W/$n.out 2>&1
  cp $S/$n/result.json $O/o2_$1_v4pipe.json; cp $S/$n/log.jsonl $O/o2_$1_v4pipe_log.jsonl; rm -rf $S/$n
}
echo "phase A $(date)"
( o2 fp32 cuda:1 3150000; o2 mixed-plan cuda:1 2100000 ) &
o2 fp64 cuda:0 2100000
wait
echo "phase B $(date)"
for spec in fp32:3150000 fp64:2100000 mixed-plan:2100000; do
  k=${spec%:*}; c=${spec#*:}
  $PY -m c4_min.minparam_frames.fast_segments --kind $k --bounds 0,5,10 --devs cuda:1,cuda:0 --ev v4 --chunk $c \
      --img $IMG --expect "" --compact --planar --refck $S/refck_o2 --prefix-cache $S/prefix_o2_$k.pkl \
      --out $S/seg_o2_$k > $W/seg_o2_$k.out 2>&1
  cp $S/seg_o2_$k/result.json $O/segments_o2_${k}_0-5-10.json
  for i in 0 1; do cp $S/seg_o2_$k/seg$i/result.json $O/segments_o2_${k}_seg$i.json; done
  rm -rf $S/seg_o2_$k
done
echo "phase C $(date)"
./analysis/doom_netspeed/gate_runs.sh v4 cuda:0 fp32:s25:3150000 fp32:lean10:3150000 mixed-plan:lean10:2100000 > $W/chainC0.out 2>&1 &
./analysis/doom_netspeed/gate_runs.sh v4 cuda:1 fp64:s25:2100000 mixed-plan:s25:2100000 fp64:lean10:2100000 > $W/chainC1.out 2>&1
wait
echo "done $(date)"
