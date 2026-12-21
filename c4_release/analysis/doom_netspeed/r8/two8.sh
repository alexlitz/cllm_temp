#!/bin/bash
# round 8: two GPUs, segment-parallel through persistent v10 workers (cuda:1 + cuda:0), e8d9b910 frames 1-20 as two
# 10-frame segments (bounds 0,10,20), every seam checked.  *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$D/../.." && pwd)
cd "$R"
export S=${S:-/dev/shm/w8ns8} W=${W:-/home/alexlitz/c4_runs/wave8_netspeed8} O=${O:-$D/results8}
export NS_DRAFT_PROC=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_FAST_SEED=1 NS_LOOP=3 NS_HASH_THREADS=4 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
EV=v10 KINDS=fp32 "$D/round6_runs.sh" cuda:1 serve_start
n=SV10_${EV:-v10}_fp32
rm -rf $S/seg_$n
flock /home/alexlitz/c4_runs/gpu_bench.lock $PY -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds 0,10,20 \
    --devs cuda:1,cuda:0 --ev v10 --chunk 8400000 --img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img --expect "" --compact \
    --wordhex --refck $S/refck_e --prefix-cache $S/prefix_e_fp32.pkl --out $S/seg_$n \
    --serve $S/serve_fp32_cuda1,$S/serve_fp32_cuda0 > $W/seg_$n.out 2>&1
cp $S/seg_$n/result.json $O/segments_$n.json
for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; done
rm -rf $S/seg_$n
KINDS=fp32 "$D/round6_runs.sh" cuda:1 serve_stop
tail -c 700 $W/seg_$n.out
