#!/bin/bash
# round 11: one segment on one GPU (cuda:1, lock held) from a reference checkpoint.  *[draft -- AI-written, pending review]*
# usage: seg1.sh OUT REFCK FRAMES [IMG=e|f] [extra args...]   (env passes through: NS13_*, EV)
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
out=$1; rc=$2; fr=$3; im=${4:-e}; shift 4
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-4} \
  NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS11_REC=1
if [ $im = e ]; then IMG=/home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img; PX=/dev/shm/w11/prefix_e_fp32.pkl
else IMG=/home/alexlitz/c4_runs/steps_opt/r3_o3.c4img; PX=/dev/shm/w11/prefix_r3_fp32.pkl; fi
rm -rf $out
flock /home/alexlitz/c4_runs/gpu_bench.lock taskset -c 0-7,32-39 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev cuda:1 \
  --ckpt $rc --img $IMG --expect "" --compact --wordhex --frames $fr --ev ${EV:-v13} --pipe --need-gib 8 --chunk ${CHUNK:-16800000} \
  --prefix-cache $PX --out $out "$@" > $out.out 2>&1
grep "NS13" $out.out | cut -c1-200
$PY -c "
import json; j=json.load(open('$out/result.json'))
print(j['exact'], j['frames_equal'], len(j['frames_verified']), j['verified_fps_frames_after_first'], j['stream_sha256'][:8], j['frames_verified'][0]['seg_wall_s'],
      {k:v for k,v in j['ev_stats'].items() if 'safe' in k or 'v13' in k})"
