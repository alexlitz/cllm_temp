#!/bin/bash
# round 10 runs: Doom scripted frames through evaluator EV (default v11) with loop v4 (fast draft, 32-byte records;
# v11: records mode NS11_REC=1 -- no token tensor, the predictions compared inside the kernels), one GPU (DEV, lock
# held) or two GPUs (persistent workers, segments).  *[draft -- AI-written, pending review]*
# usage: [EV=v11] [TAG=x] [REC=1] runs9.sh DEV what...
#   e10:   e8d9b910 scripted frames 1-10        f10:  ff751b71 scripted frames 1-10
#   two_e: two GPUs, e8d9b910 frames 1-20 as two 10-frame segments (persistent workers on cuda:1 + cuda:0)
#   two_f: the same on ff751b71 (needs refck_r3 frames 0 and 10)
#   hashes: the recorded streams (steps-opt dd7124e4 1-10, lean 1-10, faithful script 1-25) through EV, loop v3
#   tamper_e / tamperseam_e: the wrong-record control / the tampered-seam control
DEV=$1; shift
D=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$D/../.." && pwd)
cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w10}; W=${W:-/home/alexlitz/c4_runs/wave10_netspeed12}; O=${O:-$D/results10}
EV=${EV:-v12}; CHUNK=${CHUNK:-8400000}; TAG=${TAG:-$EV}
mkdir -p $O $W
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=4 NS_LOOP=${NS_LOOP:-4} NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=${REC:-1}
E=(--img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img --expect "" --compact --wordhex)
F=(--img /home/alexlitz/c4_runs/steps_opt/r3_o3.c4img --expect "" --compact --wordhex)
one() {   # NAME REFCK PREFIX FRAMES ARGS...
  n=$1; rc=$2; px=$3; fr=$4; shift 4
  rm -rf $S/$n
  flock $LOCK $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV --ckpt $rc/frame00_read.pkl "$@" \
      --frames $fr --ev $EV --pipe --need-gib 8 --chunk $CHUNK --prefix-cache $px --out $S/$n > $W/$n.out 2>&1
  cp $S/$n/result.json $O/$n.json; cp $S/$n/log.jsonl $O/${n}_log.jsonl; rm -rf $S/$n
  tail -c 500 $W/$n.out; echo
}
two() {   # NAME REFCK PREFIX ARGS...
  n=$1; rc=$2; px=$3; shift 3
  for d in cuda:1 cuda:0; do
    sd=$S/serve_${d/:/}; rm -rf $sd; mkdir -p $sd
    NS_FD_SPARE_NEXT=1 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 nohup $PY -m c4_min.minparam_frames.e1m1_faithful gpu-serve --kind fp32 --dev $d --ev $EV --jobs $sd --out $S/x \
        "${WA[@]}" --prefix-cache $px \
        > $W/serve_${n}_${d/:/}.out 2>&1 &
  done
  for d in cuda1 cuda0; do while [ ! -f $S/serve_$d/ready.json ]; do sleep 0.5; done; done
  rm -rf $S/seg_$n
  NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds ${BOUNDS:-0,10,20} \
      --devs cuda:1,cuda:0 --ev $EV --chunk $CHUNK "$@" --refck $rc --prefix-cache $px --out $S/seg_$n \
      --serve $S/serve_cuda1,$S/serve_cuda0 > $W/seg_$n.out 2>&1
  cp $S/seg_$n/result.json $O/segments_$n.json
  for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; done
  rm -rf $S/seg_$n
  touch $S/serve_cuda1/stop $S/serve_cuda0/stop
  tail -c 700 $W/seg_$n.out; echo
}
for what in "$@"; do
  case $what in
    e10) one e10_${TAG} $S/refck_e $S/prefix_e_fp32.pkl 10 "${E[@]}" ;;
    f10) one f10_${TAG} $S/refck_r3 $S/prefix_r3_fp32.pkl 10 "${F[@]}" ;;
    tamper_e) NS_TAMPER_DRAFT=50000001 one e10tamper_${TAG} $S/refck_e $S/prefix_e_fp32.pkl 3 "${E[@]}" ;;
    walk) WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
      one walk110_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl 110 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk2) WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json; WA=("${E[@]}" --keys walk_7)
      BOUNDS=${BOUNDS:-0,55,110} two walk2_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl "${E[@]}" --keys walk_7 --want $WANT7 ;;
    two_e) WA=("${E[@]}"); two two_e_${TAG} $S/refck_e $S/prefix_e_fp32.pkl "${E[@]}" ;;
    two_f) WA=("${F[@]}"); two two_f_${TAG} $S/refck_r3 $S/prefix_r3_fp32.pkl "${F[@]}" ;;
    tamperseam_e) WA=("${E[@]}"); two tamperseam_e_${TAG} $S/refck_e $S/prefix_e_fp32.pkl "${E[@]}" --tamper-seam 1 ;;
    hashes)
      S=$S W=$W O=$O EV=$EV NS_LOOP=3 NS11_REC=0 "$D/round6_hash.sh" $DEV fp32:o2:8400000 fp32:lean10:8400000 fp32:s25:8400000 ;;
  esac
done
