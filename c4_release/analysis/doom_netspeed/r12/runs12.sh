#!/bin/bash
# round 12 runs: Doom frames through evaluator EV (default v14) with loop v4 (fast draft, 32-byte records, records mode),
# one GPU (cuda:1, lock held) or two GPUs with WPG persistent workers per GPU (one segment each, concurrent on a GPU:
# while one worker's host is busy the other's kernels run), each worker and its drafter pinned to its own cores.
# *[draft -- AI-written, pending review]*
# usage: [EV=v14] [TAG=x] [WPG=1] [HP=1 hash threads on their own CCD] [DP=1 drafter off the worker CCD] [HA=1 async hash] runs12.sh what...
#   w20 / w20f:       walk_7 1-FR (default 20), one GPU;  w1s / w2s: one / two served workers, 28 / 55 frames
#   walk1 / walk1f:   walk_7 1-110, ONE served (warm) worker: decode and with start-up
#   e10 / f10:        e8d9b910 / ff751b71 scripted frames 1-10, one GPU
#   walk / walkf:     walk_7 1-110 on e8d9b910 / ff751b71, one GPU
#   walk2 / walk2f:   walk_7 1-110 on two GPUs (segments: WPG=1 -> 0,55,110; WPG=2 -> 0,28,55,83,110)
#   two_e / two_f:    scripted 1-24 on two GPUs (WPG=1 -> 0,12,24; WPG=2 -> 0,5,12,20,24)
#   tamperseam_e:     the tampered-seam control (two GPUs)
D=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$D/../.." && pwd)
cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
LOCK=/home/alexlitz/c4_runs/gpu_bench.lock
S=${S:-/dev/shm/w14}; W=${W:-/home/alexlitz/c4_runs/wave13_netspeed14}; O=${O:-$D/results12}
EV=${EV:-v14}; CHUNK=${CHUNK:-16800000}; TAG=${TAG:-$EV}; WPG=${WPG:-1}
mkdir -p $O $W
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=${NS_LOOP:-4} NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=${REC:-1} NS14_HASH_ASYNC=${HA:-1}
E=(--img /home/alexlitz/c4_runs/steps_opt/r2_e_o2.c4img --expect "" --compact --wordhex)
F=(--img /home/alexlitz/c4_runs/steps_opt/r3_o3.c4img --expect "" --compact --wordhex)
WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
# cores: worker w on CCD w (8 cores + their SMT siblings); one GPU runs use CCD 0
cores() { echo "$((8 * $1))-$((8 * $1 + 7)),$((32 + 8 * $1))-$((32 + 8 * $1 + 7))"; }
# hash threads of worker w: CCD 2 + w (8 physical cores), NS_HASH_THREADS=8 (HP=0: the worker's own cores, as round 11)
hcores() { [ "${HP:-1}" = 1 ] && echo "$((16 + 8 * ($1 % 2)))-$((16 + 8 * ($1 % 2) + 7))" || echo ""; }
# drafter of worker w (DP=1): the SMT siblings of its hash threads' cores (off the worker's own CCD); DP=0: with the worker
dcores() { [ "${DP:-1}" = 1 ] && echo "$((48 + 8 * ($1 % 2)))-$((48 + 8 * ($1 % 2) + 7))" || echo ""; }
one() {   # NAME REFCK PREFIX FRAMES ARGS...
  n=$1; rc=$2; px=$3; fr=$4; shift 4
  rm -rf $S/$n
  NS14_DRAFT_CPUS=$(dcores 0) NS14_HASH_CPUS=$(hcores 0) flock $LOCK taskset -c $(cores 0) $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev cuda:1 \
      --ckpt $rc/frame00_read.pkl "$@" --frames $fr --ev $EV --pipe --need-gib 8 --chunk $CHUNK --prefix-cache $px \
      --out $S/$n > $W/$n.out 2>&1
  cp $S/$n/result.json $O/$n.json; cp $S/$n/log.jsonl $O/${n}_log.jsonl; rm -rf $S/$n
  tail -c 400 $W/$n.out; echo
}
two() {   # NAME REFCK PREFIX BOUNDS ARGS...
  n=$1; rc=$2; px=$3; bd=$4; shift 4
  devs=(); sds=(); w=${W0:-0}
  for r in $(seq 1 $WPG); do for d in ${DEVS:-cuda:1 cuda:0}; do
    sd=$S/serve_$w; rm -rf $sd; mkdir -p $sd
    NS14_DRAFT_CPUS=$(dcores $w) NS14_HASH_CPUS=$(hcores $w) NS_FD_SPARE_NEXT=1 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 nohup taskset -c $(cores $w) $PY -m c4_min.minparam_frames.e1m1_faithful \
        gpu-serve --kind fp32 --dev $d --ev $EV --jobs $sd --out $S/x "${WA[@]}" --prefix-cache $px \
        > $W/serve_${n}_$w.out 2>&1 &
    devs+=($d); sds+=($sd); w=$((w + 1))
  done; done
  for sd in "${sds[@]}"; do while [ ! -f $sd/ready.json ]; do sleep 0.5; done; done
  rm -rf $S/seg_$n
  DL=$(IFS=,; echo "${devs[*]}"); SL=$(IFS=,; echo "${sds[*]}")
  NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 flock $LOCK $PY -m c4_min.minparam_frames.fast_segments --kind fp32 --bounds $bd \
      --devs $DL --ev $EV --chunk $CHUNK "$@" --refck $rc --prefix-cache $px --out $S/seg_$n --serve $SL > $W/seg_$n.out 2>&1
  cp $S/seg_$n/result.json $O/segments_$n.json
  for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; done
  rm -rf $S/seg_$n
  for sd in "${sds[@]}"; do touch $sd/stop; done
  sleep 2
  tail -c 600 $W/seg_$n.out; echo
}
WB=$([ $WPG = 1 ] && echo 0,55,110 || echo 0,28,55,83,110)
SB=$([ $WPG = 1 ] && echo 0,12,24 || echo 0,5,12,20,24)
for what in "$@"; do
  case $what in
    e10) one e10_${TAG} $S/refck_e $S/prefix_e_fp32.pkl 10 "${E[@]}" ;;
    f10) one f10_${TAG} $S/refck_r3 $S/prefix_r3_fp32.pkl 10 "${F[@]}" ;;
    w20) one walk20_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl ${FR:-20} "${E[@]}" --keys walk_7 --want $WANT7 ;;
    w20f) one walkf20_${TAG} $S/refck_r3_walk7 $S/prefix_r3_fp32.pkl ${FR:-20} "${F[@]}" --keys walk_7 --want $WANT7 ;;
    w1s) WA=("${E[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk1s_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl 0,28 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    w2s) WA=("${E[@]}" --keys walk_7); two walk2s_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl 0,28,55 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk) one walk110_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl 110 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walkf) one walkf110_${TAG} $S/refck_r3_walk7 $S/prefix_r3_fp32.pkl 110 "${F[@]}" --keys walk_7 --want $WANT7 ;;
    walk1) WA=("${E[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk1_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl 0,110 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk1f) WA=("${F[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk1f_${TAG} $S/refck_r3_walk7 $S/prefix_r3_fp32.pkl 0,110 "${F[@]}" --keys walk_7 --want $WANT7 ;;
    walk2) WA=("${E[@]}" --keys walk_7); two walk2_${TAG} $S/refck_e_walk7 $S/prefix_e_fp32.pkl $WB "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk2f) WA=("${F[@]}" --keys walk_7); two walk2f_${TAG} $S/refck_r3_walk7 $S/prefix_r3_fp32.pkl $WB "${F[@]}" --keys walk_7 --want $WANT7 ;;
    two_e) WA=("${E[@]}"); two two_e_${TAG} $S/refck_e $S/prefix_e_fp32.pkl $SB "${E[@]}" ;;
    two_f) WA=("${F[@]}"); two two_f_${TAG} $S/refck_r3 $S/prefix_r3_fp32.pkl $SB "${F[@]}" ;;
    tamperseam_e) WA=("${E[@]}"); two tamperseam_e_${TAG} $S/refck_e $S/prefix_e_fp32.pkl $SB "${E[@]}" --tamper-seam 1 ;;
  esac
done
