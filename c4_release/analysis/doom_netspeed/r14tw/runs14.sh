#!/bin/bash
# round 14 (two-worker attribution): runs13q.sh with the core sets as parameters: WC="0-7,32-39" (worker w: WC shifted by 8w and its SMT siblings (KIND = fp64 | mixed-plan | fp32) and the image / key set of
# runs13q.sh (coordinator, 2026-12-23): runs13.sh with the bench lock overridable (LOCKQ), for a coordinated quiet window in which
# every other GPU user is frozen and LOCK1 replaces cuda:1's lock: the two lock files must differ (flock A flock A deadlocks). *[draft -- AI-written, pending review]*
# the faithful image (FAITH=1: analysis/doom_fidelity/doom_fidelity.c4img, no --compact / --wordhex).
# *[draft -- AI-written, pending review]*
#   as runs13q.sh; overrides: WC=base cpu of worker 0 (default 0), HC=base cpu of hash 0 (default 16), DC=base cpu of drafter 0 (default 48), STEP=8 (cores per group);
#   DC="" : the drafter unpinned (inherits the worker taskset).  Same commands otherwise; no evaluator code differs. *[draft -- AI-written, pending review]*
#   w20 / w20f:       walk_7 1-FR (default 20), one GPU, e8d9b910 / ff751b71
#   walk / walkf:     walk_7 1-110 on e8d9b910 / ff751b71, one GPU
#   walk1 / walk1f:   walk_7 1-110, ONE served (warm) worker: decode and with start-up
#   walk2 / walk2f:   walk_7 1-110 on two GPUs (two served workers, segments 0,55,110)
#   e10:              e8d9b910 scripted frames 1-10, one GPU
#   fs25:             the FAITHFUL image, scripted frames 1-25, one GPU (recorded stream hash 8c883187...)
#   fa20 / fa2:       the FAITHFUL image, walk_7 1-FR one GPU / walk_7 1-110 on two GPUs
D=$(cd "$(dirname "$0")/.." && pwd)
R=$(cd "$D/../.." && pwd)
cd "$R"
# (portable) the machine-specific pieces are environment overrides; the defaults are the box the published numbers were taken on:
#   PY python with torch and CUDA | IMGDIR the folder holding r2_e_o2.c4img (e8d9b910) and r3_o3.c4img (ff751b71) | LOCKDIR the folder of
#   the two bench lock files | STEP CPUs per core group, SIB the first SMT sibling of CPU 0 (SIB= : no siblings pinned)
PY=${PY:-$([ -x /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 ] && echo /home/alexlitz/.pyenv/versions/3.12.6/bin/python3 || command -v python3)}
LOCK=${LOCKQ:-${LOCKDIR:-/home/alexlitz/c4_runs}/gpu_bench.lock}
S=${S:-/dev/shm/w14f}; W=${W:-/home/alexlitz/c4_runs/wave14_netspeed_fp64_mixed}; O=${O:-$D/results13}
KIND=${KIND:-fp64}; K=${KIND%-plan}
EV=${EV:-v14}; CHUNK=${CHUNK:-16800000}; TAG=${TAG:-$EV}; DEV1=${DEV1:-cuda:1}
mkdir -p $O $W
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS12_SEEDPROF=${NS12_SEEDPROF:-0} NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=${NS_LOOP:-4} NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
export NS11_REC=${REC:-1} NS14_HASH_ASYNC=${HA:-1}
IMGDIR=${IMGDIR:-$R/analysis/doom_steps_opt/images}      # (portable) the committed copies of the measured images (same bytes)
E=(--img $IMGDIR/r2_e_o2.c4img --expect "" --compact --wordhex)
F=(--img $IMGDIR/r3_o3.c4img --expect "" --compact --wordhex)
WANT7=$R/analysis/doom_steps_opt/results/gate_faithful_walk7_1100.json
# core sets (round 14): worker w on WC + 8w .. +7 and their SMT siblings (+32); hash w on HC + 8 (w % 2) .. (HP=0: the worker's own cores);
# drafter w on DC + 8 (w % 2) .. (DC="": unpinned, inherits the worker's taskset; DP=0: as DC="").  Defaults = runs13q.sh.
WC=${WC:-0}; HC=${HC:-16}; DC=${DC-48}
# (portable) STEP and SIB are variables: STEP=8 SIB=32 is the layout measured; HC= or DC= leaves that part unpinned
STEP=${STEP:-8}; SIB=${SIB-32}
rng() { echo "$(($1 + STEP * $2))-$(( $1 + STEP * $2 + STEP - 1))"; }
sib() { if [ -n "$SIB" ] && [ "$SIB" != 0 ]; then echo ",$(rng $(($1 + SIB)) $2)"; fi; }
cores() { echo "$(rng $WC $1)$(sib $WC $1)"; }
hcores() { if [ "${HP:-1}" = 1 ] && [ -n "$HC" ]; then echo "$(rng $HC $(($1 % 2)))"; else echo ""; fi; }
dcores() { if [ "${DP:-1}" = 1 ] && [ -n "$DC" ]; then echo "$(rng $DC $(($1 % 2)))"; else echo ""; fi; }
one() {   # NAME REFCK PREFIX FRAMES ARGS...
  n=$1; rc=$2; px=$3; fr=$4; shift 4
  rm -rf $S/$n
  NS14_DRAFT_CPUS=$(dcores 0) NS14_HASH_CPUS=$(hcores 0) flock $LOCK bash $D/r13/paused.sh taskset -c $(cores 0) $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev $DEV1 \
      --ckpt $rc/frame00_read.pkl "$@" --frames $fr --ev $EV --pipe --need-gib ${NEED:-8} --chunk $CHUNK --prefix-cache $px \
      --out "$S/$n" > "$W/$n.out" 2>&1 || return 1
  cp "$S/$n/result.json" "$O/$n.json" || return 1
  cp "$S/$n/log.jsonl" "$O/${n}_log.jsonl" || return 1
  rm -rf "$S/$n"
  tail -c 400 $W/$n.out; echo
}
two() {   # NAME REFCK PREFIX BOUNDS ARGS...
  n=$1; rc=$2; px=$3; bd=$4; shift 4
  devs=(); sds=(); pids=(); w=${W0:-0}
  for d in ${DEVS:-cuda:1 cuda:0}; do
    sd=$S/serve_$w; rm -rf $sd; mkdir -p $sd
    NS14_DRAFT_CPUS=$(dcores $w) NS14_HASH_CPUS=$(hcores $w) NS_FD_SPARE_NEXT=1 NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 nohup taskset -c $(cores $w) $PY -m c4_min.minparam_frames.e1m1_faithful \
        gpu-serve --kind $KIND --dev $d --ev $EV --jobs $sd --out $S/x "${WA[@]}" --prefix-cache $px \
        > $W/serve_${n}_$w.out 2>&1 &
    pids+=($!); devs+=($d); sds+=($sd); w=$((w + 1))
  done
  for i in "${!sds[@]}"; do
    while [ ! -f ${sds[$i]}/ready.json ]; do kill -0 ${pids[$i]} 2>/dev/null || { echo "worker $i died"; tail -5 $W/serve_${n}_$i.out; return 1; }; sleep 0.5; done
  done
  rm -rf $S/seg_$n
  DL=$(IFS=,; echo "${devs[*]}"); SL=$(IFS=,; echo "${sds[*]}")
  # (two GPUs: cuda:1 is also the GPU of other agents' long correctness runs -- its lock is taken as well)
  NS_PREFIX_MEMO=1 NS_NO_FINAL_CKPT=1 flock ${LOCK1:-${LOCKDIR:-/home/alexlitz/c4_runs}/gpu1_long.lock} flock $LOCK bash $D/r13/paused.sh $PY -m c4_min.minparam_frames.fast_segments --kind $KIND --bounds $bd \
      --devs $DL --ev $EV --chunk $CHUNK "$@" --refck $rc --prefix-cache $px --out $S/seg_$n --serve $SL > $W/seg_$n.out 2>&1
  cp $S/seg_$n/result.json $O/segments_$n.json
  for f in $S/seg_$n/seg*/result.json; do i=$(basename $(dirname $f)); cp $f $O/segments_${n}_$i.json; done
  rm -rf $S/seg_$n
  for sd in "${sds[@]}"; do touch $sd/stop; done
  for p in "${pids[@]}"; do for t in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 0.5; done; kill -0 $p 2>/dev/null && kill $p; done
  tail -c 600 $W/seg_$n.out; echo
}
WB=${WB:-0,55,110}
for what in "$@"; do
  case $what in
    e10) one e10_${K}_${TAG} $S/refck_e $S/prefix_e_$K.pkl 10 "${E[@]}" ;;
    w20) one walk20_${K}_${TAG} $S/refck_e_walk7 $S/prefix_e_$K.pkl ${FR:-20} "${E[@]}" --keys walk_7 --want $WANT7 ;;
    w20f) one walkf20_${K}_${TAG} $S/refck_r3_walk7 $S/prefix_r3_$K.pkl ${FR:-20} "${F[@]}" --keys walk_7 --want $WANT7 ;;
    walk) one walk110_${K}_${TAG} $S/refck_e_walk7 $S/prefix_e_$K.pkl 110 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walkf) one walkf110_${K}_${TAG} $S/refck_r3_walk7 $S/prefix_r3_$K.pkl 110 "${F[@]}" --keys walk_7 --want $WANT7 ;;
    walk1) WA=("${E[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk1_${K}_${TAG} $S/refck_e_walk7 $S/prefix_e_$K.pkl 0,110 "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk55) WA=("${E[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk55_${K}_${TAG} $S/refck_e_walk7 $S/prefix_e_$K.pkl 0,55 "${E[@]}" --keys walk_7 --want $WANT7 ;;   # (round 14) frames 1-55 on ONE worker (W0 selects the slot)
    walk1f) WA=("${F[@]}" --keys walk_7); DEVS=${DEVS:-cuda:1} two walk1f_${K}_${TAG} $S/refck_r3_walk7 $S/prefix_r3_$K.pkl 0,110 "${F[@]}" --keys walk_7 --want $WANT7 ;;
    walk2) WA=("${E[@]}" --keys walk_7); two walk2_${K}_${TAG} $S/refck_e_walk7 $S/prefix_e_$K.pkl $WB "${E[@]}" --keys walk_7 --want $WANT7 ;;
    walk2f) WA=("${F[@]}" --keys walk_7); two walk2f_${K}_${TAG} $S/refck_r3_walk7 $S/prefix_r3_$K.pkl $WB "${F[@]}" --keys walk_7 --want $WANT7 ;;
    fs25) one faiths25_${K}_${TAG} $S/refck_faith $S/prefix_faith_$K.pkl 25 ;;
    fa20) one faith20_${K}_${TAG} $S/refck_faith_walk7 $S/prefix_faith_$K.pkl ${FR:-20} --keys walk_7 --want $WANT7 ;;
    fa2) WA=(--keys walk_7); two faith2_${K}_${TAG} $S/refck_faith_walk7 $S/prefix_faith_$K.pkl $WB --keys walk_7 --want $WANT7 ;;
  esac
done
