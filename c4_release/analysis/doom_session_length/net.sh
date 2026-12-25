#!/bin/bash
# net.sh CMD IMG NAME [FRAMES]  -- a session-length image through the fp32 frame network on ONE GPU, one machine life
# from its own frame-0 seed (the `one` recipe of doom_netspeed/r14tw/runs14.sh: evaluator v14, the native C drafter,
# every token checked), with the ported 10-minute bot soak's committed key log (20,518 frames) and that soak's own
# frame list as the reference.  Correctness runs: no core pinning, nothing here is a speed measurement.
#   ref  IMG NAME          the frame-0 reference checkpoint (frref, CPU, seconds)
#   mirror IMG NAME        the drafter's compiled fast pass and the program-prefix cache (CPU, minutes, once per image)
#   run  IMG NAME FRAMES   frames 1..FRAMES in one life on $DEV (default cuda:0); result in results/net_NAME_FRAMES.json
# env: PIN=1 (pinned cores, for a measurement on a quiet machine), DEV, KEYS / WANT (default: the soak's), LOCK (default the shared bench lock; held for the run), CKDIR (the folder of
#      the frame-0 checkpoint, default $MY/refck_NAME; made with the SAME key log), PREFIX (default $MY/prefix_NAME_fp32.pkl).
# *[draft -- AI-written, pending review]*
set -u
H="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
R="$(cd "$H/../.." && pwd)"
PY=${PY:-$HOME/.pyenv/versions/3.12.6/bin/python3}
MY=${MY:-$HOME/c4_runs/wave16_session_length}
S=${S:-/dev/shm/w16sl}
SK=$R/analysis/doom_realtime/results/mirror/fidelity_final/soak
KEYS=${KEYS:-$SK/bot_1_keys.bin}
WANT=${WANT:-$MY/want_soak.json}
DEV=${DEV:-cuda:0}
LOCK=${LOCK:-$HOME/c4_runs/gpu_bench.lock}
cmd=$1; IMG=$2; NAME=$3; FR=${4:-110}
CKDIR=${CKDIR:-$MY/refck_$NAME}; PREFIX=${PREFIX:-$MY/prefix_${NAME}_fp32.pkl}
mkdir -p $MY/work $H/results
cd $R
[ -f $MY/want_soak.json ] || $PY -c "import json,sys; r=json.load(open(sys.argv[1])); json.dump({'frames': r['frames']}, open(sys.argv[2], 'w'))" $SK/bot_1_run.json $MY/want_soak.json
case $cmd in
  ref)
    $PY -m c4_min.minparam_frames.e1m1_faithful ref --img $IMG --expect "" --compact --wordhex --frames 2 \
        --ckpt-dir $CKDIR --ckpt-frames 0 --keys $KEYS --want $WANT --out $MY/work/ref_$NAME.json | tail -c 300; echo ;;
  mirror)   # the drafter's compiled fast pass for this program (gcc, minutes; cached in ~/.cache/c4_frref) and the prefix cache
    mkdir -p $MY/fdtmp
    FD_BUILD_TMP=$MY/fdtmp $PY -c "
import sys
from c4_min.minparam_frames import e1m1_faithful as EF, gen_fastpass as G
print(G.build(EF.load_program(sys.argv[1], None, True), log=print, jobs=6))" $IMG
    [ -f $PREFIX ] || $PY -m c4_min.minparam_frames.e1m1_faithful prefix --kind fp32 --img $IMG --expect "" --compact --wordhex \
        --prefix-cache $PREFIX --out /dev/null | tail -1 ;;
  run)
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NS12_SEEDPROF=0 NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_HASH_THREADS=${NS_HASH_THREADS:-8} NS_LOOP=4 NS_FD_WORKERS=4 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1
    export NS11_REC=1 NS14_HASH_ASYNC=1
    n=net_${NAME}_$FR
    mkdir -p $S; rm -rf $S/$n
    PINCMD=""            # PIN=1 (a quiet-window measurement): the core sets of runs14.sh's one-GPU recipe (worker 0-7 + siblings, hash 16-23, drafter 48-55)
    if [ "${PIN:-0}" = 1 ]; then export NS14_DRAFT_CPUS=${DCPUS:-48-55} NS14_HASH_CPUS=${HCPUS:-16-23}; PINCMD="taskset -c ${WCPUS:-0-7,32-39}"; fi
    flock $LOCK $PINCMD $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --dev $DEV \
        --ckpt $CKDIR/frame00_read.pkl --img $IMG --expect "" --compact --wordhex --keys $KEYS --want $WANT \
        --frames $FR --ev v14 --pipe --need-gib ${NEED:-8} --chunk ${CHUNK:-16800000} --prefix-cache $PREFIX \
        --out $S/$n > $MY/work/$n.out 2>&1
    rc=$?
    [ -f $S/$n/result.json ] && cp $S/$n/result.json $H/results/$n.json
    [ -f $S/$n/log.jsonl ] && cp $S/$n/log.jsonl $MY/work/${n}_log.jsonl
    rm -rf $S/$n
    rmdir $S 2>/dev/null
    echo "rc=$rc"; tail -c 600 $MY/work/$n.out; echo ;;
esac
