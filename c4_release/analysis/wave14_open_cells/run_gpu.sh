#!/bin/bash
# wave 14 (open cells): one resumable piece of a faithful-image run through a frame network on cuda:1, holding
# ~/c4_runs/gpu1_long.lock for the piece.  Re-run with the same NAME to resume from OUT/ckpt.pkl; a larger FRAMES
# extends the same stream (the verifier writes a checkpoint when a piece ends).  Loop settings: round 7's (drafter
# process with native slots, native host decode, numpy seeding, loop v3, threaded hash) unless LOOP=4 (fp32 v13/v14
# records mode).   *[draft -- AI-written, pending review]*
# usage: [LOOP=3|4] [IMGARGS="--img .. --expect '' .."] run_gpu.sh KIND KEYS CKPT(frame-0 pkl | boot) NAME FRAMES EV CHUNK
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=${W:-/home/alexlitz/c4_runs/wave14_open_cells}
KIND=$1; KEYS=$2; CK=$3; NAME=$4; FR=$5; EV=$6; CHUNK=$7
LOOP=${LOOP:-3}
DEV=${DEV:-cuda:1}
# cuda:1 pieces hold the long-run lock; DEV=cuda:0 is for short smoke runs only (< 5 min, --max-tokens in IMGARGS)
if [ "$DEV" = cuda:1 ]; then LOCKCMD="flock /home/alexlitz/c4_runs/gpu1_long.lock"; else LOCKCMD=""; fi
case $KEYS in
  script) WANT=script26 ;;
  *) WANT=/home/alexlitz/c4_runs/frames_doom_faithful/traces/refvm_faithful_$KEYS.json ;;
esac
mkdir -p $W
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NS_LOOP=$LOOP NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_HASH_THREADS=4
if [ "$LOOP" = 4 ]; then export NS11_REC=1 NS_FD_WORKERS=4; fi
echo "=== $(date '+%F %T') piece: $KIND $KEYS $CK frames=$FR ev=$EV chunk=$CHUNK loop=$LOOP" >> $W/$NAME.out
$LOCKCMD nice -n 5 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev $DEV \
  --ckpt $CK --keys $KEYS --want $WANT --frames $FR --ev $EV --pipe --need-gib ${NEED:-8} --chunk $CHUNK \
  --prefix-cache $W/prefix_faithful_$KIND.pkl $IMGARGS --out $W/$NAME >> $W/$NAME.out 2>&1
rc=$?
echo "=== $(date '+%F %T') piece end rc=$rc" >> $W/$NAME.out
tail -c 600 $W/$NAME.out
exit $rc
