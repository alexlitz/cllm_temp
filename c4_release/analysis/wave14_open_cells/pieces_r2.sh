#!/bin/bash
# wave 14 (open cells), second pass (2026-12-23 night): resumable pieces of one faithful-image run through a frame
# network on cuda:1, each under ~/c4_runs/gpu1_long.lock with a watchdog INSIDE the lock (a stuck piece cannot hold
# the card: `timeout` signals the python worker itself, the lock is released), resuming from OUT/ckpt.pkl between
# pieces.  Stops at the first piece that fails.  Same loop settings as run_gpu.sh (LOOP=3: round 7's, drafter process
# with native slots, loop v3).  Needs draft_proc.py / fast_verify3.py of commit 6dd508415 (the resume fix).
# *[draft -- AI-written, pending review]*
# usage: pieces_r2.sh KIND NAME FRAMES [FRAMES ...]        (each FRAMES > the frames the checkpoint already holds)
#   e.g. pieces_r2.sh mixed-plan boot_walk7_mixedplan 400 700 1000 1100
#        pieces_r2.sh fp64 boot_walk7_fp64 400 800 1100
set -u
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=${W:-/home/alexlitz/c4_runs/wave14_open_cells}
KIND=$1; NAME=$2; shift 2
KEYS=${KEYS:-walk_7}; EV=${EV:-v9}; CHUNK=${CHUNK:-4200000}; TMO=${TMO:-3000}
show() {
  $PY -c "
import json; j=json.load(open('$W/$NAME/result.json'))
print('$NAME', 'exact', j['exact'], 'frames', len(j['frames_verified']), 'equal', j['frames_equal'], 'first_bad', j['first_bad'], 'tokens', j['tokens'], 'fps', j.get('verified_fps_frames_after_first'), 'hash', j['stream_sha256'][:8], 'total_s', j['total_s'], 'ev', j['evaluator'])" 2>&1
}
case $KEYS in script) WANT=script26 ;; *) WANT=/home/alexlitz/c4_runs/frames_doom_faithful/traces/refvm_faithful_$KEYS.json ;; esac
for FR in "$@"; do
  have=$($PY -c "import json; print(len(json.load(open('$W/$NAME/result.json'))['frames_verified']))" 2>/dev/null || echo 0)
  if [ "$FR" -le "$have" ]; then echo "=== $(date '+%F %T') $NAME: $have frames held, $FR not more; skipped"; continue; fi
  echo "=== $(date '+%F %T') piece: $KIND $KEYS $NAME frames=$FR ev=$EV chunk=$CHUNK (from $have)"
  ( cd "$R"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NS_LOOP=3 NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_HASH_THREADS=4
    echo "=== $(date '+%F %T') piece: $KIND $KEYS boot frames=$FR ev=$EV chunk=$CHUNK loop=3 tmo=$TMO" >> $W/$NAME.out
    flock /home/alexlitz/c4_runs/gpu1_long.lock timeout $TMO nice -n 5 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev cuda:1 \
      --ckpt boot --keys $KEYS --want $WANT --frames $FR --ev $EV --pipe --need-gib 8 --chunk $CHUNK \
      --prefix-cache $W/prefix_faithful_$KIND.pkl --out $W/$NAME >> $W/$NAME.out 2>&1
    rc=$?
    echo "=== $(date '+%F %T') piece end rc=$rc" >> $W/$NAME.out
    exit $rc )
  rc=$?
  show
  if [ $rc -ne 0 ]; then echo "=== $(date '+%F %T') $NAME: piece to $FR failed (rc=$rc); stopping"; exit $rc; fi
  ok=$($PY -c "import json; j=json.load(open('$W/$NAME/result.json')); print(int(j['exact'] and len(j['frames_verified'])>=$FR))" 2>/dev/null || echo 0)
  if [ "$ok" != 1 ]; then echo "=== $(date '+%F %T') $NAME: result after the piece to $FR is not exact / short; stopping"; exit 3; fi
done
echo "=== $(date '+%F %T') $NAME: all pieces done"
