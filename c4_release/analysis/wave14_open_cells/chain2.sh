#!/bin/bash
# wave 14 (open cells), second chain: walk_7 past frame 110 on fp64 and mixed (one <= 45-minute piece at a time, the
# same unseeded stream extended from its checkpoint), and the faithful script through fp32 evaluator v14 (to see
# whether v14 applies to the faithful image: seeded 1-25, recorded stream 8c883187...).
# *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")" && pwd)
W=/home/alexlitz/c4_runs/wave14_open_cells
show() {
  python3 -c "
import json; j=json.load(open('$W/$1/result.json'))
print('$1', 'exact', j['exact'], 'frames', len(j['frames_verified']), 'equal', j['frames_equal'], 'tokens', j['tokens'], 'fps', j.get('verified_fps_frames_after_first'), 'hash', j['stream_sha256'][:8], 'total_s', j['total_s'])" 2>&1
}
old() {   # KIND NAME EV CHUNK LOOP: the OLD E1M1 image (34e412e3...), unseeded boot -> scripted frames 0-25 == committed
  local KIND=$1 NAME=$2 EV=$3 CHUNK=$4 LOOP=$5
  R=$(cd "$D/../.." && pwd); PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
  ( cd "$R"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export NS_LOOP=$LOOP NS_DRAFT_PROC=1 NS_FAST_SEED=1 NS_DRAFT_NATIVE=1 NS_HOST_NATIVE=1 NS_HASH_THREADS=4
    if [ "$LOOP" = 4 ]; then export NS11_REC=1 NS_FD_WORKERS=4; fi
    echo "=== $(date '+%F %T') piece: old image $KIND ev=$EV loop=$LOOP" >> $W/$NAME.out
    flock /home/alexlitz/c4_runs/gpu1_long.lock nice -n 5 $PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind $KIND --dev cuda:1 \
      --ckpt boot --keys script --img analysis/browser_webgpu/web/doom_interactive_level32.c4img --expect "" \
      --want analysis/browser_webgpu/web/doom_interactive_level32_ref.json --frames 26 --ev $EV --pipe --need-gib 8 \
      --chunk $CHUNK --out $W/$NAME >> $W/$NAME.out 2>&1
    echo "=== $(date '+%F %T') piece end rc=$?" >> $W/$NAME.out )
  show $NAME
}
for p in "$@"; do
  case $p in
    old_fp32)  old fp32 old_boot_fp32 v13 16800000 4 ;;
    old_fp64)  old fp64 old_boot_fp64 v9 4200000 3 ;;
    old_mixed) old mixed-plan old_boot_mixedplan v9 4200000 3 ;;
    fp32_combat_1100) LOOP=4 "$D/run_gpu.sh" fp32 combat_7 boot boot_combat7_fp32_1100 1100 v13 16800000 > /dev/null 2>&1; show boot_combat7_fp32_1100 ;;
    fp64_walk_*)  n=${p#fp64_walk_};  LOOP=3 "$D/run_gpu.sh" fp64 walk_7 boot boot_walk7_fp64 $n v9 4200000 > /dev/null 2>&1; show boot_walk7_fp64 ;;
    mixed_walk_*) n=${p#mixed_walk_}; LOOP=3 "$D/run_gpu.sh" mixed-plan walk_7 boot boot_walk7_mixedplan $n v9 4200000 > /dev/null 2>&1; show boot_walk7_mixedplan ;;
    fp32_s25_v14) LOOP=4 NS14_HASH_ASYNC=1 "$D/run_gpu.sh" fp32 script /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl s25_fp32_v14 25 v14 16800000 > /dev/null 2>&1; show s25_fp32_v14 ;;
    fp32_s25_v13) LOOP=4 "$D/run_gpu.sh" fp32 script /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl s25_fp32_v13 25 v13 16800000 > /dev/null 2>&1; show s25_fp32_v13 ;;
    fp32_bootwalk_v14) LOOP=4 NS14_HASH_ASYNC=1 "$D/run_gpu.sh" fp32 walk_7 boot boot_walk7_fp32_v14 1100 v14 16800000 > /dev/null 2>&1; show boot_walk7_fp32_v14 ;;
  esac
done
echo "chain2 done $(date '+%F %T')"
