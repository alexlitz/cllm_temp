#!/bin/bash
# wave 14 (open cells): the unseeded runs of item 5, one piece after the other on cuda:1 (each piece takes and
# releases ~/c4_runs/gpu1_long.lock itself, so other agents get a turn between pieces).  A piece that already has
# a result.json with the wanted frame count is skipped; an unfinished one resumes from its ckpt.pkl.
# *[draft -- AI-written, pending review]*
D=$(cd "$(dirname "$0")" && pwd)
W=/home/alexlitz/c4_runs/wave14_open_cells
piece() {   # LOOP KIND KEYS NAME FRAMES EV CHUNK
  local LOOP=$1 KIND=$2 KEYS=$3 NAME=$4 FR=$5 EV=$6 CHUNK=$7
  if [ -f $W/$NAME/result.json ] && python3 -c "
import json,sys; j=json.load(open('$W/$NAME/result.json')); sys.exit(0 if (j['exact'] and len(j['frames_verified'])>=$FR) else 1)"; then
    echo "skip $NAME (done)"; return 0
  fi
  LOOP=$LOOP "$D/run_gpu.sh" $KIND $KEYS boot $NAME $FR $EV $CHUNK > /dev/null 2>&1
  python3 -c "
import json; j=json.load(open('$W/$NAME/result.json'))
print('$NAME', 'exact', j['exact'], 'frames', len(j['frames_verified']), 'equal', j['frames_equal'], 'tokens', j['tokens'], 'fps', j.get('verified_fps_frames_after_first'), 'hash', j['stream_sha256'][:8], 'total_s', j['total_s'])" 2>&1
  rm -f $W/$NAME/ckpt.pkl.keep
}
for p in "$@"; do
  case $p in
    fp32_combat) piece 4 fp32 combat_7 boot_combat7_fp32 201 v13 16800000 ;;
    fp32_script) piece 4 fp32 script boot_script_fp32 26 v13 16800000 ;;
    fp32_walk)   piece 4 fp32 walk_7 boot_walk7_fp32 ${WALK_FRAMES:-1100} v13 16800000 ;;
    fp64_combat) piece 3 fp64 combat_7 boot_combat7_fp64 201 v9 4200000 ;;
    fp64_script) piece 3 fp64 script boot_script_fp64 26 v9 4200000 ;;
    mixed_combat) piece 3 mixed-plan combat_7 boot_combat7_mixedplan 201 v9 4200000 ;;
    mixed_script) piece 3 mixed-plan script boot_script_mixedplan 26 v9 4200000 ;;
    mixed_walk)  piece 3 mixed-plan walk_7 boot_walk7_mixedplan ${WALK_FRAMES:-111} v9 4200000 ;;
    fp64_walk)   piece 3 fp64 walk_7 boot_walk7_fp64 ${WALK_FRAMES:-111} v9 4200000 ;;
  esac
done
echo "chain done $(date '+%F %T')"
