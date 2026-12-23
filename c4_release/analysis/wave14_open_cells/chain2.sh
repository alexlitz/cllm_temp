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
for p in "$@"; do
  case $p in
    fp64_walk_*)  n=${p#fp64_walk_};  LOOP=3 "$D/run_gpu.sh" fp64 walk_7 boot boot_walk7_fp64 $n v9 4200000 > /dev/null 2>&1; show boot_walk7_fp64 ;;
    mixed_walk_*) n=${p#mixed_walk_}; LOOP=3 "$D/run_gpu.sh" mixed-plan walk_7 boot boot_walk7_mixedplan $n v9 4200000 > /dev/null 2>&1; show boot_walk7_mixedplan ;;
    fp32_s25_v14) LOOP=4 NS14_HASH_ASYNC=1 "$D/run_gpu.sh" fp32 script /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl s25_fp32_v14 25 v14 16800000 > /dev/null 2>&1; show s25_fp32_v14 ;;
    fp32_s25_v13) LOOP=4 "$D/run_gpu.sh" fp32 script /home/alexlitz/c4_runs/frames_doom_faithful/refck/frame00_read.pkl s25_fp32_v13 25 v13 16800000 > /dev/null 2>&1; show s25_fp32_v13 ;;
    fp32_bootwalk_v14) LOOP=4 NS14_HASH_ASYNC=1 "$D/run_gpu.sh" fp32 walk_7 boot boot_walk7_fp32_v14 1100 v14 16800000 > /dev/null 2>&1; show boot_walk7_fp32_v14 ;;
  esac
done
echo "chain2 done $(date '+%F %T')"
