#!/bin/bash
# round 7 dev helper: one-GPU 10-frame run (cuda:1, lock held) of EV on KIND, prints the summary.
# *[draft -- AI-written, pending review]*   usage: one7.sh EV TAG [KIND] [CHUNK] [extra env assignments...]
D=$(cd "$(dirname "$0")" && pwd)
EV=$1; TAG=$2; K=${3:-fp32}; CH=${4:-}; shift 4 2>/dev/null || shift $#
[ -z "$CH" ] && { [ "$K" = fp32 ] && CH=8400000 || CH=4200000; }
rm -f $D/results7/e10_${TAG}_$K.json
env "$@" CHUNK=$CH EV=$EV TAG=$TAG KINDS=$K $D/round7_runs.sh cuda:1 one > /dev/null
python3 - "$D/results7/e10_${TAG}_$K.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
keys = ('wall_s', 'seg_tok_s', 'chunks', 'gpu_s', 'ref_s', 'host_s', 'wait_s', 'frames_equal', 'verified_fps_frames_after_first', 'loop')
print({k: r.get(k) for k in keys}, r['stream_sha256'][:8], r.get('ev_stats', {}).get('cert_fail'))
EOF
