#!/usr/bin/env bash
# firstdiff.sh TRACE K -- dump native+port frames K-1..K+2 for keys_TRACE.bin, diff + png of K
# *[draft -- AI-written, pending review]*
H=$(cd "$(dirname "$0")/.." && pwd); T=$1; K=$2; W=/home/alexlitz/Documents/misc/c4_doom/id_port
rm -rf /tmp/fid_fn /tmp/fid_fp
python3 $H/tools/run_native.py /tmp/doom_fid_native/linuxdoom_native $W $H/results/keys_$T.bin $((K+3)) /tmp/x.json --save $((K-1)):$((K+3)) /tmp/fid_fn >/dev/null
$H/tools/run_port.sh ${IMG:-/tmp/fid_cur.c4img} $H/results/keys_$T.bin $((K+3)) /tmp/y.json /tmp/fid_fp $((K-1)) $((K+3)) >/dev/null
for k in $(seq $((K-1)) $((K+2))); do f=$(printf %05d $k); echo "$k $(python3 $H/tools/framediff.py /tmp/fid_fn/native_$f.bin /tmp/fid_fp/port_$f.bin --png /tmp/fid_d$k.png | head -1)"; done
