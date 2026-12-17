#!/usr/bin/env bash
# cycle.sh [patch args...] -- apply fidelity patches to the committed port source, build the
# image (/tmp/fid_cur.c4img), run the 26 scripted frames and diff them against the native frames.
# *[draft -- AI-written, pending review]*
set -e
H=$(cd "$(dirname "$0")/.." && pwd); PY=~/.pyenv/versions/3.12.6/bin/python3
SRC=${PORT_SRC:-/home/alexlitz/Documents/misc/c4_doom/.wt-playdoom-e1m1/id_port/interactive_full/doom_interactive.c}
python3 $H/fidelity_patches.py $SRC /tmp/fid_cur.c "$@"
$PY $H/../browser_doom/build_interactive_image.py --src /tmp/fid_cur.c --out /tmp/fid_cur.c4img --skip-ref | grep compiled
rm -rf /tmp/fid_frames_cur
$H/tools/run_port.sh /tmp/fid_cur.c4img $H/results/keys_script.bin 26 /tmp/fid_cur.json /tmp/fid_frames_cur 0 26
for k in $(seq 0 25); do f=$(printf %05d $k); echo "$k $(python3 $H/tools/framediff.py /tmp/fid_frames_native/native_$f.bin /tmp/fid_frames_cur/port_$f.bin)"; done
