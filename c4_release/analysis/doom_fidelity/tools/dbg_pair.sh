#!/usr/bin/env bash
# dbg_pair.sh NFRAMES KEYS -- build+run the instrumented copies /tmp/fid_ndbg (native src) and
# /tmp/port_dbg.c (port), collect their text traces in /tmp/fid_trace_{native,port}.txt
# *[draft -- AI-written, pending review]*
set -e
N=$1; KEYS=$(realpath $2); H=$(cd "$(dirname "$0")/.." && pwd)
W=/home/alexlitz/Documents/misc/c4_doom/id_port
( cd /tmp/fid_ndbg && gcc -m32 -O1 -fwrapv -fno-strict-aliasing -fcommon -std=gnu89 -msse2 -mfpmath=sse -ffp-contract=off -w -DNORMALUNIX -DLINUX *.c -o /tmp/fid_ndbg_bin -lm 2>&1 | grep -v preload || true )
mkdir -p /tmp/fid_home; ( cd $W && HOME=/tmp/fid_home DOOM_KEYS=$KEYS DOOM_FRAMES=$N /tmp/fid_ndbg_bin 2>/dev/null | grep -av '^[0-9a-f]\{1000\}' > /tmp/fid_trace_native.txt ) || true
~/.pyenv/versions/3.12.6/bin/python3 $H/../browser_doom/build_interactive_image.py --src /tmp/port_dbg.c --out /tmp/port_dbg.c4img --skip-ref >/dev/null
rm -f /tmp/fid_trace_port.txt
FID_TEXT=/tmp/fid_trace_port.txt $H/tools/run_port.sh /tmp/port_dbg.c4img $KEYS $N /tmp/port_dbg.json
wc -l /tmp/fid_trace_native.txt /tmp/fid_trace_port.txt
