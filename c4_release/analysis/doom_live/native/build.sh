#!/usr/bin/env bash
# native Doom for the key-delay baseline: OUT=dir ./build.sh   *[draft -- AI-written, pending review]*
# The fidelity build's staging minus two harness patches (one tic per frame, stopped clock): id's own loop and 35 Hz timer run.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; F="$H/../../doom_fidelity/native"
V="${VANILLA:-$HOME/Documents/misc/c4_doom/.wt-byod/id_port/linuxdoom-1.10}"; OUT="${OUT:-$HOME/c4_runs/doom_native_live}"
mkdir -p "$OUT"; python3 "$F/patch_vanilla.py" "$V" "$OUT/src"
cp "$V/i_system.c" "$OUT/src/"; cp "$H/i_video.c" "$OUT/src/"
sed -i 's|singletics = true; /\* harness: port patch 4 \*/|singletics = false;|' "$OUT/src/d_main.c"
grep -q 'singletics = false;' "$OUT/src/d_main.c"
cd "$OUT/src"; rm -f i_main_x11.c
gcc -m32 -O2 -fwrapv -fno-strict-aliasing -fcommon -std=gnu89 -msse2 -mfpmath=sse -w -DNORMALUNIX -DLINUX *.c -o "$OUT/doom" -lm
echo "built $OUT/doom"
