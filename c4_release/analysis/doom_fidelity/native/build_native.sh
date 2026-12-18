#!/usr/bin/env bash
# build_native.sh -- gcc build of id Software's linuxdoom-1.10 (unmodified game code) with the
# headless harness of this directory.  *[draft -- AI-written, pending review]*
#   VANILLA=/path/to/linuxdoom-1.10 OUT=/tmp/doom_fid_native ./build_native.sh
# 32-bit (-m32) like the original target: pointers and ints are both 32 bits, which the engine
# assumes.  -fwrapv: two's-complement wrap, as the 1990s compilers behaved; SSE math so double
# rounding is deterministic (vanilla FixedDiv uses double).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VANILLA="${VANILLA:-/home/alexlitz/Documents/misc/c4_doom/.wt-byod/id_port/linuxdoom-1.10}"
OUT="${OUT:-/tmp/doom_fid_native}"
python3 "$HERE/patch_vanilla.py" "$VANILLA" "$OUT/src"
cd "$OUT/src"
rm -f i_main_x11.c
CFLAGS="-m32 -O1 -g -fwrapv -fno-strict-aliasing -fcommon -std=gnu89 -msse2 -mfpmath=sse -ffp-contract=off -w -DNORMALUNIX -DLINUX ${EXTRA_CFLAGS:-}"
gcc $CFLAGS *.c -o "$OUT/linuxdoom_native" -lm
echo "built $OUT/linuxdoom_native"
