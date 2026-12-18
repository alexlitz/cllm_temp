#!/bin/sh
# Build web/doom_fast.wasm: this crate (feature mirror_linked) + the compiled C "mirror" of one
# translated E1M1 program (aot/gen_mirror.py --wasm), for the browser's fast pass
# (docs/BROWSER_FAITHFUL.md).  The mirror is UNTRUSTED (a draft); it only has to match the
# program the page translates (web/program.js), which gates/dump_prog_js.mjs dumps.
#   ./build_wasm_mirror.sh IMAGE.c4img [WORKDIR]
# Needs: a clang with the wasm32 target (CLANG=...), wasm-ld (WASMLD=...), rustup stable with
# wasm32-unknown-unknown, node.  *[draft -- AI-written, pending review]*
set -e
cd "$(dirname "$0")"
IMG=${1:?usage: build_wasm_mirror.sh IMAGE.c4img [WORKDIR]}
WD=${2:-/tmp/doom_fast_build}
CLANG=${CLANG:-clang}
WASMLD=${WASMLD:-wasm-ld}
JOBS=${JOBS:-2}
TC=${TC:-$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin}
mkdir -p "$WD/inc" "$WD/mobj"
node gates/dump_prog_js.mjs "$IMG" "$WD/prog.bin"
python3 aot/gen_mirror.py --wasm --chunk 2000 "$WD/prog.bin" "$WD/msrc"
# freestanding: the generated C needs only these five types
printf '#pragma once\ntypedef unsigned char uint8_t; typedef unsigned int uint32_t; typedef int int32_t; typedef unsigned long long uint64_t; typedef long long int64_t;\n' > "$WD/inc/stdint.h"
ls "$WD"/msrc/*.c | xargs -P "$JOBS" -I{} sh -c 'b=$(basename {} .c); o='"$WD"'/mobj/$b.o; [ -f $o ] && [ $o -nt {} ] || nice -n 10 '"$CLANG"' --target=wasm32-unknown-unknown -O2 -ffreestanding -nostdinc -I'"$WD"'/inc -c {} -o $o'
"$WASMLD" -r -o "$WD/mir.o" "$WD"/mobj/*.o
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/doom_fast_target_wasm} RUSTC=$TC/rustc $TC/cargo rustc --release --lib \
  --target wasm32-unknown-unknown --crate-type cdylib --features mirror_linked -- -C link-arg="$WD/mir.o"
cp ${CARGO_TARGET_DIR:-/tmp/doom_fast_target_wasm}/wasm32-unknown-unknown/release/doom_rt.wasm web/doom_fast.wasm
sha256sum "$IMG" "$WD/prog.bin" web/doom_fast.wasm
