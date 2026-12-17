#!/bin/sh
# Build the AOT-compiled UNTRUSTED draft for one program:  aot/build_aot.sh e1m1|title [jobs]
# (~1 CPU-hour of gcc -O1 for E1M1, 894,559 instructions in 1,791 chunks of 500).
set -e
cd "$(dirname "$0")/.."
M=$1; J=${2:-6}; D=/tmp/aot_$M
# LLMVM_MX=1: the mx program (src/macros.rs) -> /tmp/aot_<mode>_mx, generated with --mx
X=""; if [ "$LLMVM_MX" = "1" ]; then D=/tmp/aot_${M}_mx; X="--mx"; fi
B=${CARGO_TARGET_DIR:-/tmp/doom_rt_target}/release/doom_rt
mkdir -p $D
$B --mode $M --dump-prog $D/prog.bin
python3 aot/gen_aot.py $D/prog.bin $D/src500 --chunk 500 $X
cd $D/src500
ls aot_*.c | sed 's/\.c$//' | xargs -P $J -I{} sh -c 'test -f {}.o || nice -n 10 gcc -O1 -fPIC -c {}.c -o {}.o'
GL=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
gcc -shared -L"$GL" -o $D/libaot_$M.so aot_*.o
sha256sum $D/libaot_$M.so
