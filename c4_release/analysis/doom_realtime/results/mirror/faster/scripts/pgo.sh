#!/bin/bash
# pgo.sh MSRC OUTDIR IMG [env...]: PGO build of a generated mirror (train: 26 scripted frames, fast pass only)
set -e
S=$1; O=$2; IMG=$3; shift 3
G16=/usr/lib/gcc/x86_64-pc-linux-gnu/16.1.1; GL=/usr/lib/gcc/x86_64-pc-linux-gnu/15.2.1
mkdir -p $O/gen $O/use
cp $S/mir_*.c $O/gen/
cd $O/gen
ls mir_*.c | sed 's/\.c$//' | xargs -P 8 -I{} sh -c "nice -n 10 gcc -O2 -fprofile-generate -fprofile-update=single -fPIC -c {}.c -o {}.o"
gcc -shared -fprofile-generate -L$G16 -L$GL -o $O/libgen.so mir_*.o
env "$@" /tmp/dnf/v2/doom_rt --mode e1m1 --img $IMG --ref /tmp/fid2/fid_ref26.json --mirror $O/libgen.so --draft-only --fast-only --block-aligned --S 1 --K 262144 --frames 26 > $O/train.json 2>/dev/null
cp $O/gen/*.c $O/gen/*.gcda $O/use/
cd $O/use
ls mir_*.c | sed 's/\.c$//' | xargs -P 8 -I{} sh -c "nice -n 10 gcc -O2 -fprofile-use -fprofile-partial-training -Wno-missing-profile -fPIC -c {}.c -o {}.o"
gcc -shared -L$GL -o $O/libpgo.so mir_*.o
sha256sum $O/libpgo.so
