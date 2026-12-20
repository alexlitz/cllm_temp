#!/bin/sh
# build_mir.sh SRCDIR OUT.so [CFLAGS]: compile a generated mirror (gen_mirror.py output)
set -e
S=$1; OUT=$2; CF=${3:--O2}
cd $S
ls mir_*.c | sed 's/\.c$//' | xargs -P ${JOBS:-8} -I{} sh -c "test -f {}.o || nice -n 10 gcc $CF -fPIC -c {}.c -o {}.o"
GL=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
gcc -shared -L"$GL" -o $OUT mir_*.o && sha256sum $OUT
