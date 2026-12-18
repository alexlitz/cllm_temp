#!/bin/sh
# mirror library for the fidelity image (same generator / flags as /tmp/mirror_patch/m: ABI 2)
set -e
D=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/doom_realtime
cd /tmp/fid
python3 $D/aot/gen_mirror.py /tmp/fid/prog.bin /tmp/fid/msrc
cd /tmp/fid/msrc
ls mir_*.c | sed 's/\.c$//' | xargs -P 3 -I{} sh -c 'test -f {}.o || nice -n 10 gcc -O2 -fPIC -c {}.c -o {}.o'
GL=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
gcc -shared -L"$GL" -o /tmp/fid/libmir_e1m1.so mir_*.o && sha256sum /tmp/fid/libmir_e1m1.so
