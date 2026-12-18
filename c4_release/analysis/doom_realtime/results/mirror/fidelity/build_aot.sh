#!/bin/sh
# recording AOT draft for the fidelity image (default rule's expanders), as aot/build_aot.sh
set -e
D=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/doom_realtime
mkdir -p /tmp/fid/aot
python3 $D/aot/gen_aot.py /tmp/fid/prog.bin /tmp/fid/aot/src500 --chunk 500
cd /tmp/fid/aot/src500
ls aot_*.c | sed 's/\.c$//' | xargs -P 3 -I{} sh -c 'test -f {}.o || nice -n 10 gcc -O1 -fPIC -c {}.c -o {}.o'
GL=$(dirname "$(ls /usr/lib/gcc/*/*/libgcc_s.so | tail -1)")
gcc -shared -L"$GL" -o /tmp/fid/aot/libaot_e1m1.so aot_*.o && sha256sum /tmp/fid/aot/libaot_e1m1.so
