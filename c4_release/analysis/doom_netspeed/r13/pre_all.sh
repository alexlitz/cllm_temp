#!/bin/bash
# round 13: every gate / control module of a build, one nvcc at a time.  *[draft -- AI-written, pending review]*
# usage: [DEV=cuda:0] pre_all.sh KIND [WAITPID]     (WAITPID: start after that process has ended)
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
W=${W:-/home/alexlitz/c4_runs/wave14_netspeed_fp64_mixed}; K=${1%-plan}
if [ -n "$2" ]; then while kill -0 "$2" 2>/dev/null; do sleep 5; done; fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DEV=${DEV:-cuda:0}
nice -n 5 $PY analysis/doom_netspeed/r13/precompile13.py "$1" 0/1 >> $W/precompile_$K.out 2>&1
echo "pre_all done $1 rc $?" >> $W/precompile_$K.out
