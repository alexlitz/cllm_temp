#!/bin/bash
# round 14: the generated modules of the mixed build's float32-part controls (netspeed_gate12.FP32_PART_CELLS), one nvcc at
# a time, through r13/precompile13.py (the list is netspeed_gate12.control_list itself).  *[draft — AI-written, pending review]*
# usage: [DEV=cuda:0] [OUT=file] pre_fp32.sh            (modules cached under ~/.cache/torch_extensions/rv_ca/gen11_src/)
D=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$D/../.." && pwd); cd "$R"
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 DEV=${DEV:-cuda:0} PRE13_ONLY=fp32_part
nice -n 5 $PY analysis/doom_netspeed/r13/precompile13.py mixed-plan 0/1 >> "${OUT:-/dev/shm/w14f/mc/pre_fp32.out}" 2>&1
echo "pre_fp32 done rc $?" >> "${OUT:-/dev/shm/w14f/mc/pre_fp32.out}"
