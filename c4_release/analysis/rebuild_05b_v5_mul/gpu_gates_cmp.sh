#!/bin/bash
# second GPU queue (starts when gpu_gates.sh is done): the research build v5c+mul+cmp (33e904b6)
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=2
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
G=/home/alexlitz/c4_runs/v5_mul/gates
M=/home/alexlitz/c4_runs/v5_mul/v5c_mulcmp.sparse.npz
F464=/home/alexlitz/c4_runs/rebuild_05b_v2/gates4/failing_pairs.json
cd /home/alexlitz/c4_wt/v5-mul/c4_release
while [ ! -f $G/gpu.done ]; do sleep 60; done
wait_gpu() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1); [ "$f" -gt 5000 ] && return; sleep 30; done; }
run() { local name=$1; shift; [ -f $G/$name.json ] && return; wait_gpu
  LLMVM_SIGNED_DIVMOD=0 $PY analysis/rebuild_05b_v5_mul/run_fast.py c4_min.run_v5_gate --device cuda:1 --spec --max-steps 100000 "$@" --output $G/$name.json > $G/$name.log 2>&1; }
for s in $(seq 0 11); do run m_c1096_s${s}of12 --npz $M --set corpus1096 --shard $s 12; done
run m_f464 --npz $M --div pairs --pairs-json $F464
run m_jump12000000_s0of12 --npz $M --jump 12000000 --set corpus1096 --shard 0 12
run m_fresh5200 --npz $M --div battery --seed 20261125
echo done > $G/gpu_cmp.done
