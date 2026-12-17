#!/bin/bash
# third GPU queue: v5i+mul+cmp (7621d7b1), signed reference
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=2
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
G=/home/alexlitz/c4_runs/v5_mul/gates
N=/home/alexlitz/c4_runs/v5_mul/v5i_mulcmp.sparse.npz
F464=/home/alexlitz/c4_runs/rebuild_05b_v2/gates4/failing_pairs.json
cd /home/alexlitz/c4_wt/v5-mul/c4_release
wait_gpu() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1); [ "$f" -gt 5000 ] && return; sleep 30; done; }
run() { local name=$1; shift; [ -f $G/$name.json ] && return; wait_gpu
  LLMVM_SIGNED_DIVMOD=1 $PY analysis/rebuild_05b_v5_mul/run_fast.py c4_min.run_v5_gate --device cuda:1 --spec --max-steps 100000 "$@" --output $G/$name.json > $G/$name.log 2>&1; }
for s in $(seq 0 11); do run n_c1096_s${s}of12 --npz $N --set corpus1096 --shard $s 12; done
run n_f464 --npz $N --div pairs --pairs-json $F464
run n_jump16700000_s0of12 --npz $N --jump 16700000 --set corpus1096 --shard 0 12
run n_fresh5200 --npz $N --div battery --seed 20261125
run n_edge_a --npz $N --div edge --slice 0 5100
run n_edge_b --npz $N --div edge --slice 5100 10201
echo done > $G/gpu_icmp.done
