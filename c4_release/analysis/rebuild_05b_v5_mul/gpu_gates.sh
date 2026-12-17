#!/bin/bash
# rebuild/05b-v5-mul GPU gates: ONE GPU process at a time on cuda:1, wait for free memory before each run,
# resume = skip every run whose final JSON exists.  Every emitted token vs the reference VM, eviction +
# speculation (run_v5_gate --spec), no compaction.
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 PYTHONPATH=. OMP_NUM_THREADS=2
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
G=/home/alexlitz/c4_runs/v5_mul/gates
C=/home/alexlitz/c4_runs/v5_mul/v5c_mul.sparse.npz
I=/home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz
F464=/home/alexlitz/c4_runs/rebuild_05b_v2/gates4/failing_pairs.json
cd /home/alexlitz/c4_wt/v5-mul/c4_release
wait_gpu() { while true; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1); [ "$f" -gt 5000 ] && return; sleep 30; done; }
run() {  # run NAME SIGNED ARGS...
  local name=$1 signed=$2; shift 2
  [ -f $G/$name.json ] && return
  wait_gpu
  LLMVM_SIGNED_DIVMOD=$signed $PY analysis/rebuild_05b_v5_mul/run_fast.py c4_min.run_v5_gate --device cuda:1 --spec --max-steps 100000 "$@" --output $G/$name.json > $G/$name.log 2>&1
}
for s in $(seq 0 11); do run c_c1096_s${s}of12 0 --npz $C --set corpus1096 --shard $s 12; done
for s in $(seq 0 11); do run i_c1096_s${s}of12 1 --npz $I --set corpus1096 --shard $s 12; done
run i_jump16700000_s0of12 1 --npz $I --jump 16700000 --set corpus1096 --shard 0 12
run i_jump16700000_s1of12 1 --npz $I --jump 16700000 --set corpus1096 --shard 1 12
run c_jump14000000_s0of12 0 --npz $C --jump 14000000 --set corpus1096 --shard 0 12
run c_jump14000000_s1of12 0 --npz $C --jump 14000000 --set corpus1096 --shard 1 12
run c_f464 0 --npz $C --div pairs --pairs-json $F464
run i_f464 1 --npz $I --div pairs --pairs-json $F464
run c_fresh5200 0 --npz $C --div battery --seed 20261125
run c_edge_a 0 --npz $C --div edge --slice 0 5100
run c_edge_b 0 --npz $C --div edge --slice 5100 10201
echo done > $G/gpu.done
