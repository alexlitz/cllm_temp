#!/bin/bash
# round 3, item 4: chunk size vs rate, v4 and v5, fp32, steps-opt image, several separate processes per point,
# GPU-only (bench_chunks.py), lock held.  usage: chunk_sizes.sh DEV [RUNS]   *[draft -- AI-written, pending review]*
DEV=$1; RUNS=${2:-3}
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
cd "$R"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for ev in v4 v5; do
  for c in 2100000 3150000 4200000 6300000; do
    for k in $(seq $RUNS); do
      flock /home/alexlitz/c4_runs/gpu_bench.lock $PY analysis/doom_netspeed/bench_chunks.py --kind fp32 \
        --seed /dev/shm/w8ns3/seed_o2_fp32 --img /home/alexlitz/c4_runs/steps_opt/lean_hot2_o2.c4img --compact --planar \
        --dev $DEV --ev $ev --chunks $((12600000 / c)) --chunk $c --repeat 3 2>&1 | grep '^{' | \
        $PY -c "import sys, json
rs = [json.loads(l) for l in sys.stdin]
print(json.dumps(dict(ev='$ev', chunk=$c, run=$k, dev='$DEV', tok_s=[r['tok_s'] for r in rs], peak_gib=rs[-1]['peak_gib'])))"
    done
  done
done
