#!/bin/bash
# latency table side by side (lead 1, 200 frames, GPU C1' fp64 2 GPUs + 24 CPU): committed image vs fidelity image
O=${O:-/tmp/fid/lat}; mkdir -p $O; R=${RUNS:-3}
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so
M=/tmp/mirror_e1m1/libmir_e1m1.so; FM=${FMIR:-/tmp/fid/libmir_e1m1.so}; FI=${FIMG:-/tmp/fid/doom_fidelity.c4img}
C="--mode e1m1 --lib $L --quiet --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --batch-steps 8388608 --lead 1 --frames 200"
for i in $(seq 1 $R); do
  for tr in walk:7 combat:7 turns:7; do
    t=$(echo $tr | tr ':' '_')
    timeout 90 $G $C --mirror $M --events $tr --json $O/old_${t}_r$i.json >/dev/null 2>&1
    timeout 90 $G $C --mirror $FM --img $FI --events $tr --json $O/fid_${t}_r$i.json >/dev/null 2>&1
  done
done
python3 - "$O" <<'PY'
import json,glob,sys
O=sys.argv[1]
for im in ['old','fid']:
  for t in ['walk_7','combat_7','turns_7']:
    rows=[]
    for f in sorted(glob.glob(f'{O}/{im}_{t}_r*.json')):
      try: d=json.load(open(f)); k=d['keys']
      except Exception: continue
      L=k['latencyImmediate']; rows.append((round(k['verifiedFpsAfterFirst'],1),L['p50Ms'],L['p95Ms'],L['maxMs'],d['rejected']))
    print(im,t,rows)
PY
