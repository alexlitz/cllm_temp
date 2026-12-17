#!/bin/zsh
O=/tmp/mirror_k/$1; mkdir -p $O; FR=${2:-200}
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_e1m1/libmir_e1m1.so
C="--mode e1m1 --lib $L --quiet --mirror $M --rule c1prime --block-aligned --pin-draft 29 --frames $FR --batch-steps 8388608 --lead 1"
for tr in idle walk:1 combat:2 turns:1; do
  t=$(echo $tr | tr ':' '_')
  timeout 300 $G ${=C} --K 4096 --S 32 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --events $tr --json $O/fp64g2c24_$t.json >/dev/null 2>&1
  timeout 300 $G ${=C} --K 2048 --S 32 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 131072 --cpu-S 1 --events $tr --json $O/fp64g2c24_small_$t.json >/dev/null 2>&1
  LLMVM_MACHINE=mixed timeout 300 $G ${=C} --K 4096 --S 32 --gpus 0 --verifier-cpus 9-15 --events $tr --json $O/mixedg1_$t.json >/dev/null 2>&1
done
