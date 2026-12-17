#!/bin/zsh
O=/tmp/mirror_k/$1; mkdir -p $O; TR=${2:-walk:1}; FR=${3:-200}
G=/tmp/doom_mirror_target/release/doom_gpu; L=/tmp/doom_mirror_target/libgpu_verify.so; M=/tmp/mirror_e1m1/libmir_e1m1.so
C="--mode e1m1 --lib $L --quiet --mirror $M --rule c1prime --block-aligned --K 4096 --S 32 --pin-draft 29 --gpus 0,1 --verifier-cpus 0-27 --cpu-workers 24 --cpu-queue 4 --cpu-K 262144 --cpu-S 1 --frames $FR --events $TR"
for pol in 0 1 2 adaptive:3; do for bs in 8388608 33554432; do
  tag=$(echo $pol | tr ':' '_')_b$((bs/1048576))
  timeout 300 $G ${=C} --lead $pol --batch-steps $bs --json $O/$tag.json >/dev/null 2>&1
done; done
