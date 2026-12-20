#!/bin/bash
# Same-session plain-loop throughput (run_c, B=1, CPU 1 thread) of the three runtime packages on the
# bench_cpu.py program set, back to back in one job: mixed (fp32 limbs + fp64 islands, the default
# evaluation), fp64 (whole-value float64), fp32 (float32 limbs).  *[draft -- AI-written, pending review]*
set -u
cd "$(dirname "$0")/../.."
T=$(cd .. && pwd)
O=analysis/runtime_w8/results
mkdir -p $O
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
ok=0; lines=""
for spec in "c4-vm-minflop-mixed c4vm_minflop_mixed mixed" "c4-vm-minflop c4vm_minflop fp64" "c4-vm-minflop-fp32 c4vm_minflop_fp32 fp32"; do
  set -- $spec
  out=$(python3 analysis/llmvm_mixed/bench_pkg.py --pkg $T/hf_release/$1 --module $2 --json $O/bench_$3.json 2>&1)
  echo "$out" | tail -6
  l=$(echo "$out" | grep '^PROOF_RESULT' | tail -1)
  case "$l" in "PROOF_RESULT: PROVEN"*) ;; *) ok=1;; esac
  lines="$lines [$3] ${l#PROOF_RESULT: PROVEN }"
done
if [ $ok = 0 ]; then echo "PROOF_RESULT: PROVEN same-session plain loop:$lines"; else echo "PROOF_RESULT: REFUTED$lines"; fi
exit $ok
