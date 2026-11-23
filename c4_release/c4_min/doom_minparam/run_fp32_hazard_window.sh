#!/bin/sh
# fp32 package + byte-coherent shim: the Doom window around the first real
# byte->word load (doom step 22,052,517), checkpoint-started from the reference.
# ONE detached process, one thread; the two runs execute one after the other.
#   1. shimmed fp32 machine, doom 22,050,000 -> 22,060,000, lockstep vs plain bytes
#   2. NEGATIVE CONTROL: unshimmed fp32 machine vs the plain-bytes reference
OUT=${OUT:-$HOME/c4_runs/b6_followups}
HERE=$(cd "$(dirname "$0")" && pwd)
WADDIR=${WADDIR:-$HOME/c4_runs/doom_fp64_continuous}
mkdir -p "$OUT"; cd "$WADDIR" || exit 1
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$HERE/run_machine_bc.py" --machine fp32 --mem shim \
  --seed-doom-step 22050000 --stop-doom-step 22060000 --steps 100000000 \
  --mem-check-every 2000 --log-every 1000 \
  --json "$OUT/fp32_shim_hazard_window.json" > "$OUT/fp32_shim_hazard_window.log" 2>&1
python3 "$HERE/run_machine_bc.py" --machine fp32 --mem slot --compare-flat \
  --seed-doom-step 22050000 --steps 8000 --log-every 1000 \
  --json "$OUT/fp32_unshimmed_hazard_window.json" > "$OUT/fp32_unshimmed_hazard_window.log" 2>&1
echo done > "$OUT/fp32_hazard_window.done"
