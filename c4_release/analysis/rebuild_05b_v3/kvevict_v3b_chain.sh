#!/bin/bash
# generate the v3 (e7aad237) eviction policies, then prove them (dominance check + runner code).
set -e
NPZ=$HOME/c4_runs/v3_memhead/v3b.sparse.npz
R=analysis/kv_evict_05b/results
LLMVM_05B_NPZ=$NPZ python3 analysis/kv_evict_05b/analyze.py --threads 3 --eps-rel 1e-6 --eps-abs 1e-4 --out $R/policy_tol_v3b.json
LLMVM_05B_NPZ=$NPZ python3 analysis/kv_evict_05b/analyze.py --threads 3 --eps-rel 1e-6 --eps-abs 1e-4 --check $R/policy_tol_v3b.json --out /tmp/kvevict_v3b_unused.json | tail -1 > /tmp/kv_v3b_check.txt
python3 analysis/kv_evict_05b/check_policy_code.py --policy $R/policy_tol_v3b.json | tail -1 > /tmp/kv_v3b_code.txt
cat /tmp/kv_v3b_check.txt /tmp/kv_v3b_code.txt
if grep -q "PROOF_RESULT: PROVEN" /tmp/kv_v3b_check.txt && grep -q "PROOF_RESULT: PROVEN" /tmp/kv_v3b_code.txt; then
  echo "PROOF_RESULT: PROVEN policy_tol_v3b.json generated from and implied by the v3 e7aad237 weights (dominance check + runner-code check)"
else
  echo "PROOF_RESULT: REFUTED one of the checks failed"; exit 1
fi
