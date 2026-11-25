# weight sets measured here (sparse exports; sha256 of the state dict in brackets)
WT=/home/alexlitz/c4_wt/spec-05b-everywhere
declare -A NPZ=(
  [v2]=$WT/hf_release/llmvm-qwen2.5-0.5b/weights/llmvm_qwen05b.sparse.npz   # 8306321d (package, canonical)
  [v3]=$HOME/c4_runs/v3_memhead/v3b.sparse.npz                              # e7aad237 (rebuild/05b-v3-memhead)
  [v1]=$WT/hf_release/llmvm-qwen2.5-0.5b/weights/v1/llmvm_qwen05b.v1.sparse.npz   # 5bccf8bb (negative control)
  [v3v4b]=$HOME/c4_runs/v4_divide/v3v4b.sparse.npz                          # 3528187f (rebuild/05b-v4-divide-on-v3)
)
RES=$WT/c4_release/analysis/spec_05b_everywhere/results
SPEC="python $WT/c4_release/c4_min/spec_qwen05b.py"
