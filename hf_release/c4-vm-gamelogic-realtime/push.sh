#!/usr/bin/env bash
# STAGED — review, set HF_NAMESPACE, then run. NOT executed by the build agents.
# Requires: pip install -U huggingface_hub ; hf auth login
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO="${HF_NAMESPACE}/c4-vm-gamelogic-realtime"

# 0) (re)generate the LEAN COO weights if absent (no dense model, no GPU).  Export
#    against the doom-native-efficient-qwen build code (hier byte-split default ON):
if [[ ! -f model_coo.safetensors ]]; then
  echo "model_coo.safetensors missing -- run export_weights.py first:" >&2
  echo "  PYTHONHASHSEED=0 PYTHONPATH=/path/to/doom-native-efficient-qwen/c4_release python export_weights.py" >&2
  exit 1
fi

# The shared c4vm_runtime package (one level up) must ride along -- copy it into the
# repo dir for a self-contained upload (or vendor it however your Space/repo prefers).
if [[ ! -d c4vm_runtime && -d ../c4vm_runtime ]]; then
  cp -r ../c4vm_runtime ./c4vm_runtime
fi

# 1) create the model repo (idempotent)
hf repo create "$REPO" --repo-type model -y || true

# 2) upload everything except this script and the git dir.
hf upload "$REPO" . --repo-type model --exclude "push.sh" --exclude ".git*"

# --- legacy CLI form (if only `huggingface-cli` is available) ----------------
# huggingface-cli repo create "$REPO" --type model -y || true
# huggingface-cli upload "$REPO" . --repo-type model --exclude "push.sh" --exclude ".git*"
