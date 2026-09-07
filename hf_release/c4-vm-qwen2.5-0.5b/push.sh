#!/usr/bin/env bash
# STAGED — review, set HF_NAMESPACE, then run. NOT executed by the build agents.
# Requires: pip install -U huggingface_hub ; hf auth login
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO="${HF_NAMESPACE}/c4-vm-qwen2.5-0.5b"

# 1) create the model repo (idempotent)
hf repo create "$REPO" --repo-type model -y || true

# 2) upload everything except this script and the git dir.
#    model.safetensors is tracked via .gitattributes (LFS) when git-pushed; the
#    `hf upload` path uploads it as a regular large file (fine for HF hub).
hf upload "$REPO" . --repo-type model --exclude "push.sh" --exclude ".git*"

# --- legacy CLI form (if only `huggingface-cli` is available) ----------------
# huggingface-cli repo create "$REPO" --type model -y || true
# huggingface-cli upload "$REPO" . --repo-type model --exclude "push.sh" --exclude ".git*"
