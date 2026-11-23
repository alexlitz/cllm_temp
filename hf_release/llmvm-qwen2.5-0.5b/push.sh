#!/usr/bin/env bash
# STAGED, never run by the agent that prepared this directory.
# Review, set HF_NAMESPACE, then run. Requires: pip install -U huggingface_hub; hf auth login
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=alexlitz}"
REPO="${HF_NAMESPACE}/llmvm-qwen2.5-0.5b"
hf repo create "$REPO" --repo-type model --private -y || true
hf upload "$REPO" . --repo-type model --exclude "push.sh" ".git*" "__pycache__/*" "*/__pycache__/*"
