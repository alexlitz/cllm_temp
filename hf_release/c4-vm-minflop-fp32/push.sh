#!/usr/bin/env bash
# Review, set HF_NAMESPACE, then run. Requires: pip install -U huggingface_hub; hf auth login
# The repo stays PRIVATE — do not pass --public.
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO="${HF_NAMESPACE}/llmvm-fp32"
hf repo create "$REPO" --repo-type model -y || true
hf upload "$REPO" . --repo-type model --exclude "push.sh" ".git*" "__pycache__"
