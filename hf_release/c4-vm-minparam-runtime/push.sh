#!/usr/bin/env bash
# STAGED — review, set HF_NAMESPACE, then run. NOT executed by the build agents.
# Requires: pip install -U huggingface_hub ; hf auth login
#
# repo_type NOTE: this is a REFERENCE RUNTIME (a tensor-VM interpreter), NOT a
# transformers model — there are no weights and no `AutoModel` entry point. Either
# repo_type works on the hub:
#   * `model`   — keeps it alongside the sibling c4-vm-* model repos (the card
#                 states plainly it is an interpreter, not a transformers model).
#   * `dataset` — arguably a better fit for a code-only reference artifact.
# We default to `model` for sibling parity; flip REPO_TYPE=dataset if preferred.
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO_TYPE="${REPO_TYPE:-model}"     # model | dataset
REPO="${HF_NAMESPACE}/c4-vm-minparam-runtime"

# 1) create the repo (idempotent)
hf repo create "$REPO" --repo-type "$REPO_TYPE" -y || true

# 2) upload everything except this script and the git dir.
hf upload "$REPO" . --repo-type "$REPO_TYPE" --exclude "push.sh" --exclude ".git*"

# --- legacy CLI form (if only `huggingface-cli` is available) ----------------
# huggingface-cli repo create "$REPO" --type "$REPO_TYPE" -y || true
# huggingface-cli upload "$REPO" . --repo-type "$REPO_TYPE" --exclude "push.sh" --exclude ".git*"
