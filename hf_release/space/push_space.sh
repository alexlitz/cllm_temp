#!/usr/bin/env bash
# STAGED — review, set HF_NAMESPACE, then run. NOT executed by the build agents.
# Vendors the shared runtime + light model repos + the c4_min package next to app.py,
# then uploads the self-contained Docker Space.
# Requires: pip install -U huggingface_hub ; hf auth login
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"
REPO="${HF_NAMESPACE}/c4-vm-live-demo"
HERE="$(cd "$(dirname "$0")" && pwd)"
HFR="$(cd "$HERE/.." && pwd)"          # hf_release/

# 1) vendor the shared weight-guarded runtime (single source of truth)
rm -rf "$HERE/c4vm_runtime"
cp -r "$HFR/c4vm_runtime" "$HERE/c4vm_runtime"

# 2) vendor the LIGHT model repos the Space loads live (minimal + minparam-runtime)
mkdir -p "$HERE/models"
for slug in c4-vm-minimal c4-vm-minparam-runtime; do
  rm -rf "$HERE/models/$slug"
  cp -r "$HFR/$slug" "$HERE/models/$slug"
done
# the minimal repo needs its 353 MB safetensors; ensure export_weights ran:
if [[ ! -f "$HERE/models/c4-vm-minimal/model.safetensors" ]]; then
  echo "WARN: models/c4-vm-minimal/model.safetensors absent -- run c4-vm-minimal/export_weights.py first" >&2
fi

# 3) vendor the clean-room c4_min package (the byte-exact demos import it).  Point
#    C4_RELEASE at your checkout (default: three levels up from hf_release).
C4_RELEASE="${C4_RELEASE:-$(cd "$HFR/../c4_release" 2>/dev/null && pwd || true)}"
if [[ -n "${C4_RELEASE:-}" && -d "$C4_RELEASE/c4_min" ]]; then
  rm -rf "$HERE/c4_min"
  cp -r "$C4_RELEASE/c4_min" "$HERE/c4_min"
else
  echo "WARN: c4_min not vendored (set C4_RELEASE=/path/to/c4_release). The byte-exact" >&2
  echo "      Run-C / Mandelbrot demos need it; the fps tab works without it." >&2
fi

# 4) create the Space (Docker SDK) and upload (idempotent)
hf repo create "$REPO" --repo-type space --space_sdk docker -y || true
hf upload "$REPO" "$HERE" . --repo-type space \
  --exclude "push_space.sh" --exclude ".git*" --exclude "__pycache__/*"

# --- legacy CLI form (if only `huggingface-cli` is available) ----------------
# huggingface-cli repo create "$REPO" --type space --space_sdk docker -y || true
# huggingface-cli upload "$REPO" "$HERE" . --repo-type space \
#   --exclude "push_space.sh" --exclude ".git*"
