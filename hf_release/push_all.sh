#!/usr/bin/env bash
# ============================================================================
#  MASTER STAGED PUSH — review, set HF_NAMESPACE, then run.  NOT executed by
#  the build agents.  Uploads the five c4-VM model repos + the shared Space.
#
#  Requires:  pip install -U huggingface_hub ;  hf auth login
#  Usage:     export HF_NAMESPACE=youruser  &&  bash push_all.sh
#
#  Each repo has its OWN push.sh (repo-create + hf upload, weights LFS-tracked via
#  .gitattributes); this master script just runs them in-order from their dirs, then
#  the Space via space/push_space.sh.  Nothing here is run until YOU run it.
# ============================================================================
set -euo pipefail
: "${HF_NAMESPACE:?set to your HF user/org, e.g. export HF_NAMESPACE=youruser}"

HERE="$(cd "$(dirname "$0")" && pwd)"

# The five model repos, in dependency-light order (light first).
REPOS=(
  c4-vm-minimal
  c4-vm-minparam-runtime
  # c4-vm-qwen2.5-0.5b: NOT released (8-bit base ISA; everything must be 32-bit)
  # c4-vm-doom-realtime / c4-vm-gamelogic-realtime: HELD until their fps is
  # measured end to end on real frames (2026-11-17); their cards quote projections.
  c4-vm-minflop
)

echo "=================================================================="
echo " c4-VM release -> HF namespace: ${HF_NAMESPACE}"
echo " repos: ${REPOS[*]}"
echo " + Space: ${HF_NAMESPACE}/c4-vm-live-demo"
echo "=================================================================="
echo "Review each repo's push.sh + space/push_space.sh BEFORE running."
echo

for slug in "${REPOS[@]}"; do
  dir="$HERE/$slug"
  echo "------------------------------------------------------------------"
  echo ">> $slug"
  if [[ ! -x "$dir/push.sh" && ! -f "$dir/push.sh" ]]; then
    echo "   [skip] $dir/push.sh not found" >&2
    continue
  fi
  # each repo's push.sh uploads FROM its own directory (relative '.')
  ( cd "$dir" && bash push.sh )
done

echo "------------------------------------------------------------------"
echo ">> space (c4-vm-live-demo)"
if [[ -f "$HERE/space/push_space.sh" ]]; then
  ( cd "$HERE/space" && bash push_space.sh )
else
  echo "   [skip] space/push_space.sh not found" >&2
fi

echo "=================================================================="
echo " DONE — pushed 5 model repos + the Space to ${HF_NAMESPACE}."
echo "=================================================================="
