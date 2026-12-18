#!/bin/sh
# native_classify.sh NAME KEYS.bin N IMAGE OUT.json -- the fidelity agent's classifier
# (fix/doom-port-fidelity analysis/doom_fidelity/tools/classify.py: reference VM frames vs native
# linuxdoom-1.10 on the same committed input log; every differing frame classified UB-only
# (vanilla out-of-block texel reads) or other), run on a pipeline run's committed input log.
# Uses a private copy of the tools (/tmp/fidcls); nothing is written to the fidelity worktree.
# *[draft -- AI-written, pending review]*
set -e
FT=${FIDTOOLS:-/home/alexlitz/c4_wt/doom-fidelity/c4_release/analysis/doom_fidelity/tools}
mkdir -p /tmp/fidcls/results
[ -d /tmp/fidcls/tools ] || cp -r "$FT" /tmp/fidcls/
cp "$2" /tmp/fidcls/results/keys_$1.bin
python3 /tmp/fidcls/tools/classify.py "$1" "$3" "$(realpath "$4")" "$(realpath -m "$5")"
