#!/bin/bash
# round 13: a frozen copy of a commit for the queue gates (as r12/freeze12.sh), plus gen11.py of the base commit for
# src_identity.py (a frozen copy has no git).  *[draft -- AI-written, pending review]*
# usage: freeze13.sh COMMIT    -> ~/c4_runs/wave14_netspeed_fp64_mixed/frozen_COMMIT
set -e
C=$1
cd "$(dirname "$0")/../../../.."
F=/home/alexlitz/c4_runs/wave14_netspeed_fp64_mixed/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_steps_opt/results \
    c4_release/analysis/doom_fidelity | tar -x -C "$F"
git show ce8a9c65c:c4_release/c4_min/minparam_frames/gen11.py > "$F/gen11_base_ce8a9c65c.py"
mkdir -p "$F/c4_release/analysis/browser_webgpu/web"
cp c4_release/analysis/browser_webgpu/web/doom1.wad "$F/c4_release/analysis/browser_webgpu/web/"
du -sh "$F"
