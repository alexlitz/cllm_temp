#!/bin/bash
# wave 15 (generality): a frozen copy of a commit for the queue gates, as doom_netspeed/r14tw/freeze14tw.sh (plus gen11.py of
# the base commit f4be85375 for src_identity.py).  usage: freeze15g.sh COMMIT  -> ~/c4_runs/wave15_generality/frozen_COMMIT
# *[draft -- AI-written, pending review]*
set -e
C=$1
cd "$(dirname "$0")/../../../.."
F=/home/alexlitz/c4_runs/wave15_generality/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_generality \
    c4_release/analysis/doom_steps_opt/results c4_release/analysis/doom_fidelity c4_release/tests | tar -x -C "$F"
git show f4be85375:c4_release/c4_min/minparam_frames/gen11.py > "$F/gen11_base_f4be85375c.py"
mkdir -p "$F/c4_release/analysis/browser_webgpu/web"
cp c4_release/analysis/browser_webgpu/web/doom1.wad "$F/c4_release/analysis/browser_webgpu/web/"
cp c4_release/analysis/browser_webgpu/web/doom_interactive_level32.c4img "$F/c4_release/analysis/browser_webgpu/web/"
du -sh "$F"
