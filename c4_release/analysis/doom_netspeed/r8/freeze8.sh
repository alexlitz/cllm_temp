#!/bin/bash
# round 8: a frozen copy of a commit for the queue gates (c4_release without the large analysis/ tree, plus
# analysis/doom_netspeed, analysis/doom_steps_opt/results and hf_release).  *[draft -- AI-written, pending review]*
# usage: freeze8.sh COMMIT    -> ~/c4_runs/wave8_netspeed8/frozen_COMMIT
set -e
C=$1
cd "$(dirname "$0")/../../../.."
F=/home/alexlitz/c4_runs/wave8_netspeed8/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_steps_opt/results \
    c4_release/analysis/doom_fidelity | tar -x -C "$F"
mkdir -p "$F/c4_release/analysis/browser_webgpu/web"          # (the WAD the reference VM reads; not in the archive)
cp c4_release/analysis/browser_webgpu/web/doom1.wad "$F/c4_release/analysis/browser_webgpu/web/"
du -sh "$F"
