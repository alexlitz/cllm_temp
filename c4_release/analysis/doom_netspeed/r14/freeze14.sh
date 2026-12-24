#!/bin/bash
# round 14: a frozen copy of a commit for the queue jobs (as r13/freeze13.sh).  *[draft — AI-written, pending review]*
# usage: freeze14.sh COMMIT    -> ~/c4_runs/wave14_netspeed_mixed_control/frozen_COMMIT/c4_release/...
set -e
C=$1
cd "$(dirname "$0")/../../../.."
F=/home/alexlitz/c4_runs/wave14_netspeed_mixed_control/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_steps_opt/results \
    c4_release/analysis/doom_fidelity | tar -x -C "$F"
mkdir -p "$F/c4_release/analysis/browser_webgpu/web"
cp c4_release/analysis/browser_webgpu/web/doom1.wad "$F/c4_release/analysis/browser_webgpu/web/"
mkdir -p "$F/c4_release/analysis/doom_netspeed/results14/gates"
du -sh "$F"; echo "$F"
