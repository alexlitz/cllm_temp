#!/bin/bash
# freeze16.sh COMMIT -> ~/c4_runs/wave16_session_length/frozen_COMMIT : a frozen copy of a commit for the queue jobs
# (as doom_netspeed/r15live/freeze15.sh).  *[draft -- AI-written, pending review]*
set -e
C=$1
cd "$(dirname "$0")/../../.."
F=$HOME/c4_runs/wave16_session_length/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" $P c4_release/analysis/doom_session_length c4_release/analysis/doom_netspeed/r15live \
    c4_release/analysis/doom_netspeed/r14tw c4_release/analysis/doom_netspeed/r13 c4_release/analysis/doom_steps_opt \
    c4_release/analysis/doom_fidelity c4_release/analysis/frames_doom_faithful/lean \
    c4_release/analysis/doom_realtime/results/mirror/fidelity_final/soak | tar -x -C "$F"
mkdir -p "$F/c4_release/analysis/browser_webgpu/web"
cp c4_release/analysis/browser_webgpu/web/doom1.wad "$F/c4_release/analysis/browser_webgpu/web/"
du -sh "$F"
