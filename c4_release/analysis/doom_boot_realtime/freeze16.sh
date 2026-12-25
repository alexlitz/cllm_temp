#!/bin/bash
# (wave 16) a frozen copy of a commit for the queue gates, as r14tw/freeze14tw.sh.
# usage: freeze16.sh COMMIT  -> ~/c4_runs/wave16_boot_realtime/frozen_COMMIT      *[draft -- AI-written, pending review]*
set -e
C=$1
cd "$(dirname "$0")/../../.."
F=$HOME/c4_runs/wave16_boot_realtime/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_boot_realtime \
    c4_release/analysis/doom_steps_opt/results c4_release/analysis/doom_steps_opt/images/r2_e_o2.c4img \
    c4_release/analysis/doom_fidelity c4_release/analysis/browser_webgpu/web/doom1.wad | tar -x -C "$F"
git ls-tree -r 3821c7064 c4_release/c4_min > "$F/base_3821c7064_c4min.lstree"
du -sh "$F"
