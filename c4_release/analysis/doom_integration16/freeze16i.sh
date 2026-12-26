#!/bin/bash
# (wave 16 integration) a frozen copy of a commit of the combined tree for the queue gates: the union of what the merged
# branches' freeze scripts take (r15live/freeze15.sh, doom_generality/tools/freeze15g.sh, doom_boot_realtime/freeze16.sh,
# doom_session_length/freeze16.sh) -- including the committed e8d9b910 image, whose absence from wave 15's frozen copy made
# the five w15liveb-live-* jobs end without a verdict.  ~210 MB.
# usage: freeze16i.sh COMMIT [DIR]  -> DIR/frozen_COMMIT (default ~/c4_runs/wave16_integration_runs)
# *[draft -- AI-written, pending review]*
set -e
C=$1
cd "$(dirname "$0")/../../.."
F=${2:-$HOME/c4_runs/wave16_integration_runs}/frozen_$C
mkdir -p "$F"
P=$(git ls-tree --name-only "$C" c4_release/ | grep -v '^c4_release/analysis$' | grep -v 'npz.bak')
git archive "$C" hf_release $P c4_release/analysis/doom_netspeed c4_release/analysis/doom_generality \
    c4_release/analysis/doom_boot_realtime c4_release/analysis/doom_session_length c4_release/analysis/doom_integration16 \
    c4_release/analysis/doom_live c4_release/analysis/doom_steps_opt c4_release/analysis/doom_fidelity \
    c4_release/analysis/frames_doom_faithful/lean c4_release/analysis/doom_realtime/results/mirror/fidelity_final/soak \
    c4_release/analysis/browser_webgpu/web/doom1.wad c4_release/analysis/browser_webgpu/web/doom_interactive_level32.c4img \
    | tar -x -C "$F"
git show ce8a9c65c:c4_release/c4_min/minparam_frames/gen11.py > "$F/gen11_base_ce8a9c65c.py"
git show 00e91b029:c4_release/c4_min/minparam_frames/gen11.py > "$F/gen11_base_00e91b029.py"
git show 00e91b029:c4_release/c4_min/minparam_frames/gpu_frames2.py > "$F/gpu_frames2_base_00e91b029.py"
du -sh "$F"
