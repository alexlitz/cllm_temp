#!/bin/bash
# CPU gates with the final binaries: C1' tampers (doom_rt), C0-C7 tampers (faithful image), port battery
D=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aadd6df36ed3e694e/c4_release/analysis/doom_realtime
cd $D
DOOM_RT=/tmp/dnf/v3/doom_rt TAMPER_OUT=tamper_c1p_fastpath.json python3 gates/tamper_c1p.py /tmp/mirror_dirty/libmir_e1m1.so > /tmp/dnf/tamper_c1p_v3.log 2>&1
DOOM_RT=/tmp/dnf/v3/doom_rt IMG=/tmp/fid2/doom_fidelity.c4img REF=/tmp/fid2/fid_ref26.json MIRROR_EXTRA="--local-states --mirror-ext-cache" TAMPER_OUT=tamper_mirror_fastpath.json python3 gates/tamper_mirror.py /tmp/dnf/fidpad/pgo/libpgo.so /tmp/fid2/aot/libaot_e1m1.so > /tmp/dnf/tamper_mirror_v3.log 2>&1
/tmp/dnf/v3/port_battery /home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/web_canonical/results/port_battery results/mirror/faster/port_battery.json > /dev/null
echo gates-done
