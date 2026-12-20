#!/bin/bash
# 10-minute closed-loop reactive-bot soak, faithful image, compact translation, new verifier + PGO mirror
D=/home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aadd6df36ed3e694e/c4_release/analysis/doom_realtime
export LLMVM_DOOM_COMPACT=1
export DOOM_GPU=/tmp/dnf/v2/doom_gpu LIBGPU=/tmp/dnf/v2/libgpu_verify.so LIBMIR=/tmp/dnf/pgo/libpgo.so IMG=/tmp/fid2/doom_fidelity.c4img
export EXTRA="--cpu-queue 32 --verifier-cpus 0-23,32-55 --pin-draft 28 --wad /home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-aadd6df36ed3e694e/c4_release/analysis/browser_webgpu/web/doom1.wad"
export MEMLOG=1 PY=$HOME/.pyenv/versions/3.12.6/bin/python3
cd $D && $PY gates/peer_soak.py /tmp/dnf/soak 600 1
