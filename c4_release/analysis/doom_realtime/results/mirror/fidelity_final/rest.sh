#!/bin/bash
D=/home/alexlitz/c4_wt/doom-mirror/c4_release/analysis/doom_realtime; PY=$HOME/.pyenv/versions/3.12.6/bin/python3
export IMG=/tmp/fid2/doom_fidelity.c4img LIBMIR=/tmp/fid2/libmir_e1m1.so PY
O=/tmp/fid2/lat_cont RUNS=3 FIMG=$IMG FMIR=$LIBMIR /tmp/fid/lat.sh > /tmp/fid2/lat_cont.txt 2>&1
cd /tmp/fid2
FRAMES=1000 MAX_WALL_S=400 $PY $D/gates/peer_closed_loop.py /tmp/fid2/peer random bot:1 bot:3 bot:4 bot:5 bot:6 bot:7 remote replay:$D/peers/session_scripted_view1.txt slow bursty flaky > /tmp/fid2/peer.log 2>&1
mkdir -p /tmp/fid2/tamper; (cd $D && PEER=bot $PY gates/tamper_play.py $LIBMIR /tmp/doom_mirror_target/libgpu_verify.so /tmp/fid2/tamper > /tmp/fid2/tamper.log 2>&1)
MEMLOG=1 $PY $D/gates/peer_soak.py /tmp/fid2/soak 600 1 > /tmp/fid2/soak.log 2>&1
echo ALLDONE >> /tmp/fid2/soak.log
