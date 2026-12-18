#!/bin/bash
# quiet window 7: side-by-side throughput (series.sh, 3 runs) + latency (lat.sh, 2 runs); <= 10 min
O=/tmp/fid2/qw7; mkdir -p $O
trap '~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1' EXIT
~/c4_runs/quiet_window.sh stop > $O/qw.txt 2>&1; date +%s >> $O/qw.txt
sleep 3; uptime > $O/load_start.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_start.txt
O=$O/series RUNS=3 FIMG=/tmp/fid2/doom_fidelity.c4img FMIR=/tmp/fid2/libmir_e1m1.so FAOT=/tmp/fid2/aot/libaot_e1m1.so FREF=/tmp/fid2/fid_ref26.json /tmp/fid/series.sh > $O/series.txt 2>&1
uptime > $O/load_mid.txt
O=$O/lat RUNS=2 FIMG=/tmp/fid2/doom_fidelity.c4img FMIR=/tmp/fid2/libmir_e1m1.so /tmp/fid/lat.sh > $O/lat.txt 2>&1
uptime > $O/load_end.txt
~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1; date +%s >> $O/qw.txt; trap - EXIT
