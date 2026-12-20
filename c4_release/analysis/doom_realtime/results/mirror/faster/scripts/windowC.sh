#!/bin/bash
# quiet window: campaign jobs paused (quiet_window.sh stop ... cont, always cont on exit); <= 10 min
O=${O:-/tmp/dnf/qw}; mkdir -p $O
trap '~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1; date +%s >> $O/qw.txt' EXIT
~/c4_runs/quiet_window.sh stop > $O/qw.txt 2>&1; date +%s >> $O/qw.txt
sleep 3; uptime > $O/load_start.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_start.txt
O=$O/tput RUNS=2 FR=600 CONFIGS="base_c1p v1lean_c1p v5pad_c1p v5fidc_c1p v5leanq_c1p" timeout 360 /tmp/dnf/bin/tput.sh > $O/tput.txt 2>&1
uptime > $O/load_mid.txt
O=$O/c0c7 RUNS=2 CONFIGS="base_c0c7 v6pad_c0c7 v1lean_c0c7 v6lean_c0c7" timeout 150 /tmp/dnf/bin/series2.sh > $O/c0c7.txt 2>&1
uptime > $O/load_end.txt
