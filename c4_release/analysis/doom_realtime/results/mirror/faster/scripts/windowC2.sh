#!/bin/bash
# quiet window 2 (C1' throughput only): campaign jobs paused; always cont on exit; <= 10 min
O=${O:-/tmp/dnf/qw2}; mkdir -p $O
trap '~/c4_runs/quiet_window.sh cont >> $O/qw.txt 2>&1; date +%s >> $O/qw.txt' EXIT
~/c4_runs/quiet_window.sh stop > $O/qw.txt 2>&1; date +%s >> $O/qw.txt
sleep 3; uptime > $O/load_start.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_start.txt
O=$O/tput RUNS=2 FR=600 TMO=120 CONFIGS="b16_base_c1p g1_base_c1p b16_v1lean_c1p b8_v5pad_c1p b8_v5fidc_c1p b8_v5leanq_c1p" timeout 480 /tmp/dnf/bin/tput.sh > $O/tput.txt 2>&1
uptime > $O/load_end.txt; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $O/load_end.txt
