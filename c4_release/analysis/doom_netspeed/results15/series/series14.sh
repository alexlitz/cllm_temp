#!/bin/bash
# series 14: does memory filling DURING a run slow the running workers?  long run (frames 1-1099, ~25 s of decode); 16 GB is
# allocated by holdmem.py starting ~6 s after the workers' job began (so it lands ~6-12 s into the decode)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh mid_ctrl walk2 2>&1 | tail -1 | cut -c1-40
( WB=0,550,1099 NOCHASE=1 SAMPLER=0 ./run.sh mid_fill walk2 > mid_fill.log 2>&1 & )
sleep 44
$PY holdmem.py 16 60 > /dev/null 2>&1 &
HP=$!
sleep 90
kill $HP 2>/dev/null
tail -c 300 mid_fill.log | tr '\n' ' ' | cut -c1-120; echo
echo SERIES14 DONE
