#!/bin/bash
# series 13: the dose — 4 / 8 / 16 GB held resident (holdmem.py) against baseline, alternating; two-worker runs; sampler on
# (CPU 5) so the per-run memory state is logged
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
run() { NOCHASE=1 SPIN=5 ./run.sh $1 walk2 2>&1 | tail -1 | cut -c1-40; }
run db0
for g in 4 8 16; do
  $PY holdmem.py $g 300 > /dev/null 2>&1 &
  HP=$!; sleep $((g + 4))
  grep -E "MemAvailable|MemFree" /proc/meminfo | tr '\n' ' '; echo
  run dp${g}
  kill $HP 2>/dev/null; wait $HP 2>/dev/null
  sleep 4
  run db$g
done
echo SERIES13 DONE
