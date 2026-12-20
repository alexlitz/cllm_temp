#!/bin/bash
# series.sh: interleaved fps runs, 26 scripted E1M1 frames.  Env: O, RUNS, T (target dir), CONFIGS (list of names)
# config files /tmp/dnf/cfg/NAME.sh define CMD (full command line without --json)
O=${O:-/tmp/dnf/series}; mkdir -p $O; R=${RUNS:-3}
for i in $(seq 1 $R); do
  for c in $CONFIGS; do
    . /tmp/dnf/cfg/$c.sh
    uptime > $O/${c}_r$i.load
    timeout ${TMO:-200} $CMD --json $O/${c}_r$i.json > /dev/null 2> $O/${c}_r$i.err
  done
done
python3 /tmp/dnf/bin/summ.py $O $CONFIGS
