#!/bin/bash
# series2.sh: interleaved fps runs; each config in its own subshell (env exports stay local)
O=${O:-/tmp/dnf/series}; mkdir -p $O; R=${RUNS:-3}
for i in $(seq 1 $R); do
  for c in $CONFIGS; do
    ( . /tmp/dnf/cfg/$c.sh
      uptime > $O/${c}_r$i.load
      timeout ${TMO:-200} $CMD $EXTRA --json $O/${c}_r$i.json > /dev/null 2> $O/${c}_r$i.err )
  done
done
python3 /tmp/dnf/bin/summ.py $O $CONFIGS
