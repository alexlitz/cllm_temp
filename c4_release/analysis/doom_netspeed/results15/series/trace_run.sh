#!/bin/bash
# trace the chaser + sampler block of run.sh as bash runs it (no measurement run)
MY=/home/alexlitz/c4_runs/wave14_netspeed_two_workers
TAG=tt
cd $MY
set -x
NOCHASE=${NOCHASE:-0}
BURNPID=""; CHPIDS=""
if [ "${NOCHASE:-0}" != 1 ]; then
  rm -f $MY/chase_$TAG_*.jsonl
  for c in ${CHASE:-39 47 55 63}; do
    $MY/memprobe chase $c 128 4 > $MY/chase_${TAG}_$c.jsonl 2>/dev/null &
    CHPIDS="$CHPIDS $!"
  done
fi
set +x
sleep 1.5
echo "CHPIDS=$CHPIDS"
ls -la $MY/ | grep chase_
head -1 "$MY/chase_${TAG}_39.jsonl"
for p in $CHPIDS; do kill $p 2>/dev/null; done
sleep 0.3
echo "left: $(pgrep -af 'memprobe' | grep -v pgrep | wc -l)"
rm -f $MY/chase_$TAG_*.jsonl
