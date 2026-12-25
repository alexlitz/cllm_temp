#!/bin/bash
# test: sampler cadence with the four chasers running (as run.sh starts them), 5 s
MY=/home/alexlitz/c4_runs/wave14_netspeed_two_workers
cd $MY
rm -f chase_t_*.jsonl /tmp/w14ns_t3.jsonl
CHPIDS=""
for c in 39 47 55 63; do
  $MY/memprobe chase $c 128 8 > $MY/chase_t_$c.jsonl 2>/dev/null &
  CHPIDS="$CHPIDS $!"
done
sleep 0.3
$HOME/.pyenv/versions/3.12.6/bin/python3 sampler.py --out /tmp/w14ns_t3.jsonl --hz 10 --duration 5 --match "gpu-serve|spawn_main" > /dev/null 2>&1
echo "samples: $(grep -c '"thr"' /tmp/w14ns_t3.jsonl)  chasers: $(echo $CHPIDS | wc -w)"
wc -l chase_t_*.jsonl
head -2 chase_t_39.jsonl
for p in $CHPIDS; do kill $p 2>/dev/null; done
sleep 0.2
echo "left: $(pgrep -af 'memprobe' | grep -v pgrep | wc -l)"
rm -f chase_t_*.jsonl
