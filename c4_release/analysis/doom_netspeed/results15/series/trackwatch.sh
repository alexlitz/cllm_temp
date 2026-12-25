#!/bin/bash
# watch the worker's resource-tracker process through one run: its state, and what happens to it at the worker's exit
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
NOCHASE=1 SAMPLER=0 ./run.sh tw1 walk1 > tw1.log 2>&1 &
RP=$!
# wait for the worker's ready.json
for t in $(seq 1 200); do [ -f /dev/shm/w14f/serve_0/ready.json ] && break; sleep 0.5; done
WP=$(~/.pyenv/versions/3.12.6/bin/python3 -c "import json; print(json.load(open('/dev/shm/w14f/serve_0/ready.json'))['pid'])" 2>/dev/null)
echo "worker pid $WP at $(date +%H:%M:%S)"
prev=""
while kill -0 $RP 2>/dev/null; do
  kids=$(pgrep -P $WP 2>/dev/null | tr '\n' ' ')
  for k in $kids; do
    cl=$(ps -o args= -p $k 2>/dev/null | cut -c1-60)
    st=$(ps -o stat= -p $k 2>/dev/null)
    line="$k [$st] $cl"
    case "$prev" in *"$k"*) ;; *) echo "$(date +%H:%M:%S.%N | cut -c1-12) child appears: $line";; esac
  done
  for k in $prev_kids; do
    case " $kids " in *" $k "*) ;; *) echo "$(date +%H:%M:%S.%N | cut -c1-12) child gone: $k  (was: $(grep "^$k " /tmp/tw_kids 2>/dev/null | cut -d' ' -f2- | cut -c1-60))";; esac
  done
  for k in $kids; do echo "$k $(ps -o args= -p $k 2>/dev/null | cut -c1-70)" >> /tmp/tw_kids; done
  prev_kids="$kids"
  sleep 0.3
done
echo "run.sh ended at $(date +%H:%M:%S)"
rm -f /tmp/tw_kids
ls -la --time-style=+%H:%M:%S /dev/shm/psm_* | awk '{print $6, $7}' | tail -2
grep -c "resource_tracker\|leaked" w/serve_walk1_fp32_tw1_0.out
