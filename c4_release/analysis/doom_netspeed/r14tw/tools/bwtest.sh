#!/bin/bash
# bwtest: aggregate read bandwidth (8 readers on CCD A + C) and dependent-load latency on CCD D, with and without a dead 16 GB
# tmpfs file (pressure), two rounds alternating
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
P=/dev/shm/w14f/press.bin
one() {
  for c in 0 1 2 3 16 17 18 19; do ./memprobe read 256 $c 4 2>/dev/null > /tmp/bw_$c.json & done
  sleep 0.7
  ch=$(./memprobe chase 29 256 2.5 | tail -1 | grep -o '"ns_per_load": [0-9.]*' | cut -d' ' -f2)
  sleep 2.5
  tot=$(cat /tmp/bw_*.json | grep -o '"gbps": [0-9.]*' | cut -d' ' -f2 | awk '{s+=$1} END {print s}')
  echo "  $1: 8 readers total ${tot} GB/s; chase on D under load: ${ch} ns; MemAvailable $(grep MemAvailable /proc/meminfo | awk '{print int($2/1048576)}')G; buddy o9/o10 $(grep 'zone *Normal' /proc/buddyinfo | awk '{print $13, $14}')"
}
rm -f $P; one "no pressure  (round 1)"
fallocate -l 16G $P; one "16 GB pressure (round 1)"
rm -f $P; sleep 1; one "no pressure  (round 2)"
fallocate -l 16G $P; one "16 GB pressure (round 2)"
rm -f $P
