#!/bin/bash
# filltest2: LOADED dependent-load latency (chase on CCD D under 8 readers on CCD A+C, all fresh allocations) at increasing
# fill levels (dead tmpfs file), two rounds; the readers' own aggregate rate too (sum of the per-thread final lines)
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
P=/dev/shm/w14f/press.bin
one() {
  rm -f /tmp/bw_*.json
  for c in 0 1 2 3 16 17 18 19; do ./memprobe read 256 $c 4 2>/dev/null > /tmp/bw_$c.json & done
  sleep 0.7
  ch=$(./memprobe chase 29 256 2.5 | tail -1 | grep -o '"ns_per_load": [0-9.]*' | cut -d' ' -f2)
  sleep 2.8
  tot=$(for c in 0 1 2 3 16 17 18 19; do tail -1 /tmp/bw_$c.json | grep -o '"gbps": [0-9.]*' | cut -d' ' -f2; done | awk '{s+=$1} END {printf "%.0f", s}')
  echo "  fill $1G: MemAvailable $(grep MemAvailable /proc/meminfo | awk '{print int($2/1048576)}')G | 8 readers ${tot} GB/s | chase under load ${ch} ns | buddy o8-10 $(grep 'zone *Normal' /proc/buddyinfo | awk '{print $13, $14, $15}')"
}
for r in 1 2; do
  for g in 0 6 12 18 24; do
    rm -f $P; [ $g -gt 0 ] && dd if=/dev/zero of=$P bs=1M count=$((g * 1024)) status=none
    one $g
  done
done
rm -f $P
