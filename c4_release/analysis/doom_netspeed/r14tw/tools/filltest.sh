#!/bin/bash
# filltest: latency (memprobe chase) and read bandwidth of a FRESH 256 MB allocation at increasing /dev/shm fill levels
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
P=/dev/shm/w14f/press.bin
for g in 0 4 8 12 16 20 24; do
  rm -f $P; [ $g -gt 0 ] && fallocate -l ${g}G $P 2>/dev/null
  avail=$(grep MemAvailable /proc/meminfo | awk '{print int($2/1048576)}')
  ch=$(./memprobe chase 29 256 1.5 | tail -1 | grep -o '"ns_per_load": [0-9.]*' | cut -d' ' -f2)
  rd=$(./hugetest read 256 small 1.5 29 | grep -o '"gbps": [0-9.]*' | cut -d' ' -f2)
  rd2=$(./hugetest read 256 small 1.5 29 | grep -o '"gbps": [0-9.]*' | cut -d' ' -f2)
  b=$(grep "zone *Normal" /proc/buddyinfo | awk '{print "orders 8-10 free:", $13, $14, $15}')
  echo "fill ${g}G: MemAvailable ${avail}G | chase 256MB fresh: ${ch} ns | read: ${rd} / ${rd2} GB/s | ${b}"
done
rm -f $P
