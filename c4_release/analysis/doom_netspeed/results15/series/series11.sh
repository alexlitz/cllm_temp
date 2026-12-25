#!/bin/bash
# series 11: memory pressure as the state variable — /dev/shm filled with a dead 16 GB tmpfs file (as the leaked blocks had
# it: 25 of 32 GB) against empty, alternating, two-worker runs, no probes
cd /home/alexlitz/wave14_netspeed_two_workers 2>/dev/null || cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
P=/dev/shm/w14f/press.bin
fallocate -l 16G $P 2>/dev/null || dd if=/dev/zero of=$P bs=1M count=16000 status=none
du -sh $P; grep -E "MemAvailable" /proc/meminfo
NOCHASE=1 SAMPLER=0 ./run.sh pr_on1 walk2 2>&1 | tail -1 | cut -c1-60
NOCHASE=1 SAMPLER=0 ./run.sh pr_on2 walk2 2>&1 | tail -1 | cut -c1-60
rm -f $P; sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null
grep -E "MemAvailable" /proc/meminfo
NOCHASE=1 SAMPLER=0 ./run.sh pr_off1 walk2 2>&1 | tail -1 | cut -c1-60
NOCHASE=1 SAMPLER=0 ./run.sh pr_off2 walk2 2>&1 | tail -1 | cut -c1-60
echo SERIES11 DONE
