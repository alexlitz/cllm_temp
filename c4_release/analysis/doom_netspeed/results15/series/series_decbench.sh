#!/bin/bash
# decbench series: the host decode (fd_dec_apply2 over a 16.8M-row chunk of synthetic records) on CPU 5 (CCD A, the
# worker's CCD) with the records in the local L3 / in DRAM / written by a thread on CCD D (cpu 27) just before; and the
# "dram" case next to 16 streaming readers on CCDs B and D.  Each line: JSON from decbench.py.
cd /home/alexlitz/c4_runs/wave14_netspeed_two_workers
PY=/home/alexlitz/.pyenv/versions/3.12.6/bin/python3
CPUS="8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31"
echo "local:";  $PY decbench.py 5 local 10 2>/dev/null
echo "dram:";   $PY decbench.py 5 dram 10 2>/dev/null
echo "remote (writer on cpu 27, CCD D):"; $PY decbench.py 5 remote 10 27 2>/dev/null
echo "remote (writer on cpu 19, CCD C):"; $PY decbench.py 5 remote 10 19 2>/dev/null
./memprobe read $CPUS 128 40 > /dev/null 2>&1 &
BP=$!
sleep 2
echo "dram + 16 readers on CCDs B,D:"; $PY decbench.py 5 dram 10 2>/dev/null
echo "local + 16 readers:"; $PY decbench.py 5 local 10 2>/dev/null
echo "remote(cpu 19, CCD C) + 16 readers:"; $PY decbench.py 5 remote 10 19 2>/dev/null
kill $BP 2>/dev/null; sleep 0.3
echo "DEC BENCH DONE"
