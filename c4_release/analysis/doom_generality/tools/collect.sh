#!/bin/bash
# copy a run's result, log and machine-state files from the scratch log directory (W = ~/c4_runs/wave15_generality)
# into analysis/doom_generality/results/<prog>/ (the .out console log without its per-frame events; an error run's
# traceback is kept: the last 60 lines).  *[draft -- AI-written, pending review]*
#   tools/collect.sh PROG NAME [NAME...]      (NAME = the run's name, as given to run_one.sh)
cd "$(dirname "$0")/.."
P=$1; shift
W=${W:-/home/alexlitz/c4_runs/wave15_generality}
mkdir -p results/$P
for n in "$@"; do
  for ext in json state; do
    [ -f $W/$n.$ext ] && cp $W/$n.$ext results/$P/
  done
  [ -f $W/${n}_log.jsonl ] && cp $W/${n}_log.jsonl results/$P/
  if [ -f $W/$n.out ]; then
    # (a run that ends normally still prints an ignored BufferError of SharedMemory.__del__ at exit: not an error)
    if [ -f $W/$n.json ]; then
      grep -v '"event": "frame"' $W/$n.out | grep -v "BufferError\|Exception ignored\|_mmap.close\|self.close()\|shared_memory.py\|_contextlib.py\|return func(\*args\|resource_tracker\|warnings.warn\|^ *\^" > results/$P/${n}_console.txt
      rm -f results/$P/${n}_error.txt
    else
      { echo "== console log of $n: the error (last 60 lines; the full log is in $W/$n.out)"; tail -60 $W/$n.out; } > results/$P/${n}_error.txt
      rm -f results/$P/${n}_console.txt
    fi
  fi
  echo "collected $n -> results/$P/"
done
