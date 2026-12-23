#!/bin/bash
# wave 14 (open cells): copy a finished run's result.json / log.jsonl from the scratch directory into results/.
# usage: collect.sh NAME [DEST_NAME]        *[draft -- AI-written, pending review]*
W=${W:-/home/alexlitz/c4_runs/wave14_open_cells}
O=$(cd "$(dirname "$0")" && pwd)/results
mkdir -p $O
N=$1; D=${2:-$1}
cp $W/$N/result.json $O/e1m1_${D}_gpu.json && cp $W/$N/log.jsonl $O/e1m1_${D}_gpu_log.jsonl && echo "collected $D"
