#!/bin/sh
# ONE continuous shimmed fp64 machine run of the Doom title program from step 0
# toward HALT (97,552,051 translated steps), lockstep-checked every step.
# Single detached process, one thread.  Re-running this script RESUMES from the
# machine's own last checkpoint (written every 250,000 verified steps).
#
#   progress:  python3 -c "import json;d=json.load(open('$RUN/progress.json'));print(d['translated_step_abs'],'/ 97552051',d['verified_steps_per_s'],'steps/s',d['updated_utc'],d['divergence'])"
#   log:       $RUN/run.log   (one line per 100,000 steps, CHECKPOINT / READ / PARSE lines)
#   done when: run.log ends with "OK: ..." and progress.json has "halted": [true, true]
RUN=${RUN:-$HOME/c4_runs/doom_fp64_continuous}
HERE=$(cd "$(dirname "$0")" && pwd)
WAD_REF=variants/browser-e2e-checkpoint-pipeline:c4_release/web/programs/doom1.wad
mkdir -p "$RUN"
[ -f "$RUN/doom1.wad" ] || git -C "$HERE" show "$WAD_REF" > "$RUN/doom1.wad"
if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then
  echo "already running: pid $(cat "$RUN/pid")"; exit 0
fi
cd "$RUN"
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 setsid nohup python3 \
  "$HERE/run_machine_bc.py" --machine fp64 --mem shim --steps 1000000000 \
  --resume --checkpoint "$RUN/machine.ckpt" --checkpoint-every 250000 \
  --mem-check-every 250000 --log-every 100000 --json "$RUN/progress.json" \
  >> "$RUN/run.log" 2>&1 < /dev/null &
echo $! > "$RUN/pid"
echo "started pid $(cat "$RUN/pid"); log $RUN/run.log; progress $RUN/progress.json"
