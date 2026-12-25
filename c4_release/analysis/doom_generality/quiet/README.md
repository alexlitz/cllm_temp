# Quiet-window batteries of wave15-generality

*[draft — AI-written, pending review]*

Three command files for `~/c4_runs/bin/frozen_battery.sh <file>` (it freezes the proof queue, runs the lines, thaws).
Every run takes the bench lock itself and writes `<name>.state` (GPU memory, other compute processes, load) next to
its result in `~/c4_runs/wave15_generality/`; run names carry the suffix `_q`, so the loaded-machine results stay.
Needs, unchanged since the loaded runs: `/dev/shm/w15g` (reference checkpoints `refck_*_long`, the wanted-frame files
`*_ref12001.json` / `mzoom_ref501.json` / `e8d9_walk5500_ref.json`, the prefix caches) and `/dev/shm/w14f`
(`prefix_e_*.pkl`, `refck_e_walk7`).  If `/dev/shm/w15g` was cleaned, `tools/long_runs.sh` waits for the files:
regenerate them first with the `vm_ref.py` lines of NOTES.md §2 (about 20 minutes of one CPU core each).

| file | what | expected time on a quiet machine |
|---|---|---|
| `A_two_gpus.txt` | brick 12,000, chip8 12,000, mzoom 500 (default 16.8M-row chunk), Doom e8d9b910 5,500 frames on two GPUs | ~12 min |
| `B_one_gpu.txt` | the same four on one GPU (12,000 / 12,000 / 500 / 5,000 frames) | ~15 min |
| `C_builds.txt` | short one-GPU runs (brick 100, chip8 40, mzoom 16, Doom 110) on fp32, fp64 and mixed; the rule check | ~10 min |

After each: `bash /home/alexlitz/Documents/misc/c4_release/.claude/worktrees/agent-ad59b3fd7f07456dd/c4_release/analysis/doom_generality/tools/collect_quiet.sh` prints the table lines (fps whole-run, 30-second windows, percentiles) and the
rule check.  Another session's jobs (video analysis, Go tests) were at load 30–50 during the loaded runs of 2026-12-24:
the window needs them paused too (`EXT <pid>...` lines, with their owner's agreement).
