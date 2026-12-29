# AGENTS.md: llmvm (a C4 virtual machine built into transformer weights)

*[draft, AI-written, pending review]* For any coding agent (Codex reads this file by itself; `CLAUDE.md` files are for Claude Code).

## Start here

1. If `~/c4_runs/HANDOFF.md` exists, read it first: the live state of this workstation (jobs in flight, next step, approvals). It is private: do not commit it or copy it here.
2. `git log --oneline -10 origin/minflop-canonical`. The canonical branch is `minflop-canonical`, not `main`. Code is under `c4_release/`; run commands from there.
3. Current record: `c4_release/docs/FRAMES_DOOM_FAITHFUL.md` (the highest 3.x sections are the newest), `c4_release/docs/TODO_2026_12_21.md` (open work), `c4_release/docs/TESTING_CHECKLIST.md` (what must be tested), `c4_release/analysis/doom_live/NOTES.md`.
   `c4_release/CLAUDE.md` and `docs/TODO.md` describe an older model (`neural_vm`), not this work.

Python: `~/.pyenv/versions/3.12.6/bin/python3`.

## What the claims mean

- "Verified by the network": the frame network itself predicts every token of the stream and each prediction equals the drafted token. The native C drafter only proposes. A replay on the CPU reference VM is not network verification.
- Fp32 frame network fingerprint `8b5d4fe1c21ba359`, evaluator v14, 35 tokens per VM step. Never change canonical weights in place.
- Causal, token input only; no value computed by the host may enter the network. Base instruction set only, no macro-instructions.
- Measure, do not project. Give the conditions (GPU, load, image, frames) with every speed. Report failed and rejected runs.
- `play.py --early` shows pictures before they are checked: never call those verified at display time.

## Working rules

- One git worktree per piece of work; commit often; do not use bare `git stash`. Mark AI-written documents with `*[draft, AI-written, pending review]*`.
- Commits and pushes of git branches to `origin` are allowed. Creating, uploading or deleting anything on Hugging Face or GitHub beyond that needs the owner's OK; so do releases and deploys. This repository is public: no email addresses, credentials, or details of private machines and clusters.
- Ask before deleting worktrees, run records, `/tmp` or `/dev/shm` files. Files under `/dev/shm/w14f`, `w15g`, `w16int` are inputs of the runs.
- Stop only processes you started, by PID; never `pkill -f`. Other people's jobs share this machine. No CUDA MPS.
- Never densify the 0.5B model (it needs over 100 GB of memory).
- GPU measurements take the lock `~/c4_runs/gpu_bench.lock` (`live.sh` and `play.py` do it themselves).

## Changing verifier code (`c4_release/c4_min/`)

1. Work on a branch; run the affected tests: `python3 -m unittest analysis.doom_netspeed.test_verify_one`, `python3 -m pytest -q tests/test_safe_piece_limit.py`,
   `python3 -m pytest -q analysis/doom_live/test_live.py` (alone: it uses one fixed scratch directory, and its latency cases can miss their limits by under 1 ms on a loaded machine),
   `python3 analysis/doom_netspeed/r15live/test_live_play.py`, `python3 analysis/doom_netspeed/r15live/test_live_clock.py`.
2. Commit, then `bash analysis/doom_integration16/freeze16i.sh COMMIT` and `python3 FROZEN/c4_release/analysis/doom_integration16/submit16i.py FROZEN COMMIT TAG` (`DRY=1` prints only). TAG must be new: the job ids are `w16int<TAG>-*`.
3. `python3 analysis/doom_integration16/gate_status.py TAG` until it prints `ALL 43 PROVEN`. Merge to `minflop-canonical` with `--no-ff` only then, and push. A REFUTED or INCONCLUSIVE job is read (its log is in `~/c4_runs/proof_queue/logs/`) before it is run again.

Changes to documents and tools only do not need the gates.
