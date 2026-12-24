# wave 14 open cells (GPU) — working notes

*[draft — AI-written, pending review]* Branch `wave14-open-cells-gpu` (worktree
`.claude/worktrees/agent-a1502829cada96ac2`). Written up in `docs/FRAMES_DOOM_FAITHFUL.md` §3.27,
`docs/SELFHOST_LEVELS.md` §14, `docs/SPEC_FRAMES.md` §4.2.1, `docs/FEATURE_MATRIX.md`, `docs/TODO_2026_12_21.md` item 2.
Results: `results/` (one `e1m1_*_gpu.json` + `_log.jsonl` per run; `queue_verdicts.json` = the 16 queue records).

## State (2026-12-24 01:40)

Done and committed:
* mixed F: walk_7 1–110 seeded 110/110; boot → walk_7 0–110 111/111; resumed to 400 (400/400).
* fp64 F: boot → walk_7 0–200, 0–400, 0–800 (800/800); combat_7 0–200 201/201; script 0–25 26/26.
* mixed F: combat_7 0–200 201/201; script 0–25 26/26.
* fp32 F: combat_7 0–1099 1100/1100; walk_7 0–1099 1100/1100; script 0–25 26/26; seeded script 1–25 through v14.
* old image `34e412e3` boot → script 0–25 on fp32 / fp64 / mixed, 26/26 each.
* ISA depth 2 / 3 and L5a (addsi, cnt5, sum) on the three frame networks: queue records, all PROVEN.

Running (resumable pieces, each under `~/c4_runs/gpu1_long.lock`, watchdog inside the lock):
* `pieces_r2.sh mixed-plan boot_walk7_mixedplan 400 700 1000 1100` (400 → 700 in progress at 01:40),
* `pieces_r2.sh fp64 boot_walk7_fp64 800 1100` (800 → 1,100 queued on the lock).
Scratch: `~/c4_runs/wave14_open_cells/<NAME>/{result.json,log.jsonl,ckpt.pkl}` and `.out`; the runners' summaries in
`~/c4_runs/wave14_open_cells_r2/pieces_{mixed,fp64}.out`. If a runner dies, re-run the same command: it resumes from
`ckpt.pkl` and skips targets already reached. Collect with `collect.sh NAME DEST` (then rename to the frame count).

Pending in the proof queue (CPU, long): `w14oc-faithful-combat7-fp32`, `w14oc-faithful-combat7-mixed` (combat_7 frames
0–60 under the fp32 R / mixed R package verifiers). Do not resubmit.

## The hang (2026-12-23 17:14 → 22:52) and the fix (`6dd508415`)

A piece that stops at its frame count leaves the drafter child several slots ahead of the parent; `dp.state()` saves all
of that as the checkpoint's stream buffer (42,000,000 tokens for the 4.2M chunk). On resume the child's native path put
the whole carry into one slot (capacity 4,200,074) → `ValueError` → the child sent `("err", …)` and exited → the parent's
`finally` asked the dead child for its state and blocked forever (the parent holds the queue's write end: no EOF).
Fixed in `draft_proc.py` (slice the carry; queue reads that raise on a dead child) and `fast_verify3.py` (ask for the
final state only if the child is alive). The draft is the reference stream's tokens either way and every token is still
compared with the network's prediction: the exactness standard is unchanged. Test: the same checkpoint resumed on
cuda:0 to frame 112, 113/113.

## Rules kept

No pushes; no pkill/killall (every stop by exact PID); cuda:1 long runs only under the lock in ≤ 45-minute pieces; no
speed measurement (shared box, no bench lock); the quiet window 23:25–00:10 was kept (chain2.sh was SIGSTOPped by PID
966374 at 23:03 so that no new piece started in it, SIGCONT at 00:10; chain2 then finished its fp64 200 → 400 stage and
exited at 00:25).
