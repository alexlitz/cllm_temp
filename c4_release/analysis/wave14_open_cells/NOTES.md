# wave 14 open cells (GPU) — working notes

*[draft — AI-written, pending review]* Branch `wave14-open-cells-gpu` (worktree
`.claude/worktrees/agent-a1502829cada96ac2`). Written up in `docs/FRAMES_DOOM_FAITHFUL.md` §3.27,
`docs/SELFHOST_LEVELS.md` §14, `docs/SPEC_FRAMES.md` §4.2.1, `docs/FEATURE_MATRIX.md`, `docs/TODO_2026_12_21.md` item 2.
Results: `results/` (one `e1m1_*_gpu.json` + `_log.jsonl` per run; `queue_verdicts.json` = the 17 queue records).

## Final state (2026-12-24 10:20)

All frame-network cells of the list are closed; nothing of this task is running on a GPU.

* **walk_7 from the boot, no seed, the whole 1,100-frame trace, one token stream on all three frame networks**:
  453,886,236,720 tokens, 12,968,178,192 steps, stream sha256 `5fd4d128…` on fp32 F (one piece, evaluator v13 / loop v4),
  fp64 F (boot → 200, then resumed 200 → 400 → 800 → 1,100; evaluator v9 / loop v3) and mixed F (boot → 110, then
  resumed 111 → 400 → 700 → 1,000 → 1,100; v9 / loop v3). Every frame == refvm; every pair of runs agrees on all 1,100
  frames (`xcheck.py`). Result files: `e1m1_boot_walk7_{fp32_v13,fp64_1100_v9,mixedplan_1100_v9}_gpu.json` plus the
  per-piece `{fp64_200,fp64_400,fp64_800,mixedplan_400,mixedplan_700}_v9` files.
* mixed F: walk_7 1–110 seeded 110/110; combat_7 0–200 201/201; script 0–25 26/26 (both from the boot).
* fp64 F: combat_7 0–200 201/201; script 0–25 26/26 (from the boot).
* fp32 F: combat_7 0–1099 1100/1100; script 0–25 26/26 (from the boot); the seeded script 1–25 through v14 25/25.
* The old image `34e412e3` from the boot, script 0–25, on fp32 / fp64 / mixed: 26/26 each, one stream `7b69ca32…`.
* ISA depth 2 / 3 and L5a (addsi, cnt5, sum) on the three frame networks: queue records, all PROVEN (two tamper
  controls REFUTED as intended).
* **Runtime packages (CPU, queue)**: `w14oc-faithful-combat7-mixed` **PROVEN** 2026-12-24 07:03 (combat_7 frames 0–60
  under the mixed R package verifier, 61/61 == reference, 1,124,761,600 drafted steps all accepted, 25,544 s; json
  `analysis/runtime_w8/results/faithful_e1m1_mixed_combat_7_61f_w3.json`). `w14oc-faithful-combat7-fp32` was still
  **running** at 10:04 (started 2026-12-24 00:16; draft frame 49 of 61; checkpoints in
  `~/c4_runs/wave14_open_cells/ck_combat7_fp32`; resumable). Not collected by this task; the docs say so.

Still open: combat_7 past frame 200 on fp64 F / mixed F (the fp64 / mixed checkpoints `boot_combat7_{fp64,mixedplan}`
hold no ckpt.pkl: a further run would start from the boot again, ~20 min of GPU to frame 200 at the measured rate);
live keyboard input.

Scratch (`~/c4_runs/wave14_open_cells/`, `~/c4_runs/wave14_open_cells_r2/`): the small `result.json` / `log.jsonl` /
`.out` files are kept; the resumable `ckpt.pkl` files of the completed runs and the cuda:0 test copy were deleted
(~4.3 GB); the prefill caches `prefix_faithful_{fp32,mixed-plan}.pkl` (810 MB) are kept for any future boot run.

## The hang (2026-12-23 17:14 → 22:52) and the fix (`6dd508415`)

A piece that stops at its frame count leaves the drafter child several slots ahead of the parent; `dp.state()` saves all
of that as the checkpoint's stream buffer (42,000,000 tokens for the 4.2M chunk). On resume the child's native path put
the whole carry into one slot (capacity 4,200,074) → `ValueError` → the child sent `("err", …)` and exited → the parent's
`finally` asked the dead child for its state and blocked forever (the parent holds the queue's write end: no EOF).
Fixed in `draft_proc.py` (slice the carry; queue reads that raise on a dead child) and `fast_verify3.py` (ask for the
final state only if the child is alive). The draft is the reference stream's tokens either way and every token is still
compared with the network's prediction: the exactness standard is unchanged. Test: the same checkpoint resumed on
cuda:0 to frame 112, 113/113. Since then seven resumed pieces ran through it without a fault.

## Rules kept

No pushes; no pkill/killall (every stop by exact PID); cuda:1 long runs only under the lock in ≤ 45-minute pieces
(`pieces_r2.sh`: watchdog inside the lock); no speed measurement (shared box, no bench lock); the quiet window
23:25–00:10 was kept (chain2.sh was SIGSTOPped by PID 966374 at 23:03 so that no new piece started in it, SIGCONT at
00:10; chain2 then finished its fp64 200 → 400 stage and exited at 00:25).
