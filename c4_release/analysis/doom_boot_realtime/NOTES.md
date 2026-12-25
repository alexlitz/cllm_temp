# Realtime from a cold boot — working notes (wave 16)

*[draft — AI-written, pending review]* Branch `wave16-boot-realtime` (from `minflop-canonical` `3821c7064`).
Work folder `~/c4_runs/wave16_boot_realtime`, scratch `/dev/shm/w16boot`.

## 1. What seeding supplies, and what a from-step-0 run through v14 needs (2026-12-24)

Read: `e1m1_faithful.py` (`gpu`, `gpu-serve`), `fast_segments.py`, `fast_verify4.py` (loop v4), `fastdraft.py`,
`FRAMES_DOOM_FAITHFUL.md` §3.8, §3.9, §3.26, §3.29, §3.31, §3.32.

**A seeded run** (every published realtime figure) starts from a reference checkpoint `frameKK_read.pkl`
(the native reference's state at the fd-0 read that detects frame K). `gpu()` then

1. loads the program prefix (BOS, the nine-token program entries, the data rows) — a CPU prefill kept as a
   pickle (`--prefix-cache`), and in a served worker as device copies (`_GPU_PREFIX`);
2. steps the reference to the first step with no I/O event (S0), takes the reference's memory as
   (address, word) pairs that differ from the prefix (`memory_words_np`) and its registers, and feeds them to
   the network as tokens: one store frame per live word (about 614k frames, 21M seed tokens on the faithful
   image) and the frame at S0−1. These tokens are input: the network's predictions on them are not compared;
3. copies the reference's memory, tool state and input-row count into the host;
4. decodes from S0, comparing every token.

So the seed is a host-chosen copy of a reference state. It is tied back to the network only by a seam check
(`fast_segments`: the previous segment's network-derived state == the state the next was seeded with) or,
for frame 0, by the separate unseeded runs of §3.9 / §3.29.

**An unseeded run** exists: `--ckpt boot` (§3.8). It feeds the prefix and the prompt's 36 fixed seed tokens
through the CPU runner inside the call (95–270 s of CPU prefill per run) and decodes from step 0. It was run
through v9 and v13 as a correctness result (§3.29), under contention, never through v14, never through a
served worker, never timed.

**What did not exist for a from-step-0 run through v14 and the persistent machinery:**

- the boot path ignored `--prefix-cache` and the worker's device copy of the prefix: every boot paid the CPU
  prefill;
- `fast_segments` could not express a boot segment (every segment had a checkpoint), so a boot could not be
  joined to seeded segments by a seam check, nor sent to a served worker as a job;
- no measurement of the boot through v14 (rate through the level load's WAD reads: 1.9M input rows in about
  3,600 tool requests on `e8d9b910`), and no gate or negative control for a boot through this path.

Boot length on `e8d9b910`, walk_7 keys (native reference, `ref_e.json`): frame 0 is detected at step
110,430,169 (seed step S0 = 110,430,170); frame 110 at step 507,680,857; 3,616 requests and 1,913,723 input
rows through frame 110.

## 2. Changes

- `e1m1_faithful.gpu`: with `--ckpt boot --prefix-cache P` the prefix comes from the cache (or the worker's
  device copy) and the 36 seed tokens are fed on the GPU (`boot_fast`; `NS16_BOOT_FAST=0` restores the old
  path). The seeded branch is untouched.
- `fast_segments --bounds boot,b0,b1,…`: a first segment with no seed, from step 0 to the seed step of the
  frame-b0 segment; its `seam_out` is compared with that segment's `seam_in`. `boot,b0` alone is one unseeded
  run through frame b0. Works through `--serve` (a served worker gets `ckpt: "boot"`).
