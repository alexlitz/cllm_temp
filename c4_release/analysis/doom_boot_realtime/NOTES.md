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

## 3. First runs: one process per run, one GPU (2026-12-24 21:54–22:15, LOADED machine)

`tools/boot1.sh` / `tools/batch.sh` (the shared bench lock held; cuda:0; load average 46–76, other agents'
workers resident on both GPUs: rates here are not the machine's). fp32 `8b5d4fe1`, evaluator v14, loop v4,
image `e8d9b910`, walk_7 keys. Every run: `exact`, no merge fallback, no seed (0 memory frames, 0 seed tokens).

| run | tokens from step 0, each compared | frames == reference | frame 0 verified after | run wall (GPU / host) | stream hash |
|---|---|---|---|---|---|
| `boot_fast_f3` (new path, default merge 4,096) | 4,135,666,500 (118,161,900 steps) | 0–2: 3/3 | 8.15 s | 8.4 s (3.7 / 6.7) | `da36ab8a…` |
| `boot_old_f3` (`NS16_BOOT_FAST=0`: the old CPU-prefill path) | the same | 3/3 | 14.37 s (+ 80 s prefill) | 14.5 s (6.6 / 8.1) | `da36ab8a…` |
| `boot_mm64k_f3` (`NS16_MAX_MERGE=65536`) | the same | 3/3 | **4.64 s** | 5.0 s (4.0 / 3.2) | `da36ab8a…` |
| `boot_f111_a` (default merge) | 17,768,829,995 (507,680,857 steps) | 0–110: 111/111 | 7.39 s | 17.3 s; frames 1→110 11.2 fps | `64802c45…` |
| `boot_mm64k_f111_a` | the same | 111/111 | **4.34 s** | 15.0 s; frames 1→110 10.5 fps | `64802c45…` |

- Frame 0 is detected at token 3,865,055,915 (step 110,430,169), the reference's step.
- The new path gives the old path's stream (`da36ab8a…`): the prefix from the cache plus the 36 seed tokens fed
  on the GPU is the same start as the CPU prefill of prefix + seed.
- Where the default boot's time goes: 129 of the level load's 1,746 tool answers are WAD reads above 4,096
  bytes (959,093 of 1,866,821 input rows). Each ends its chunk, drains the pipeline and is fed through the
  dense input path: 3.1 s of request feeds + 1.1 s of waits out of 8.4 s. With `NS16_MAX_MERGE=65536` (driver
  only: the verifier's existing `max_merge` threshold, set per run, unseeded runs only) they ride inside the
  chunks through v14's input-row kernel like the small ones; same stream hash, no fallback, 4.3–4.6 s to frame 0.
- A fresh process spends 30–40 s before its run on building the runner (kernel modules loaded); a served
  worker pays that once.
- The 10–11 fps over frames 1–110 is the loaded machine (the published one-GPU 21.46 fps is a quiet-machine
  figure); the seeded baseline under the same load is in §4.

## 4. Through served workers, one GPU and two (session L1, 2026-12-24 22:31–22:35, LOADED machine)

`tools/session16.sh L1 2`: both shared bench locks held once; a served worker (kept drafter,
`NS15_LIVE_DRAFT=1`, `NS16_MAX_MERGE=65536`) on cuda:0, then a pair (worker 0 cuda:1, worker 1 cuda:0); runs
back to back with their seeded baselines. Load average 34–67, other agents' processes resident on both
GPUs, so these are not the machine's rates: the seeded two-GPU baseline in the same session gave 7.4 and
20.3 fps by decode span against 36–40 published for a quiet machine. Summaries: `tools/summ16.py`,
`tools/timeline16.py`, `tools/compare16.py`.

**One GPU, one unseeded stream** (`boot,110`; `segments_L1_b1_1*.json`): accepted, 17,768,829,995 tokens from
step 0 each compared, frames 0–110 111/111 == reference, stream `64802c45…` (== §3's one-process runs).
Job start-up 0.21 s (prefix from the worker's device copy, 36 seed tokens, drafter). Frame 0 verified 4.44 s
after the decode start (24.9M steps/s through the level load); frames 1→110 in 8.15 s = 13.4 fps. Seeded
baseline right after (`0,110`, `L1_s1_1`): 110/110, 11.6 fps over frames 2→110, 11.4 by decode span.
`compare_boot_vs_seeded_L1.json`: frames 1–110 have the same hash and the same token position in both
(offset 35 · 110,430,170 = 3,865,055,950), and the unseeded stream's tokens after S0 equal the seeded run's
13,903,774,045.

**Two GPUs** (`boot,0,55,110`: worker 0 checks the boot while worker 1 runs frames 1–55 seeded at the frame-0
reference checkpoint; worker 0 then runs 56–110 seeded at frame 55):

| run | accepted, seams (S0 = 110,430,170; frame 55/70) | boot segment | frame 0 unconditional | all of frames 0–110 unconditional | seeded baseline, same pair |
|---|---|---|---|---|---|
| `L1_b2_1` (the pair's first job) | yes, equal / equal | 7.01 s | 6.42 s | 17.46 s | `L1_s2_1` 7.37 fps by decode span |
| `L1_b2_2` | yes, equal / equal | 4.20 s | 4.16 s | 8.77 s (12.7 frames/s boot included; 23.9 fps after frame 0) | `L1_s2_2` 20.3 fps |
| `L1_b2bal_1` (`boot,0,70,110`) | yes, equal / equal | 7.56 s | 5.70 s | 12.25 s | |
| `L1_b2bal_2` | yes, equal / equal | 4.64 s | 4.44 s | 8.45 s (13.1; 27.4 after frame 0) | |

Boot segment: 3,865,055,950 tokens (35 · S0), stream `ed18d2c8…` in all four runs, frame 0 == reference, 1,746
tool requests / 1,866,821 input rows. The seeded segments' hashes are the recorded ones (`21c76e45…`,
`a9101f3f…`). Start-up before the first decode 0.28–0.29 s.

Timeline of `L1_b2_2` (seconds from the first decode start): worker 1's first frame (frame 1) is checked at
0.33 s, but it rests on the frame-0 reference checkpoint; the boot ends on worker 0 at 4.20 s with its seam
state equal to that checkpoint's, at which moment the 47 frames worker 1 has checked by then become
unconditional (frame 0 itself was checked by the unseeded stream at 4.16 s); frame 55 at 4.82 s; frames 56–110 (worker 0, seeded at frame 55, itself confirmed
when worker 1's segment ends at 4.90 s) by 8.77 s.

**A failed run that was the machine, not the path**: `L1_b1_2` (the second `boot,110` through the same
worker) died 7 s in with `OSError: [Errno 28] No space left on device` on a log line (`w/seg_L1_b1_2.out`); the
root file system had 5.5 GB free of 3.4 TB at that time (76 GB an hour earlier; not from this work: 0.7 MB
written). The second boot through a kept worker is covered by `L1_b2_2` / `L1_b2bal_2` (worker 0's 4th and 6th
segment were boots after seeded segments) and by the gate.

## 5. Session L2: the second boot through one worker, the long run, the second image (2026-12-24 22:56–23:04, LOADED machine)

Load average 34–47, other agents' processes on both GPUs. Every run accepted, every seam equal.

- **Two boots back to back through one worker** (`L2_b1_1`, `L2_b1_2`; cuda:0): 111/111 each, stream `64802c45…`
  both times; frame 0 after 3.86 s / 4.63 s; frames 1→110 11.5 / 12.0 fps. (This is the run that the full disk
  had cut short in L1.)
- **Boot, then 1,099 frames on two GPUs** (`L2_b2long_1`, `boot,0,550,1099`): accepted, 1,100/1,100 == reference,
  101,387,196,470 tokens, seams at S0 and at frame 550 equal. Boot segment 4.90 s on worker 0 (frame 0 at
  4.70 s); worker 1's frames 1–550 took 55.9 s and worker 0's 551–1099 39.9 s; all 1,100 frames unconditional
  at 56.1 s = 19.6 frames/s from the first decode start, boot included. Seeded baseline right after
  (`L2_s2long_1`, `0,550,1099`): 20.2 fps by decode span. With this split the boot rides on the worker whose
  later segment is the lighter one, so it costs 1.5 s of 56.
- **`ff751b71`** (`IMGF=1`, session L2f): S0 = 109,877,024, boot segment 3,845,695,840 tokens, stream `1597d68c…`.
  One GPU `boot,110`: 111/111, stream `55809522…` twice; frame 0 after 21.98 s in the worker's first job (13.9 s
  of it in the drafter; a first-use cost of the worker on this image, cause not looked at) and 3.57 s in the
  second; frames 1→110 14.8 / 16.0 fps against 13.6–13.7 seeded in the same session.
  `compare_boot_vs_seeded_L2f.json`: frames 1–110 same hash and same token position (offset 3,845,695,840),
  tokens after S0 equal. Two GPUs `boot,0,55,110`: accepted twice, seams equal, seeded segments' hashes the
  recorded `9aafb4a9…` / `1e9dc629…`; second run: boot 3.67 s, frame 0 at 3.64 s, all 111 frames at 7.28 s
  (15.3 frames/s boot included, 30.2 after frame 0); seeded baseline 22.7 / 18.3 fps by decode span.
- The root disk was back to 54 GB free by 23:05.

## 6. Gates (2026-12-24)

Queue set `w16boota-*` from `submit16.py` (frozen `44819c203`, `~/c4_runs/wave16_boot_realtime/frozen_44819c203`):
`evalid` **PROVEN** (22:38; 1,321 files under `c4_min/`, only the two driver files differ from `3821c7064`).
Pending when these notes were written (39 jobs ahead in the queue, one GPU job at a time):
`loopctl14-fp32`, `live-cuda0`, `live-cuda1`, `boot-cuda0`, `boot-cuda1`, `boot-controls-cuda1`.

The boot gate and its controls were also run directly under the bench lock (cuda:1, loaded machine, 23:13–23:22;
`results/gates_direct/*.jsonl`, console `w/gate_direct.out`):

- `boot_gate.py --dev cuda:1 --rec ed18d2c8`: **PROVEN** — two jobs of `boot,0,2` through one served worker, both
  accepted, boot segments exact with 3,865,055,950 tokens and no seed, stream `ed18d2c8…` twice, seams equal, no
  block left.
- `boot_gate.py --dev cuda:1 --controls`: **PROVEN**, five of five caught:
  `draft-early` first_bad index 35,000,001 (the tampered token), `draft-late` index 3,864,880,951 (the tampered
  token), `read` (READ 200) fails at step 39,282,205 offset 9, `read-big` (READ 2, 20,228 bytes) at step 1,541,552
  offset 9 — all four `where: device`, i.e. the network's comparison; `seam`: boot exact, `words_sha256` differs, not
  accepted.

The read controls show something worth stating: a wrong WAD byte in the drafter's answer is fed to the network
as an input row, and the run is refused at the step where the program uses that byte and the network's
prediction (computed from the wrong byte) no longer agrees with the draft (computed from the right one).

Not gated: `NS16_BOOT_FAST=0` (the old path, run once, same stream); the one-process `boot1.sh` path beyond §3.

## 7. Open

- Quiet-window measurement: commands in FRAMES_DOOM_FAITHFUL.md §3.33 (end).
- The queue gates above.
- `r14tw/tools/run.sh` exports `S=/dev/shm/w14f` unconditionally, so `try_here.sh`'s own `S` is overridden for
  everything that goes through `run.sh` (that folder does not exist now; a run recreates it). Not touched here.
- The faithful image, fp64, mixed, live keys with a boot: not run.
