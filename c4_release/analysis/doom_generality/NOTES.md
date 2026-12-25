# NOTES — wave15-generality (the fast frame pipeline on programs other than the Doom images)

*[draft — AI-written, pending review]*  Branch `wave15-generality` (off `minflop-canonical` `f4be85375`).
Task: measure, every token checked, how the through-the-network pipeline (fp32 Doom build `8b5d4fe1`,
evaluator v14, native drafter, verify loop v4) behaves on other programs, and what decides its speed.
Deliverables: results per program here, docs/GENERALITY_2026_12_24.md, FEATURE_MATRIX cells measured only.

Scratch: `~/c4_runs/wave15_generality/` (W, logs + results copies), `/dev/shm/w15g` (S: checkpoints,
prefix caches, run dirs).  Existing round-13/14 scratch reused read-only: `/dev/shm/w14f/refck_*`,
`prefix_*_fp32.pkl`.

## 0. What the pipeline assumes about a program (read from the code, 2026-12-24 ~16:30)

Generic (no Doom logic): `frref.c`/`FastRef` (frame ISA: 4-byte slots, signed DIV/MOD, shift < 32, guard
against touching [min(0xC00000, cur), 0xE00000) outside the stubs), `fastdraft.c` + `gen_fastpass.py`
(the mirror is generated per program, cached by program hash), `doom_gpu.Verifier`,
`fast_verify4.PipelinedVerifier3` (records mode), `fast_segments.py` (segments at frame boundaries with
seam checks), `doom_frames.prepare/translate/stubs/prompt_layout` (any c4vm32-ABI `(op, imm)` program).

Doom-specific (hard-wired in `e1m1_faithful.gpu`, `gpu-serve`, the drafter's `_child_fast/_child_spare`):
* the tool: `E1M1Tool(wad, script=load_keys(keys))` with `E.read_wad()` (doom1.wad sha-checked) in the
  worker AND in every drafter process (`EF.make_tool(keys, planar, EF.E.read_wad())`, `tool_args=(keys, planar)`);
* the frame rule of `E1M1Tool.scan`: a stdout line >= 100,000 chars with a hex prefix = one frame;
  `decode_frame_line` needs exactly 128,000 chars = 64,000 bytes (plain hex or `%08x` words with `--wordhex`);
  after each frame line the batch for the next frame is "owed"; the next fd-0 READ takes pending+owed bytes;
  a missing batch is `ff 00`.  `keys` may be a PATH to a key file `(u32 batch, u32 len, bytes)...`;
* frames must be detected at a request (the loop asserts no frame is detected outside a request);
* the build: `doom_run.build_net` = `M.build(io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True)`;
  the v11–v14 kernels are generated per build and the static proofs (check_v11 / front11 / in14) were run
  for the three Doom-variant builds only;
* per-image artefacts: reference checkpoints `frameKK_read.pkl` (`e1m1_faithful ref --ckpt-dir`),
  the prefix cache (`--prefix-cache`, CPU prefill, made if missing), seeds (`--frames 0 --ev v6`).

So a NEW program runs through the stock pipeline unchanged if it: is compiled to a C4IMG32 image by
`src/compiler.py` (c4 subset, stdlib memory.c4, heap base set as build_interactive_image does), prints one
frame per iteration as a 128,000-char hex line through printf requests (PRTF), then calls `read(0, buf, n)`
(the frame-detecting request), and touches no file.  That is the route taken for the new programs.

## 1. Status log (newest last)

* 16:30 branch + this file; read the docs and the evaluator entry points.
* 16:20–16:34 same-session baselines (machine quiet: load 1–2, 50 GiB available, no other GPU compute
  process; nvidia-smi logged in `~/c4_runs/wave15_generality/<run>.state`), fp32 `8b5d4fe1`, v14, one GPU
  cuda:1, bench lock held, `tools/run_one.sh` (= runs13q.sh `one`):
  - `e8d9b910` walk_7 1–110: 110/110 == refvm, stream `f24ee2ee…`, **21.58 fps**, 12.84 ns/step (decode 5.05 s;
    fresh process: seed phase 22.5 s).
  - faithful `b0737433` walk_7 1–110 (full translation, plain hex): 110/110, stream `e0ef359a…`, **5.41 fps**,
    12.83 ns/step — reproduces §3.28's 5.41.
  - OLD image `34e412e3` (574,721 instr, full translation, 128,000 putchar per frame), scripted frames 1–25:
    **25/25 == `doom_interactive_level32_ref.json`** (c4vm32's frames; `e1m1_faithful ref` 26/26, 6.7 s),
    **4.05 fps**, 12.92 ns/step, 18.3M steps/frame, stream `f849b24a…` (first v14 run of this image).
    Reference checkpoints `/dev/shm/w15g/refck_old` (frames 0,5,10,12,20,24), prefix cache
    `/dev/shm/w15g/prefix_old_fp32.pkl` (8,085,223 rows, CPU prefill ~2 min).
  So the per-step cost is flat across the three Doom images (12.8–12.9 ns); fps = steps per frame alone.
  Results copied to `~/c4_runs/wave15_generality/*.json`; the three result/log files are also committed under
  `results/` (`results/2026-12-24_baselines/`).
* 16:40–17:00 new program 1, **brick** (`src/brick.c`, image `2261f6ae…`, 113,601 instr of which 112K are the
  16 x 1,000-argument print calls; compact word-hex translation): reference (`tools/vm_ref.py`, FastRef + E1M1Tool,
  keys = a Python mirror of the game steering the paddle, `keys/brick_bot_400.bin`) 100 frames, 649,569 steps/frame,
  17 requests/frame; **stdout == native gcc -m32 build** (tool hash chain `f51c9880…` equal, 100 lines; frame-0
  sha `34a05980…` equal).  Through the network (one GPU, v14, seeded at frame 0): **100/100 frames exact**
  (every token == the network's argmax, stream `230f9280…`), frames 1–99 == the reference's hashes (frame 100 had no
  reference hash: `--want` held frames 0–99), **107.6 verified fps**, 14.31 ns/step, 136 chunks, 0 merge fallbacks.
  Start-up of a NEW program in a fresh process: prefix prefill 9.8 s (CPU) + **the fast-pass mirror build 169 s**
  (`gen_fastpass`: 113,872 instr, 274 leaders, 29 chunks, gcc -O2; cached by program hash afterwards) + seed 0.8 s.
* 17:00 new program 2, **mzoom** (`src/mzoom.c`, image `04aa8b6a…`): Mandelbrot zoom, 160x100 cells, 12.12 fixed point,
  MAXIT 24, 16.2–38.2M steps per frame (8-frame cycle); reference == native gcc (16 frame hashes equal).
  **FAILS through the network at the first chunk: torch.OutOfMemoryError in the dense path (gpu_frames4.py:273,
  `torch.nonzero(fl != 0)`, 22.6 GiB in use, +562 MiB)** — the run's first chunk is token mode (no previous record:
  `prc11[0] is None` in fast_verify4.run), its kernels failed a run-time premise, and the safe retry evaluates the
  whole 16.8M-row chunk densely, which does not fit an A5000 (the piecewise retry of round 11 covers records chunks
  only).  brick's first chunk passed; mzoom's does not.  Retrying with `NS13_CROSSALL=0` (the frame-detecting READ
  ends the chunk, so the first chunk is 35 rows and every later chunk is a records chunk with the piecewise retry).
* 17:10–17:20 `NS13_CROSSALL=0` did NOT avoid it (same OOM at fast_verify4.py:1147); the diagnostic wrapper
  `tools/diag_feed.py` (20:10) shows the sequence: seed chunks (70 / 476,105 / 34 rows) pass, then
  `feed_chunk rows=16800000 … _feed -> DENSE path (safe)`: the first chunk is 16.8M rows in token mode, its kernels
  fail a run-time premise, the dense retry needs > 23 GB.  **`--chunk 8400000` runs: mzoom 1–16 16/16 exact,
  frames == reference, stream `f867fdff…`, 2.22 fps, 14.9 ns/step, `cert_fail: 0`, 2,015 chunks** (loaded machine:
  load 18 at the start).  brick at 8.4M chunks: 100/100 exact, same stream `230f9280…`, 90.8 fps, 16.95 ns/step
  (loaded: load 11–18) against 107.6 / 14.31 at 16.8M chunks (quiet).
* (interrupted by the usage limit ~17:30; resumed 20:05 — the coordinator committed the tree as `645175496`.)
* 20:05–20:20 chip8 finished: `DRW`'s row count is the low nibble (was the low byte), the `8XY?` selector is the low
  nibble (was the register y), the ROM's digit routine no longer clobbers V0/V1, the 5th pixel column is a byte
  store (a word store spilled into the next cell).  Image `9c0a7fe7…` (114,368 instr).  Reference == native
  gcc -m32 for all 40 frames; 1,198,138 steps/frame, 17 requests/frame.  Through the network (one GPU, 16.8M
  chunks, shared machine: load 8): **40/40 exact**, frames 40/40 == reference, stream `aff09c87…`, **61.9 fps**,
  13.48 ns/step, 100 chunks; mirror build 183 s (cached now).
* Class mixes (`results/*/*_profile*.json`, every step's opcode from the reference's frame tokens): mean step-row
  cells e8d9b910 243, faithful 242, chip8 240, mzoom 233, Mandelbrot 233, brick 223 — the heavy Doom images have the
  MOST cells per step and the LOWEST ns/step (12.8): the class mix is not what decides the cost on these programs.
* Rule (one GPU, 16.8M chunks, quiet): frame time ≈ 12.85 ns × steps + 0.056 ms × requests; errors −1.8 % (e8d9b910),
  +0.6 % (faithful), +2.0 % (old image), +1.1 % (chip8); brick is the fit's second point.
* Doc: `docs/GENERALITY_2026_12_24.md` (first version committed `8d77488a4`).
* 20:20–20:30 two GPUs (`tools/run_two.sh`, persistent served workers; the machine was SHARED: another agent's job
  on cuda:0 at 97 % during brick and chip8, host load 16–18 during mzoom → lower bounds): brick 0,50,100:
  segments exact, seam equal, **141.9 fps by decode span** (40.3 with start-up), but `fast_segments` did NOT
  accept it: the last segment reports frame 99 twice (deferred path, then the drained path of the last chunk:
  `fast_verify4.run` takes `nf = len(frames)` before `resolve_all(); drain()`) → a harness finding on light
  frames (Doom's frames span 7–30 chunks, brick's 1.36).  chip8 0,20,40: accepted, **76.2 fps** (19.0 with
  start-up).  mzoom 0,8,16 at 8.4M chunks: accepted, **3.05 fps** (2.23 with start-up).  Ratios to one GPU
  1.32 / 1.23 / 1.37.
* 20:23 Mandelbrot (old/mandelbrot_c4.c, unmodified) as a tool-mode image (696 instr), `boot` → HALT on one GPU:
  exact, 100,729,686 tokens, stream `d2d0d73c…`, 1,985 printf requests all formatted natively, 5.7 s of run
  after 22 s of start-up (17.8M tok/s) — mirror build 3.9 s for 960 instructions.
* Next (not done): clean two-GPU re-measurement; brick at 8.4M chunks on a quiet machine; Mandelbrot / Eliza on
  the neural-I/O builds; per-class cost micro programs; the c4opt optimizer on the new programs.
* 20:40–20:56 (resumed after the coordinator's messages)
  - (a) `fast_segments` fix: `collect_frames` (commit `780c31ee1`, only `c4_min/minparam_frames/fast_segments.py` +
    `tests/test_fast_segments_collect.py`): a frame reported twice with one hash counts once; wrong hash / two hashes /
    missing index fail.  Pipeline: brick two GPUs 0,50,100 `accepted: true` (`brick2_100_b`); control with a wrong wanted
    hash for frame 99: `accepted: false`, rc 1 (`brick2_100_bad99`).
  - (b) token-chunk piecewise safe retry in `gpu_frames13.py` (`V13Runner._feed`, commits `812b76aa1` + the switch fix):
    the first test failed with the SAME OOM because the branch's switch compared an int with a string (the branch never
    ran) — fixed; `tools/gate_tok_piece.sh` (mzoom at the default chunk, brick with every chunk forced to safe mode, control
    `NS13_CTL=piece_nocommit_tok=1`) queued on the lock behind the long runs.  Gate submission:
    `tools/freeze15g.sh COMMIT` + `tools/submit15g.py FROZEN COMMIT TAG` (netspeed gate 8 + retry 4 + controls 2 + srcid +
    loopctl14 + tokpiece + segments-accept = 18 jobs) — NOT submitted yet (wait for the local gate to pass).
  - Long runs (`tools/long_runs.sh two chains one stats`, running in the background; log `~/c4_runs/wave15_generality/long/`):
    brick 12,000 frames on two GPUs DONE — accepted, 12,000/12,000 frames == reference, 5 seams equal, 118.95 fps by decode
    span (100.9 s), 119.75 fps whole-stream (per-frame timestamps), windows 130.6 / 118.1 / 118.1, p50 13.0 / p95 25.8 /
    p99 33.2 / max 76.4 ms, no gap > 100 ms inside a segment, inter-segment gaps 0.7–1.3 s; machine SHARED (load 11–25).
    chip8 12,000 (two GPUs) next, then mzoom 500 (8.4M chunks), Doom e8d9b910 5,500 (walk_7 then idle), then the one-GPU runs.

## 2. Takeover session (2026-12-24 21:05 onward; the first agent's model became unavailable)

State found: `long_runs.sh two chains one stats` still alive (waiting for the chip8 reference), the chip8 12,001-frame
reference still running, an `mzoom16_fp32_fix2` run queued on the bench lock, nothing generating the mzoom 501 reference.
The first local run of `gate_tok_piece.sh` had ended REFUTED for two reasons that are not the fix: the mzoom run died at its
final checkpoint (`OSError: Disk quota exceeded` — /dev/shm has a user quota; the run itself was past the first chunk), and
the criterion asked for a records piece that a forced brick run never makes (forced runs feed per request: brick's
records chunks are under one piece).

* 21:08 merged `minflop-canonical` `3821c7064` (one conflict, `fast_segments.py`: both sides kept — `collect_frames`
  and canonical's no-result / job-timeout handling); `tests/test_fast_segments_collect.py` passes.
* 21:10 gates of the two fixes:
  - `gate_tok_piece.sh`: `NS_NO_FINAL_CKPT=1`; the forced-run criterion is now `>= 1 token piece and >= 2 safe retries`
    (the records pieces are `loop_controls14`'s `piece_retry`); a fourth check, **without the change**
    (`NS13_SAFE_PIECE_TOK=0`) the mzoom run must fail.  Local run (cuda:1, bench lock per run), **PROVEN**: mzoom 1–16 at
    the default 16.8M-row chunk exact, 16/16 frames, stream `f867fdff…` == the 8.4M-chunk run's; brick 1–10 forced:
    exact, stream == the unforced run's (`12d7b139…`), 8 token pieces, 5 safe retries; control `piece_nocommit_tok`
    caught (first bad token at index 2,100,001 = the first row of the second piece); without the change:
    `OutOfMemoryError`, no result.  `results/gates/gate_tok_piece_local.json`.
  - `tests/test_fast_segments_collect.py`: a sixth case — the rule that `collect_frames` replaced rejects the duplicate
    report (the gate fails without the fix); `__main__` prints a `PROOF_RESULT` line.
  - `submit15g.py`: the token-piece job no longer wraps the script in the bench lock (the script takes it per run: the
    outer lock would have blocked it forever).  Frozen copy `~/c4_runs/wave15_generality/frozen_00ae86cab`, 18 jobs
    `w15ga-*` submitted 21:21.
* 21:10 **brick differed from its native build from frame 488 on** — found by the streamed native chain over 12,001
  lines (`chain_compare.py --native -`; the 100-frame check of the afternoon could not see it).  Cause: the digit font
  string of `src/brick.c` had 46 of its 50 characters, so the digit 9 (first drawn when the score reaches 9, frame 488)
  read past the string; the bytes after it differ between gcc's rodata and the VM's data segment.  The network and the
  frame reference agreed with each other throughout (the program's behaviour on the VM is deterministic); the *program*
  was wrong.  Font corrected, image `632c291e…` (same 113,601 instructions; "brickB" in the run names).  The first
  image's results (107.6 fps on frames 1–100; the 12,000-frame run at 119.75 fps) stand as runs of that image; its
  12,000-frame run is NOT a native-equal run after frame 487 and is replaced below.
  Native chains now: brickB 12,001 lines == reference (`06b40534…`), chip8 12,001 == (`c00065c1…`), mzoom 501 ==
  (`8792d1e9…`).
