### 3.33 From a cold boot: the unseeded boot through evaluator v14 and the persistent workers (wave 16, 2026-12-24)

*[draft — AI-written, pending review]* Branch `wave16-boot-realtime` (from `3821c7064`). Working notes
`analysis/doom_boot_realtime/NOTES.md`; tools `analysis/doom_boot_realtime/{boot_gate.py, submit16.py, evalid.py}` and
`tools/{setup16.sh, runs16.sh, session16.sh, boot1.sh, summ16.py, timeline16.py, compare16.py}`; results
`analysis/doom_boot_realtime/results/`. **Every rate in this section was taken on a loaded machine** (load average 34–76,
other agents' workers resident on both GPUs). The seeded two-GPU runs made in the same sessions gave 7–23 fps by decode span
against the 36–44 of §3.32, and the seeded 1,099-frame run 20.2 against 52–59. The figures show that the path works and what
it costs next to a seeded run under the same load; they are not the machine's rates. The quiet-window commands are at the end.

**1. What was missing.** Every realtime figure of §3.26–§3.32 starts at a reference checkpoint: the native reference's memory
at frame 0 (or 55 / 550) is fed to the network as about 615,000 store frames whose predictions are not compared, and the host
copies the reference's memory and tool state. The unseeded start (`--ckpt boot`, §3.8) existed as a correctness path only: it
re-ran the CPU prefill of the program prefix inside every run (80–270 s), `fast_segments` could not express a segment without
a seed, and it had never been run through v14 or a served worker. Changed, in the two driver files only (`e1m1_faithful.py`,
`fast_segments.py`; no evaluator, kernel-generator, verify-loop or drafter file — gate `evalid`, item 5):

- `gpu --ckpt boot --prefix-cache P`: the program prefix comes from the prefix cache, or in a served worker from its device
  copy, as in the seeded runs; then the prompt's 36 fixed seed tokens (`SEED` + the initial frame, constants of
  `prompt_layout`) are fed on the GPU. Nothing else is supplied: 0 memory frames, 0 seed tokens, no reference checkpoint. The
  stream equals the old path's (`da36ab8a…` over step 0 → frame 2 both ways).
- `fast_segments --bounds boot,b0,b1,…`: a first segment with no seed, from step 0 to the step at which the frame-b0 segment
  is seeded; its seam state (the memory words the network's stores wrote, the tool state, the input-row count, the last frame's
  35 tokens) is compared with the state that segment was seeded with, as at every other seam. `boot,b0` alone is one unseeded
  stream through frame b0. A served worker takes it as a job like any other.
- `NS16_MAX_MERGE=65536` (opt-in, unseeded runs only): the verifier's existing threshold up to which a tool answer rides inside
  a chunk through v14's input-row kernel. The level load's WAD reads go up to 20,228 bytes; 129 of its 1,746 tool answers
  (959,093 of 1,866,821 input rows) are above the default 4,096, and each of those ended its chunk, drained the pipeline and
  went through the dense input path (4.2 s of an 8.4 s boot). The stream hash is the same with either setting; every served
  run below uses 65,536.

**2. The boot itself** (fp32 `8b5d4fe1`, evaluator v14, loop v4, walk_7 keys). On `e8d9b910` frame 0 is detected at step
110,430,169 (token 3,865,055,915), the native reference's step; on `ff751b71` at step 109,877,023. The boot segment is
3,865,055,950 tokens (`ff751b71`: 3,845,695,840), each compared with the network's prediction, with 1,746 tool requests and
1,866,821 input rows (the WAD reads) on `e8d9b910`; stream `ed18d2c8…` (`1597d68c…`) in every run. Through a served worker the
job's start-up is 0.1–0.3 s. Frame 0 was verified **3.6–4.7 s after the decode start in 8 of 12 served runs** (24–31M steps/s
through the level load); the other four were 5.7 and 6.4 s (the first pair's first two boots on `e8d9b910`), 9.2 s and 22.0 s
(the first boots of the pair and of the single worker on `ff751b71`; in the 22 s run 13.9 s were the drafter's). One process
per run with the default threshold: 7.4–8.2 s.

**3. One GPU: one unseeded stream, step 0 → frame 110** (`boot,110` through one served worker on cuda:0).

| | `e8d9b910` | `ff751b71` |
|---|---|---|
| tokens from step 0, every one compared | 17,768,829,995 (507,680,857 steps) | 16,335,917,745 (466,740,507 steps) |
| frames 0–110 == reference | 111/111 in each of 5 runs (3 served, 2 one-process) | 111/111 in each of 2 runs |
| stream hash | `64802c45…` in all 5 | `55809522…` in both |
| frame 0 verified after (served) | 4.44 / 3.86 / 4.63 s | 21.98 / 3.57 s |
| frames 1→110, **loaded** | 13.4 / 11.5 / 12.0 fps | 14.8 / 16.0 fps |
| a seeded run of frames 1–110 beside it, loaded | 11.6 fps | 13.5 / 13.7 fps |

`compare16.py` (`compare_boot_vs_seeded_L1.json`, `compare_boot_vs_seeded_L2f.json`): frames 1–110 of the unseeded stream have
the same hash and the same token position as the seeded run's (offset 35·S0 = 3,865,055,950 / 3,845,695,840 tokens), and the
unseeded stream's tokens after S0 are exactly the seeded run's count. So after the boot the stream is the seeded runs' stream,
and under the same load it ran at the seeded runs' rate. The published one-GPU rates (21.46 / 23.75 fps, quiet) were not
re-measured here.

**4. Two GPUs: the boot on one while the other already checks frames** (`boot,0,55,110`: worker 0 checks the boot; worker 1
starts at once on frames 1–55, seeded at the frame-0 reference checkpoint; worker 0 then takes 56–110, seeded at frame 55).

| run (loaded) | accepted; seams at S0 and at the split | boot segment | frame 0 verified, unseeded | all of frames 0–110 unconditional | seeded two-GPU run beside it |
|---|---|---|---|---|---|
| `e8d9b910` `boot,0,55,110`, run 2 | yes; equal, equal | 4.20 s | 4.16 s | 8.77 s (12.7 frames/s boot included; 23.9 fps after frame 0) | 20.3 fps by decode span |
| `e8d9b910` `boot,0,70,110`, run 2 | yes; equal, equal | 4.64 s | 4.44 s | 8.45 s (13.1; 27.4) | |
| `ff751b71` `boot,0,55,110`, run 2 | yes; equal, equal | 3.67 s | 3.64 s | 7.28 s (15.3; 30.2) | 22.7 / 18.3 fps |
| `e8d9b910` `boot,0,550,1099` | yes; equal, equal; **1,100/1,100**, 101,387,196,470 tokens | 4.90 s | 4.70 s | 56.1 s (**19.6 frames/s boot included**) | `0,550,1099`: 20.2 fps |

(The pairs' first runs, also accepted with equal seams: all frames at 17.5 s and 12.3 s on `e8d9b910`, 13.4 s on `ff751b71`.)
The seeded segments' stream hashes are the recorded ones (`21c76e45…` / `a9101f3f…`; `9aafb4a9…` / `1e9dc629…`).

*What is verified at each moment* (`timeline16.py`; `e8d9b910` `boot,0,55,110` run 2; seconds from the first decode start,
which is 0.29 s after the job was sent):

- 0.33 s: worker 1 has checked frame 1. Every token of it was compared by the network, **given** a start state that is a host
  copy of the reference checkpoint. Until the boot ends this is the standing of every frame of §3.26–§3.32.
- 4.16 s: worker 0's unseeded stream reaches frame 0: the first frame checked with no host-chosen state.
- 4.20 s: the boot segment ends and writes its seam state; it equals the frame-0 seed: memory words (count and sha256 over
  address, value pairs), tool state, input-row count, last frame, step. From here the 47 frames worker 1 has checked so far,
  and each further one as it is checked, rest on the network's own stream from step 0 and on nothing else. (In these runs
  `fast_segments` compares the seams after all segments have ended; the two files it compares exist from this moment.)
- 4.82 s: frame 55. 4.90 s: worker 1's segment ends and its seam confirms worker 0's frame-55 seed. 8.77 s: frame 110.

So a viewer of this arrangement would get frames from 0.3 s on, provisional for the first 4.2 s and unconditional after
that; a viewer who is shown unconditional frames only would get frame 0 at 4.2 s with 47 more ready behind it. Over the long
run the boot is nearly free on two GPUs: it rides on the worker whose later segment is the lighter one (frames 551–1099 took
39.9 s, frames 1–550 55.9 s), and the whole run is 19.6 frames/s boot included against 20.2 fps for the seeded run beside it.
Not compared at a seam, here as in `fast_segments` generally: the KV caches (a seeded segment's cache holds the seed frames at
other positions). The seam is the VM state they encode; item 3 and §3.9 compare an unseeded stream with a seeded one frame by
frame.

**5. Gates.** GATES_PLACEHOLDER

**6. Conditions; what is not done.** fp32 `8b5d4fe1`, evaluator v14, fewer-steps images `e8d9b910` / `ff751b71` (opt-in, not
canonical), walk_7 replayed keys, `NS16_MAX_MERGE=65536`, workers already running (a worker's own start, about 50 s here, is
before these figures, as in §3.32), **loaded machine**. Not done: a quiet-window measurement (commands below); the faithful
image `b0737433` (its boot is 233.5M steps, §3.9; not run through this path), fp64 and mixed; live keys together with a boot;
drawing frames while the boot is being checked (the timeline above is read from the result files); a schedule that keeps both
GPUs on frames from the first second of a short run (with `boot,0,55,110` worker 0 spends its first 4 s on the boot, so the
110-frame run is 12.7 frames/s boot included); why a worker's first boot is sometimes slow (item 2).

Quiet window (queue frozen, other sessions stopped; about 10 minutes of GPU in all):

```
T=analysis/doom_boot_realtime/tools
$T/setup16.sh                                              # before the window, CPU only: checkpoints and prefix caches, both images
QUIET=1 $T/session16.sh Q1 3                               # e8d9b910: one GPU boot,110 + seeded; two GPUs boot,0,55,110 / seeded / boot,0,70,110; 3 each
QUIET=1 ONLY="b2long s2long" $T/session16.sh Q1 1          # e8d9b910: boot,0,550,1099 and its seeded baseline
QUIET=1 IMGF=1 $T/session16.sh Q1f 3                       # ff751b71, the same set
QUIET=1 IMGF=1 ONLY="b2long s2long" $T/session16.sh Q1f 1
R=analysis/doom_boot_realtime/results
python3 $T/summ16.py $R/segments_Q1*_[bs]*_?.json
for n in Q1_b2_3 Q1_b2bal_3 Q1_b2long_1 Q1f_b2_3 Q1f_b2long_1; do python3 $T/timeline16.py $R $n; done
```

(`session16.sh` takes the two shared bench locks itself, starts the worker or the pair, runs and stops it; `ls /dev/shm/psm_*`
is unchanged afterwards. Its log is `~/c4_runs/wave16_boot_realtime/w/runs16.log`.)
