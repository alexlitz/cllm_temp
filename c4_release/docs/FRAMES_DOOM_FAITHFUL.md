# Doom on the frame networks, on the GPU, with the faithful E1M1 image

*[draft — AI-written, pending review]*

Branch `feat/frames-doom-faithful` (worktree `/home/alexlitz/c4_wt/frames-doom-faithful`, off
`minflop-canonical` `b2b252bc9`, with `minflop-canonical` merged at `412b01e49` for the GPU
evaluator's int64 key fix). Code: `c4_min/minparam_frames/{frref.c, frref.py, doom_gpu.py,
e1m1_faithful.py}`, `analysis/frames_e1m1/lean/build_lean.py --src`. Results:
`analysis/frames_doom_faithful/`.

Networks: the Doom variants of docs/FRAMES_DOOM.md (`build(io="tool", signed_divmod=True,
unbounded=True, fetch24=True, ext_io=True)`): fp64 `cc937c27`, fp32 `8b5d4fe1`, both with
**unbounded** positions and (D)+(Z) eviction (SELFSIM_L5B.md §5.2: the bounded fp64 build loses
memory words older than 2^34 − 24 rows; nothing here uses a bounded build). That variant is still
not approved by the owner (9-token entries, four opcode tokens, reserved input positions).

Evaluator: `gpu_frames2.GpuFrameRunner2` with the unbounded cache rules (as
`frames_selfhost_gpu.py`), one long causal chunk of ≤ 2.1M rows per pass, the reference stream as
the draft. Every row's argmax must equal the next reference token and the token after each chunk
is the network's own; a mismatch stops the run. The host answers tool requests from its own copy
of the memory the network's tokens wrote and the delivered bytes must equal the reference's; it
feeds them as input rows at the reserved positions. The fixed GPU (`cuda:1`, an RTX A5000) was
shared with another long run (L5b self-emulation) during every run below.

## 0. Short answer

| | result |
|---|---|
| native frame reference `frref` (C step loop; the Python tools answer requests) | == `doom_frames.Ref` on the **whole** title stream: 3,568,231,241 tokens, stream sha256 `1f0f57b5…`, memory digest `97df136f…` equal; ~1G tokens/s vs 7.0M tokens/s |
| title boot → HALT, fp64 `cc937c27`, GPU | **exact**: 3,568,231,241 tokens, 101,949,464 steps, HALT; stdout `f2a03561…`, title line `2e883404…`; stream hash `78623616…` == the reference's; decode 1,153 s (3.10M tok/s) + 200 s CPU prefill |
| title boot → HALT, fp32 `8b5d4fe1`, GPU | **exact**: same 3,568,231,241 tokens, HALT, stdout, title line and stream hash; decode 1,161 s (3.07M tok/s) + 149 s CPU prefill |
| faithful E1M1 frame reference (`doom_fidelity.c4img` `b0737433…`, frame translation) | **26/26 == fidelity_script26_ref.json**; frame 0 at step 233,531,774; frames 1–25: 14.78M–15.63M steps (mean 15.03M ≈ 526M tokens) |
| faithful E1M1 through the network on the GPU (fp64, seeded once at frame 0) | **frames 1–25: 25/25 == native**; 13,148,811,305 tokens exact; 517M–547M tokens and 139–160 s per frame; **0.0067 verified fps**; GPU 77% / host 18% / draft 5% of wall |
| lean faithful image (out + mem + loop, compact translation; no `fix0`) | 26/26 scripted == faithful reference; walk_7 and combat_7 **1,100/1,100** each == refvm on the faithful image; **7.85M steps ≈ 275M tokens per frame** (scripted mean); through the network (fp64, GPU): **frames 1–10: 10/10 == native**, 2,726,804,885 tokens exact, **0.0131 verified fps** |
| keyboard read through the network | the fd-0 read delivering `00 ae ff 00` (RIGHT down, script batch 8) crossed on both images; the next frame == native (§5) |
| faithful E1M1 through the network, **fp32 `8b5d4fe1`** (GPU, seeded once at frame 0; 2026-12-18, §3.5) | **frames 1–25: 25/25 == native**; 13,148,811,305 tokens exact; stream hash `8c883187…` == the fp64 run's; 102.8–133.6 s per frame; **0.0092 verified fps** |
| faithful image, **walk_7 key trace**, through the network, **fp32 `8b5d4fe1`** (§3.5) | **frames 1–80: 80/80 == refvm** (== native linuxdoom on these frames: the first UB-only walk_7 frame is 1,049); 41,712,875,400 tokens exact; **0.0081 verified fps** |
| lean image through the network, **fp32 `8b5d4fe1`** (§3.5) | **frames 1–10: 10/10 == native**; 2,726,804,885 tokens exact; stream hash `05749b3d…` == the fp64 lean run's; **0.0125 verified fps** |
| faithful image **further out** (§3.8, 2026-12-19; seeded at frame 0 except the boot run) | fp64: walk_7 **frames 1–110 110/110**, 55,526,343,075 tokens; **combat_7 frames 1–100 100/100** (first combat trace through a network: firing, two on-demand lump loads), 50,709,741,390 tokens; fp32: combat_7 1–60 60/60, stream == fp64; fp32: walk_7 frames 1–110 110/110, stream `e0ef359a…` == fp64; **boot from the program start, no seed (fp64): frames 0–1 == native**, 8,720,694,990 tokens; 0.0096–0.0101 verified fps |
| **one unseeded stream, boot → walk_7 frames 0–110** (§3.9, 2026-12-19; no seed, no host copy of memory) | fp64 and fp32: **111/111 == refvm**, **63,699,955,200 tokens exact from step 0**, stream hashes equal (`1a0a35fd…`); frames 1–110 == the seeded runs' at the same token positions; 0.0091 / 0.0097 verified fps |
| **combat_7 frames 1–100 on all three frame networks** (§3.8, §3.10; seeded at frame 0) | fp64, fp32 and mixed (plan): **100/100 == refvm** each, 50,709,741,390 tokens, stream hashes equal (`a55c4961…`); 0.0097 / 0.0099 / 0.0072 verified fps |
| **faster network evaluation** (§3.11, 2026-12-20; GPU evaluator v3 + pipelined loop, no build change) | every residual lane == v2 on corpus88 + battery (3 builds, 12/12 queue gates); script 1–25 and lean 1–10 stream hashes == recorded on all three builds; same-session **1.84–2.2× per GPU** (fp32 46.6–48.4 s per faithful frame on a quiet GPU, 0.021 verified fps); **two GPUs by segments with checked VM-state seams: 0.042 verified fps** (fp32, frames 1–10); ~1,650× (one GPU) / ~830× (two) from 35 fps |
| *(2026-12-19, `wave8-doom-steps-opt`)* **fewer steps per frame, base ISA** (§4.1, DOOM_STEPS_OPT.md): lean + hot-loop rewrites + bytecode optimizer `dd7124e4` | 26/26 scripted == native, walk_7 and combat_7 1,100/1,100 each == refvm; **5.52M steps per frame** scripted (compact; faithful 10.33M, lean 7.85M), 8.36M full translation (faithful 15.03M); through the network (fp64, GPU): **frames 1–10 10/10 == native**, 1,920,849,525 tokens exact, 42.4–51.7 s per frame, **0.0216 verified fps** (lean re-run, same session: 56.0–57.8 s, 0.0176) |

## 1. Native frame reference (`frref.c`, `frref.py`)

The Python reference `doom_frames.Ref` runs at ~7M tokens/s; the GPU verifies at ~3M tokens/s, so
the earlier E1M1 GPU run spent ~30% of its wall time producing the draft. `frref.c` is the same
reference in C: the frames' ISA (signed DIV/MOD, PUTCHAR as an output frame), the same frame
tokens (`frame_local`), the same guards (Doom code never touches the reserved I/O region; shift
counts < 32). Requests are not executed in C: the loop stops before a request instruction and the
**same Python tool object** (`DoomTool`, `E1M1Tool`) runs it on a `Mem`-compatible view of the C
memory; the delivered bytes are written, then C emits the request frame. PUTCHAR bytes are drained
into the tool's stdout before every request, so stdout order is the reference's. Memory is a
2^32-byte `MAP_NORESERVE` mapping with a bitmap of written 64 KiB pages (= `Mem.pages`); `state()`
and `load()` use `Ref.state()`'s format, so checkpoints are interchangeable.

Gate (`python -m c4_min.minparam_frames.frref --gate --steps 101949464`,
`analysis/frames_doom_faithful/frref_gate_title_full.json`): the Python reference and `frref` over
the whole title stream, 3,568,231,241 tokens: equal stream sha256 (`1f0f57b5…`), equal registers,
equal memory digest at the end, HALT at step 101,949,464, stdout `f2a03561…`, title line
`2e883404…`. Python 533 s, C 15 s.

This is a test of the reference against the reference, not part of the network's verdict: the
network's tokens are compared with `frref`'s stream, which is gated equal to `doom_frames.Ref`.

## 2. Title boot → HALT on the GPU (`doom_gpu.py title`)

`python -m c4_min.minparam_frames.doom_gpu title --kind {fp64,fp32} --out DIR` (re-run resumes
from `DIR/ckpt.pkl`: the GPU caches, positions, reference and host state, the hash chain; written
every 20 min). Prefill of the 7,800,356-row prompt on the CPU `EvictBatchRunner` (as `doom_run`),
then the caches are loaded into the GPU runner. Stream hash: sha256 chain over 2^20-token blocks of
u16 local ids; `doom_gpu title-refhash` computes the same hash from the reference alone.

| | fp64 `cc937c27` | fp32 `8b5d4fe1` |
|---|---|---|
| tokens verified, every one == reference | **3,568,231,241** (101,949,464 steps), HALT | **3,568,231,241** (101,949,464 steps), HALT |
| stdout sha256 / title line | `f2a03561…` / `2e883404…` (== c4vm32) | `f2a03561…` / `2e883404…` |
| stream hash | `78623616…` == reference stream hash | `78623616…` |
| requests / mid-run input rows | 1,456 / 1,015,546 | 1,456 / 1,015,546 |
| decode wall / rate | 1,153 s / **3.10M tokens/s** (88.5K steps/s) | 1,161 s / **3.07M tokens/s** (87.8K steps/s) |
| time split | GPU 899 s, host token processing 190 s, draft (frref) 61 s | GPU 852 s, host 225 s, draft 81 s |
| CPU prefill | 200 s | 149 s |
| live cache rows at HALT | 2,909,342 | 2,909,342 |
| peak GPU memory | 14.5 GiB (chunk 2.1M rows) | 12.6 GiB |

The CPU runs of the same builds (`~/c4_runs/frames_doom/{fp64,fp32}`, docs/FRAMES_DOOM.md §7)
were left running as the independent check; at the time of writing they were at ~1.0–1.1G tokens
after 14 h. *(2026-12-19: both were stopped by owner decision before finishing; they are not results.)*

Results: `analysis/frames_doom_faithful/title_{fp64,fp32}_gpu.json` (+ `_log.jsonl`).

## 3. Faithful E1M1 on the frame network

### 3.1 Wiring (`e1m1_faithful.py`)

Same wiring as the old image (FRAMES_E1M1_MOE.md §1): `doom_frames.prepare` (ABI translation +
result stubs, stubs' cursor word at 0xBFFFFC), `E1M1Tool` (the keys-mode host rule: batch 0
pending at boot; each completed frame line owes the next batch; an fd-0 READ takes up to n pending
bytes, then appends the owed batches; frames hashed from the host's own stdout). The batches come
from the fidelity agent's key files (`analysis/doom_fidelity/results/keys_*.bin`; a missing batch
is `ff 00`, as refvm's `KeyHost`); `keys_script.bin` equals `doom_e1m1.batch_for_frame` for every
batch it holds (0–63). Image `doom_fidelity.c4img` (sha256 `b0737433…`, 580,533 instructions):
same data base and stack top as the old image; translation 903,094 frame instructions, sha256
`1a1d9b0a…`.

### 3.2 Frame reference

`python -m c4_min.minparam_frames.e1m1_faithful ref --frames 26 --keys script --out
analysis/frames_doom_faithful/reference_script26.json` (17 s):

* **26/26 frames == `fidelity_script26_ref.json`** (the reference VM's hashes, which equal native
  linuxdoom-1.10; frame 0 `e956fd00…`).
* frame 0 detected at step 233,531,774 (8.17G tokens); frames 1–25 take 14.78M–15.63M steps,
  mean 15.03M ≈ **526M tokens per frame** (old image: 19.1M steps ≈ 668M tokens).
* requests 1,759; input rows 1,910,299 by frame 25.

### 3.3 Reserved input positions

The faithful image uses 1,901,925 input rows by frame 0 (35,168 data rows + the level load's WAD
reads) and 1,910,299 by frame 25, of 2^21 − 1 = 2,097,151 reserved. After the level load a frame
costs 6 rows (the fd-0 read: 4-byte result + the 2-byte batch `ff 00`), 8 with a key event, and
4,110 when Doom caches a lump on demand (frames 9 and 16 of the script). On the two 1,100-frame
traces the run is at 1,916,789 (walk_7) and 1,917,161 (combat_7) rows after 1,100 frames: ~14
rows per frame on average after frame 25. *Derived*: the remaining ~180K rows last on the order of
10^4 frames of such play; a burst of on-demand lump loads (new textures, sprites, sounds — e.g. a
new area of the map) costs ~4K rows each and is what would end it first. The limit is the fp32
build's 2^21 input-row index; consumed input rows are not evicted.

### 3.4 Through the network on the GPU

`python -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --ckpt
~/c4_runs/frames_doom_faithful/refck/frame00_read.pkl --out DIR --frames 25`
(`analysis/frames_doom_faithful/e1m1_faithful_fp64_gpu.json`, `_log.jsonl`).

Start: the program prefix (BOS, 903,094 nine-token entries, data rows; 8,163,015 rows) prefilled on
the CPU `EvictBatchRunner` (234 s) and loaded into the GPU caches; then the frame-0 checkpoint
seeded **once, as tokens**, as `e1m1_lanes.run_lane` does (one store frame per live memory word —
613,914 frames — a bridge frame and frame S; 21,487,060 seed tokens, 6.2 s on the GPU; the network
computes every key itself). From there one long causal stream: chunks of ≤ 2.1M draft tokens,
every row's argmax == the next reference token, the token after each chunk the network's own.
The seed is the one host-chosen part (a copy of the checkpoint's memory); everything after it is
plain autoregressive decoding (DOOM_REAL_VERIFY.md §4).

| | fp64 `cc937c27`, cuda:1 |
|---|---|
| tokens verified, every one == reference | **13,148,811,305** (375,680,323 steps), no mismatch |
| frames | **1–25: 25/25 == `fidelity_script26_ref.json`** (native linuxdoom) |
| tokens per frame | 517.4M–546.8M |
| seconds per frame | 138.7–159.9 |
| **verified fps** (frames 1→25) | **0.0067** |
| decode wall / rate | 3,730 s / 3.52M tokens/s (100.7K steps/s) |
| time split | GPU network evaluation 2,869 s (77%); host token processing 666 s (18%: decoding the emitted frames into the host's memory and stdout, frame hashing, requests); draft (`frref`) 191 s (5%); checkpoints 5 s |
| requests / input rows during the run | 29 / 8,374 (fd-0 reads, two on-demand lump reads of 4,110 rows) |
| live cache rows (end) | 3,058,245 (903,094 fetch, ~2.15M memory) |
| peak GPU memory | 14.5 GiB |
| stream hash | `8c883187…` |

Against the old image's run (DOOM_REAL_VERIFY.md §0.1: 0.00156 fps, 672M tokens per frame, GPU
shared, Python draft ~30%): the faithful image is 22% fewer tokens per frame, the native draft
takes the draft share from ~30% to 5%, and the GPU was not contended for most of this run. The
rest of the gap to the measured title rate (3.10M tok/s with many requests) is the evaluator.

### 3.5 The same runs on the fp32 build `8b5d4fe1` (2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8/fp32-frames-l3a-e1m1`. The same commands as §3.4 and §4
with `--kind fp32`, the same reference checkpoints (`refck/frame00_read.pkl`, `refck_oml_compact/frame00_read.pkl`),
same evaluator (`GpuFrameRunner2` in float32 for this build, chunk 2.1M rows), cuda:1 (RTX A5000; the
machine was shared with other jobs, cuda:0 busy). No code, build or weight was changed; nothing failed.
Runner scripts: `~/c4_runs/wave8_fp32frames/run_e1m1.sh`.

| | faithful `b0737433` | lean `17efb14b` (out+mem+loop, compact) |
|---|---|---|
| seed (tokens, one time, host copy of the checkpoint's memory) | 613,914 memory frames, 21,487,060 tokens | 645,762 memory frames, 22,601,740 tokens |
| tokens verified after the seed, every one == reference | **13,148,811,305** (375,680,323 steps), no mismatch | **2,726,804,885** (77,908,711 steps), no mismatch |
| frames == native (`fidelity_script26_ref.json`) | **1–25: 25/25** | **1–10: 10/10** |
| stream hash | `8c883187…` == fp64 (§3.4) | `05749b3d…` == fp64 (§4) |
| tokens per frame | 517.4M–546.8M | 270.2M–276.3M |
| seconds per frame | 102.8–133.6 | 54.4–91.5 |
| **verified fps** (frames 1→last) | **0.0092** | **0.0125** |
| decode wall / rate | 2,706 s / 4.86M tok/s | 815 s / 3.35M tok/s |
| time split | GPU 2,415 s (89%), host 248 s (9%), draft 43 s (2%) | GPU 764 s, host 44 s, draft 7 s |
| CPU prefill | 99 s | 68 s |
| requests / input rows during the run | 29 / 8,374 | 22 / 4,206 |
| live cache rows (end) / peak GPU memory | 3,058,245 / 12.6 GiB | 2,853,663 / 12.5 GiB |
| result | `e1m1_faithful_fp32_gpu.json` (+ `_log.jsonl`) | `e1m1_lean_fp32_gpu.json` (+ `_log.jsonl`) |

Both runs cross the frame-8 keyboard read (§5). The fp32 and fp64 streams are hash-equal because both are equal to
the same reference stream; the fps differences between the two builds here reflect the shared machine at the time
(the lean run's per-frame time fell from ~91 s to 54 s mid-run), not a measured property of the build.

**Longer run: the walk_7 key trace.** The script reference has native hashes for frames 0–25 only, so the remaining
GPU budget went to a trace with a longer reference: the fidelity agent's walk_7 key log (movement keys), frame-0
checkpoint made with `e1m1_faithful ref --frames 81 --keys walk_7 --want refvm_faithful_walk_7.json --ckpt-frames 0`
(frames 0–80 == refvm, 20 s), then `gpu --kind fp32 --keys walk_7 --want …/traces/refvm_faithful_walk_7.json
--frames 80` (`~/c4_runs/wave8_fp32frames/run_walk7.sh`; result `e1m1_walk7_fp32_gpu.json` + `_log.jsonl`):

| | faithful `b0737433`, walk_7, fp32 `8b5d4fe1` |
|---|---|
| tokens verified after the seed, every one == reference | **41,712,875,400** (1,191,796,440 steps), no mismatch |
| frames == refvm on the faithful image | **1–80: 80/80**. refvm == native linuxdoom on all of them (`classify_walk_7.json`: the 52 UB-only walk_7 frames start at frame 1,049) |
| tokens / seconds per frame | 494.8M–546.8M / 99.6–135.1 s |
| **verified fps** | **0.0081** |
| decode wall / rate | 9,830 s / 4.24M tok/s; GPU 8,848 s (90%), host 847 s, draft 131 s |
| requests / input rows during the run | 80 / 486 |
| live cache rows (end) / peak GPU | 3,046,550 / 12.6 GiB |
| stream hash | `3094ee74…` (== fp64's and mixed's, §3.6 / §3.7) |

GPU time used for the fp32 E1M1 runs in total: ~3.8 h of wall on cuda:1 (lean 15 min, script 47 min, walk_7 2.8 h).

### 3.6 The same runs on llmvm-mixed `1b63ba67`, under its dtype plan (2026-12-18)

*[draft — AI-written, pending review]* Branch `wave8/mixed-frames-closeout`. These are the commands of §3.5 with
`--kind mixed-plan`: `doom_run.build_net` compiles the mixed Doom build with `mixed.compile_plan`, and
`GpuFrameRunner2` runs the 864 fp32-designated cells in float32 and everything else in float64
(`LLMVM_MIXED.md` §5.5). The reference checkpoints are the same, the chunk is 2.1M rows, and the GPU was
cuda:1 (cuda:0 busy with the 0.5B boot). No code, build or weight was changed, and nothing failed. Runner
script: `~/c4_runs/wave8_mixedframes/gpu_queue.sh`.

| | faithful `b0737433`, script | lean `17efb14b` (out+mem+loop, compact) |
|---|---|---|
| seed (tokens, one time) | 613,914 memory frames, 21,487,060 tokens | 645,762 memory frames, 22,601,740 tokens |
| tokens verified after the seed, every one == reference | **13,148,811,305** (375,680,323 steps), no mismatch | **2,726,804,885** (77,908,711 steps), no mismatch |
| frames == native (`fidelity_script26_ref.json`) | **1–25: 25/25** | **1–10: 10/10** |
| stream hash | `8c883187…` == fp64 == fp32 | `05749b3d…` == fp64 == fp32 |
| tokens per frame | 517.4M–546.8M | 270.2M–276.3M |
| seconds per frame | 119.3–126.0 | 62.2–64.8 |
| **verified fps** (frames 1→last) | **0.0082** | **0.0158** |
| decode wall / rate | 3,039 s / 4.33M tok/s | 632 s / 4.32M tok/s |
| time split | GPU 2,774 s (91%), host 229 s, draft 34 s | GPU 580 s, host 44 s, draft 7 s |
| CPU prefill | 116 s | 75 s |
| requests / input rows during the run | 29 / 8,374 | 22 / 4,206 |
| live cache rows (end) / peak GPU memory | 3,058,245 / **21.1 GiB** | 2,853,663 / **20.9 GiB** |
| result | `e1m1_faithful_mixedplan_gpu.json` (+ `_log.jsonl`) | `e1m1_lean_mixedplan_gpu.json` (+ `_log.jsonl`) |

Peak GPU memory is ~1.7× the fp32 runs' (12.6 GiB). mixed F carries 1,076 lanes against fp32 F's 1,261, but its
residual and attention are float64, and the fp32 pack's gathered input copy comes on top. On a 24 GiB card this
leaves ~3 GiB. The fps differences against §3.4/§3.5 reflect the shared machine, not the build.

**walk_7 key trace on mixed, frames 1–80.** The same frame-0 checkpoint and command as the fp32 walk_7 run
(`--keys walk_7 --want …/traces/refvm_faithful_walk_7.json --frames 80`; result `e1m1_walk7_mixedplan_gpu.json` + `_log.jsonl`):

| | faithful `b0737433`, walk_7, mixed `1b63ba67` under the plan |
|---|---|
| tokens verified after the seed, every one == reference | **41,712,875,400** (1,191,796,440 steps), no mismatch |
| frames == refvm (== native linuxdoom on these frames) | **1–80: 80/80** |
| tokens / seconds per frame | 494.8M–546.8M / 111.8–134.4 s |
| **verified fps** | **0.0084** |
| decode wall / rate | 9,584 s / 4.35M tok/s; GPU 8,731 s (91%), host 737 s, draft 108 s |
| requests / input rows during the run | 80 / 486 |
| live cache rows (end) / peak GPU | 3,046,550 / 21.1 GiB |
| stream hash | `3094ee74…` **== fp32's** (§3.5) |

GPU time for the mixed E1M1 runs: ~3.9 h of wall on cuda:1 (lean 12 min, script 53 min, walk_7 2.7 h).

### 3.7 walk_7 frames 1–80 on fp64 `cc937c27` (2026-12-19)

*[draft — AI-written, pending review]* The fp32 walk_7 command of §3.5 run with `--kind fp64`
(`~/c4_runs/wave8_mixedframes/gpu_queue.sh`; result `e1m1_walk7_fp64_gpu.json` + `_log.jsonl`), cuda:1:

| | faithful `b0737433`, walk_7, fp64 `cc937c27` |
|---|---|
| tokens verified after the seed, every one == reference | **41,712,875,400** (1,191,796,440 steps), no mismatch |
| frames == refvm (== native on these frames) | **1–80: 80/80** |
| tokens / seconds per frame | 494.8M–546.8M / 101.3–113.1 s |
| **verified fps** | **0.0093** |
| decode wall / rate | 8,585 s / 4.86M tok/s; GPU 7,848 s (91%), host 646 s, draft 85 s |
| live cache rows (end) / peak GPU | 3,046,550 / 14.5 GiB |
| stream hash | `3094ee74…` **== fp32 == mixed** |

The walk_7 trace's frames 1–80 are thus exact through all three frame networks, with the same token stream.

### 3.8 Further out: walk_7 past frame 80, combat_7 on fp64 and fp32, boot to frame 0 (2026-12-18/19)

*[draft — AI-written, pending review]* Branch `wave8-doom-frames-ext`. Same driver and evaluator as §3.4–3.5
(`e1m1_faithful gpu`, `GpuFrameRunner2`, chunk 2.1M rows, faithful image `b0737433…`), on **cuda:0** (RTX A5000,
not shared with another GPU job; cuda:1 ran the mixed runs of §3.6–3.7 at the same time, so host CPU and memory were
shared; the fp32 walk_7 extension ran on cuda:1 after those finished). One process per GPU; the cuda:0 runs in sequence by `analysis/frames_doom_faithful/runners_wave8_doomext/chain.sh`
(each step resumes from its `ckpt.pkl`, ~650 MB, written every 20 min). Frame hashes are compared with refvm on the
faithful image (`~/c4_runs/frames_doom_faithful/traces/refvm_faithful_{walk_7,combat_7}.json`, 1,100 frames each).
Every frame run below except the boot run is **seeded once at frame 0 from a host copy of the reference
checkpoint's memory** (613,914 memory frames, 21,487,060 seed tokens, as §3.4); the boot run has no seed.
Nothing failed and no network token differed from the reference.

| run | frames == refvm | tokens verified after the seed, every one == reference | s / frame | verified fps | decode wall (GPU / host / draft) | stream hash |
|---|---|---|---|---|---|---|
| walk_7, fp64 `cc937c27` (second, independent run of §3.7, cuda:0) | **1–80: 80/80** | **41,712,875,400** (1,191,796,440 steps) | 101.1–119.1 | **0.0093** | 8,591 s (7,780 / 703 / 100) | `3094ee74…` **== the fp32 run of §3.5** |
| walk_7, fp64, **extended to 110** (same stream, resumed from the frame-80 checkpoint) | **1–110: 110/110** | **55,526,343,075** (1,586,466,945 steps; frames 81–110: 13,813,467,675) | 88.3–119.1 (146.0 for frame 81, which includes the resume) | **0.0096** (1→110); 0.0106 (80→110) | 11,435 s (10,381 / 917 / 127) | `e0ef359a…` |
| walk_7, fp32 `8b5d4fe1`, from the seed again (cuda:1) | **1–110: 110/110** | **55,526,343,075** | 82.8–105.4 | **0.0104** | 10,552 s (9,618 / 824 / 107) | `e0ef359a…` **== fp64** |
| combat_7, fp64 | **1–60: 60/60** | **31,390,801,365** (896,880,039 steps) | 103.7–111.6 | **0.0094** | 6,376 s (5,809 / 497 / 66) | `fd52cdc3…` |
| combat_7, fp32 `8b5d4fe1` | **1–60: 60/60** | **31,390,801,365** | 97.0–104.2 | **0.0101** | 5,969 s (5,415 / 489 / 64) | `fd52cdc3…` **== fp64** |
| combat_7, fp64, **extended to 100** (same stream, resumed from the frame-60 checkpoint) | **1–100: 100/100** | **50,709,741,390** (1,448,849,754 steps) | 87.1–111.6 (102.5 for frame 61, incl. the resume) | **0.0097** (1→100); 0.0103 (60→100) | 10,267 s (9,370 / 788 / 104) | `a55c4961…` |
| **boot from the program start**, fp64, walk_7 keys, **no seed** | **frames 0–1: 2/2** (frame 0 `e956fd00…`) | **8,720,694,990** from step 0 (249,162,714 steps); frame 0 detected at token 8,173,612,090 (step 233,531,774, == the reference) | 120.6 (frame 1) | n.a. | 2,145 s (1,896 / 224 / 24) + 104 s CPU prefill of the program prompt | `ed9c5703…` |

*Fps* is frames after the first divided by the wall between them (`verified_fps_frames_after_first`), the same
definition as §3.4–3.5; it is ~0.009–0.010 frames per second, i.e. roughly 83–120 s of wall per Doom frame.
This is a verification rate, **not realtime** (20 fps is ~2,000× away). The fp32/fp64 speed differences are
within the run-to-run spread on a shared host.

**walk_7, fp64.** The same seed, key trace and reference as §3.5 and §3.7; this run (on cuda:0, started before §3.7's
result was known) emits the same 41,712,875,400 tokens with the same stream hash `3094ee74…` as §3.7, fp32 and mixed.
It kept its checkpoint, so it was then extended past frame 80. Results `e1m1_walk7_fp64_cuda0_gpu.json` (frames 1–80) and `e1m1_walk7_fp64_110_gpu.json` (frames 1–110; 110 requests,
670 input rows during the run). In walk_7 UP (`0xad`, forward) is held over batches 65–90 and 102–123, so frames
81–110 walk forward, stop, and walk again.

**combat_7 (first time through any network).** The fidelity agent's combat key log: FIRE (ctrl, `0x9d`) down/up at
batches 20/23 and 26/29, then RIGHT turns (30–68), UP (71–78), FIRE again at 83, 102, 119, 128. So frames 21–30
render the pistol firing; two on-demand lump reads of 4,104 and 4,110 input rows (near frames 31 and 40; 8,590
input rows over the run) go through the network's input rows and result stubs. The fp32 and fp64 streams are hash-equal
(`fd52cdc3…`). The reference for this trace was re-made with `e1m1_faithful ref --frames 201 --keys combat_7 --want
…/refvm_faithful_combat_7.json --ckpt-frames 0` (**frames 0–200 == refvm**, 102,822,262,025 tokens, 38.5 s;
`reference_combat7_201.json`). refvm equals native linuxdoom on combat_7 except 9 UB-only 1-pixel frames, the first at
frame 74 (DOOM_PORT_FIDELITY.md §5.2; frames are compared with refvm). Results `e1m1_combat7_{fp64,fp32}_gpu.json`
(fp64 frames 1–60) and `e1m1_combat7_fp64_100_gpu.json` (frames 1–100: it crosses the UB-only frame 74, equal to
refvm, and the second FIRE burst of batch 83; 104 requests, 8,844 input rows). Whether a monster is on screen or hit in these frames
was not checked; only the firing input and its frames are claimed.

**Boot to frame 0 without a seed.** `e1m1_faithful gpu --ckpt boot` (new: starts from the program prompt as
`doom_gpu title` does; no memory copy, no reference checkpoint). Prefix rate measured first (301,469,910 tokens
exact in 101 s, ~3.0M tok/s) against the reference count (frame 0 at step 233,531,774 = 8,173,612,090 tokens):
*derived* budget ~45 min, so it was run. Measured: 8,720,694,990 tokens exact from step 0 through frame 1, with
1,731 requests and 1,866,763 input rows (the WAD reads of the level load) fed through the network's input rows;
frames 0 and 1 == refvm (== native, `fidelity_script26_ref.json` frame 0). Decode 2,145 s (4.07M tok/s) + 104 s
CPU prefill. So the frame-0 state that §3.4–3.8 seed from a host copy is also reached by the network itself; the
seeded runs and this run were not joined into one stream (the long runs above still start from the seed).
Result `e1m1_boot_fp64_gpu.json`.

GPU wall used in this section: ~8.5 h on cuda:0 (walk_7 80 + 30 frames 3.2 h, combat_7 fp64 60 + 40 frames 2.9 h,
combat_7 fp32 1.7 h, boot 0.6 h) and 3.0 h on cuda:1 (fp32 walk_7 1–110, after the coordinator freed it): ~11.4 h in all,
over the ~10 h budget by the cuda:1 run. The fp32 walk_7 run re-ran frames 1–80 because §3.5's run kept no checkpoint.

Rerun (`R=analysis/frames_doom_faithful/runners_wave8_doomext`; each resumes from `OUT/ckpt.pkl`, a larger
`FRAMES` extends the same stream):

```
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 201 --keys combat_7 \
    --want ~/c4_runs/frames_doom_faithful/traces/refvm_faithful_combat_7.json --ckpt-dir CK --ckpt-frames 0 --out X.json
$R/run_gpu.sh fp64 walk_7 ~/c4_runs/wave8_fp32frames/refck_walk7/frame00_read.pkl walk7_fp64 80   # (run_walk7_fp64.sh)
$R/run_gpu.sh fp64 combat_7 CK/frame00_read.pkl combat7_fp64 60          # and fp32
$R/run_gpu.sh fp64 walk_7 boot boot_fp64 2
DEV=cuda:1 $R/run_gpu_dev.sh fp32 walk_7 ~/c4_runs/wave8_fp32frames/refck_walk7/frame00_read.pkl walk7_fp32 110
```

### 3.9 One unseeded stream: boot → walk_7 frames 0–110, fp64 and fp32 (2026-12-19)

*[draft — AI-written, pending review]* Branch `wave8-doom-unseeded`. Same driver, evaluator and refvm hashes as
§3.8, with `--ckpt boot --keys walk_7 --frames 111`: the run starts from the program prompt (BOS, 903,094 nine-token
entries, data rows; CPU prefill, then the GPU) and decodes **one causal stream from step 0** through the level load
and 111 frames. **No seed, no reference checkpoint, no host copy of memory**: the host only answers tool requests from
its own copy of the memory the network's tokens wrote (delivered bytes checked equal to the reference's) and feeds
them as input rows, as in every run here. fp64 on cuda:0 and fp32 on cuda:1 ran at the same time (host CPU shared).

| | fp64 `cc937c27`, cuda:0 | fp32 `8b5d4fe1`, cuda:1 |
|---|---|---|
| tokens verified from step 0, every one == reference | **63,699,955,200** (1,819,998,720 steps), no mismatch | **63,699,955,200**, no mismatch |
| frames == refvm (== native linuxdoom on these frames) | **0–110: 111/111** | **0–110: 111/111** |
| frame 0 | token 8,173,612,090 (step 233,531,774, == reference), wall 1,902 s | same token, wall 1,829 s |
| requests / input rows (incl. the level load's WAD reads) | 1,840 / 1,867,427 | 1,840 / 1,867,427 |
| seconds per frame (frames 1–110) | 95.5–119.6 | 89.4–112.0 |
| **verified fps** (frame 0 → 110) | **0.0091** | **0.0097** |
| decode wall (GPU / host / draft) + CPU prefill | 14,014 s (12,844 / 1,036 / 124) + 94 s | 13,183 s (12,010 / 1,041 / 123) + 95 s |
| live cache rows (end) / peak GPU memory | 4,730,111 / 14.7 GiB | 4,730,111 / 12.7 GiB |
| stream hash | `1a0a35fd…` | `1a0a35fd…` **== fp64** |
| result | `e1m1_boot_walk7_fp64_gpu.json` (+ `_log.jsonl`) | `e1m1_boot_walk7_fp32_gpu.json` (+ `_log.jsonl`) |

**Against the seeded runs** (`compare_unseeded_seeded.py`, results `compare_boot_vs_seeded_walk7_{fp64,fp32}.json`): the
seeded walk_7 runs of §3.8 (`e1m1_walk7_{fp64,fp32}_110_gpu.json`) count tokens from step S0 = 233,531,775, so a
frame at the same reference step sits exactly 35·S0 = 8,173,612,125 tokens later in the unseeded stream. For both
builds all **110/110** frames 1–110 have the same hash **and** the same token position, and the unseeded stream's
tokens after S0 (63,699,955,200 − 8,173,612,125 = 55,526,343,075) are exactly the seeded runs' count. The stream hashes
differ from the seeded runs' (`e0ef359a…`) only because they hash a different start (step 0 vs S0). So the frame-0
seed used everywhere else in this document was equivalent here to the network booting by itself, and walk_7
frames 0–110 are now verified with no host-chosen state at all.

Still ~0.009–0.010 verified fps (~90–120 s per frame): a verification rate, not realtime.

**mixed-plan build `1b63ba67` (`--kind mixed-plan`), unseeded boot through frames 0–1.** The first attempt (cuda:1,
chunk 2.1M rows, 08:02–08:26) stopped with a CUDA out-of-memory error at 5,071,638,040 tokens (peak 21.2 GiB, cache
4.1M rows; the boot's cache reaches 4.7M rows by frame 0, against 3.05M in the seeded runs). Every token up to there
was exact (`bad: null`), but it is not a result (`e1m1_boot_mixedplan_attempt1_oom_log.jsonl`). Re-run from the start
with `--chunk 1000000` (the chunk only sets how many rows are evaluated per pass; tokens and checks are the same):
**8,720,694,990 tokens exact from step 0, frames 0–1 == refvm (== native)**, frame 0 at token 8,173,612,090, 1,731
requests / 1,866,763 input rows, stream hash `ed9c5703…` **== the fp64 boot run of §3.8**; decode 2,656 s (GPU 2,419 /
host 218 / draft 17) + 88 s prefill, peak GPU memory 10.5 GiB, live cache 4,722,045 rows (`e1m1_boot_mixedplan_gpu.json`).

GPU wall for §3.9: 4.0 h on cuda:0 and 3.7 h on cuda:1 (concurrent), plus the mixed attempts (above).

Rerun: `DEV=cuda:0 analysis/frames_doom_faithful/runners_wave8_doomext/run_gpu_dev.sh fp64 walk_7 boot boot_walk7_fp64 111`
(fp32: `DEV=cuda:1 … fp32 … boot_walk7_fp32 111`), then
`python analysis/frames_doom_faithful/compare_unseeded_seeded.py BOOT/result.json e1m1_walk7_fp64_110_gpu.json …/refvm_faithful_walk_7.json`.

### 3.10 combat_7 frames 1–100 on fp32 and on mixed under the plan (2026-12-19)

*[draft — AI-written, pending review]* Branch `wave8-doom-combat100`. The fp64 combat_7 1–100 run of §3.8 repeated on the
other two frame networks: same driver, frame-0 seed (`refck_combat7/frame00_read.pkl`, a host copy of the reference
checkpoint's memory), refvm hashes and evaluator, cuda:1, one process (cuda:0 was used by another agent). fp32 had to
start again from the seed (its frame-60 checkpoint had been deleted); mixed used `--kind mixed-plan --chunk 1000000`
(the 2.1M-row chunk ran out of memory on the mixed boot, §3.9). Runner: `runners_wave8_doomext/chain4.sh`.

| | fp32 `8b5d4fe1` | mixed `1b63ba67` under the plan |
|---|---|---|
| tokens verified after the seed, every one == reference | **50,709,741,390** (1,448,849,754 steps), no mismatch | **50,709,741,390**, no mismatch |
| frames == refvm | **1–100: 100/100** | **1–100: 100/100** |
| frame hashes and token positions == fp64 (§3.8) | 100/100 | 100/100 |
| stream hash | `a55c4961…` **== fp64** | `a55c4961…` **== fp64** |
| seconds per frame | 84.8–108.6 | 118.1–152.0 |
| **verified fps** | **0.0099** | **0.0072** |
| decode wall (GPU / host / draft) + CPU prefill | 10,109 s (9,025 / 940 / 140) + 103 s | 13,981 s (13,041 / 835 / 97) + 109 s |
| requests / input rows during the run | 104 / 8,844 | 104 / 8,844 |
| live cache rows (end) / peak GPU memory | 3,059,747 / 12.6 GiB | 3,059,747 / 10.4 GiB (chunk 1M) |
| result | `e1m1_combat7_fp32_100_gpu.json` (+ `_log.jsonl`) | `e1m1_combat7_mixedplan_gpu.json` (+ `_log.jsonl`) |

So combat_7 frames 1–100 (both FIRE bursts, the two on-demand lump loads, and the UB-only frame 74, compared with
refvm) are exact through all three frame networks with one token stream. Still ~0.007–0.010 verified fps: not realtime.
GPU wall: 2.8 h (fp32) + 3.9 h (mixed) on cuda:1.

### 3.11 Making the network computation faster (2026-12-20)

*[draft — AI-written, pending review]* Branch `wave8-doom-netspeed` (off `minflop-canonical` `255501276`). The work is
the network's own computation: the GPU teacher-forced evaluation of the three frame networks (fp64 `cc937c27`, fp32
`8b5d4fe1`, mixed `1b63ba67` under its plan) with the reference stream as the draft, every emitted token compared, 35-token
frames, token input, causal attention, no macro-instructions, no host-computed value entering the network. No build,
weight or fingerprint changed. Code: `c4_min/minparam_frames/{gpu_frames3.py, cuda/ns3.cu, fast_verify.py,
fast_verify2.py, fast_segments.py, netspeed_gate.py}`; tools and results `analysis/doom_netspeed/`.

**1. Where the time went (before).** One faithful frame pair (frames 1–2 from the frame-0 seed, 1,093,853,950 tokens),
fp32, `GpuFrameRunner2` (v2) in the serial verify loop, cuda:0, a synchronising timer at every part
(`analysis/doom_netspeed/profile_frame.py`; the timers slow the run by ~15%; unprofiled v2 in the same session:
4.6M tokens/s GPU-only, `ab_bench.sh`):

| part (fp32, frames 1–2, 268 s profiled wall) | seconds | share |
|---|---|---|
| reference draft (native `frref`) | 2.7 | 1% |
| host token processing (decode MST frames into host memory, stdout, hashing, requests) | 17.6 | 7% |
| checkpointing | 0.0 | 0% |
| GPU evaluator total | 247.6 | 92% |
| — embedding (the residual `X = E[:, tokens]`, 1,261 lanes × every row) | 29.8 | 11% |
| — attention lookups: gather flag heads (L4 `MEM0` / `PC0`, L220) | 43.8 | 16% |
| — attention lookups: emission heads (L8, L218) | 20.2 | 8% |
| — attention lookups: memory reads (16 content heads, L20 / L22) | 18.2 | 7% |
| — attention lookups: marker (L0) / gather bytes (L4) / code fetch (L6) | 8.6 / 7.2 / 1.0 | 6% |
| — attention K/V/Q/flag projections | 12.9 | 5% |
| — attention output projections + residual adds | 6.0 | 2% |
| — FFN sublayers 1–19 / 21–217 (step-only) / 219+ | 36.1 / 19.6 / 5.5 | 23% |
| — unembedding + argmax | 5.8 | 2% |
| — cache merge + eviction after each chunk | 27.3 | 10% |
| — predictions to host, compare | ~5 | 2% |

By attention sublayer: L4 (35 gather heads) 50.5 s, L20+L22 (memory) 21.3, L218 (emit) 16.4, L0 (marker) 10.8,
L220 8.6, L8 8.4, L6 (fetch) 2.2. A `torch.profiler` pass over one 2.1M-row chunk (`bench_chunks.py --torchprof`): 330 ms
of GPU time, of it 36% batched tiny matmuls (`einsum` window lookups: `bmm`/`gemv` with a batch of 2.1M 1×d·d×W
products), 25% gathers (`index`), 14% the sparse-linear kernel, 5% residual adds; the CPU waited in 699 stream
synchronisations per chunk.

**2. What changed (v3 evaluator `gpu_frames3.FastRunner`, `--ev v3`; pipelined loop `--pipe`).** Every item keeps the
values that reach the residual equal to v2's, bit for bit (gated below):

| change | how it stays exact | what covers it |
|---|---|---|
| **winner-first attention** (one fused kernel `lookup_win`, `cuda/ns3.cu`): per query, binary-search the latest candidate (newest support row at or before it, with the query's key for memory heads), compute its logit, softmax1 weight and value; certify that every OTHER candidate weighs exactly 0, else fall back to v2's window code for that query | certificate per query: no older candidate, or B(q) − ρ·min(d₂, cap) − m ≤ −(U_dev + slack), where d₂ is the second-newest candidate's distance, m = max(0, l_latest), B(q) = Kref·q + Σ\|q_j\|·Dmax_j bounds every candidate's score in the group (Kref the group's first key, Dmax_j = max \|K_ij − Kref_j\|), U_dev the device's exp underflow point measured at start-up over a 4,096-wide grid, slack = 16 ulp of the logit size (plus 8(2d+2) ulp of the term size when the group's keys differ). Then v2's sum has exactly one non-zero term, so its value is this one. | heads proofs `fdoom-fp32-heads`, `fdoom-fp64-heads`, `fmixed-heads-r2` (every head selects exactly one row) are why the certificate holds; it is checked anyway. On the Doom stream **0 certificate failures** in 6 × 2.1M-row chunks (`cert_fail` = 0); on corpus prompts some rows are not one-hot (weights ~10⁻¹³) and take the v2 path |
| incremental merge + eviction of content (memory) caches | (D) and (Z) decide an entry only from entries with the same full key, so only hash groups the chunk touches can change; those go through v2's `Cache.evict_merge` itself and are inserted back (disjoint hashes) | eviction proofs U4/U5 (`fdoom-*-unbounded-check`, `fmixed-unbounded-check-r2`) as before; the per-chunk two-GPU cache checksum below compares the result |
| merged base + chunk entries for lookups by insertion, not by re-sorting the 2.1M-entry base | same order as v2's two stable argsorts ((hash, position), no ties) | gate |
| reused residual buffer: the entries the previous chunk wrote are zeroed (recorded per write), then the embedding lanes overwritten; short chunks (request input rows) use a temporary | the buffer equals v2's fresh `E[:, tokens] + P` | gate |
| one stacked flag map + one `nonzero` per attention sublayer for all heads' support rows; all K/V of a sublayer before its lookups | flags are the same sums (padding terms are exact zeros); K/V read only the sublayer's input | gate |
| FFN: step / non-step row sets once per chunk after the step lane is final; non-step parts evaluated on every row and added at non-step rows only (masked add); step parts on a compact gather of their input lanes | each row's values come from the same operations | gate |
| (opt-in `NS_GRAPH=1`, **not used: fails on Doom**) one CUDA graph replay for the step-only FFN sublayers 23–217 | meant to replay the eager kernels with the same arguments | passed the corpus gate with 280-row chunks (61 replays, bit-identical), but on the Doom stream the first replayed chunk predicted a wrong token at its second row (index 2,100,001, got 0, expected 162, twice, with and without expandable segments) and the verify loop stopped the run. Not diagnosed; default off |
| pipelined verify loop (`fast_verify.PipelinedVerifier`): the draft produced ahead by a thread; the host's token decoding in a thread (vectorised: `host_frames_fast`) | the main thread waits for the host before every request, HALT, checkpoint and the end, so requests, frames and stop points are the serial loop's | stream hashes and frames equal the serial runs'; `host_fast_check.py` (1.2G tokens, memory/stdout/state equal after every chunk) |

**3. Two GPUs.** Two ways were built.

* *Row split, one stream, exact by construction* (`fast_verify2.TwoGpuProc`, `--devs cuda:0,cuda:1`): each chunk's
  rows split in two; GPU b runs in its own process; at every attention sublayer GPU a sends its support entries of the
  chunk (positions, K, V; staged through host memory: the direct peer copy returns zeros on this machine) before b's
  lookups; b's own entries go back for a's merge; after every chunk both GPUs' caches must be bit-identical (an exact
  integer checksum of every cache's positions and raw K/V bits). Negative controls: one value of one transferred support
  entry changed → b's prediction differs at the first b row (`bad` at index 700,002); one value of b's largest cache
  changed after a commit → the checksum check stops the run. **Measured: no gain** — 11.1–12.1M tokens/s on two GPUs
  against 11.6M on one (fp32, quiet GPUs, `bench_chunks.py --devs`): each chunk's halves wait on ~70 MB of support
  entries per direction and on the other GPU's lag at every attention sublayer (8 per chunk), which costs as much as the
  second GPU saves at this chunk size. It stays as an option; it is not used for the numbers below.
* *Segment-parallel with explicit seams* (`fast_segments.py`): the frames are split at frame boundaries and each
  segment is an ordinary seeded run (seeded once, as tokens, from the reference checkpoint at the fd-0 read of its first
  frame), one segment per GPU, concurrently. A segment counts only if its seed is the state the previous segment's
  network reached: segment i runs exactly to the reference step at which segment i+1 was seeded and writes the state its
  host decoded from the network's own tokens there (`seam_out.json`: the memory words the network's stores wrote, the I/O
  tool state, the input-row count, the last frame's 35 tokens); segment i+1 writes the state it was seeded with
  (`seam_in.json`); the run is accepted only if they are equal field by field. What is equal at a seam is the VM state, not
  the KV cache (the seeded cache holds the seed frames at other positions); that is the premise of every seeded run in this
  document (and §3.9 checked it once against an unseeded stream). Negative control (`--tamper-seam 1`, one seeded memory
  word XOR 1): segment 1's frame 2 still equalled native, but the seam check reported `words_sha256` differing and
  rejected the run (`analysis/doom_netspeed/results/segtest_lean_fp32_tamper.json`) — output equality alone would have
  accepted it.

**4. Gates.**

(a) *Corpus and battery, every token, every residual lane* (`netspeed_gate.py`, queue TEST jobs
`w8ns-gate-{fp32,fp64,mixed-plan}-s{0..3}of4`, frozen worktree at `ed5bd0e7f`, all **PROVEN/PASS**): per build the 88
corpus programs and 280 battery programs (16 binary ops × 17 operand pairs incl. edge values, 8 memory/call/branch
micro programs), 368 programs, 180,058 reference tokens / 220,054 rows per build, fed teacher-forced through core.Runner
(fast, evict; token by token), GpuFrameRunner2 and v3. Every v3 prediction == the reference token; every residual lane of
every row of v3 is bit-identical to v2's; v3 == core.Runner on every lane except the lanes where v2 itself differs from
core.Runner — fp32: `I0`, `I0SQ`, `IOP_38`, `IOP_8` (one prompt row per program where a program-gather head is not
one-hot, weights ~10⁻¹³; the last bits of numpy's and CUDA's exp differ, `lane_diff.py`), fp64 / mixed: those plus the
log-sink divide lanes (`LOGK_*`, `RECIP`, `QY`, `Q0`, `Q1`, `C1`, `C1P`, `UNDER`; DOOM_REAL_VERIFY.md §3.1). Negative
controls on shard 0 of every build, all caught: a flipped FFN input weight, a flipped FFN output weight and a flipped
attention value weight change the predictions; a wrong draft token is rejected at its row. The two-GPU row split with every
chunk split (`NS_SPLIT_MIN=2`, 2,240-row chunks): 28 programs, 24,248 tokens, every residual lane of both halves
bit-identical to v2 (`gate_twogpu_rowsplit_fp32_s0of12.json`). The CUDA-graph path (`NS_GRAPH=1`, `--nocheck`, 280-row
chunks): 8 programs, 61 graph replays, bit-identical to v2 — and yet wrong on the Doom stream (above): the corpus gate
does not cover it, so it stays off.

(b) *Negative controls on the Doom paths*: tampered support-entry transfer (row split) → prediction mismatch; diverged
second-GPU cache → checksum stop; tampered segment seam → `words_sha256` differs, run rejected (§3.11.3); wrong draft token
(`NS_TAMPER_DRAFT`) → rejected by the pipelined loop at that index.

(c) *Faithful E1M1 through the networks, v3 + pipelined loop, one GPU, one stream from the frame-0 seed*
(`analysis/doom_netspeed/results/e1m1_*_v3pipe.json`):

| run | fp64 `cc937c27` | fp32 `8b5d4fe1` | mixed `1b63ba67` (plan) |
|---|---|---|---|
| faithful script frames 1–25 == native | **25/25**, 13,148,811,305 tokens | **25/25** | **25/25** |
| stream hash (recorded `8c883187…`) | `8c883187…` **equal** | `8c883187…` **equal** | `8c883187…` **equal** |
| s / frame, verified fps (shared GPU, chunk) | 70–110, **0.0124** (1.75M rows) | 51–88, **0.0155** (2.1M) | 79–89, **0.0123** (1M) |
| lean frames 1–10 == native | **10/10**, 2,726,804,885 tokens | **10/10** | **10/10** |
| stream hash (recorded `05749b3d…`) | `05749b3d…` **equal** | `05749b3d…` **equal** | `05749b3d…` **equal** |
| s / frame, verified fps | 32–40, **0.0291** | 33–38, **0.0275** | 41–43, **0.0239** (1M) |
| v2 runs of the same frames (§3.4–3.6, §4) | 139–160 s, 0.0067; lean 0.0131 | 103–134 s, 0.0092; lean 0.0125 | 119–126 s, 0.0082; lean 0.0158 |

These gate runs shared the machine with other jobs (another agent's CUDA verifier on both GPUs for part of the time, a
GPU job of the owner's on cuda:0 throughout, the queue gates), so their rates are not the clean before/after numbers; those
are in §3.11.5. The fp64 run's first attempt at 2.1M-row chunks ran out of GPU memory at frame 7 (v3's peak is higher than
v2's: the reused buffer plus the full-row FFN parts; every token up to there was exact); re-run at 1.75M rows.

**5. Speed, before and after (same session, same GPU, lock held).** Faithful image, frames 1–3 from the frame-0
seed (`timing.sh`, `profile_frame.py --prof 0`; frames 2–3 = 1,074,169,460 tokens timed, frame 1 includes warm-up):
v2 = `GpuFrameRunner2` in the serial loop (every earlier run), v3 = `gpu_frames3` in the pipelined loop. Both builds'
streams equal the reference at every token in every run (`exact`, 3/3 frames == native). cuda:0 carried a GPU job of the
owner's (~30% SM) during these runs; cuda:1 had no other GPU job for the fp64 pair and the fp32 v3 repeat.

| build, GPU, chunk | v2: s / frame (frames 2, 3) | v2 tokens/s | v3: s / frame | v3 tokens/s | speedup | v3 verified fps |
|---|---|---|---|---|---|---|
| fp32, cuda:0, 2.1M rows | 144.7, 124.2 | 3.90M | 64.2, 57.1 | 9.05M | **2.2×** | 0.0165 |
| fp32, cuda:1, 2.1M rows | — | — | 48.4, 46.6 | **11.25M** | — | **0.0211** |
| fp64, cuda:1, 1.75M rows | 117.5, 111.9 | 4.64M | 63.6, 61.2 | 8.57M | **1.84×** | 0.0160 |
| mixed (plan), cuda:0, 1M rows | 182.4, 144.4 | 3.42M | 80.3, 77.5 | 6.77M | **2.07×** | 0.0127 |

GPU-only (no verify loop; `bench_chunks.py`, 6 × 2.1M-row chunks, fp32, both GPUs quiet): v2 4.6M tokens/s, v3 11.6M
(2.5×). Mixed gains least because its FFN sublayers (two precision parts per sublayer) still run v2's code (v3's FFN
changes are for single-precision-part builds; the attention, eviction, residual-buffer and loop changes apply).

*Where the time goes now* (v3, fp32, quiet cuda:1, `bench_chunks.py --prof`, synchronising timers, per 2.1M-row
chunk, 10.9M tokens/s with the timers; `results/profile_v3_fp32_6chunks.json`; v2's per-chunk figures from part 1 for
comparison, ÷ 521 chunks, profiled on cuda:0 with the owner's job running, so not a same-GPU pair): FFN sublayers 1–19 49.7 ms (v2 69), attention 56.6 ms (v2 227: L4 19.2, L20 13.8, L218 11.3,
L0 4.7, L22 2.2, L6 2.2, L220 1.7, L8 1.5), step-only FFN 21–217 18.5 ms (v2 38), cache merge + eviction 18.0 ms (v2 52),
unembedding 16.3 ms (v2 11), embedding + reset 14.0 ms (v2 57), FFN 219+ 7.0 ms (v2 11).

*Two GPUs, segment-parallel* (`fast_segments.py --bounds 0,5,10`, faithful script frames 1–10, v3 + pipelined loop,
segment 0 = frames 1–5 on cuda:1, segment 1 = frames 6–10 on cuda:0 seeded at frame 5; results
`analysis/doom_netspeed/results/segments_*`):

| build | frames == native | seam (step 309,419,282) | tokens verified | decode wall (slower segment) | **verified fps, 2 GPUs** | one GPU, same build (above) |
|---|---|---|---|---|---|---|
| fp32 | **10/10** | **equal** (all fields) | 5,258,513,750 | 239.7 s | **0.0417** | 0.0165–0.0211 |
| fp64 (1.75M rows) | **10/10** | **equal** | 5,258,513,750 | 400.4 s | **0.0250** | 0.0160 |
| mixed (1M rows) | **10/10** | **equal** | 5,258,513,750 | 518.5 s | **0.0193** | 0.0127 |

The fps is frames / the slower segment's decode wall (prefill and seeding excluded, as everywhere in this document;
with them, fp32 0.0391). The cuda:0 segment is the slower one (the owner's GPU job). Each segment's first frame includes
warm-up, so longer segments do better.

**6. The gap to 35 fps, from the measured rates.** Best measured network rate on the faithful image: fp32 v3, one
quiet GPU, 46.6–48.4 s per frame (11.25M tokens/s); two GPUs by segments 0.042 verified fps. 35 fps on this image
needs 35 × ~527M = ~18.4G tokens/s verified: **~1,650× the one-GPU rate, ~830× the two-GPU rate** (*derived* from the
measured rates). What bounds it now (v3 GPU-only, fp32, `bench_chunks.py`): a fixed ~60 ms per chunk of kernel launches
and host synchronisations (Python driving ~2,000 kernels and several hundred `nonzero` / `.item()` syncs per chunk) plus
~86 ms per million rows, of which the all-row sublayers dominate (embedding and its reset, the L0/L4/L8/L218/L220 flag
heads over every row, FFN sublayers 1–19 and 219 on every row, the unembedding), and ~12–20 GiB of the 24 GiB card per
2.1M-row chunk (the residual holds 1,261 lanes for every row though non-step rows touch ~283). The row split shows the two
GPUs cannot share one chunk cheaply over this machine's host-staged transfers. Not realtime, and not close.

**What was tried and did not help (or was not kept).**

* The two-GPU row split (above): exact, but no faster than one GPU at 2.1–3.15M rows per GPU. Its first version lost
  another ~80 ms per chunk to a `multiprocessing.Queue` feeder thread starved of the interpreter lock while the main
  thread launched kernels (fixed with pipes; still no gain).
* A first certificate with the bound Σ|q_j|·max|K_ij| failed on 97% of the memory queries (the 2^30-scaled key terms
  cancel in the true score but not in the bound) and saved nothing; the reference-key form above fails on none.
* The certificate's slack first scaled with the size of the products (10⁻⁴ of 10¹⁴): every memory query with a second
  candidate fell back to v2. The slack is now a few ulps of the logits when the group's keys are bit-identical.
* Narrowing the window gather (v2's W is the widest window in the batch) was subsumed by the winner-first lookup.
* The CUDA-graph replay of the step-only FFN run (above): wrong on the Doom stream, off.
* Bigger chunks: the per-chunk fixed cost is ~60 ms (launches and host syncs) against ~86 ms per million rows (fp32,
  single GPU, `bench_chunks.py` at 1.05M and 2.1M rows); 2.1M rows already fill ~12–20 GiB of the 24 GiB card.

**Rerun** (`R=analysis/doom_netspeed`; `PY -m c4_min.minparam_frames.…`):

```
e1m1_faithful gpu --kind fp32 --ckpt …/refck/frame00_read.pkl --frames 25 --ev v3 --pipe --out DIR      # one GPU
fast_segments --kind fp32 --bounds 0,5,10 --devs cuda:1,cuda:0 --out DIR                                # two GPUs, seams
fast_segments … --tamper-seam 1                                                                        # control: rejected
netspeed_gate --kind fp32 --what both --n-battery 2 --shard 0/4 --controls --out X.json                # corpus + battery
$R/timing.sh fp32 cuda:0 3; $R/bench_chunks.py --kind fp32 --seed SEED --ev v3 [--devs cuda:0,cuda:1 --tamper 3]
```

### 3.12 Round 2: the steps-opt image through v3, and v4 (compact residual, fewer syncs) (2026-12-20)

*[draft — AI-written, pending review]* Branch `wave8-doom-netspeed2` (off `minflop-canonical` `65f29c768`). New:
`c4_min/minparam_frames/gpu_frames4.py` (evaluator **v4**, `--ev v4`), helper kernels in `cuda/ns3.cu`, the CUDA-graph
device fix in `gpu_frames3.py`; results `analysis/doom_netspeed/results2/`. No build, weight or fingerprint changed.

**1. The CUDA-graph failure, diagnosed.** `torch.cuda.graph` captures on the *current device's* stream. The Doom runs
that failed ran the evaluator on cuda:1 while the process's current device was cuda:0, so the step-only FFN kernels ran
eagerly at "capture" time instead of being recorded, and the replays of the next chunk replayed an incomplete graph (the
wrong token at index 2,100,001). The corpus gate and the Doom runs that passed all ran on cuda:0, the current device. Fix:
capture and replay inside `torch.cuda.device(runner.dev)`. **Gate extension:** the graph gate now runs on cuda:1 (a
non-current device): with the old code it fails (3/8 programs, `results2/gate_graph_cuda1_olddevicebug.json`), with the
fix it passes (8/8, `gate_graph_cuda1_fixed.json`; queue `w8ns-gate-graph-cuda1-{fp32,fp64,mixed-plan}` over corpus88 +
battery). The finding generalises: every earlier gate ran the runner on the process's current device. With the fix the
graph path is exact but buys only ~1.6% (11.40 → 11.59M tokens/s, fp32, GPU-only), so it stays off by default.

**2. v4: the residual compacted by row role.** A lane is touched on a non-step row only if a non-step cell, an all-row
head (query or output), the embedding, the positional lane, a key / value / flag projection or the unembedding touches it
— 283 of fp32's 1,261 lanes (`gpu_frames4.live_lanes`, computed from the spec at start-up). v4 keeps those 283 lanes on
every row (`Xa`) and the other 978 only on the step rows (`Xs`, one column per step row). Every all-row map reads only `Xa`
(asserted at start-up), every step-row map reads a compact gather of its input lanes from both, and every output goes to
its lane's home; a step-only lane on a non-step row is never written, so it stays 0 exactly as in v2's full array (record
mode rebuilds the full array for the gate). The mixed plan's two-precision FFN sublayers get the v3 treatment here (masked
full-row non-step parts, compact step-row gathers; the float32 part's input lanes cast once as v2 does). Host syncs per
2.1M-row chunk: 699 (v2) → 560 (v3) → ~110 (v4): masked adds instead of per-head `nonzero` splits, the content heads'
hash-collision check deferred to the commit (one sync for all heads; a collision still stops the run before the chunk is
accepted), the flag caches' eviction fast path batched (one sync for all caches instead of five per cache), host-side
lengths sent through pinned memory (109 syncs counted, `bench_chunks.py --syncdebug`). Then the FFN unit activations in
one fused kernel (`ffn_act`: relu / linear / round / SwiGLU, v2's operations in v2's order) instead of an index-and-assign
per activation kind, and the predictions sent to the host as int16. GPU-only, fp32, quiet cuda:1 (`bench_chunks.py`, 12.6M
tokens):

| evaluator | 2.1M-row chunks | 3.15M-row chunks | peak GiB (2.1M) | GPU / CPU ms per 2.1M chunk (torch profiler) | host syncs per chunk |
|---|---|---|---|---|---|
| v2 | 4.6M tokens/s | — | 12.6 | 330 / 372 | 699 |
| v3 | 11.4M | — | 12.0 | 148 / 189 | 560 |
| v4, residual compaction only (`78261434b`) | 12.9M | — | 4.4 | 125 / 165 | 427 |
| v4 + fewer syncs (`5d1806adf`) | 14.5M | 15.4M | 4.4 | 117 / 148 | 109 |
| **v4 (`b44c1bb52`)** | **17.8M** | **19.5M** | 4.4 | 94 / 123 | 109 |

4.2M-row chunks were slower than 3.15M (10.9M; not diagnosed), so 3.15M is the fp32 chunk in the runs below. Where the
94 ms of GPU time go now (`results2/torchprof_v4_fp32_chunk.txt`): the sparse-linear kernel 33 ms (35%: the all-row maps —
flags, all-row queries, non-step FFN parts, output projections, unembedding), copies 9 ms, the activation kernel 5.6,
latest-candidate lookups 4.6, the per-group key-deviation scatter 4.3, masked adds 3.5, argmax 3.3, gathers 2.7–3.5;
the CPU still waits ~50 ms per chunk in the 109 syncs.

**3. The current best honest through-the-network number: the steps-opt image `dd7124e4`** (`DOOM_STEPS_OPT.md`: lean +
hot-loop rewrites + optimizer, base ISA, ~192M tokens per frame), scripted frames 1–10, seeded once at its own frame-0
reference checkpoint, every token checked, pipelined loop. All runs **10/10 == native**, 1,920,849,525 tokens, stream hash
`c86a3753…` (== the steps-opt agent's fp64 v2 run). One GPU each:

| build | v3: s / frame, verified fps (GPU) | **v4 `b44c1bb52`: s / frame, verified fps** (GPU, chunk) | v4 tokens/s | peak GiB v3 → v4 |
|---|---|---|---|---|
| fp32 `8b5d4fe1` | 18.1–18.6, 0.0547 (cuda:1) | **10.6–12.2, 0.0865** (cuda:1, 3.15M) | 16.6M | 18.1 → 7.8 |
| fp64 `cc937c27` | 28.7–30.3, 0.0338 (cuda:0) | **22.6–23.1, 0.0439** (cuda:0, 2.1M) | 8.4M | 18.3 → 8.9 |
| mixed `1b63ba67` | 29.5–30.5, 0.0333 (cuda:1, 1M) | **17.2–19.5, 0.0544** (cuda:1, 2.1M) | 10.4M | 15.6 → 9.2 |

cuda:0 carried a GPU job of the owner's during both fp64 runs (an interim v4 run at `5d1806adf` saw that job end mid-run
and went from 26 to 18.6 s per frame on the same card, so fp64 here is a contended number). The queue gates ran on cuda:1
during the fp32 and mixed runs (light).

For scale, the steps-opt agent's own run of this image through fp64 with v2 (cuda:1, lock held): 42.4–51.7 s per frame,
0.0216 verified fps (`DOOM_STEPS_OPT.md` §5).

*Two GPUs, segment-parallel* (`fast_segments.py --bounds 0,5,10`, v4, frames 1–5 on cuda:1 and 6–10 on cuda:0 seeded at
frame 5; `results2/segments_o2_*`): all three builds **accepted** — 10/10 frames == native, the seam (reference step
139,754,548) equal on every field.

| build | s / frame, segment on cuda:1 / cuda:0 | slower segment's decode wall | **verified fps, 2 GPUs (decode)** | end-to-end, incl. each process's start-up |
|---|---|---|---|---|
| fp32 | 10.7–11.3 / 13.2–13.7 | 67.0 s | **0.149** | 0.058 (172 s) |
| fp64 | 17.5–18.6 / 21.8–22.4 | 110.6 s | **0.090** | 0.045 (220 s) |
| mixed | 18.1–19.9 / 22.4–23.3 | 113.5 s | **0.088** | 0.045 (222 s) |

Decode fps is the definition used everywhere in this document (frames over the slower segment's decode wall). With
five-frame segments the start-up dominates the end-to-end figure: each segment process spent ~97 s seeding, almost all of
it in the JIT check of the two CUDA extensions (a cProfile of one start-up: 54 s in `gpu_frames2.ext()`, 51 s in
`ext3()`; another worktree building the same-named extension from another path makes torch rebuild it). That is a
fixed per-process cost, not per frame; it was not fixed here.

**4. Gates for v4** (`b44c1bb52` unless stated):
* corpus88 + battery, every residual lane, all three builds: queue `w8nsv4b-gate-{fp32,fp64,mixed-plan}-s{0..3}of4`
  (12/12 **PASS**, `b44c1bb52`: 368 programs and 180,058 tokens per build, every v4 residual lane bit-identical to v2, == core.Runner outside v2's own lanes, negative controls caught on shard 0 of each build); at `5d1806adf` (before the fused activations): `w8nsv4-gate-*` 12/12 **PASS**, the same claims as §3.11.4,
  negative controls caught.
* the CUDA-graph gate on cuda:1 (§3.12.1): `w8ns-gate-graph-cuda1-{fp32,fp64,mixed-plan}` 3/3 **PASS**, 352 programs and
  177,242 tokens each.
* Doom, one stream from the frame-0 seed, v4 + pipelined loop:

| run (`b44c1bb52`, `results2/e1m1_{s25,lean10}v4_*.json`) | fp64 `cc937c27` (2.1M rows) | fp32 `8b5d4fe1` (3.15M rows) | mixed `1b63ba67` (2.1M rows) |
|---|---|---|---|
| faithful script frames 1–25 == native | **25/25**, 13,148,811,305 tokens | **25/25** | **25/25** |
| stream hash (recorded `8c883187…`) | **equal** | **equal** | **equal** |
| s / frame, verified fps (both GPUs busy with these runs) | 44.5–52.4, 0.0213 (cuda:1) | 26.4–36.4, **0.0338** (cuda:0) | 46.7–49.5, 0.0210 (cuda:1) |
| lean frames 1–10 == native | **10/10**, 2,726,804,885 tokens | **10/10** | **10/10** |
| stream hash (recorded `05749b3d…`) | **equal** | **equal** | **equal** |
| s / frame, verified fps | 23.5–24.0, 0.0422 (cuda:1) | 14.7–19.5, 0.0578 (cuda:0) | 23.7–24.3, 0.0418 (cuda:0) |
| peak GPU GiB (v3 at the same runs, §3.11.4) | 10.1 (18.3) | 7.9 (20.0) | 10.4 (16.7) |

(The same six runs at `5d1806adf` all passed as well, `results2/e1m1_*v4-5d1806a_*`.)

**5. The gap to 35 fps, from the measured rates.** Best measured network rates (`dd7124e4` image, ~192M tokens per
frame): fp32 v4 one GPU 10.6–12.2 s per frame (**0.0865 verified fps**, 16.6M tokens/s); two GPUs by segments **0.149
verified fps** (decode). 35 fps needs 35 × ~192M ≈ 6.7G tokens/s verified: **~400× the one-GPU rate, ~235× the
two-GPU rate** (*derived* from the measured rates). Against round 1's best (faithful image, v3, 0.021 / 0.042 fps): 4.1×
one GPU, 3.6× two GPUs — 2.7× of that from the image (fewer tokens per frame), the rest from v4. What bounds it now:
~94 ms of GPU time per 2.1M-row chunk, a third of it the sparse-linear maps over every row (the all-row sublayers do
real per-row work the network defines: role decoding, gather-head queries, emission), plus ~25 ms per chunk of
host-sync bubbles (109 syncs, mostly one per lookup group for the certificate fallback and one per content head), plus
the per-process start-up for short segments.

### 3.13 The round-2 fewer-steps image `e8d9b910` through fp64 v4 (2026-12-20)

*[draft — AI-written, pending review]* Branch `wave8-doom-steps-opt2`, `DOOM_STEPS_OPT.md` §8. The image: 3.64M
steps per scripted frame (round 1's `dd7124e4`: 5.52M), base ISA, same frames. Its frame line is printf `%08x` per
framebuffer word, so the host decodes it with `--wordhex` (an opt-in frame-line *format*, not an instruction;
no network or weight change). fp64 `cc937c27`, v4 + pipelined loop, cuda:1, seeded once at its own frame-0
reference checkpoint:

| | `dd7124e4` (§3.12, cuda:0, owner job on the card) | **`e8d9b910`** (cuda:1) |
|---|---|---|
| scripted frames == native | 1–10: 10/10 | 1–10: **10/10** |
| tokens, all exact | 1,920,849,525 | **1,269,673,545** |
| tokens per frame | 192M | **127M** |
| s per frame | 22.6–23.1 | **11.3–12.9** |
| verified fps (*derived*: frames after frame 1 / wall) | 0.0439 | **0.0859** |

The token factor is 1.51×; the wall-clock factor (1.96×) mixes in a different card and load and is not a
same-session comparison. fp32 and mixed runs of `e8d9b910` and walk_7 / combat_7 through the network were not
run. Result: `analysis/doom_steps_opt/results/e1m1_r2_e_o2_fp64_v4_gpu.json`.

## 4. Lean faithful image

`analysis/frames_e1m1/lean/build_lean.py` gained `--src`: the lean patches applied to the
fidelity-patched source (`fidelity_patches.py` on the committed port source; the build with no
patches reproduces `b0737433…` byte for byte). Patches as in FRAMES_E1M1_MOE.md §3 — `out`
(word-wise planar hex line, one printf per frame), `mem` (word-wise memcpy/memmove/memset), `loop`
(pixel loops of R_DrawColumn / R_DrawSpan) and the compact translation — **without `fix0`** (the
faithful image keeps vanilla's deathmatch-only key cards, `spawnplayer_cards`). All anchors applied
once to the faithful source.

| variant | image sha256 | frame instr. | frame 0 at step | steps / frame (scripted 1–25: mean, min–max) | tokens / frame (mean) |
|---|---|---|---|---|---|
| faithful | `b0737433` | 903,094 | 233,531,774 | 15.03M (14.78–15.63M) | 526M |
| faithful, compact translation | `b0737433` | 580,869 | 164,462,692 | 10.33M (10.16–10.77M) | 362M |
| out | `4b6d5dc9` | 903,251 | 230,987,989 | 12.48M (12.24–13.09M) | 437M |
| mem | `9e8efb21` | 903,262 | 192,768,489 | 14.62M (14.44–14.90M) | 512M |
| loop | `4fd89d7c` | 903,084 | 233,077,058 | 14.57M (14.33–15.18M) | 510M |
| out + mem + loop | `17efb14b` | 903,409 | 189,769,988 | 11.62M (11.44–11.89M) | 407M |
| **out + mem + loop, compact** | `17efb14b` | 581,080 | 133,262,942 | **7.85M (7.72–8.03M)** | **275M** |

Every row: 26/26 scripted frames == `fidelity_script26_ref.json` (`analysis/frames_doom_faithful/lean/ref_*.json`).
Input rows: the lean image uses ~18 rows per steady-state frame (the frame line is one printf
request, 4 more rows) against ~14 for the faithful image.

Long traces (`trace_*.json`): the fidelity agent's key logs walk_7 and combat_7, 1,100 frames
each (the logs cover batches 0–1,099), compared with refvm (the fidelity agent's reference VM,
c4vm32 semantics) on the faithful image:

| trace | faithful frame translation | lean (out+mem+loop, compact) | steps/frame mean faithful → lean |
|---|---|---|---|
| walk_7 | **1,100/1,100** | **1,100/1,100** | 11.59M → 5.70M |
| combat_7 | **1,100/1,100** | **1,100/1,100** | 12.14M → 6.06M |

So the lean image's frames equal the faithful image's (which equal native linuxdoom on these traces
apart from the UB-only frames classified in DOOM_PORT_FIDELITY.md §5.2; the fidelity agent showed
those pixels are heap-shift invariant, and they are equal here too).

**Through the network** (`e1m1_faithful gpu ... --img fid_out_mem_loop.c4img --planar --compact
--frames 10`, `analysis/frames_doom_faithful/e1m1_lean_fp64_gpu.json`): fp64 `cc937c27`, cuda:1,
seeded once at the lean frame-0 checkpoint (645,762 memory frames, 22,601,740 seed tokens), then
one stream: **2,726,804,885 tokens exact, frames 1–10: 10/10 == native**, 270.2M–276.3M tokens
and 73.6–79.4 s per frame, **0.0131 verified fps** (3.57M tok/s; GPU 597 s, host 129 s, draft
38 s of 764 s). It crosses the frame-8 keyboard read (§5).

The first attempt stopped at the first frame's printf with a *tool_result* mismatch
(`e1m1_lean_fp64_gpu_attempt1_hostslot_bug.json`): every network token was equal (276,499,579
tokens), but the host's tool read the printf arguments 8 bytes apart instead of the compact
translation's 4 (a driver bug: the host tool's `slot` was not set; the reference's was). The
delivered-bytes check caught it; fixed in `e1m1_faithful.gpu`.

### 4.1 Fewer steps per frame in the base ISA (2026-12-19)

*[draft — AI-written, pending review]* Branch `wave8-doom-steps-opt`; full write-up `DOOM_STEPS_OPT.md`.

The image is still plain c4 bytecode, and the networks run it unchanged. Two changes:
* an opt-in bytecode optimizer, `src/c4opt.py`: AX tracking, store/reload and constant-load elimination,
  folding, identities, branch folding and threading, loop rotation;
* plain-C rewrites of R_DrawSpan, R_DrawColumn, the frame-line hex planes and FixedDiv2.

Steps per frame, scripted 1–25 (compact translation):

| image | steps per frame |
|---|---|
| faithful | 10.33M |
| lean | 7.85M |
| faithful + optimizer | 9.40M |
| lean + optimizer | 7.03M |
| lean + rewrites | 6.16M |
| **lean + rewrites + optimizer `dd7124e4`** | **5.52M** |

Gates for `dd7124e4`:
* scripted 0–25: 26/26 == native, with both translations;
* walk_7 and combat_7 0–1099: 1,100/1,100 each == the faithful image's frames;
* the 1,096 corpus with the optimizer: 1,096/1,096.

Through fp64 `cc937c27` on cuda:1:
* frames 1–10: 10/10 == native;
* 192M tokens per frame, against 272M for lean;
* 0.0216 against 0.0176 verified fps, with the lean run re-done in the same session.

## 5. A keyboard read through the network

In the faithful run of §3.4 every frame is detected at an fd-0 READ: the network emits the request
frame (`TOOL_CALL`), the host reads the call's arguments from the memory the network's tokens
wrote, takes the bytes by the keys-mode rule, and feeds `result word + bytes` as input rows at
the next reserved positions; the result stub (`RD`) then copies them into Doom's buffer through
the network's own LI/SI frames. The reads at frames 1–7 deliver the idle batch
`02000000 ff00`. The read that detects frame 8 (token 4,209,093,455 after the seed, step
353,791,588) delivers **`04000000 00ae ff00`** — 4 bytes, a key-down of RIGHT (0xae) and the end
marker, the script's batch 8 — and frame 9, the first frame rendered after it, equals native
linuxdoom (`fidelity_script26_ref.json`). The delivered bytes are also checked equal to the
reference's at every request. Later reads deliver the other scripted events (key-up RIGHT at
batch 12, UP, LEFT, FIRE); their frames are in §3.4.

## 6. What remains, and why

* **Speed.** 0.0067 verified fps on the faithful image (§3.4); 20 fps is ~3,000× away. Of the
  wall time 77% is the GPU evaluator (the 34 non-step gather heads and every sublayer run on all
  35 rows of a step; DOOM_REAL_VERIFY.md §3.1), 18% is host token processing in Python (vectorised
  per chunk but still per-frame numpy work and a stdout copy), 5% the draft. The lean image halves
  the tokens per frame (§4). Not attempted here: MoE-routed evaluation on the GPU, the second GPU
  (it was busy with the 0.5B boot), a native host loop.
* **Reserved input rows** (§3.3): ~187K rows were left after the scripted 26 frames and ~14 rows
  per frame (18 on the lean image) are used in steady play; on-demand lump loads cost ~4K each.
  The bound is the fp32 build's 2^21 input-row index; evicting consumed input rows (they are dead
  once the stub has advanced its cursor past them) or a larger reservation on fp64 would lift it.
  Not built.
* **fp32 E1M1 through the network**: done 2026-12-18 (§3.5): faithful script 25/25 and walk_7 80/80, lean 10/10.
  combat_7 1–60 and walk_7 1–110: done 2026-12-19 (§3.8); combat_7 1–100 (§3.10). Not run on fp32: the boot to frame 0.
* **mixed E1M1 through the network** (under the dtype plan): done 2026-12-18 (§3.6): script 25/25, walk_7 80/80,
  lean 10/10. **fp64 walk_7** frames 1–80: done 2026-12-19 (§3.7). fp64 walk_7 1–110, combat_7 1–100 and the boot to
  frame 1: done 2026-12-19 (§3.8). Mixed: the unseeded boot to frame 1 (§3.9) and combat_7 1–100 (§3.10) done; not run on mixed: walk_7 past frame 80.
* The seed at frame 0 is a host-chosen copy of a reference checkpoint (as in the earlier E1M1
  runs). The boot to frame 0 was run through the fp64 network on its own (§3.8: 8,720,694,990 tokens from the
  program start through frame 1, exact, 36 min), and **one unseeded stream from the boot through walk_7 frames
  0–110 was run on fp64 and fp32** (§3.9: 111/111 each, equal to the seeded runs frame for frame). The script,
  combat_7, lean and mixed frame results still start from the seed.
* The 9-token entries, four opcode tokens and reserved input positions (docs/FRAMES_DOOM.md) still
  need the owner's approval; making `doom_fidelity.c4img` the canonical E1M1 image is the owner's
  decision (DOOM_PORT_FIDELITY.md §1).
* The CPU title runs (`~/c4_runs/frames_doom/{fp64,fp32}`) were stopped by owner decision
  (2026-12-19); they are not results.

## 7. Rerun

```
cd c4_release
PY=~/.pyenv/versions/3.12.6/bin/python3
$PY -m c4_min.minparam_frames.frref --gate --steps 101949464 --out analysis/frames_doom_faithful/frref_gate_title_full.json
$PY -m c4_min.minparam_frames.doom_gpu title --kind fp64 --out ~/c4_runs/frames_doom_faithful/title_fp64   # and --kind fp32
$PY -m c4_min.minparam_frames.doom_gpu title-refhash
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 26 --keys script --out analysis/frames_doom_faithful/reference_script26.json \
    --ckpt-dir ~/c4_runs/frames_doom_faithful/refck --ckpt-frames 0,7
$PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp64 --ckpt ~/c4_runs/frames_doom_faithful/refck/frame00_read.pkl \
    --out ~/c4_runs/frames_doom_faithful/e1m1_fp64 --frames 25
# fp32 (§3.5): the same with --kind fp32; lean:
$PY -m c4_min.minparam_frames.e1m1_faithful gpu --kind fp32 --ckpt ~/c4_runs/frames_doom_faithful/refck_oml_compact/frame00_read.pkl \
    --img ~/c4_runs/frames_doom_faithful/lean/fid_out_mem_loop.c4img --expect "" --planar --compact --frames 10 --out DIR
# lean: fidelity source, then the variants (no fix0)
python3 analysis/doom_fidelity/fidelity_patches.py <port source> /tmp/fdf_doom_fidelity.c
$PY analysis/frames_e1m1/lean/build_lean.py --patches out,mem,loop --src /tmp/fdf_doom_fidelity.c --out L.c4img
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 26 --img L.c4img --expect "" --planar --compact --out X.json
$PY -m c4_min.minparam_frames.e1m1_faithful ref --frames 1100 --keys walk_7 --want refvm_faithful_walk_7.json --no-stop \
    --img L.c4img --expect "" --planar --compact --out Y.json      # refvm: analysis/doom_fidelity/tools/run_port.sh
```
