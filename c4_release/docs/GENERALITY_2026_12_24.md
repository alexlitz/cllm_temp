# The frame pipeline on programs other than the Doom images (wave 15, 2026-12-24)

*[draft — AI-written, pending review]*

Branch `wave15-generality` (off `minflop-canonical` `f4be85375`). Question put by the owner: "that we can run
any similar programs with a similar level of performance". This wave measures, by running them, how the
through-the-network pipeline of `FRAMES_DOOM_FAITHFUL.md` §3.23–§3.31 behaves on programs other than the Doom
images it was tuned on, and what decides its speed. Programs, tools, result files: `analysis/doom_generality/`
(`NOTES.md` is the working log). The first measurements (§3–§5) used the stock drivers unchanged; the two defects
they exposed were then fixed in shared code and gated (§6b): `fast_segments.py`'s frame verdict (`collect_frames`)
and `gpu_frames13.py`'s safe retry of a token chunk. No kernel, no build, no recorded token or stream hash changed
(the generated fp32 kernel source is byte-identical, gate `w15ga-srcid-fp32`). Canonical `3821c7064` is merged.
Every run uses the fp32 Doom build `8b5d4fe1` and evaluator v14 unless a row says otherwise.

**Conditions.** Only the rows marked *quiet* were taken with the machine to itself. Everything measured after 20:20
— the two-GPU runs and every long run of §5b — was taken on a shared machine (other agents' Doom soaks and gates
on the same bench lock, another session's video and Go jobs; host load 10–65): those rates are what the box gave
at that moment, not what the pipeline does. The quiet-window batteries are in `analysis/doom_generality/quiet/`
(§8); until they are run, the one-GPU table of §3 (load 1–8) is the speed evidence and §5b is the exactness and
stability evidence.

## 0. Short answer

| program | image | VM steps / frame | requests / frame | verified fps, one GPU | ns per VM step | exact |
|---|---|---|---|---|---|---|
| Doom `e8d9b910`, walk_7 1–110 | 397,250 instr, word-hex | 3.57M | 17 | **21.58** | 12.84 | 110/110 == refvm, stream `f24ee2ee…` |
| Doom faithful `b0737433`, walk_7 1–110 | 580,533 instr | 14.28M | 1 | **5.41** | 12.83 | 110/110 == refvm, stream `e0ef359a…` |
| Doom OLD `34e412e3`, scripted 1–25 (first v14 run of this image) | 574,721 instr, 128,000 putchar per frame | 18.33M | 1.2 | **4.05** | 12.92 | 25/25 == `doom_interactive_level32_ref.json` |
| **brick** (new: Breakout-like game, keyboard input) | 113,601 instr (112K = the frame print) | 0.650M | 17 | **107.6** | 14.31 | 100/100 tokens == the network's prediction; 99/99 frames with a reference hash == the frame reference; == native gcc -m32 |
| **mzoom** (new: Mandelbrot zoom, 3 MUL + 2 DIV per iteration per cell) | 112,724 instr | 16.2–38.2M (30.2M mean over frames 1–16) | 1.1 | **2.22** (8.4M-row chunks; **fails at 16.8M-row chunks**, §6) | 14.9 | 16/16 == reference hashes; == native gcc -m32 |
| **chip8** (new: CHIP-8 interpreter + a 168-byte ROM) | 114,368 instr | 1.20M | 17 | **61.9** | 13.48 | 40/40 frames == reference hashes; == native gcc -m32 |
| Mandelbrot 60×30 (`old/mandelbrot_c4.c`, unmodified; tool mode, boot → HALT) | 696 instr | 2.88M steps in all, 1,985 printf requests | — | not frame-shaped: **100,729,686 tokens in 5.7 s of run (17.8M tok/s)**; start-up 22 s | 19.7 over the run (12.85 for the records chunks) | exact to HALT, stream `d2d0d73c…`; the frame VM's stdout == native gcc -m32 (`7d2cdcf0…`) |

* Every program runs through the stock pipeline with Doom's I/O conventions and is exact: every drafted token equals
  the network's own argmax (the device comparison in the kernels), the frames the host decodes from the network's
  tokens equal the frame reference's hashes, and the reference equals the same source built natively (gcc -m32).
* **The cost per VM step is flat: 12.8–12.9 ns on one GPU for every image with heavy frames** (3.6M to 18.3M steps
  per frame), although the opcode mixes differ (mean step-row cells 223–243 of the evaluator's per-class costs);
  the three new programs follow the same rule within 2% (brick 107.6, chip8 61.9, mzoom 2.22 fps).
  What decides the frame rate is the number of VM steps per frame; the per-frame fixed cost (~1 ms at 17
  requests per frame) shows only on light frames (brick: 14.3 ns/step).
* To run a new program one compiles it to a C4IMG32 image with the c4 compiler, prints one 128,000-character
  hex line per frame through printf requests and reads its input with `read(0, …)`; no harness change is needed
  (§2.3). The first run of a new program pays a one-time cost: the drafter's mirror build (169–223 s of gcc for
  these 113K-instruction images).
* One failure found (§6): with the pipeline's default 16.8M-row chunks, mzoom's first chunk fails a run-time
  premise in the kernels and its safe retry (dense, not piecewise for this path) ran out of GPU memory. **Fixed
  and gated** (§6 item 6, §6b): the retry is piecewise; mzoom runs at the default chunk, 500 frames exact.
* **Long runs (§5b): brick 12,000, chip8 12,000, mzoom 500 frames on two GPUs and on one, every frame equal to
  the frame reference and the reference's whole stdout equal to the native build's** (hash chain over every
  line). Doom `e8d9b910` cannot run 5,000 frames in one stream: its reserved input rows end the stream after frame
  2,612 (§6 item 8); its long run is 2,600 frames.
* The brick rows of this table are of the FIRST brick image (`2261f6ae`), whose digit font was 4 characters short
  (§6 item 7: native-equal only up to frame 487). The corrected image `632c291e` (same instruction count, same
  steps per frame within 0.1 %) is the one in the long runs; on one GPU, 100 frames: 103.1 fps at load 10.
* **Other builds (§7b):** the same three programs on the fp64 and mixed Doom-variant builds through the fast
  pipeline, and on the signed + neural-I/O + unbounded fp32 build `cdd71098` through the reference evaluator
  (there is no fast pipeline for that build): see the table there.

## 1. Inventory

| program / image | what it is | where | I/O shape |
|---|---|---|---|
| `34e412e3` | the old looping E1M1 image (c4vm32 ABI, 574,721 instr; full translation 894,438 frame instructions) | `analysis/browser_webgpu/web/doom_interactive_level32.c4img`; frames `…_ref.json` (c4vm32's) | 128,000 putchar per frame (plain hex), fd-0 read per tic; 19.1M steps per frame scripted |
| `b0737433` | the faithful E1M1 image (580,533 instr; == native linuxdoom on the fidelity script) | `analysis/doom_fidelity/doom_fidelity.c4img` | one printf line per frame (plain hex, full translation) or planar / compact variants; fd-0 read |
| `17efb14b` | lean faithful image (out + mem + loop) | `~/c4_runs/steps_opt/lean.c4img` | planar line; not run this wave |
| `dd7124e4` | lean + hot-loop rewrites + c4opt (round 1) | `~/c4_runs/steps_opt/lean_hot2_o2.c4img` | not run this wave |
| `e8d9b910`, `ff751b71` | fewer-steps images, rounds 2 and 3 (word-hex frame line) | `~/c4_runs/steps_opt/r2_e_o2.c4img`, `r3_o3.c4img` | 16 printf requests of 1,000 `%08x` words + putchar + fd-0 read; 3.61M / 3.24M steps per walk_7 frame |
| `old/mandelbrot_c4.c` | fixed-point 10.10 Mandelbrot 60×30, printf output | repo root `old/` | ran on the neural-I/O builds through the reference evaluator (2.57–2.83M tok/s, `BLOG_EVIDENCE_2026_12_23.md`); this wave: as a tool-mode C4IMG32 image (696 instr, 1,985 printf requests, 2,877,991 steps, HALT) |
| `old/eliza_simple.c` | keyword Eliza, getchar input | repo root `old/` | ran on the neural-I/O builds (3.6M tokens); not run this wave (its getchar requests get EOF from the Doom host rule, §7) |
| `brick`, `mzoom`, `chip8` | new, written for this wave in the c4 subset | `analysis/doom_generality/src/` | Doom's conventions: 16 printf requests + putchar + fd-0 read per frame |

Network builds: every run of this wave is on the fp32 **Doom variant** `8b5d4fe1`
(`doom_run.build_net`: `io="tool", signed_divmod=True, unbounded=True, fetch24=True, ext_io=True`), the only build
the v11–v14 kernels and their static proofs (`check_v11`, `check_front11`, `check_in14`, gates `w13ns14-*`) cover
(fp64 `cc937c27` and mixed `1b63ba67` since round 13; the neural-I/O + signed builds `cdd71098` / `b0b4387d` that
Mandelbrot and Eliza ran on have no kernels and no proofs — §7).

Scratch of the pipeline (per image): the reference checkpoints `frameKK_read.pkl` (`e1m1_faithful ref --ckpt-dir`),
the prefix cache of the program (CPU prefill, `--prefix-cache`, made if missing: 142 MB for `e8d9b910`, 272 MB
for the faithful image, 285 MB for the old image, 36 MB for brick), the drafter's mirror (`gen_fastpass`, cached
by program hash under `~/.cache/c4_frref/fastpass_*.so`), the seed (computed inside a run from the checkpoint).

## 2. What the pipeline assumes about a program

### 2.1 Generic parts (no Doom logic)
`frref.c` / `FastRef` (the frame ISA: 4-byte slots, signed DIV/MOD, shift counts < 32, a guard against touching
[min(0xC00000, cursor), 0xE00000) outside the result stubs), `fastdraft.c` + `gen_fastpass.py` (the mirror is
generated per program), `doom_gpu.Verifier`, `fast_verify4.PipelinedVerifier3` (loop v4, records mode),
`fast_segments.py` (two GPUs: segments at frame boundaries, seam checks), `doom_frames.prepare / translate /
stubs / prompt_layout` (any c4vm32-ABI `(op, imm)` program with data and an argc table).

### 2.2 Doom-specific parts
1. **The host tool**, hard-wired in `e1m1_faithful.gpu`, `gpu-serve` and the drafter's child processes
   (`EF.make_tool(keys, planar, EF.E.read_wad())`; `tool_args = (keys, planar)`): `E1M1Tool` holds `doom1.wad`
   (sha-checked) as the only file, applies the fd-0 rule "batch 0 pending at start; each complete frame line owes
   the next batch; the next read takes pending + owed; a missing batch is `ff 00`", and detects a frame by a stdout
   line of ≥ 100,000 characters with a hex prefix — decoded as exactly 64,000 bytes (plain hex, planar, or
   `%08x` words with `--wordhex`) and hashed.
2. **Frames must be detected at a request**: the loop asserts that no frame is detected outside a request.
3. **The build and its kernels** (above) and the per-image scratch.
4. **Sizes tuned on Doom**: 16.8M-row chunks (480,000 steps), `max_cross = 64` crossed requests per chunk, a prefix
   cache per program, `GAP_ROWS_FP32 = 2^21 − 1` reserved input rows, the cursor word at `0xBFFFFC`.

### 2.3 How to run a new program (the exact commands)
The program must: be written in the c4 subset of `src/compiler.py` (int / char / pointers, while / if / else,
enums, `++`/`--`, `?:`; no arrays, no `for`, no `switch`, no compound assignment, no initialisers, no `unsigned`;
`int *` strides 8 bytes, so buffers are `char *` and words are read with `*(int *)(p + k)`); print one frame per
iteration as ONE line of 128,000 hex characters through printf requests (`printf(FMT, *(int *)(fb + 0), …)` with
`FMT` = 1,000 × `%08x`, 16 calls: `tools/gen_print.py` writes the block); end the line with `putchar(10)`; then call
`read(0, keys, 16)` (the frame-detecting request); touch no file; never read memory at ≥ 0xBFFFFC.

```
cd c4_release; PY=~/.pyenv/versions/3.12.6/bin/python3; G=analysis/doom_generality; S=/dev/shm/w15g
$PY $G/tools/build_image.py --src $G/src/brick.c --out $G/images/brick.c4img --json $G/images/brick.c4img.json
$PY $G/tools/make_keys.py brick --frames 400 --out $G/keys/brick_bot_400.bin        # key batches, Doom's key-file format
# reference (native FastRef + the Doom host rule): per-frame steps / hashes, stdout, checkpoints; then the native check
$PY $G/tools/vm_ref.py --img $G/images/brick.c4img --keys $G/keys/brick_bot_400.bin --frames 101 --compact --wordhex \
    --out $S/brick_ref101.json --stdout $S/brick_ref.txt --ckpt-dir $S/refck_brick --ckpt-frames 0,50
bash $G/tools/native/build.sh brick; (cd $G && KEYS=keys/brick_bot_400.bin NREAD=100 tools/native/brick > $S/native.txt)
$PY $G/tools/profile_ops.py --img $G/images/brick.c4img --keys $G/keys/brick_bot_400.bin --frames 100 --compact --wordhex \
    --out $G/results/brick/brick_profile100.json                                 # the opcode-class mix
# through the network, one GPU (seeded at frame 0; args file: one shell-quoted argument per line)
printf -- '--compact\n--wordhex\n--keys\n%s\n--want\n%s\n' $G/keys/brick_bot_400.bin $S/brick_ref101.json > $S/args_brick.txt
TAG=a bash $G/tools/run_one.sh brick100_fp32_a $S/refck_brick $S/prefix_brick_fp32.pkl fp32 cuda:1 100 0 $G/images/brick.c4img $S/args_brick.txt
# two GPUs: segments 0,50,100 on two persistent workers (checkpoints at frames 0 and 50)
TAG=a bash $G/tools/run_two.sh brick2_100 $S/refck_brick $S/prefix_brick_fp32.pkl $G/images/brick.c4img $S/args_brick.txt 0,50,100
bash $G/tools/collect.sh brick brick100_fp32_a brick2_100                                # results into $G/results/brick/
```
`run_one.sh` is `analysis/doom_netspeed/r13/runs13q.sh`'s `one` (core placement 0–7 / 16–23 / 48–55, the
environment of rounds 11–14, the bench lock); `run_two.sh` is its `two`. A program that halts instead of
looping on frames (Mandelbrot) runs with `boot` in place of the checkpoint frame: `run_one.sh NAME REFCK PREFIX
fp32 cuda:1 1000000 boot IMG ARGS`.

A first run of a new image in a fresh process pays, once: the prefix prefill on the CPU (9.8 s for a 1.0M-row
prompt), **the drafter's mirror build (169 s for brick, 223 s for mzoom: 113K instructions of which 112K are the
print calls; gcc -O2 on 29 chunks)**, the seed (0.8 s). The mirror is cached by program hash; a changed source
builds a new one. (Build it before taking the bench lock: an unlocked first run, then the measured run.)

## 3. Measurements (one RTX A5000, cuda:1, fp32 `8b5d4fe1`, v14, seeded at the frame-0 reference checkpoint)

Machine state per run is in `results/*/<run>.state` (nvidia-smi and load before and after). "decode" = frames
after the first / the time between the first and the last frame (`verified_fps_frames_after_first`), as §3.26.

| run | frames | steps (frames 1–N) | steps / frame | requests | chunks | decode s | **fps** | ns / step | peak GPU |
|---|---|---|---|---|---|---|---|---|---|
| `e8d9b910` walk_7 1–110 (quiet: load 1–2, 50 GiB available) | 110/110 | 393,212,478 | 3.575M | 1,870 | 828 | 5.05 | **21.58** | 12.84 | 1.84 GiB |
| faithful `b0737433` walk_7 1–110 (quiet) | 110/110 | 1,570,836,006 | 14.28M | 110 | 3,306 | 20.15 | **5.41** | 12.83 | 2.0 GiB |
| old `34e412e3` scripted 1–25 (quiet) | 25/25 | 458,193,441 | 18.33M | 29 | 996 | 5.92 | **4.05** | 12.92 | 2.0 GiB |
| brick 1–100, 16.8M-row chunks (quiet) | 100/100 | 64,304,075 | 0.644M | 1,700 | 136 | 0.92 | **107.6** | 14.31 | 1.78 GiB |
| brick 1–100, 8.4M-row chunks (loaded: load 11–18, 38 GiB available) | 100/100 | 64,304,075 | 0.644M | 1,700 | 271 | 1.09 | 90.8 | 16.95 | 0.91 GiB |
| mzoom 1–16, 8.4M-row chunks (loaded: load 18 at the start) | 16/16 | 453,605,774 | 30.24M | 272 | 2,015 | 6.76 | **2.22** | 14.9 | 0.91 GiB |
| chip8 1–40, 16.8M-row chunks (shared: load 8, another agent's 302 MiB process on a GPU) | 40/40 | 46,733,233 | 1.198M | 680 | 100 | 0.63 | **61.9** | 13.48 | 1.77 GiB |
| Mandelbrot, tool-mode image, boot → HALT (shared: load 11) | HALT | 2,877,991 in all | — | 1,985 | 31 | 5.67 (whole run after start-up) | 17.8M tok/s | 19.7 (5.67 s / 2.88M steps; the first, token-mode chunk takes 1.43 s) | 0.84 GiB |

Tokens per second through the network (decode): e8d9b910 2.32G tok/s (segment rate incl. start-up 2.32G),
faithful 2.55G, old 2.17G, brick 2.27G tok/s over the whole run (`seg_tok_s`: 2.27G). The reference evaluator
(`GpuFrameRunner2`, teacher-forced chunks of 350,000 rows) ran Mandelbrot at 2.57M tok/s on `cdd71098`
(`BLOG_EVIDENCE_2026_12_23.md`): the fast pipeline is ~800× that per token on the Doom build (two different
builds; the comparison is of the two evaluators' throughputs, *derived* from the two measured rates).

**Opcode-class mix and the cost per step.** The evaluator's M kernel computes, per step row, only the cells of the
step's opcode class (fp32 `8b5d4fe1`, `results13/gates/v11static_fp32.json`: IMM 198, LEA 203, LC 207, PSH 214,
SI 220, ADDSUB 225, MUL 229, CMP 238, LI 251, CTRL_O 264, LEV 301, BIT 646, DIVMOD 582, GENERIC 1,313) and, per
step, the 34 byte rows' 136 + 64 cells regardless; P 9 + 4–30 per row; T 3.

| program | PSH | LI | LEA | IMM | ADDSUB | BIT | SI | CTRL_O | CMP | MUL | DIVMOD | mean step-row cells | ns / step (16.8M chunks) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `e8d9b910` walk_7 1–6 | 24.0% | 18.3% | 14.3% | 14.3% | 10.2% | 5.1% | 3.6% | 4.6% | 2.0% | 0.9% | 0.04% | 243 | 12.84 |
| faithful walk_7 1–3 | 32.0% | 10.7% | 11.6% | 8.9% | 5.6% | 3.6% | 3.4% | 20.2% | 1.2% | 0.7% | 0.006% | 242 | 12.83 |
| brick 1–100 | 22.1% | 19.9% | 15.3% | 16.6% | 9.5% | 0.1% | 6.4% | 6.6% | 3.3% | 0.2% | 0.001% | 223 | 14.31 |
| mzoom 1–9 | 22.4% | 21.0% | 21.8% | 9.2% | 5.6% | 0% | 6.3% | 3.6% | 2.1% | 5.1% | 2.9% | 233 | (14.9 at 8.4M chunks) |
| chip8 1–40 | 22.2% | 16.2% | 14.0% | 18.5% | 6.6% | 4.4% | 5.4% | 7.5% | 4.1% | 0.06% | 0.001% | 240 | 13.48 |
| Mandelbrot (tool mode, whole run) | 22.2% | 21.0% | 23.3% | 7.7% | 5.1% | 0% | 6.5% | 3.9% | 2.2% | 5.0% | 3.0% | 233 | |

(mixes from `results/*/…_profile.json`: the executed opcode of every step, read off the reference's frame
tokens.) The mean step-row cell count spans 223–243 across these programs, and the heavy-frame images with the
MOST cells per step (the Doom images) have the LOWEST cost per step. So the class mix, as it varies between real
programs written for this compiler, is not what decides the cost: all of them are two-thirds PSH / LEA / LI /
IMM, the four cheapest classes (198–251 cells), and the byte rows are the same for every step. The step-row part
of the M kernel is a minority of the per-step cost (M is 7.1 ns of the 12.85 ns, §3.26; its step rows 243 of
their 34 + 243 cells).

**Per-frame cost.** frame time = 12.85 ns × steps + a fixed part that only shows on light frames: brick at
643,040 steps per frame takes 9.29 ms, i.e. 0.95 ms more than 12.85 ns × steps; its 17 requests (16 printf + the
read) and 1.36 chunks per frame are the candidates; the heavy images (1 or 17 requests per frame) show no fixed
part within their ±0.1 ns/step noise (≤ 0.5–3 ms per frame would be visible: faithful at 1 request per frame
12.83 against e8d9b910 at 17: 12.84).

**Chunk size.** brick at 8.4M-row chunks: 16.95 ns/step against 14.31 at 16.8M (271 chunks against 136), but that
run was taken on a loaded machine (load 11–18); mzoom at 8.4M chunks 14.9. The chunk size costs roughly
2 ns/step when halved (*one loaded measurement each; re-measure on a quiet machine before quoting*).

## 4. The rule

For a new program run with Doom's I/O conventions through this pipeline on one RTX A5000 (fp32 `8b5d4fe1`, v14,
16.8M-row chunks, quiet machine), from its steps per frame S and requests per frame R:

  frame time ≈ 12.85 ns × S + 0.056 ms × R        fps ≈ 1000 / (that, in ms)

Measured points against the rule (one GPU): e8d9b910 walk_7 21.2 predicted / 21.58 measured (−1.8%); faithful
5.44 / 5.41 (+0.6%); old image 4.13 / 4.05 (+2.0%); brick 107.6 / 107.6 (the fit's point). So **within ±2% on
these four** (three of them not used in the fit); the constants were fitted on e8d9b910 (per step) and brick
(per request), so the error on programs with a different requests-per-frame ratio is not established: a program
with many small frames (hundreds of requests per frame) would pay more than 0.056 ms × R if its chunks also
multiply. Two GPUs (segments of equal weight on two persistent workers, decode span): ×1.8–1.9 for heavy frames (Doom,
§3.28), ×1.2–1.4 measured here on a shared machine (§5) — expect about ×1.3 for
programs of a few hundred thousand to a few million steps per frame until re-measured on a quiet machine.

**Re-check on the runs of the evening (`tools/rule_check.py`, `results/long/rule_check_loaded.json`).** The rule
is a quiet-machine rule and the only run of the evening near those conditions agrees with it: corrected brick
1–100 at load 10: 9.29 ms predicted, 9.70 measured (−4.2 %). Every long one-GPU run was taken at load 38–73 and
is slower than the rule by a factor that follows the load, not the program: brick 12,000 frames 14.0 ms against
8.2 (×1.70, 24.7 ns/step), Doom `e8d9b910` 2,600 frames 64.3 against 35.5 (×1.81, 23.9 ns/step), mzoom 500 frames
670 against 390 (×1.72, 22.1 ns/step), chip8 12,000 frames 38.3 against 16.4 (×2.34, 32.0 ns/step, the highest
load). So tonight's data neither confirm nor refute the rule beyond the one point; what they add is that a loaded
host costs 1.7–2.3× on one GPU for every program alike (the cost per VM step stays flat across programs at a
given load: 22–25 ns for three programs with 0.6M, 3.6M and 30M steps per frame). Battery B of the quiet window
re-checks the rule on 12,000-frame runs.

Where the speed is Doom's shape rather than general: the per-step constant (the kernels' cost on this class mix:
a stream that were mostly BIT (646 cells) or DIVMOD (582) steps would cost more per step — not measured; none of
these programs has more than 5% of either), the 16.8M-row chunk (a program whose frames are cut by large tool
answers — WAD reads above `max_merge` — gets more chunks), the prefix cache (a 550,000-instruction program costs
150–250 s of CPU prefill once; a small program 10 s), the reserved input rows (2^21 − 1: Doom's WAD loads consume
1.9M of them by frame 25; the new programs consume 17 per frame), and the frame rule of the tool.

## 5. Two GPUs

`tools/run_two.sh` (= `runs13q.sh`'s `two`: two persistent served workers, segments at frame boundaries with
seam checks). *[one measurement so far, taken on a shared machine: another agent's process was computing on cuda:0
(97 % utilisation, 2.6 GiB) during the run; load 9–16]*

| run | segments | exact | seam | decode span | **fps, two GPUs (decode span)** | with warm-worker start-up | one GPU |
|---|---|---|---|---|---|---|---|
| brick, bounds 0,50,100 (`results/brick/brick2_100*.json`) | 50 + 50 frames, 0.70 s each | both; frames 1–100 == reference | equal (step 33,184,717) | 0.712 s | **141.9** (144.3 by the rounded field) | 40.3 (2.51 s span) | 107.6 |
| chip8, bounds 0,20,40 (`results/chip8/chip8_2_40*.json`; cuda:0 shared) | 20 + 20 frames, 0.4 / 0.5 s | both; frames 1–40 == reference; accepted | equal (step 26,692,980) | 0.525 s | **76.2** | 19.0 (2.11 s span) | 61.9 |
| mzoom, bounds 0,8,16, 8.4M-row chunks (`results/mzoom/mzoom2_16_c8m*.json`; cuda:0 shared) | 8 + 9 frames, 5.2 / 4.3 s | both; frames 1–16 == reference; accepted | equal (step 257,839,838) | 5.25 s | **3.05** | 2.23 (7.18 s span) | 2.22 |

So on these programs two GPUs gave 1.32× (brick), 1.23× (chip8) and 1.37× (mzoom) one GPU's rate, not the
1.8–1.9× of the heavy Doom images: each segment is short (0.4–5 s), the two workers' host threads (record
decode, hash) slow each other (§3.31); in the brick and chip8 runs another agent's job was computing on cuda:0
(97 % utilisation), and the mzoom run started with the host at load 16–18 — these are lower bounds; a clean
re-measurement is owed. With warm-worker start-up counted,
a 40-frame run of chip8 is faster on ONE GPU (61.9) than on two (19.0): the per-segment start-up (~0.3 s
of seed before the first frame, plus the drafter's start) is a large part of a 0.5 s segment.

**Finding (harness, light frames): `fast_segments` did not accept the run** (`accepted: false`, exit 1) although
every segment is exact and the seam is equal: in the LAST segment the second-to-last frame (99) is reported twice
— once by the deferred-request path of the host thread (`deferred: true`) and once more by the drained path of the
final chunk (`fast_verify4.run`: `nf = len(frames)` is taken before `resolve_all(); drain()`, and the drained
lazy chunks' deferred READ had already appended that frame), so the frame list has a duplicate and
`ks == range(...)` fails. The Doom images never meet it because one of their frames spans 7–30 chunks (the
previous frame's READ is never still queued when the last chunk arrives); a frame of brick's size spans 1.36
chunks. The one-GPU driver does not make this check.
   **Fixed (`780c31ee1`, `c4_min/minparam_frames/fast_segments.py` only):** `collect_frames` keys the frames of all
   segments by index; a second report with the SAME hash counts once, two hashes for one index, a wrong hash
   (`equal` false in any report) or a missing index fail the verdict (`tests/test_fast_segments_collect.py`, 5 cases).
   On the pipeline: brick two GPUs 0,50,100 now `accepted: true` (100/100 frames, 1 duplicate report counted once,
   `results/brick/brick2_100_b*.json`); negative control — the same run with a wrong wanted hash for frame 99 —
   `accepted: false`, exit 1 (`results/brick/brick2_100_bad99*.json`); chip8 and mzoom runs accepted as before.

## 5b. Long runs (the owner's directive of 2026-12-24: ≥ 5,000 frames per realtime program, two GPUs first)

Inputs are recorded key files (brick: the Python mirror of the game steering the paddle, `keys/brick_bot_12500.bin`,
0 misses over 12,500 frames; chip8: keys 6 / 4 alternating every 8 frames, key 5 tapped every 50 frames; mzoom: no
keys; Doom `e8d9b910`: the walk_7 trace's 1,100 frames, then idle batches). The frame reference and the checkpoints
at the segment boundaries come from `tools/vm_ref.py` (Doom: `e1m1_faithful ref`); **the native build (gcc -m32)
runs the same keys and its stdout is compared over the whole run** by the host rule's hash chain over every line
(`tools/chain_compare.py --native -`, streamed): brick 12,001 lines equal (`06b40534…`), chip8 12,001 equal
(`c00065c1…`), mzoom 501 equal (`8792d1e9…`); Doom's reference is refvm's. A run is listed as exact only if every
token equals the network's prediction (one contradiction fails the run), every frame index is present, and every
frame equals the reference's hash.
Two GPUs: two fresh persistent served workers per run (`tools/run_two.sh`), segments of 2,000 frames (brick, chip8),
250 (mzoom), 1,300 (Doom), seam checks at every boundary. One GPU: one stream seeded at the frame-0 checkpoint
(`tools/run_one.sh`, cuda:1). Per-frame times are `time.perf_counter()` at every verified-frame report
(`tools/timed_run.py`: the loop's frame callback wrapped; no harness change), evaluated by `tools/frame_stats.py`;
`tools/long_summary.py` prints the lines below. Machine state per run: the `.state` files
(`results/long/`).

**All runs of this table were taken on a SHARED, LOADED machine** (host load in the last column: the 1-minute average at the start → at the end of the run; other agents' Doom runs and gates between and around them; another session's video and Go
jobs). They establish exactness over thousands of frames and show how the rate holds over a run under that load.
They are NOT the pipeline's speed: the same chip8 stream ran at 61.9 fps on one GPU at load 8 (§3) and at 26.1
here at load 45–65.

| run | frames | exact, == reference, == native | wall (decode span) | fps whole run / excl. first second | fps per 30-s window: first … last (worst) | frame time p50 / p95 / p99 / max (ms) | 1 % low (fps) | gaps > 100 / 250 / 1000 ms | host load |
|---|---|---|---|---|---|---|---|---|---|
| **brick, two GPUs**, 6 × 2,000 | 12,000 | accepted; 12,000/12,000; 5 seams equal; native chain equal | 85.9 s | **140.6 / 140.9** (139.7 by decode span) | 132.6, 142.0 (132.6) | 12.9 / 22.1 / 26.7 / 41.8 | 33.0 | 0 / 0 / 0 | 10 → 30 |
| **chip8, two GPUs**, 6 × 2,000 | 12,000 | accepted; 12,000/12,000; 5 seams equal; native chain equal | 236.9 s | **50.8 / 50.8** | 60.4, 64.3, 59.0, 56.6, 46.1, 36.0, 33.2 (33.2) | 24.3 / 70.9 / 88.5 / 122.7 | 9.8 | 33 / 0 / 0 | 12 → 26 |
| **mzoom, two GPUs**, 2 × 250 (8.4M-row chunks) | 500 | accepted; 500/500; seam equal; native chain equal | 351.4 s | **1.44 / 1.44** | 1.17 … 1.43 (1.13; best 1.80) | 1,391 / 2,241 / 3,156 / 6,368 | 0.21 | (frames are > 250 ms) | 30 → 44 |
| **Doom `e8d9b910`, two GPUs**, 2 × 1,300 (walk_7 1–1,100, then idle) | 2,600 | accepted; 2,600/2,600 == refvm's reference; seam equal | 177.0 s | **15.0 / 15.0** (14.7 by decode span) | 12.4, 12.0, 13.8, 17.5, 20.0 (12.0) | 103.5 / 252.4 / 338.7 / 680.4 | 2.5 | 1,361 / 139 / 0 | 45 → 78 |
| **brick, one GPU** | 12,000 | exact; 12,000/12,000; native chain equal; stream `20a36f52…` | 168.1 s | **71.4 / 71.4** (24.7 ns/step) | 68.7, 81.5, 64.9, 64.0, 72.0 (64.0) | 13.0 / 22.4 / 30.6 / 71.8 | 25.7 | 0 / 0 / 0 | 73 → 39 (7 GiB of memory available at the start) |
| **chip8, one GPU** | 12,000 | exact; 12,000/12,000; native chain equal; stream `d59fed8e…` | 460.1 s | **26.1 / 26.1** (31.96 ns/step) | 28.9, 19.5, 20.0, 17.1, 26.7, 23.3, 27.2, 27.0, 26.8, 27.1, 28.1, 27.1, 29.8, 30.4, 31.8 (17.1) | 34.7 / 63.1 / 109.0 / 566.2 | 6.0 | 151 / 16 / 0 | 46 at the start (5-min 58) |
| **mzoom, one GPU** (the default 16.8M-row chunk: the fixed path) | 500 | exact; 500/500; native chain equal; stream `aaec0288…` | 334.2 s | **1.50 / 1.49** (22.1 ns/step) | 1.57 … 1.73 (1.27) | 694 / 1,028 / 1,279 / 1,545 | 0.70 | (frames are > 250 ms) | 44 → 45 |
| **Doom `e8d9b910`, one GPU** | 2,600 | exact; 2,600/2,600 == refvm's reference; stream `28553125…` | 167.2 s | **15.6 / 15.6** (23.9 ns/step) | 15.0, 15.2, 15.9, 14.8, 16.4 (14.8) | 58.9 / 107.1 / 144.7 / 560.2 | 5.7 | 175 / 1 / 0 | 39 → 38 |

Read with the load column: (1) no run slows with the frame index — brick's last window is its best and chip8's
one-GPU windows end at their highest (31.8 fps) after a low of 17.1 in the fourth; the windows move with what
else was running;
(2) under load the two-GPU runs of light frames are host-bound: in brick's run each worker ran at ~25 ns per VM
step against 14.3 alone, so two workers gave 1.3× one (139.7 against 107.6 quiet), and chip8's cuda:1 worker ran at
25.5 fps against 43.7 on cuda:0 (its first segment took 123 s against 44–64 s for the other five); (3) the long
gaps are host stalls (chip8 one GPU: 16 gaps over 250 ms at load 46–58; none over 1 s), not rollbacks — every run
has 0 contradicted tokens.

Failed attempts that belong here: the first brick image's 12,000-frame run (119.75 fps, all frames == the frame
reference) is not a native-equal run after frame 487 (§6 item 7) and is replaced by the row above; Doom at 5,500
and 2,700 frames stopped at the input-row bound (§6 item 8; the 2,700-frame run verified 2,612 frames, all equal);
the first one-GPU brick run lost its timing file to a full disk at its last step (§6 item 10) and was repeated.

## 6. Failures and findings on non-Doom programs

1. **mzoom: CUDA out of memory on the pipeline's default chunk size.** With `--chunk 16800000` the run dies in its
   first chunk: `torch.OutOfMemoryError` in the dense path (`gpu_frames4.py:273`, `torch.nonzero(fl != 0)`: 22.6 GiB
   in use, +562 MiB asked). The diagnostic wrapper `tools/diag_feed.py` (logs every feed; no harness change) shows
   the sequence (`results/mzoom/mzoom_diag_error.txt`): the seed chunks pass, then `feed_chunk rows=16800000 …
   _feed -> DENSE path (safe)`: the run's first chunk is a token-mode chunk (no previous record:
   `fast_verify4.run`'s `prc11[0] is None`), its kernels fail a run-time premise, and the safe retry evaluates the
   whole 16.8M-row chunk densely, which does not fit (the piecewise retry of round 11, `gpu_frames13.py`, covers
   records chunks only). With `--chunk 8400000` the first chunk (240,000 steps) passes its premises and the whole
   run is exact (16/16 frames, `cert_fail: 0`, no fallback). brick's first chunk passes at 16.8M rows. Which
   premise fails, and at which step of mzoom's first 480,000 steps, was not found (the kernels report one fail flag);
   the same instructions run exact for 450M steps in records chunks afterwards. `NS13_CROSSALL=0` did not avoid it.
2. **The first chunk is always token mode and its safe retry is not piecewise** — a latent limit for any program
   whose first chunk fails a premise (Doom's images have not met it in ~40 recorded runs).
3. **A new program's first run builds its mirror**: 169–223 s of gcc (4 jobs) for a 113K-instruction image, inside
   the measured process (and inside the bench lock if the run holds it). The 16 print calls are 112K of the
   instructions; the drafter then runs them on the stepper (`stepper_steps` 2.8M of 68M for brick).
4. **In the c4 subset every frame print is 16 × 1,001-argument calls**; the host formats them natively
   (`host_printf_native` 1,600 of 1,600 for brick, 0 Python fallbacks).
5. The c4 compiler's code is 3–4× the steps of the hand-written estimate (brick: 650K steps per frame: the
   clear loop alone ~24 steps per word store) — the optimizer `c4opt` (DOOM_STEPS_OPT.md) was not applied to the
   new programs; the Mandelbrot's `printf("%c")` per pixel is one tool request per character in tool mode (1,985
   requests for 2,454 characters).

6. **Fixed and gated (finding 1 and 2): the safe retry of a token chunk is piecewise** (`gpu_frames13.py`,
   `V13Runner._feed`, commits `812b76aa1` + `6b018f92e`): pieces of at most 2.1M rows, each committed before the next,
   the context of piece k the 35 stream tokens before it (what a whole chunk keeps); kill-switch
   `NS13_SAFE_PIECE_TOK=0`, negative control `NS13_CTL=piece_nocommit_tok=1`. mzoom now runs at the default chunk:
   frames 1–16 exact, stream `f867fdff…` equal to the 8.4M-row-chunk run's. Gate `tools/gate_tok_piece.sh` (§6b).
7. **A program bug found by the long native comparison (brick):** the digit font string had 46 of its 50
   characters, so the digit 9 read past the string; the bytes there differ between gcc's rodata and the VM's data
   segment, and from frame 488 (score 9) the native build's frames differed from the VM's. The network and the frame
   reference agreed throughout — the VM is deterministic and the network follows it — so no check of the pipeline
   could see it; only the native chain over the whole run did (`chain_compare.py --native -`, streamed: 12,001
   lines are 1.5 GB of text). The 100-frame native check of the first version stopped before the score reached 9.
   Corrected image `632c291e…` (same 113,601 instructions); every long run below uses it and its 12,001 native
   lines equal the reference's (`06b40534…`). chip8 (12,001 lines, `c00065c1…`) and mzoom (501 lines,
   `8792d1e9…`) were equal as written.
8. **The length of one stream is bounded by the reserved input rows** (the fp32 build's 2^21 − 1 = 2,097,151
   input-row index, `FRAMES_DOOM_FAITHFUL.md` §1): every request answer consumes rows, and consumed rows are not
   reclaimed. Doom `e8d9b910` enters frame 0 with 1,906,013 rows used (the WAD loads) and takes 70–78 per frame: **with
   walk_7 the stream ends after frame 2,612** — the attempts at 5,500 and at 2,700 frames failed with `input
   reservation exhausted` (the 2,700-frame run verified frames 1–2,612, all equal to the reference, and stopped;
   the frame reference does not enforce the bound). The new programs take 71 rows per frame from an empty
   reservation: brick and chip8 could run ~29,000 frames in one stream (about 3.5 minutes at 140 fps), mzoom
   ~500,000. A longer run needs a new stream or reclaiming consumed rows — not built.
9. **`fast_segments` crashed instead of reporting when a served job failed** (`KeyError: 't1'` in the no-result
   path that came with canonical's round-15 merge: a served job that raises sets no end time). Defaults set; the
   verdict of such a run is `accepted: false`, exit 1, with the segment marked `no_result` (before: a traceback,
   exit 1).
10. **The first version of the long-run tooling held the bench lock while a Python reference VM ran** (the
   neural-I/O runs, §7b) and wrote 2.4 GB of raw reference tokens to the root disk, which was at 100 % (3.4 TB,
   under 4 GB free): the disk ran out at 22:30, the brick one-GPU long run lost its timing file at its last step
   (`OSError: No space left on device`), and other sessions' jobs on the box may have been hit in the same minutes.
   The files were removed at once; the reference stream is now made before the GPU is taken and stored as zlib
   blocks (13× smaller). The root disk's free space is a shared hazard of this box.

## 6b. Gates of the two fixes

Both fixes are in code shared with the Doom runs, so the netspeed gate with its negative controls was re-run on a
frozen copy of commit `00ae86cab` (`tools/freeze15g.sh`, `tools/submit15g.py`, proof queue jobs `w15ga-*`; two
shards resubmitted as `w15gb-*` after one timed out waiting for the bench lock and one lost its log to the full
disk), plus one gate per fix that fails without it.

| gate | what it shows | result |
|---|---|---|
| netspeed gate, fp32 `8b5d4fe1`, v14: 4 shards on cuda:0, 4 on cuda:1, 4 on cuda:1 with every chunk re-evaluated in safe mode | every prediction == the reference token == v2's; kernel-row lanes bit-identical to v2 | **10 of 12 shards PROVEN** (`w15ga-gate-fp32-*`: all 4 on cuda:0, 3 of 4 on cuda:1, 3 of 4 safe-mode); the other two ended without a verdict for reasons outside the gate (one timed out waiting for the bench lock, one lost its log when the disk filled) and are resubmitted as `w15gb-*` — PENDING in the queue at the time of writing |
| negative controls on both GPUs (12 alterations each) | every one caught | PENDING in the queue (`w15ga-controls-fp32-cuda0/1`) |
| `src_identity` | the generated source of every fp32 kernel module byte-identical to the base commit's | **PROVEN** (`w15ga-srcid-fp32`) |
| `loop_controls14` on Doom frames 1–3 | v14's loop mechanisms and their controls, incl. the records-chunk piecewise retry | PENDING in the queue (`w15ga-loopctl14-fp32`) |
| **fix (b)**: `tools/gate_tok_piece.sh` | mzoom 1–16 at the default 16.8M-row chunk exact, 16/16 frames, stream == the 8.4M-chunk run's (`f867fdff…`); brick 1–10 with every chunk forced to safe mode exact with the unforced run's stream (8 token pieces, 5 safe retries); control `piece_nocommit_tok` (the commit between pieces dropped) caught at token 2,100,001 = the first row of the second piece; **without the change** (`NS13_SAFE_PIECE_TOK=0`) the mzoom run fails (`OutOfMemoryError`, no result) | **PROVEN** locally on cuda:1 (`results/gates/gate_tok_piece_local.json`); the queue job `w15ga-tokpiece-fp32` is PENDING |
| **fix (a)**: `tests/test_fast_segments_collect.py` (6 cases) + the pipeline pair | a frame reported twice with one hash counts once; a wrong hash, two hashes for one index, a missing index fail; the Doom shape is unchanged; **the rule it replaced rejects the duplicate report**. On the pipeline: brick two GPUs accepted (100 frames; 12,000 frames with 2 duplicate reports), and the same run with a wrong wanted hash for frame 99 rejected | **PROVEN** (`w15ga-segments-accept`) |

A third change to shared code came after the frozen commit and is NOT covered by these jobs: the no-result path of
`fast_segments.py` (§6 item 9: two `setdefault` calls where a failed served job left no times). It runs only when a
segment has no result; the 2,700-frame Doom run exercised it (reported `accepted: false`, exit 1).

## 7. Not done, and why

* **A quiet-machine measurement of anything in §5 and §5b** — the batteries are ready (§8), the window is the
  coordinator's to arrange.
* Doom beyond 2,612 frames in one stream (§6 item 8), and 5,000+ frames of mzoom (2–3 fps: 500 frames is the run).
* Eliza through the Doom pipeline: its `getchar` requests get EOF from the Doom host rule (`E1M1Tool` has no
  stdin); a variant reading with `read(0, …)` from one batch would run, but that is not the committed source.
* The per-class cost (micro programs of one opcode class), the optimizer `c4opt` on the new programs, the lean /
  round-1 Doom images, the persistent worker pair (`PERSIST=1`, now merged) for the new programs' two-GPU runs.
* Which premise mzoom's first chunk fails (the kernels report one flag); the piecewise retry makes it harmless.

## 7b. The same programs on other builds of the network

Two different things exist under "other builds", and they differ by three to four orders of magnitude in speed.

**(i) The other Doom-variant builds — the fast pipeline has kernels for them** (fp64 `cc937c27`, mixed `1b63ba67`;
evaluator v14 since round 13). `tools/other_builds.sh`: the same images, checkpoints and wanted frames, one GPU,
short runs. All on the loaded machine (host load in the last column): the rates are lower bounds by a wide margin
(the fp32 runs of the same hour were 2–4× below their quiet rates).

| program | build | frames | exact; frames == reference | stream hash | fps (this load) | ns per VM step | peak GPU memory | host load at start → end |
|---|---|---|---|---|---|---|---|---|
| brick 1–100 | fp64 `cc937c27` | 100 | exact; 100/100 | `d0169431…` == the fp32 run's | 31.6 | 48.7 | 2.88 GiB | 45 → 40 |
| chip8 1–40 | fp64 | 40 | exact; 40/40 | `aff09c87…` == fp32's | 13.4 | 62.1 | 2.87 GiB | 40 → 82 |
| mzoom 1–16 (default chunk) | fp64 | 16 | exact; 16/16 | `f867fdff…` == fp32's | 0.90 | 36.6 | 2.80 GiB | 82 → 250 |
| Doom `e8d9b910` walk_7 1–110 | fp64 | 110 | exact; 110/110 | `f24ee2ee…` == fp32's | 7.5 | 37.0 | 3.01 GiB | 250 → 261 |
| brick 1–100 | mixed `1b63ba67` | — | **not run**: the run spent 11 minutes of its bench lock in the CUDA compile of a kernel module for this build (`nvcc` / `ptxas` under load 50–280) and was stopped to let the fp32 long runs through; battery C runs it | | | | | |

So the fp64 build runs every one of the programs exactly and emits the same token stream as the fp32 build (the
stream hash covers every token). How much slower fp64 is than fp32 on these programs cannot be read from this
table: the load changed by a factor of six between its rows. On a quiet machine Doom's fp64 / fp32 ratio is in
`FRAMES_DOOM_FAITHFUL.md` §3.26–§3.28; battery C of the quiet window (§8.1) measures it for the new programs.

**(ii) The signed + neural-I/O + unbounded fp32 build `cdd71098`** (the build Mandelbrot and Eliza ran on,
`BLOG_EVIDENCE_2026_12_23.md`): there are no v11–v14 kernels and no native drafter for it; the only evaluator is
the reference one (`gpu_frames2.GpuFrameRunner2`, teacher-forced causal chunks of 350,000 rows, the draft from the
Python reference VM `io05b_oracle.Machine`). In this build printf, putchar and read are C library code in
bytecode: every output character is ~20 VM steps and leaves as a token triple of the network.
`tools/neural_io_run.py` runs the same C sources that way:

* **The images as written do not fit this build:** `ValueError: The prompt encodes only 16 instruction-index
  bits` — 114,983 instructions after linking the neural libc, of which 112K are the 16 print calls of 1,000
  arguments (the tool-mode convention). With the print section as a loop (`--loop-print`: 16,000 calls of
  `printf("%08x", word)`, the same output text) the programs are 2,934 (brick), 5,531 (chip8) and 2,057 (mzoom)
  instructions. The native comparison stays the unchanged source's gcc build, with the same key batches (each
  padded to the 16 bytes the program reads).
* **A frame costs 12.96M VM steps for brick** (0.65M in tool mode: printing 16,000 words through the bytecode
  printf is ~780 steps per word), 13.5M / 12.2M for chip8 (frames 0 / 1), 32.5M / 43.4M for mzoom (reference VM,
  two frames each; its stdout == the native build's).

| program | build | frames | exact | frame == native / == the frame reference's hash | tokens | time for the frame | GPU decode | reference VM (before the GPU is taken) | host load |
|---|---|---|---|---|---|---|---|---|---|
| brick, frame 0 (print as a loop) | `cdd71098` | 1 | every token == the network's argmax | yes / yes (`34a05980…`) | 453,536,265 (12,958,179 steps) | **265.2 s (0.0038 fps)** | 198.4 s (2.29M tok/s) | 926 s | 48–87 |
| chip8, frame 0 (print as a loop) | `cdd71098` | 1 | every token == the network's argmax | yes / yes | 472,973,200 (13,513,520 steps) | **213.2 s (0.0047 fps)** | 171.7 s (2.75M tok/s) | 1017 s | 28–34 |

So on `cdd71098` the same game is correct, token for token, and four to five orders of magnitude from realtime:
~20× more VM steps per frame (the I/O in bytecode) times a reference evaluator that is ~1,000× slower per token
than v14's kernels (2.29M tok/s here against 2.3G tok/s in §3). "A similar level of performance" holds for
programs run **on the Doom-variant builds through the fast pipeline** (i); it does not hold for the neural-I/O
builds, for which the fast pipeline (kernels, static proofs, drafter, the tool-request host rule) does not exist.
mzoom on `cdd71098` was not run (one frame is 1.1G tokens: ~8 minutes of GPU and ~40 minutes of reference VM).

## 8. Rerun

See §2.3 for a new program; the Doom baselines:
```
TAG=a bash $G/tools/run_one.sh e8d9_walk110_fp32_a /dev/shm/w14f/refck_e_walk7 /dev/shm/w14f/prefix_e_fp32.pkl fp32 cuda:1 110 0 ~/c4_runs/steps_opt/r2_e_o2.c4img $S/args_e_walk7.txt
TAG=a bash $G/tools/run_one.sh faith_walk110_fp32_a /dev/shm/w14f/refck_faith_walk7 /dev/shm/w14f/prefix_faith_fp32.pkl fp32 cuda:1 110 0 analysis/doom_fidelity/doom_fidelity.c4img $S/args_faith_walk7.txt
TAG=a bash $G/tools/run_one.sh old_script25_fp32_a $S/refck_old $S/prefix_old_fp32.pkl fp32 cuda:1 25 0 analysis/browser_webgpu/web/doom_interactive_level32.c4img $S/args_old_script.txt
```

### 8.1 The long runs and the quiet-window batteries

```
G=analysis/doom_generality
# references + checkpoints (CPU, ~10-20 min each), native chains, then the runs (each takes the bench lock itself)
python $G/tools/vm_ref.py --img $G/images/brick.c4img --keys $G/keys/brick_bot_12500.bin --frames 12001 --compact --wordhex \
    --out /dev/shm/w15g/brickB_ref12001.json --ckpt-dir /dev/shm/w15g/refck_brickB_long --ckpt-frames 0,2000,4000,6000,8000,10000,12000
python $G/tools/vm_ref.py --img $G/images/chip8.c4img --keys $G/keys/chip8_12500.bin --frames 12001 --compact --wordhex \
    --out /dev/shm/w15g/chip8_ref12001.json --ckpt-dir /dev/shm/w15g/refck_chip8_long --ckpt-frames 0,2000,4000,6000,8000,10000,12000
python $G/tools/vm_ref.py --img $G/images/mzoom.c4img --keys $G/keys/none.bin --frames 501 --compact --wordhex \
    --out /dev/shm/w15g/mzoom_ref501.json --ckpt-dir /dev/shm/w15g/refck_mzoom_long --ckpt-frames 0,250,500
python -m c4_min.minparam_frames.e1m1_faithful ref --frames 2601 --keys walk_7 --img ~/c4_runs/steps_opt/r2_e_o2.c4img --expect "" \
    --compact --wordhex --want '' --out /dev/shm/w15g/e8d9_walk2600_ref.json --ckpt-dir /dev/shm/w15g/refck_e_2600 --ckpt-frames 0,1300,2600
bash $G/tools/long_runs.sh chains warm two one stats        # loaded-machine names; TAGX=_q for a second set
bash $G/tools/other_builds.sh fp64 mixed
python $G/tools/long_summary.py
```

**Quiet window** (`analysis/doom_generality/quiet/README.md`): three command files for
`~/c4_runs/bin/frozen_battery.sh`, each about a quarter of an hour, run names with the suffix `_q`:

```
~/c4_runs/bin/frozen_battery.sh <worktree>/c4_release/analysis/doom_generality/quiet/A_two_gpus.txt   # brick 12,000, chip8 12,000, mzoom 500, Doom 2,600 on two GPUs (~12 min)
~/c4_runs/bin/frozen_battery.sh <worktree>/c4_release/analysis/doom_generality/quiet/B_one_gpu.txt    # the same four on one GPU (~15 min)
~/c4_runs/bin/frozen_battery.sh <worktree>/c4_release/analysis/doom_generality/quiet/C_builds.txt     # brick 100, chip8 40, mzoom 16, Doom 110 on fp32, fp64, mixed (~10 min)
bash <worktree>/c4_release/analysis/doom_generality/tools/collect_quiet.sh                            # the table lines + the rule check
```

The batteries need `/dev/shm/w15g` as the loaded runs left it (checkpoints, wanted-frame files, prefix caches;
0.6 GB) and the other sessions' jobs paused for the window (`EXT <pid>…` lines in the command files, with their
owners' agreement): on 2026-12-24 those jobs, not this campaign's queue, were most of the load.
