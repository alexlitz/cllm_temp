# llmvm feature matrix: canonical models (consistency pass 2026-12-21)

*\[draft — AI-written, pending review\]*

**Snapshot (2026-12-21 consistency pass, branch `wave12-consistency-pass-1221` off `minflop-canonical` `5d93f2ca8`).**
Since the previous pass (`b592f825b`, 2026-12-19 ~11:00) about twenty result branches were merged, each editing this
file piecemeal. Every cell touched by them was re-derived from its topic doc, result file and queue record
(`~/c4_runs/proof_queue/done/<id>.json` and `runner.out`; the record wins over prose). Queue and runs as of
**2026-12-21 ~20:20 local**: nothing pending or running in the queue (`pending/`, `running/` empty; last record
`w11ns13-gate-fp32-cuda1-s3of4` PROVEN 19:46), no llmvm process in `pgrep`. The speed rows moved out of the main table
into **§3.1**, which keeps three different things apart: the network generating on its own, the network verifying a
draft, and a ported step function. §5 (open cells) was rebuilt from scratch; contradictions found in this pass are
§6 rows 29–39. Earlier snapshots (2026-12-17 … 2026-12-19) are in the file's history.

**Wave 16 integration, merged 2026-12-25 (`718c25528`).** *[draft — AI-written, pending review]* `minflop-canonical` now also holds `wave15-generality`,
`wave15-live-input`, `wave15-live-front`, `wave16-boot-realtime`, `wave16-session-length` and the ROCm port
(`experiment/rocm-frame-verification`), through branch `wave16-integration` (`8180114a7`). The merged commit's gate set is
43 / 43 PROVEN (`w16intd-*`, `analysis/doom_integration16/submit16i.py`, frozen copy `~/c4_runs/wave16_integration_runs/frozen_8180114a7`). What those gates establish, all on fp32 F (`8b5d4fe1`, evaluator v14, RTX A5000s), pass / fail only:
the netspeed gate set of the fewer-steps pipeline is unchanged by the merges (4 shards per GPU, safe-mode retries,
negative controls, generated kernel source and extension names identical); **live keys** — a live session with the ported
random peer is accepted by the network on one GPU (each GPU), on two GPUs (leader + follower) and through persistent
workers, its committed key log replayed on the reference VM gives every verified frame, the same log through the
non-live pipeline gives the same frames, and a tampered drafter batch is refused at that batch (also on image `sl2`,
one GPU); **unseeded boot** through v14 and a served worker — 3,865,055,950 tokens from step 0 each compared, frame 0 and
the seam equal, stream hash `ed18d2c8` twice, five negative controls refused; **session length** — images `sl2`
`8d49d0c2` / `sl3` `38c5c817`: frame gates on the reference VM and one machine life of 6,000 frames each through the
network; **other programs** — the token-chunk piecewise safe retry on mzoom and brick with its control. **Conditions:**
every timing taken so far for boot, live keys, other programs and long sessions was taken on a loaded machine and is not
a result; the quiet-machine numbers for all four are owed. Not run: live keys from an unseeded boot; `NS_GATE_FRAME=1` on
NVIDIA; anything on ROCm from the combined tree; two GPUs and long live sessions on `sl2` / `sl3`. Open owner decisions
and the detail: `TODO_2026_12_21.md` (wave 16 integration, merged). The cells below were not re-derived in this merge.

**Columns** (five variants; the three min-param models appear in two execution forms):

| column | variant | what it is | checklist status |
|---|---|---|---|
| **0.5B** | `llmvm-qwen2.5-0.5b` | stock `Qwen2ForCausalLM`, Qwen2.5-0.5B config, `input_ids` only | token-level model |
| **fp64 F** | frame network of `llmvm-fp64` | 35-byte-token frame network (`c4_min/minparam_frames`, float64) | token-level, checklist form |
| **fp32 F** | frame network of `llmvm-fp32` | same, float32 16-bit half-limbs | token-level, checklist form |
| **mixed F** | `llmvm-mixed` frame network | fp32 frame build with the fp64 build's MUL and DIV/MOD cells (`kind="mixed"`); its SHR is the fp32 barrel shifter (only mixed R swaps SHR too), and its attention sublayers and rounding constant are float64 | token-level, checklist form |
| **fp64 R** | `llmvm-fp64` runtime | state-vector package `hf_release/c4-vm-minflop` | fast path, not checklist form by design |
| **fp32 R** | `llmvm-fp32` runtime | `hf_release/c4-vm-minflop-fp32` | as fp64 R |
| **mixed R** | `llmvm-mixed` runtime | local package `hf_release/c4-vm-minflop-mixed` (`MixedFullISAVM`) | as fp64 R |

`llmvm-mixed` is a variant of llmvm-fp32 (`LLMVM_MIXED.md` §1). Whether it is a fourth canonical model is an
owner decision.

**Status words.** Every cell starts with one of these:
* **measured**: a run, with its count and the doc or record it comes from;
* **proven**: a queue proof on the real built weights, named by record id;
* **pending**: a named running job or run;
* **not done**: not built or not run;
* **n.a.**: does not apply by design.

A cell can hold more than one of them, for different parts. Nothing here is a projection. *Derived* marks
arithmetic on measured numbers.

**Wording.** "Verified by the network" is used only for the token-level computation that
`TESTING_CHECKLIST.md` defines (0.5B and F columns). The realtime Doom numbers come from **a ported step
function that re-checks every step** (flat memory; equal to the package by battery). They are not the
network. Macro-instruction (mx) numbers appear only as side notes.

## Builds

| model | builds (sha256 prefix) | source |
|---|---|---|
| 0.5B | v2 `8306321d`; v3 `e7aad237`; v4 `3528187f`; v4+signed `c92176ac`; v4+`mul` `a7339143`; v5c `b64acf40`; v5h `04b4999c`; v5i `b5c793ba`; v5i-tool `ea314623`; v5c+mul `78075c1e`, v5i+mul `380633b4` (merged b2901d160); research `cmp` builds v5c+mul+cmp `33e904b6`, v5i+mul+cmp `7621d7b1` | `REBUILD_05B_V5_UNBOUNDED.md` §12.1; `REBUILD_05B_V5_MUL.md` §1, §4.5 |
| fp64 F | base `67c15c67`; I/O `74cb0371`; unbounded `a0edd29c`; signed `dee00d9b`; **Doom variant `cc937c27`**; MoE `68fc2cb9` | `FRAMES_DOOM.md` §2; `FRAMES_E1M1_MOE.md` §4.1; `HORIZONS.md` §1 |
| fp32 F | base `6844352e`; I/O `fe150408`; unbounded `514959f5`, I/O unbounded `b0b4387d`; signed `997d312c`; **Doom variant `8b5d4fe1`**; MoE `3adb06f6` | same |
| mixed F | base `040c1f34` (bounded); unbounded `13c24264`; I/O unbounded `08271248` / `245d45eb`; **Doom variant `1b63ba67`** (replaces `ec3f93d1`, which had a wrong DIV/MOD constant); MoE `d9005919`; neural-I/O unbounded signed `e9fdcdd8` (the quine's network) | `LLMVM_MIXED.md` §5.0, §5.1; `HORIZONS.md` §1 |
| fp64 R | `c4-vm-minflop` v1 (uploaded); v2 (SP/BP wrap, swap pending owner); v3 (signed DIV/MOD, prepared) | `FIX_FP64_HORIZON.md`; `SIGNED_DIVMOD.md` |
| fp32 R | `release/llmvm-fp32` v1 (packaged, not uploaded); v2 (signed, prepared) | [^pkg32]; `SIGNED_DIVMOD.md` |
| mixed R | `hf_release/c4-vm-minflop-mixed` (local; SHA256SUMS `4e6023ff…`), not uploaded | `LLMVM_MIXED.md` §2 |

The frame-network Doom variants (fp64, fp32, mixed) and MoE variants are opt-in and **not approved by the
owner**: 9-token program entries, four new opcode tokens, mid-run input rows at reserved positions
(`FRAMES_DOOM.md` intro). Most F-column gates of checklist items 3, 5, 7–9 ran on these Doom variants.

Two further opt-ins, defaults byte-identical (2026-12-18, branch `fix/io-wrap-heap-ptr`): **`in_wrap=True`** for the
non-Doom unbounded I/O frame builds (INIDX wraps at 2^22; new fingerprints; making it the default would change the
six default unbounded I/O fingerprints, `HORIZONS.md` §2.4) and the **`above_data`** loader layout with the stdlib
`__heap_ptr` set above the data segment (`CLOSEOUT_2026_12_18.md` §2.2). Both are owner decisions.

## 1. Testing checklist × model

One row per `TESTING_CHECKLIST.md` item.

| # | item | 0.5B | fp64 F | fp32 F | mixed F | fp64 R | fp32 R | mixed R |
|---|---|---|---|---|---|---|---|---|
| 1 | All 1000+ tests pass | **measured** 1,096/1,096, every token: v1 (31 with compaction) [^c05]; v5c, v5h [^v5]; v5c+mul, v5i+mul, v5c+mul+cmp, v5i+mul+cmp [^v5mul] | **measured** 1,096/1,096 on base, I/O, unbounded+eviction, signed, Doom variant (`fdoom-fp64-c1096-*of4`), MoE (`fmoe-fp64-c1096-*of4`) [^fc1096] | **measured** 1,096/1,096, same builds (`fdoom-fp32-c1096-*of4`, `fmoe-fp32-c1096-*of4`) [^fc1096] | **measured** 1,096/1,096 on `1b63ba67` (`fmixed-c1096-{0..3}of4-r2`, 2,819,436 tokens). The unsuffixed `fmixed-c1096-*` records ran fp32 F by a tooling bug and do not count. **Under the dtype plan with the fp32 cells run in float32** (2026-12-18): 1,096/1,096 (`fmixp-c1096-{0..3}of4`), battery 1,334/1,334, negdiv 272/272 [^mixF] [^mixP] | **measured** 1,096/1,096, per-step 84,908/84,908 (v1); v2 `fp64h-corpus-perstep-s0..3`; v3 `sdm-pkg-fp64-corpus1096` [^c64] | **measured** 1,096/1,096, 84,908/84,908; v2 `sdm-pkg-fp32-corpus1096` [^c64] | **measured** 1,096/1,096 (`rmixed-corpus1096-{0..3}of4`, 274 each, exit + stdout == reference) [^mixR]; *(wave 8)* again 1,096/1,096 under the dtype audit: 472,412,784 ops outside the fp64 islands, all float32 and none in any other float dtype; 468,712,662 of them shadow-re-evaluated in float64, 0 differ (`w8rt-mixed-dtype-audit-c1096-{0..7}of8`, 8 × 137 programs; each record is INCONCLUSIVE by design = "shard passed", the 8 shards are a disjoint cover) [^w8rt] |
| 2 | 100% autoregressive, no external memory or logic, standard layers | **measured**: stock config, `input_ids` only, literal generate loop. Memory is attention over the model's own MEM rows. The host only selects or evicts cached rows. **Exception:** v5 rebasing past 2^24 re-rotates keys on the host (opt-in, labelled, owner ruling pending; used by the Doom boot run) [^v5doom] | **measured**: code and memory reads are attention over the KV cache; eviction proven exact; tool calls run by the host on arguments read from its copy of the memory the network's tokens wrote [^fdoom] | **measured**, as fp64 F | **measured**, as fp32 F (same protocol and eviction). Since 2026-12-18 the fp32 cells also run in true float32 under the dtype plan (`fmixp-*`, every residual lane bit-identical to the all-fp64 evaluation on corpus88) [^mixP]; the earlier runs evaluated the whole network in float64 [^mixF] | **n.a.**: state-vector `step()`, CAM cell with hard-argmax read code [^mem], host loader and I/O boundary | **n.a.**, as fp64 R | **n.a.**, as fp64 R |
| 3 | ONNX export runs and passes the tests | **measured** 1,096/1,096 on v5c `b64acf40` in onnxruntime 1.23.2 (CPU, optimisations off; sparse-initializer file 10.5 MB), 2,819,436 tokens, nothing skipped (`onnx05b-v5c-c1096-{0..11}of12` + 7 single-program jobs). Exact on this runtime and CPU; not proven for every summation order [^onnx05]. *(wave 8)* v5i+mul+cmp `7621d7b1` as the rank-2 graph: **1,096/1,096**, 2,819,436 tokens (`w8-onnx05b-c4form-ort-c1096-{0..3}of4`). I/O builds v5i `b5c793ba`, v5i-tool `ea314623`, `7621d7b1` (position-causal mask): v5i and 7621d7b1 asm+argv 6/6, print 6/6, stdin 6/6 each, v5i-tool asm+tool 5/5, 2,367,721 tokens == I/O reference (`w8-onnx05b-io-chain`) [^w8] | **measured** 1,096/1,096 on `cc937c27`: 896 through the dense graph (`fonnx-fp64-c1096-*of4-r2`) + 200 longer streams through the streaming-KV graph (`pcl-fonnx-fp64-long-{0,1}of2`, 101 + 99) [^fonnx]. *(wave 14)* **one graph for all 1,096**: the streaming-KV graph alone, no dense graph, streams of 71–292,916 tokens, nothing skipped (`w14-onnx-single-fp64-c1096-{0..3}of4`) [^w14onnx] | **measured** 1,096/1,096 on `8b5d4fe1`: 896 dense (`-r2`) + 200 streaming (`pcl-fonnx-fp32-long-{0,1}of2`) [^fonnx]. *(wave 14)* **one graph for all 1,096**: the streaming-KV graph alone, nothing skipped (`w14-onnx-single-fp32-c1096-{0..3}of4`) [^w14onnx] | **measured** 1,096/1,096 under the dtype plan, FLOAT and DOUBLE both in the graph: 896 dense (`fmixp-onnx-c1096-{0..3}of4`) + the 200 longer streams through the streaming-KV graph (`fmixp-onnx-long-{0,1}of2`, 101 + 99). All-fp64 graph: 896/896 (`fmixed-onnx-c1096-*of4-r2`) [^mixF] [^mixP]. *(wave 14)* **one graph for all 1,096** under the plan: the streaming-KV graph alone, nothing skipped (`w14-onnx-single-mixedplan-c1096-{0..3}of4`) [^w14onnx]. The all-fp64 graph is still dense-only, 896/896 | **n.a.** (not a transformer forward) | **n.a.** | **n.a.** |
| 4 | I/O (read/write user messages) through the pure AR model | **measured**: v3+io asm 5/5, C stdout 5/5, stdin 6/6, argv 2/2, corpus with I/O 1056/1056 + 8/8 [^io05b]; GPU gate `io05b-gpu-gate-neural` 17/17, 998,742 tokens (`c188dc7f`) [^cl]; v5i mid-run input: asm 5/5, stdin 6/6, print 6/6, argv 1/1, 102,000-byte input with 99 requests, 3,608,501 tokens [^v5] | **measured**: neural asm + argv 6/6, print 6/6, stdin 6/6, corpus 1096/1096; **proven** `mpfio-*` heads, embed/unembed, step core (36 opcodes) [^fio] | **measured** and **proven**, same gates and proofs [^fio] | **measured**: neural unbounded `08271248` asm + argv 6/6 with input rows read after a 2^62-row gap [^hz]; Doom-ABI I/O program `fmixed-io-gate-r3` 1/1, under the plan `fmixp-io-gate` 1/1 [^mixF]; neural `08271248` print 6/6, stdin 6/6, asm + argv 6/6, both all-fp64 (`fmixed-neural-io-*`) and under the plan (`fmixp-neural-io-*`) [^mixP] | **n.a.**: PRTF/READ run in the host I/O boundary | **n.a.** | **n.a.** |
| 5 | Tool-use I/O | **measured**: v3 tool 4/4 C + 1/1 asm [^io05b]; v5i-tool `ea314623` 5/5 (`05b-v5c-tool-gate-r2`) [^v5doom]; GPU gate `io05b-gpu-gate-tool` 5/5, 277,695 tokens (`61f0c8ad`, finished 2026-12-18 08:56) | **measured**: tool 5/5 + `tool_cat_file` 1/1 [^fio]; Doom variant `fdoom-fp64-iosets-tool` 6/6, `-io-gate-r2` 1/1; MoE `fmoe-fp64-iosets-tool` 6/6 [^fdoom] | **measured**: `fdoom-fp32-iosets-tool` 6/6, `-io-gate-r2` 1/1; `fmoe-fp32-iosets-tool` 6/6 | **measured**: `fmixed-iosets-tool-r2` 6/6 (asm, tool, argv), under the dtype plan `fmixp-iosets-tool` 6/6 [^mixP]; tool result read after a 2^62-row gap 1/1 [^mixF] [^hz] | **n.a.** (the Doom driver serves I/O on the host) | **n.a.** | **n.a.** |
| 6 | KV eviction correct over long runs | **proven** exact (v2) [^kv]; **measured**: v5 cache ~1,302 rows from 18K to 1.0M tokens, 10M-token runs 2/2 [^v5]; rec_fib without compaction, 6 programs × v4 and v4+mul = 12/12 (`v4-recfib-lean-cpu-*`, `ogmul-recfib-lean-cpu-*`) [^cl]. **measured**: Doom boot run 4, 26,485,971 emitted tokens exact (756,742 steps, ~274,000 cached rows at the end), **stopped by owner decision** 2026-12-18 17:44, not a failure [^v5doom] | **proven** U1–U5 (`fub-*`), `hz-int64-horizons` [^fub] [^hz]; **measured**: Doom title boot→HALT 3,568,231,241 tokens (GPU, live cache 2,909,342 rows at HALT) [^fdf]; L2 1,049,360,306 tokens [^shf]; L5b 22,642,301,046 outer tokens [^l5b]; *(wave 14)* unseeded combat_7 frames 0–200 102,822,262,025 tokens, walk_7 frames 0–1099 453,886,236,720 tokens [^w14ocg] | **proven**, as fp64 F; **measured**: title HALT 3,568,231,241 tokens [^fdf]; L2 on the unbounded build 1,049,360,306 tokens [^shf]; L5b 27,718,828,061 outer tokens [^l5b]; *(wave 14)* unseeded walk_7 frames 0–1099 453,886,236,720 tokens, combat_7 0–1099 475,168,855,175 tokens [^w14ocg] | **proven** `fmixed-unbounded-check-r2`, `hz-int64-horizons`; **measured**: corpus 1,096 with eviction, corpus88 from rows up to 2^63 − 2^20 (`hz-mixed*`, 6/6), `fmixed-batchu-c88-*-r2` 88/88 [^mixF] [^hz]; under the plan on GPU: Doom title boot→HALT 3,568,231,241 tokens [^mixP], E1M1 walk_7 41,712,875,400 tokens, L5b cnt5 25,648,587,336 outer tokens [^mixW8]; *(wave 14)* unseeded boot → walk_7 frames 0–1099 453,886,236,720 tokens, combat_7 0–200 102,822,262,025 tokens [^w14ocg] | **n.a.** (no KV cache; write log) | **n.a.** | **n.a.** |
| 7 | ONNX runtime written in C4 C passes the 1000+ tests | **measured** *(wave 8)* **1,096/1,096**, 2,819,436 emitted tokens == reference: `c4onnx.c` (C4 C, soft binary32, new Sqrt/Cos/Sin kernels) compiled natively with gcc `-m32` reads the rank-2 `.onnx` of `7621d7b1`, builds the v5 prompt and applies the v5 eviction policy itself (`w8-c4onnx05b-native-c1096-{0..7}of8`). On the reference c4 VM: measured 2.6·10^8 VM steps per graph run (128 s); program 100000 (284 runs) **REFUTED** `w8-c4onnx05b-refvm-c0` (VM unsigned division of a negative operand broke Sqrt; fixed 1c502e372, first graph run node-for-node == native); re-run **PROVEN** `w8-c4onnx05b-refvm-c0-r2`: program 100000 176/176 tokens == reference, stdout == native (50,452 s) [^w8]. *(wave 14, 2026-12-23)* The driver's **I/O input section, mid-run deliveries and code paging** **measured**: on `7621d7b1` (rank-2 graph, native build) asm + argv 6/6, print 6/6, stdin 6/6 (incl. `interactive`, 2 READ requests answered mid-run), 18/18 programs, 1,037,663 tokens == I/O reference, prompt == `build_prompt_io`, stdout == reference == gcc; code paging (page 32, four 65,605-instruction programs) 4/4, 10,224 tokens; non-I/O path unchanged (every 100th 11/11; fp32 / fp64 frame path 11/11 each); on the reference c4 VM one graph run == native, 2,437 node hashes (`w14-c4onnx05b-refvm-probe512`) [^w14drv] | **measured** 1,096/1,096, every emitted token == reference: `c4onnx.c` (C4 C, soft binary64) compiled natively with gcc `-m32`, row selection; `obq-c4onnx-fp64-sel-c1096-{0,1,3}of4` 822 + `close-c4onnx-fp64-sel-c1096-2of4-short` 273 + `close-c4onnx-fp64-sel-c1096-100734` 1 (292,916 tokens, finished 08:31) [^c4onnx]. On the reference c4 VM: program 100000 176/176 tokens, stdout == native, the runtime's bytecode inside a bundle (`hp-bundle-refvm-fp64-100000`, opt-in `above_data` loader) [^cl]; *(2026-12-23)* the runtime's own bytecode on the stated sample 100000, 100100, 100150, 100200, 101026: **5/5 PROVEN** (TEST; 3,141–3,715 s per job) (`w14oc-c4onnx-refvm-fp64-*`) [^w14oc]; the other 1,091 programs **not done** there | **measured** 1,096/1,096: `obq-c4onnx-fp32-sel-c1096-{0..3}of4` 1,090 + `-long6` 6 (919,596 tokens) [^c4onnx]. On the reference c4 VM (the runtime's own bytecode): program 100000, 176/176 tokens, stdout == native (`obq-c4onnx-refvm-fp32-100000`); *(2026-12-24)* the stated sample 100100, 100150, 100200, 101026: **4/4 PROVEN** (TEST; 8,656–11,211 s per job) (`w14oc-c4onnx-refvm-fp32-*`) [^w14oc]; the other 1,091 programs **not done** there | *(wave 8, 2026-12-19)* **measured** 1,096/1,096, 2,819,436 emitted tokens == reference: `c4onnx.c` now evaluates FLOAT and DOUBLE tensors of one graph in soft binary32 / binary64 with Cast between them; native gcc `-m32` on the plan graph of `1b63ba67`, row selection (`w8mx-c4onnx-native-*`, 7 records). binary32 negative control PASS (plan mutants emit wrong tokens, == the Python float32 evaluator). On the reference c4 VM: program 100000 176/176 tokens, stdout == native (`w8mx-c4onnx-refvm-100000`, 7,306 s) [^mixW8b]; *(2026-12-23)* the stated sample 100100, 100150, 100200, 101026: **4/4 PROVEN** (TEST; 7,813–8,807 s per job) (`w14oc-c4onnx-refvm-mixed-*`) [^w14oc]; the other 1,091 programs **not done** there | **n.a.** | **n.a.** | **n.a.** |
| 8 | Bundler (model + bytecode + runtime in one file), Python and C4 C; 1000+ tests | **measured** *(wave 8)* every 10th program **110/110** (`w8-bundlers05b-every10-{0,1}of2`): listing == compiler32, C4-C bundler == Python bundler byte for byte, the 37.8 MB bundle's tokens and exit == reference; whole test_suite_1000 **1,096/1,096** (`w8-bundlers05b-all-{0..5}of6`). ~~not done: the C4-C bundler on the reference VM (KILLED_MEMORY at 5 GB, 10.8 MB container)~~ *(wave 14)* **done, measured**: `c4bundler.c` without the payload copy and with buffered output (same bytes: 1,096/1,096 programs identical to the Python bundler on the 0.5B graph, `w14-c4bundler05b-identity-{0..3}of4`; 1,096/1,096 each on the fp32, fp64 and mixed-plan graphs, `w14-c4bundler-identity-*`) **PROVEN** (TEST) on the reference c4 VM, whole 0.5B graph + program 100000, output == Python bundler byte for byte, peak RSS 1,334.7 MB, 1,188.8 s (`w14-c4bundler05b-refvm-100000`). Still not done: a bundle (runtime run) itself on the reference VM [^w14drv] | **measured** whole test_suite_1000 **1,096/1,096** *(2026-12-23)* (`w14oc-bundlers-fp64-all-{0..7}of8`, 8 × 137 programs): listing == compiler32, C4-C bundler output == Python bundler byte for byte, bundle tokens and exit == reference (2,819,436 tokens); the every-10th gate 110/110 (`obq-bundlers-fp64-every10`) is part of it [^bq] [^w14oc]. bundle on the reference VM: program 100000 176/176 tokens, stdout == native (`hp-bundle-refvm-fp64-100000`, opt-in `above_data` loader, 3,562 s) [^cl] | **measured** whole test_suite_1000 **1,096/1,096** *(2026-12-23)* (`w14oc-bundlers-fp32-all-{0..7}of8`, 8 × 137 programs): listing == compiler32, C4-C bundler output == Python bundler byte for byte, bundle tokens and exit == reference (2,819,436 tokens); the every-10th gate 110/110 (`obq-bundlers-fp32-every10`) is part of it [^w14oc]; C4-C bundler on the reference VM == Python bundler (program 100000, 888,016 B); bundle on the reference VM: program 100000 176/176 tokens and stdout == native with the opt-in `above_data` loader and no preset (`hp-bundle-refvm-fp32-100000`; the default layout fails: `obq-bundle-refvm-fp32-100000` KILLED_MEMORY) [^bq] [^cl] | *(wave 8)* **measured** whole test_suite_1000 **1,096/1,096** (`w8mx-bundlers-all-{0..7}of8`): listing == compiler32, C4-C bundler == Python bundler byte for byte, bundle tokens and exit == reference; the C4-C bundler on the reference VM == Python bundler (program 100000); *(2026-12-23)* a bundle itself on the reference VM: program 100000 176/176 tokens, stdout == native (`w14oc-bundle-refvm-mixed-100000` PROVEN, TEST, 8,775 s) [^mixW8b] [^w14oc] | **n.a.** | **n.a.** | **n.a.** |
| 9 | Quine in C4 C, run via the model, with runtime + weights + bytecode | **measured** *(wave 8)*: the quine's printer bytecode on the 0.5B, plain AR loop, reduced data section (T′ 32 B, P′ 24 B): 547,996 tokens == reference, printed text == T′ with holes filled (`w8-quine05b-printer-reduced-plain`). **not done, infeasible**: the full quine (37.9 MB source, 10.7M data rows) does not fit the 0.5B's 1,024-row input section, and at the measured 120 tok/s would take ~3.3·10^10 tokens ≈ 9 years (*derived*) [^w8] | **measured**: `quine.c` 766,844 B (`396b78e4…`; holds the fp64 neural-I/O unbounded frame network `94663906`); native and reference-VM output == source; printed by that frame network on GPU: 691,136,706 tokens == reference, output == source, 2,714 s [^bq]. **not done**: through the C4-C runtime at full size | **measured**: `quine.c` 962,428 B (`7a506796…`; holds the fp32 neural-I/O unbounded frame network `cdd71098`); native and reference-VM output == source (**proven** `obq-quine-refvm-native-mode-r2`, TEST); printed by the frame network on GPU: 826,677,006 tokens == reference, output == source, 3,322 s [^bq]. **not done**: through the C4-C runtime at full size (reduced-data gate result not recorded) | *(wave 8)* **measured**: `quine.c` 968,180 B (`d9e8e1ab…`; holds the mixed neural-I/O unbounded signed build `e9fdcdd8`); native and reference-VM output == source; printed by the frame network on GPU under the plan: 864,540,426 tokens == reference, output == source, 1,696 s (`w8mx-quine-gpu-full`). through the C4-C runtime, reduced data section: mini-10 534,696 tokens == reference (`w8mx-quine-cmodel-reduced-mini10` PROVEN, 16,573 s); the mini-40 attempt `w8mx-quine-cmodel-reduced` TIMEOUT at 14,400 s (record kept). **not done**: through the C4-C runtime at full size (infeasible, >19 days *derived*) [^mixW8b] | **n.a.** | **n.a.** | **n.a.** |
| 10 | Vanilla transformer (MoE, SwiGLU, vanilla attention), ONNX, 1000+ tests | **measured**: stock Qwen2 (RoPE attention, SwiGLU MLP), ONNX 1,096/1,096 (row 3). **not done**: MoE (the 0.5B config is dense; owner decides whether that satisfies "MoE") | **proven** MoE variant `68fc2cb9` (`fmoe-fp64-check`, `-r2`), **measured** 1,096/1,096. Attention is softmax1 + ALiBi; FFN cells include ReLU, round `(z+C)−C` and the log-sink reciprocal besides SwiGLU gates. ONNX 1,096 on the non-MoE Doom variant. *(wave 14)* **measured** ONNX with the top-1 routing in the graph: 1,096/1,096, 2,819,436 tokens, one streaming-KV graph (`w14-onnx-moe-fp64-c1096-{0..3}of4`); route-mutant control 0/11, **REFUTED** as intended (`w14-onnx-ctl-routemutant-fp64-c1096-every100`) [^w14onnx]. **not done**: that graph in the C4-C runtime (no `Equal` kernel in `c4onnx.c`) [^moe] | **proven** MoE `3adb06f6` (`fmoe-fp32-check-r2`; the first check REFUTED by an interval overflow in the checker), **measured** 1,096/1,096 [^moe]. *(wave 14)* **measured** ONNX with the top-1 routing in the graph: 1,096/1,096, 2,819,436 tokens (`w14-onnx-moe-fp32-c1096-{0..3}of4`); route-mutant control 0/11, **REFUTED** as intended (`w14-onnx-ctl-routemutant-fp32-c1096-every100`) [^w14onnx]. **not done**: that graph in the C4-C runtime | *(wave 8, 2026-12-19)* **proven** MoE variant `d9005919` (moe_spec of `1b63ba67`, depth 44, 16 MoE layers): `w8mx-moe-check-allfp64` PROVEN; under the dtype plan **PROVEN unconditionally** `w8mx-moe-check-plan-h` (premise (H), every residual lane below float32 max/4, discharged in the same run; the earlier `w8mx-moe-check-plan` was conditional on it) [^mixH]; step core on the MoE spec PROVEN under the plan and all-fp64 by the r4 split (8 records). **measured** routed under the plan: corpus 1,096/1,096, battery 1,334/1,334, negdiv 308/308, row 2^31+5 88/88, BatchRunner == Runner 88/88, tool I/O sets 6/6 [^mixW8b]. ONNX 1,096/1,096 under the plan on the non-MoE build (row 3); *(wave 14)* **measured** ONNX with the top-1 routing in the graph, under the plan: 1,096/1,096, 2,819,436 tokens (`w14-onnx-moe-mixedplan-c1096-{0..3}of4`); route-mutant control 0/11, **REFUTED** as intended (`w14-onnx-ctl-routemutant-mixedplan-c1096-every100`) [^w14onnx]. **not done**: that graph in the C4-C runtime | **n.a.** (Qwen2 carrier 86/88 is a reduced carrier, not the package [^van]) | **n.a.** (carrier 86/88 [^van]) | **n.a.** |

## 2. GOALS.md rules × model

| rule | 0.5B | fp64 F | fp32 F | mixed F | fp64 R | fp32 R | mixed R |
|---|---|---|---|---|---|---|---|
| 32-bit everything | **measured** (32-bit registers, addresses, words) | **measured** (4-byte fields, one float64 per value) | **measured** (16-bit half-limbs) | **measured** (half-limbs; fp64 words inside MUL/DIV/MOD; SHR is the fp32 barrel shifter) | **measured** | **measured** | **measured** |
| Causal + token input | **measured**; rebasing past 2^24 is the labelled exception | **measured** | **measured** | **measured** | **n.a.** (state vector, host loader) | **n.a.** | **n.a.** |
| 35-byte-token step frame | **measured** | **measured** (0.5B codec; Doom variant adds 9-token entries and 4 opcode tokens, opt-in) [^fdoom] | **measured** | **measured** (Doom-variant codec) | **n.a.** (one `step()` per instruction; the frame form is fp64 F) | **n.a.** | **n.a.** |
| Full c4 ISA in-model | **proven** on opt-in builds: signed setup `sdm-05b-l2-*of32` 32/32 shards (six 12-06 REFUTED records void, re-run PROVEN), `sdm-05b-l23-r2`, `sdm-05b-l12`; **measured** `sdm-05b-gpu-464` 464/464, `-battery5200`, `-cpu-battery` 320/320, `-gpu-edge` 20,402/20,402, `-gpu-corpus88-r3` 88/88 (all on `c92176ac`) [^sdm05b]. I/O in v3+io / v5i | **proven**: base 30 opcodes Z3; I/O 36; Doom variant 40 (`fdoom-fp64-stepcore-z3`); signed `sdm-frames-fp64-stepcore` [^fdoom] [^pclose] | **proven**: base 30/30; I/O 36; signed `sdm-frames-fp32-stepcore-nodiv` (28) + `-div-r2` + `-mod-r2`; Doom variant `fdoom-fp32-stepcore-z3-nodiv` (38) + `-div-r2` + `-mod-r2`. The first `-divmod` records (INCONCLUSIVE, query timeout) stand [^pclose] | **proven** in both configurations by the r4 split: under the dtype plan `fmixed-stepcore-z3-plan-r4-nodiv` + `-div-{ffft,tf,tt}`, all fp64 `-allfp64-r4-nomod` + `-mod-{ffft,tf,tt}` (8 records, `CLOSEOUT_2026_12_18.md` §6). Earlier `-r2`/`-r3` INCONCLUSIVE (Z3 `unknown`), r1 REFUTED on the defective `ec3f93d1`. **measured** negdiv 272/272 (fp64 evaluation and plan) [^mixF] [^mixP] | **proven**: composed step, v2 no step bound [^p64]; signed v3 cells [^sdiv] | **proven**: composed step for every step count [^p32]; signed v2 [^sdiv] | **proven**: `rt2-mixed-step-z3-s{0..3}of4` (opcodes 0–33, 38, 39), `rt2-mixed-units`, `mixed-pkg-units` [^mixR] |
| Self-host | **measured** L1 only (v3+io, v5h, v5i with mid-run input). L2 does not fit v3 (36,951 input rows > N_MAX 1,024) [^sh05l] [^v5] | **measured** L1 3/3; L2 (GPU, `74cb0371`) 1,049,360,306 tokens exact, listing == compiler32; L3a 3/3 with a host-assisted link (compiler32's symbol table) [^shf]; **host-link-free** (2026-12-18, unbounded build `958136bd`, GPU): L2 901,932,921 tokens (C1 == C0), L3a 3/3, L3b C2 == C1 (901,932,921 tokens), L4 3/3 [^shhf]. (The CPU L2 re-run was stopped by owner decision; not a result.) | **measured** L1 3/3; L2 on the unbounded build `b0b4387d` (GPU) 1,049,360,306 tokens exact, listing == compiler32 [^shf]; L3a 3/3 with a host-assisted link (compiler32's symbol table), C1 made by the fp32 network in a selfio L2 (1,152,598,896 tokens exact) [^shf]. **host-link-free** (2026-12-18, GPU): L2 901,932,921 tokens (C1 == C0), L3a 3/3, L3b C2 == C1, L4 3/3 [^shhf]. (CPU L2 re-run stopped by owner decision.) | **measured** under the plan (fp32 cells in float32), GPU, no host link: L2 C1 == C0 and L3b C2 == C1 (901,932,921 tokens each), L3a 3/3, L4 3/3; streams == fp64 F / fp32 F [^mixW8] | **measured** L1–L4 [^shl1] [^shl2] [^shl3] | **measured** L1–L4 (L3b, L4 2026-12-17) [^shl32] | **measured** L1 3/3 [^mixR]; *(wave 8)* L2 22,455,206 steps C1 == compiler32, L3a 3/3, L3b C2 == C1, L4 3/3 (`w8rt-mixed-selfhost-l2-r2`, `-l3a`, `-l3b`, `-l4`) [^w8rt] |
| Self-emulate | **measured** L5a to a 22-step target; ISA depth 2 6/6; depth 3 blocked (live set); L5b does not fit [^emu05] | **measured** L5b (the network evaluating its own stored weights, bit-exact): imm2, addsi on the bounded build; cnt5 on the unbounded build `a0edd29c`, 22,642,301,046 outer tokens == reference, inner 771/771 (cnt5 on the bounded build REFUTED at the 2^34 memory-age horizon) [^l5b]; ISA depth 2 and 3 [^ffemu]; *(wave 14)* L5a at the token interface (the 0.5B's own-step emulator run on the network): `addsi`, `cnt5`, `sum` PROVEN [^w14ocg] | **measured** L5b on the unbounded build `514959f5`: imm2, addsi, cnt5 (27,718,828,061 outer tokens, inner 771/771) [^l5b]; ISA depth 2; *(wave 14)* ISA depth 3 on the unbounded build (46,798,151 tokens) and L5a (`addsi`, `cnt5`, `sum`) [^w14ocg] | **measured** L5b under the plan (the mixed network evaluating its own weights, binary32 where the plan says fp32): imm2, addsi, cnt5 (25,648,587,336 outer tokens, inner 771/771) [^mixW8]; *(wave 14)* ISA depth 2 and 3 on the unbounded build `13c24264` and L5a (`addsi`, `cnt5`, `sum`) under the plan [^w14ocg] | **measured** own-forward 7/7 (`rp-fp64v2-ownforward-array-r2` **proven** on v2), ISA depth 2, depth 3 [^of] [^d23]; *(wave 8)* L5b: the package, every step verified by its own lanes, runs the L5b program over llmvm-fp64's frame-form weights: imm2 71/71, addsi 246/246, cnt5 771/771 inner tokens == real (646,922,887 outer steps). A literal forward of the R step itself: **not built** [^w8rt] | **measured**, as fp64 R [^of] [^d23]; *(wave 8)* L5b over llmvm-fp32's frame-form weights: imm2 71/71 (103,609,622 outer steps), addsi 246/246 (307,544,227 outer steps), cnt5 771/771 (791,966,516 outer steps, wave 8b) [^w8rt] | *(wave 8)* L5b **measured**: the package, every step verified by its own lanes, runs the L5b program over llmvm-mixed's frame-form weights (kind `mixpu`): imm2 71/71, addsi 246/246, cnt5 771/771 (732,816,781 outer steps). Own-forward, ISA depth: **not done** [^w8rt] |
| Fit a named standard LLM host | **measured**: is the Qwen2.5-0.5B config; host-embed into Qwen2.5-1.5B runs [^emu05] | **not done** (census only) | **not done** | **not done** | **measured** (static census) ProtGPT3-MSA; the runnable carrier does not fit [^fit] | **measured** (static) APT3-275M [^fit] | **not done** |
| Vanilla implementation (stock code) | **measured** | **measured**: ONNX graph of standard ops [^fonnx]. **not done**: stock-Qwen2 code (softmax1 + ALiBi) | as fp64 F | as fp64 F (ONNX 1,096 under the plan) | **measured**: Qwen2 carrier 86/88 [^van] | **measured**: 86/88 [^van] | **not done** |
| Measure, don't project | this matrix | same | same | same | same | same | same |

## 3. Main table

| | **0.5B** | **fp64 F** | **fp32 F** | **mixed F** | **fp64 R** | **fp32 R** | **mixed R** |
|---|---|---|---|---|---|---|---|
| Family | LLM-shaped (stock Qwen2) | min-param, frame network | min-param, frame network | min-param, frame network | min-param, state vector | min-param, state vector | min-param, state vector |
| Shape | hidden 896, 24 L, 14q/2kv heads, FFN 4,864, vocab 151,936 | base 18 layers, 45 heads, 532 FFN units, 480 lanes; Doom variant 22 layers (44 sublayers), 56 heads, 766 FFN cells, 659 lanes [^census2] | base 104 layers; Doom variant 111 layers (222 sublayers), 56 heads, 1,455 cells, 1,261 lanes [^census2] | Doom variant 44 sublayers, 56 heads, 1,245 FFN cells, 1,076 lanes [^mixF] | 21 distinct / 217 stored / 444 unrolled values [^census] | 26 / 332 / 2,418 [^census] | **not done** (no census) |
| Parameters, non-zero | 915,996 (v2); v5c 863,971; v5i 891,634 [^v2] [^v5mul] | base 1,999 stored / 3,521 unrolled; Doom 3,192 / 6,303 [^census2] | base 1,898 / 7,531; Doom 3,048 / 10,782 [^census2] | Doom 3,048 stored / 9,584 unrolled [^mixF] | 217 stored [^census] | 332 stored [^census] | **not done** |
| Number format | float32 | float64 | float32 half-limbs | half-limbs; plan: residual and attention fp64, 864 of 1,245 FFN cells fp32-provable; the 153 other fp32 cells **proven** exact under the plan [^mixC]. Evaluated in true float32 for the fp32 cells since 2026-12-18 (`core.Compiled(plan=...)`) [^mixP]; earlier runs in float64 [^mixF] | float64 | float32 half-limbs | float32 half-limbs + fp64 in MUL, SHR, DIV/MOD; *(wave 8)* **measured op by op** on the corpus: every op outside the three islands runs in float32 [^w8rt] |
| Package | v2 built locally, not uploaded; v4 local `release/llmvm-qwen05b`; v5 family opt-in; owner picks [^pkg05] | not packaged; proposal pending owner [^fpkg] | same | not packaged | v1 uploaded; v2 built, swap pending; v3 prepared [^fp64v2] [^sdiv] | packaged, not uploaded; v2 prepared [^pkg32] | local package, not uploaded; name and status pending owner [^mixR] |
| Step format | 35 byte tokens per step, one stock forward per token | 35 byte tokens per step, one forward per token | same | same | one `step()` per instruction | same | same |
| MoE | **n.a.**: dense stock config | **proven** MoE `68fc2cb9`; routing removes 42.3% of FFN units per step row on E1M1's opcode mix [^moe]; ONNX with the routing in the graph 1,096/1,096 *(wave 14)* [^w14onnx] | **proven** MoE `3adb06f6` [^moe]; ONNX with the routing in the graph 1,096/1,096 *(wave 14)* [^w14onnx] | **proven** MoE `d9005919` (`w8mx-moe-check-allfp64`; under the plan unconditionally `w8mx-moe-check-plan-h`); **measured** routed corpus 1,096/1,096 [^mixW8b] [^mixH]; ONNX with the routing in the graph 1,096/1,096 under the plan *(wave 14)* [^w14onnx] | **n.a.** | **n.a.** | **n.a.** |
| ONNX | **measured** 1,096/1,096 (v5c) [^onnx05] | **measured** 1,096/1,096; *(wave 14)* **one streaming-KV graph for all 1,096** (`w14-onnx-single-fp64-*`; before: 896 dense + 200 streaming) [^fonnx] [^w14onnx] | **measured** 1,096/1,096; *(wave 14)* **one streaming-KV graph for all 1,096** (`w14-onnx-single-fp32-*`; before: 896 dense + 200 streaming) [^fonnx] [^w14onnx] | **measured** 1,096/1,096 under the plan; *(wave 14)* **one streaming-KV graph for all 1,096** (`w14-onnx-single-mixedplan-*`; before: 896 dense + 200 streaming) [^w14onnx]. All-fp64 graph: 896/896, dense only [^mixF] [^mixP] | **n.a.** | **n.a.** | **n.a.** |
| ONNX runtime in C4 C | **measured** 1,096/1,096 (native build, `7621d7b1`); on the reference c4 VM program 100000 176/176 tokens, **proven** (TEST) `w8-c4onnx05b-refvm-c0-r2` (first run REFUTED, kept) [^w8]. *(wave 14)* The driver does the I/O input section, mid-run deliveries and code paging itself: I/O 18/18 (1,037,663 tokens), paging 4/4, non-I/O regression 11/11; the C4-C bundler **PROVEN** (TEST) on the reference VM (peak RSS 1.33 GB) [^w14drv] | **measured** 1,096/1,096 (native build); 5 programs on the reference c4 VM (100000 inside a bundle; the runtime's own bytecode on the 100000–101026 sample, 5/5) [^c4onnx] [^cl] [^w14oc] | **measured** 1,096/1,096 (native build); 5 programs on the reference c4 VM (100000 + the 100100–101026 sample, 4/4) [^c4onnx] [^w14oc] | **measured** 1,096/1,096 (native build, FLOAT and DOUBLE nodes); 5 programs on the reference c4 VM (`w8mx-c4onnx-refvm-100000`, `w14oc-c4onnx-refvm-mixed-*` PROVEN TEST) [^mixW8b] [^w14oc] | **n.a.** | **n.a.** | **n.a.** |
| Whole ISA | **measured** on opt-in builds (I/O: v3+io, v5i; signed: v4+signed, v5h/v5i) [^io05b] [^v5] | **proven**: 30 base + LC/SC/PRTF/READ/OPEN/CLOS + LSEEK/FSTAT/GETCHAR/PUTCHAR (Doom variant) [^fio] [^fdoom] | **proven**, same set [^pclose] | **proven** (step core r4 split, both configurations, §2); **measured** 1,096 + negdiv 272/272 | **proven**; signed DIV/MOD in v3 [^sdiv] | **proven**; signed in v2 [^sdiv] | **proven** (opcodes 0–33, 38, 39) [^mixR] |
| DIV/MOD | radix-16 in the frame. v2: 464/464, 5,200/5,200, edge 20,402/20,402 [^v2] [^div05]; v5i+mul+cmp edge 20,402/20,402 [^cl]. Signed `c92176ac`: §2 row. `mul` order fix **proven** on v4 and v5c/v5i [^og] [^v5mul] | log-sink reciprocal + ±1 corrector; **proven** `recip-bound` [^fdoom] | 32-round restoring division, **proven** (signed: §2) [^pclose] | fp64 log-sink cells inside the fp32 frame; **measured** negdiv 272/272 [^mixF] | log-sink divide; DIV64 **proven** [^p64] | long division; U-DIV32 **proven** [^p32] | fp64 log-sink cell; MIXDIV **proven** (`rt2-mixed-units`) [^mixR] |
| Corpus, full 1,096 | **measured** (row 1, §1) | **measured** | **measured** | **measured** | **measured** | **measured** | **measured** 1,096/1,096 (`rmixed-corpus1096-*of4`; dtype audit, row 1 §1) [^mixR] [^w8rt] |
| Positions and horizons | v1–v4: 32,768-token window, live reads older than ~12K tokens fail (compaction beyond) [^age]. v5: positions **proven** to 2^24 (v5h/v5i selector bank, readouts, memcam); jump runs exact to 16.7M, first miss at 2^24 + 2; past 2^24 only by opt-in rebasing [^v5] [^hz] | unbounded builds: **proven** at every int64 distance (`hz-int64-horizons`); **measured** late starts to 2^100, corpus88 from 2^63 − 20,000, memory ages to 2^63 − 2^20. Bounded build: memory exact for d ≤ 2^34 − 1, positions break at row 2^53 + 4. Non-Doom unbounded I/O builds: input section must not straddle a multiple of 2^22 (2/11 counterexample) [^hz] | unbounded as fp64 F. Bounded: memory exact for d ≤ 2^25 − 2, positions break at 2^24 + 3 [^hz] | as fp64 F (`hz-mixedu-*`, `hz-mixeddoom-*` 6/6; bounded mixed = bounded fp64 horizons) [^hz] | unbounded write log | same | same |
| KV cache | row 6 of §1 | Doom title live cache 2,909,342 rows at HALT (GPU) [^fdf] | 2,909,342 rows at HALT [^fdf] | **measured** title under the plan: live cache 2,909,342 rows at HALT (`title_mixedplan_gpu.json`) [^mixP] | **n.a.** | **n.a.** | **n.a.** |
| Self-host L1 | **measured**: v3+io one-liner 929,741 tokens; v5h one-liner and if/else; v5i one-liner with mid-run input 935,796 tokens [^sh05l] [^v5] | **measured** 3/3, listing == compiler32 [^shl1] | **measured** 3/3 [^shl1] | **measured** as L3a/L4 of the host-free chain (C1 == C2 == C0 word for word, so the same streams as L1): one-liner / if-else / loop, exits 42/10/45 [^mixW8] | **measured** 3/3 [^shl1] | **measured** 3/3 [^shl1] | **measured** 3/3 [^mixR] |
| Self-host L2 | does not fit (v3) [^sh05l] | **measured** 1,049,360,306 tokens (GPU, bounded I/O build) [^shf] | **measured** 1,049,360,306 tokens (GPU, unbounded build) [^shf] | **measured** under the plan, GPU: 901,932,921 tokens, C1 == C0, stream `a7126324…` == fp64/fp32 [^mixW8] | **measured** 22,455,206 steps [^shl2] | **measured** [^shl2] | **measured** 22,455,206 steps, 10,721 s [^w8rt] |
| Self-host L3 / L4 | blocked by L2 | **measured**, no host link: L3a 3/3, L3b C2 == C1 (901,932,921 tokens), L4 3/3 [^shhf]; earlier L3a 3/3 with the host-assisted link [^shf] | **measured**, no host link: L3a 3/3, L3b C2 == C1 (901,932,921 tokens), L4 3/3 [^shhf] | **measured** under the plan, no host link: L3a 3/3, L3b C2 == C1 (901,932,921 tokens), L4 3/3 [^mixW8] | **measured** L3b C2 == C1, L4 3/3 [^shl3] | **measured** L3b (22,455,206 steps), L4 3/3 [^shl32] | **measured** L3a 3/3, L3b C2 == C1 (10,560 s), L4 3/3 [^w8rt] |
| Self-simulation L5a / L5b | L5a **measured** (22-step `cnt5`, 9,872,451 tokens); L5b does not fit [^sh05l] | L5b **measured** (§2 row); L5a **measured** *(wave 14)* at the token interface: `addsi` 2,603,511 / `cnt5` 9,872,451 / `sum` 117,074,756 tokens, every token == reference, the emulated stream == the real network's own [^w14ocg] | L5b **measured** on the unbounded build [^l5b]; L5a **measured** *(wave 14)*, the same three targets on `514959f5` [^w14ocg] | L5b **measured** under the plan (`13c24264`): S0/S2 1096/1096; S4 imm2 / addsi / cnt5 PROVEN on GPU (3.76G / 10.27G / 25.65G outer tokens, inner 71/71, 246/246, 771/771) [^mixW8]; L5a **measured** *(wave 14)* under the plan, the same three targets [^w14ocg] | L5a **measured** (depth 1) [^shl5]; L5b **measured** *(wave 8)* imm2, addsi, cnt5 (outer = package, inner = frame-form weights) [^w8rt] | L5a **measured**; L5b **measured** imm2, addsi, cnt5 [^w8rt] | *(wave 8)* L5b **measured**: the package, every step verified by its own lanes, runs the L5b program over llmvm-mixed's frame-form weights (kind `mixpu`): imm2 71/71, addsi 246/246, cnt5 771/771 (732,816,781 outer steps). Own-forward, ISA depth: **not done** [^w8rt] |
| Example programs: Mandelbrot 60×30 (`old/mandelbrot_c4.c`), Eliza 6 lines (`old/eliza_simple.c`) *(2026-12-23)*; other programs through the fast pipeline *(wave 15)*: brick, chip8, mzoom, the old Doom image | **not done** | **measured** (GPU, the network verifying the reference stream as draft): Mandelbrot 109,997,721 tokens == reference (3,142,792 steps), stdout == gcc, on the signed + neural-I/O + unbounded build `94663906` (the default unsigned build `958136bd` equals its reference but not gcc); Eliza with one input request per line 3,628,836 tokens == reference, stdout == gcc, `958136bd` [^blogev] | **measured**, same token counts: Mandelbrot on `cdd71098` (signed), Eliza on `b0b4387d` [^blogev]; *(wave 15, 2026-12-24)* **measured** through the fast pipeline (evaluator v14 + native drafter, fp32 Doom variant `8b5d4fe1`, one RTX A5000, every token == the network's argmax, every frame == the frame reference and == native gcc -m32) on programs written for it with Doom's I/O conventions: brick (a Breakout-like game with keyboard input) 100/100 frames, **107.6 fps** at 649,569 steps per frame; chip8 (a CHIP-8 interpreter running a ROM) 40/40, **61.9 fps** at 1.20M steps; mzoom (a Mandelbrot zoom, 3 MUL + 2 DIV per cell iteration) 16/16 at 8.4M-row chunks, **2.22 fps** at 30.2M steps per frame — and **fails** at the default 16.8M-row chunks (its first chunk's safe retry runs out of GPU memory); the old Doom image `34e412e3` scripted 1–25: 25/25 == c4vm32's frames, **4.05 fps** at 18.3M steps; 12.8–13.5 ns per VM step on all of them whatever the opcode-class mix [^gen15] | **not done** | **not done** | **not done** | **not done** |
| Emulation A: own-forward | **measured** mechanism form (L5a row); v3+v4b own-step 1,571,571 tokens [^spec05b] | **not done** | **not done** | **not done** | **measured** 7/7 gates; emulator ≡ machine **proven** [^of] | **measured** 7/7 [^of] | **not done** |
| Emulation B / C: ISA depth 2 / 3 | depth 2 6/6 (942,766 tokens); depth 3 blocked, 1,230 frames exact then `code_set_too_large` [^emu05] | **measured** depth 2; depth 3 1,337,090 steps, 46,798,151 tokens [^ffemu] | **measured** depth 2; *(wave 14)* depth 3 on the unbounded build `514959f5`: 1,337,090 steps, 46,798,151 tokens, stream hash == fp64's [^w14ocg] | *(wave 14)* **measured** depth 2 and 3 on the unbounded build `13c24264` under the plan (depth 3: 46,798,151 tokens, stream hash == fp64's); tamper control REFUTED as intended [^w14ocg] | **measured** depth 2 (14,716 steps), depth 3 (1,437,850 steps) [^d23] | **measured** [^d23] | **not done** |
| Emulation D: host-embed | **measured**: v2 VM inside Qwen2.5-1.5B; VM 1,054/1,054 + 88/88; host perplexity 10.3591 vs 10.3591 [^emu05] | **not done** | **not done** | **not done** | no runnable carrier fits [^embed] | same | **not done** |
| SGD-stable | v4 not stable on DIV/MOD; bounded_decode keeps σ=1e-5 off the divide [^tfu] | **not done** | **not done** | **not done** | **measured** research construction recovers from σ=1e-3 (wd=0) [^sgd] | **measured** (battery) basin 5e-4 / 1e-4 [^sgd32] | **not done** |
| Trained from random | **measured**: not reached, 11,611/24,352 units, composed 0/62 [^tfu] | **not done** | **not done** | **not done** | **measured** with the routing sparsity given [^tfu] | **measured** 2 seeds, 1,096/1,096; 18/18 unit lemmas **proven** [^tfu] | **not done** |
| Doom title (boot→HALT) | **not done, stopped by owner decision**: v5i-tool boot run 4 was exact to 26,485,971 emitted tokens (756,742 steps), reached the WAD open (fd 3 at step 728,686, 10 tool calls == reference), no WAD read; one opt-in rebase [^v5doom] | **measured** on GPU: 3,568,231,241 tokens (101,949,464 steps) == reference, HALT, stdout `f2a03561`, title line `2e883404`, 1,153 s decode [^fdf]. (CPU re-run stopped by owner decision; not a result.) | **measured** on GPU: same tokens, HALT and hashes, 1,161 s decode [^fdf]. (CPU re-run stopped by owner decision.) | **measured** on GPU under the dtype plan: 3,568,231,241 tokens (101,949,464 steps) == reference, HALT, stream hash `78623616…`, stdout `f2a03561`, title line `2e883404`, 2,294 s decode (1.56M tok/s, shared GPU), peak 4.5 GiB [^mixP] | **measured** 97,552,051 steps under the fixed verifier; v2, v3 re-runs PASS; serial plain run 205,302 s [^doom64] | **measured** 97,552,051 steps, 1,393 s [^doom32] | **proven** (TEST) `rmixed-doom-boot-halt`: 97,552,051 steps, HALT, stdout `f2a03561`, 4,027 s queue wall [^mixR] |
| Doom E1M1, old image | **not done** | **measured** frames 1–3 == committed, 2,003,735,965 tokens, 0.00156 verified fps [^e1m1]; *(wave 14)* from the boot, no seed: script frames 0–25 **26/26** == the committed reference, 24,826,200,350 tokens [^w14ocg] | **measured** *(wave 14)* from the boot, no seed: script frames 0–25 **26/26** == the committed reference, the same tokens, stream == fp64's / mixed's [^w14ocg] | **measured** *(wave 14)* from the boot: script frames 0–25 **26/26** == the committed reference, the same tokens and stream [^w14ocg] | **measured** 12/12 (`svfix-rerun-e1m1-12frames`); v3 signed 12/12 (`sdm-doom-pkg-e1m1`, 432,998,400 steps) [^doom64] | **measured** 12/12, 434,585,600 steps [^doom32] | **proven** (TEST) `rmixed-e1m1-12frames` 12/12 == committed, 12,061 s [^mixR] |
| Doom E1M1, faithful image `doom_fidelity.c4img` (26/26 frames == native linuxdoom on the reference VM [^fid]) | **not done** | **measured**, verified by the network (GPU, seeded once at frame 0): **frames 1–25 == native**, 13,148,811,305 tokens, 0.0067 verified fps; lean faithful image frames 1–10 == native, 2,726,804,885 tokens, 0.0131 verified fps; keyboard read crossed; walk_7 frames 1–80 80/80, 41,712,875,400 tokens, stream == fp32 F / mixed F [^fdf] [^mixW8]; *(2026-12-19)* walk_7 extended to **frames 1–110 110/110** (55,526,343,075 tokens, 0.0096 verified fps); **combat_7 frames 1–100 100/100** == refvm (50,709,741,390 tokens, firing frames and two on-demand lump loads, 0.0097 verified fps); **boot from the program start, no seed: frames 0–1 == native**, 8,720,694,990 tokens exact (1,866,763 input rows through the network) [^fdx]; **one unseeded stream boot → walk_7 frames 0–110: 111/111 == refvm, 63,699,955,200 tokens from step 0**, 0.0091 verified fps [^fdu]; *(2026-12-19)* **fewer-steps image** `dd7124e4` (base ISA: bytecode optimizer + hot-loop C rewrites, 5.52M steps/frame vs faithful 10.33M / lean 7.85M, compact): frames 1–10 10/10 == native, 1,920,849,525 tokens, **0.0216 verified fps** (lean re-run same session 0.0176) [^dso]; *(round 2)* image `e8d9b910` (3.64M steps/frame; opt-in word-hex frame line decoded host-side, no model change): frames 1–10 10/10 == native, 1,269,673,545 tokens, **0.0859 verified fps** (v4, one GPU) [^dso2]; *(round 3)* image `ff751b71` (3.26M steps / 114M tokens per scripted frame, *derived* 35 × steps; same frames, same frame line; frame-reference gates here; not run through the fp64 network; through the fp32 network see that column) [^dso3]; *(wave 14, 2026-12-23)* **from the boot, no seed** (`FRAMES_DOOM_FAITHFUL.md` §3.29): combat_7 frames 0–200 **201/201** == refvm (102,822,262,025 tokens), script 0–25 **26/26** == the native frame reference (21,322,423,430 tokens), **walk_7 frames 0–1099 1100/1100** == refvm, the whole trace (453,886,236,720 tokens, 12,968,178,192 steps, stream `5fd4d128…` **== fp32 F's** over the same span), streams == mixed F's [^w14ocg] | **measured**, verified by the network (GPU, unbounded Doom variant `8b5d4fe1`, seeded once at frame 0; 2026-12-18): **frames 1–25 == native**, 13,148,811,305 tokens, 0.0092 verified fps; walk_7 key trace frames 1–80 == refvm (== native on those frames), 41,712,875,400 tokens, 0.0081 verified fps; lean image frames 1–10 == native, 2,726,804,885 tokens, 0.0125 verified fps; both stream hashes == the fp64 runs' [^fdf32]; *(2026-12-19)* **combat_7 frames 1–60 60/60** == refvm, 31,390,801,365 tokens, stream == fp64 F's, 0.0101 verified fps; **walk_7 frames 1–110 110/110** (55,526,343,075 tokens, stream == fp64 F's, 0.0104 verified fps) [^fdx]; **one unseeded stream boot → walk_7 frames 0–110: 111/111**, 63,699,955,200 tokens from step 0, stream == fp64 F's, 0.0097 verified fps [^fdu]; **combat_7 frames 1–100 100/100**, stream == fp64 F's, 0.0099 verified fps [^fdc]; *(2026-12-20/21, opt-in fewer-steps images, not canonical)* `e8d9b910` and `ff751b71` scripted 1–10 10/10 == native and walk_7 1–110 110/110 == refvm each (`ff751b71` walk_7 first run: stream `59079f2a…`); faithful script 1–25 25/25 again through evaluator v13 (stream `8c883187…`); rates in §3.1 [^fns8] [^fns11]; *(wave 14)* **from the boot, no seed, one piece each** (§3.30): combat_7 **frames 0–1099 1100/1100** == refvm (475,168,855,175 tokens, 13,576,253,005 steps, stream `68823dde…`), walk_7 **0–1099 1100/1100** == refvm (453,886,236,720 tokens, stream `5fd4d128…`), script 0–25 **26/26** == the native frame reference (21,322,423,430 tokens, stream `c364392d…` == fp64 / mixed); the seeded script 1–25 through evaluator v14 25/25, stream `8c883187…` == recorded [^w14ocg] | **measured** under the plan, GPU: script frames 1–25 25/25 == native (13,148,811,305 tokens), walk_7 frames 1–80 80/80 (41,712,875,400), lean 1–10 10/10; streams == fp32 F (and fp64 F where run); 0.0082 / 0.0084 / 0.0158 verified fps [^mixW8]; *(2026-12-19)* **unseeded boot from the program start, frames 0–1 == native**, 8,720,694,990 tokens, stream == fp64 F's boot (chunk 1M rows; the 2.1M-row attempt ran out of GPU memory) [^fdu]; **combat_7 frames 1–100 100/100** (seeded at frame 0), 50,709,741,390 tokens, stream == fp64 F's, 0.0072 verified fps [^fdc]; *(wave 14, 2026-12-23)* (§3.30) **walk_7 frames 1–110 110/110** (seeded at frame 0; 55,526,343,075 tokens, stream `e0ef359a…` == fp64 / fp32) and **from the boot, no seed**: walk_7 **frames 0–110 111/111** (63,699,955,200 tokens, stream `1a0a35fd…` == the fp64 / fp32 boot runs'), combat_7 **0–200 201/201** == refvm (102,822,262,025 tokens), script **0–25 26/26** == the native frame reference (21,322,423,430 tokens), **walk_7 from the boot frames 0–1099 1100/1100** == refvm, the whole trace (453,886,236,720 tokens, stream `5fd4d128…` **== fp64 F's == fp32 F's**), streams == fp64 F's [^w14ocg] | *(wave 8)* **measured**, the package under its own sound verifier (not the network, not the port): scripted frames 0–25 **26/26 == native**, 602,521,600 steps, 79 s per frame (0.0127 frames/s); walk_7 frames 0–120 **121/121 == refvm**, 1,946,675,200 steps, 73 s per frame; *(wave 8b)* combat_7 frames 0–200 **201/201** == refvm reference (native except UB-only frame 74), 2,934,988,800 steps, 72 s per frame [^w8rt] | *(wave 8)* **measured**, same: 26/26, 581 s per frame (0.00172 frames/s); *(wave 8b)* walk_7 0–120 **121/121**, 554 s per frame [^w8rt]; *(wave 14)* combat_7 frames 0–60 under the package verifier: **measured**, 61/61 == reference, 1,124,761,600 drafted steps all accepted, 43,844 s with 3 workers (`w14oc-faithful-combat7-fp32` PROVEN, TEST) | *(wave 8)* **measured**, same: 26/26, 354 s per frame (0.00283 frames/s); *(wave 8b)* walk_7 0–120 **121/121**, 340 s per frame [^w8rt]; *(wave 14)* combat_7 frames 0–60: **61/61 == the reference** (`reference_combat7_201.json`: refvm, == native except the UB-only frame 74), 1,124,761,600 drafted steps all accepted, 25,544 s with 3 workers, 318–388 s per frame after frame 0 (`w14oc-faithful-combat7-mixed`, PROVEN TEST) [^w14ocg] |
| Browser demo | **not done** [^web] | **not done** | **not done** | **not done** | **measured** `/doom/canonical/` (deployed 2026-11-25, old image): JS port of the fp64 step; E1M1 12/12 and title HALT [^web]. **Local dist only, not deployed (2026-12-18):** faithful image + mirror fast pass + expanders in WebAssembly, a ported step function re-checks every step (rule C0–C7; C1′ opt-in): headless Chromium 158, frames 0–25 **26/26 == native linuxdoom** (9 loads), 5.67–6.24 checked fps (6 verifiers + 3 expanders; sequential draft 4.51–4.75); keyboard 120/120 frames == native on the page's input log, latency p50 284–315 ms; 5-min soak 2,709 frames, 9.1 fps, no rejection; 8/8 negative controls [^bf] | **not done** | **not done** |
| Live front-end for interactive play: keyboard capture, display, the Poisson players and the reactive bot, latency and displayed-fps accounting (`analysis/doom_live`, wave 15) | **not done** (no frame network has run live keys through it) | **not done** | **not done** | **not done** | **measured** against a CPU mock driver with known latencies and against the ported pipeline's `doom_play` through an adapter: every key event's latency recovered to within the display lag (busy p50 81.6 vs the mock's 80.7 ms, max 100.7 vs 99.7; 30 fps, L 60 ms, lead 1); the front-end's cost 60–110 µs per key event (`keys.json` in place) and 0.8–3 ms per frame (file → screen); `doom_play` end to end on the angle-patched image (3 verifier threads + 1 expander, CPU): 60/60 frames shown in order, **60/60 == refvm**, input latency p50 460.6 ms by the front-end vs 456.3 by `doom_play`; the X11 keyboard on a private Xvfb with xdotool keys; sustained play: 30-minute sessions (54,002 frames, none skipped or out of order) with the front-end's memory flat (36.0 → 36.5 MB headless, 158.2 → 157.7 MB in the window, 36.6 → 36.7 MB with the reactive bot), 256 raw frames kept on the RAM disk, and one report (`session_report.py`) that also reproduces the fps and latency of the GPU driver's 19 real live sessions from their files; 22 tests. Not the network; the GPU driver's live-key mode is another agent's [^live] *(2026-12-25: that mode is merged, `718c25528`, and gated pass / fail on fp32 F — the note at the top of this file; whether this front-end has driven it from the merged tree was not checked in the merge)* | **not done** | **not done** |
| Proofs | v2 145 PROVEN / 0 REFUTED, divide not order-invariant [^p05]; v5h readouts 8/8, selector 16/16, memcam, L0 g0 veto [^v5]; v5+mul and cmp builds 24/24 and 29/29 [^v5mul]. **Certified interval forward (every float32 summation order), wave 14:** on `7621d7b1` corpus88 **84/88**, divide gate **9/34**, memory set **10/11** (streamed certifier == whole-stream, 5 TEST records PROVEN); on v5c+mul `78075c1e` corpus88 75/88, divide gate 34/34, memory set 11/11; `cmp` closes the comparison-flag class (13/13) [^w14cif] | heads, embed/unembed, step core, recip bound on base, I/O, unbounded, Doom; U1–U5; MoE; `hz-int64-horizons` [^fproofs] [^hz]; **whole-run composition (fp64 base `67c15c67` and unbounded `a0edd29c` only)**: one Lean theorem (token stream == reference frames for N steps, HALT) from 8 row-interface facts, **proven** (`w14comp-lean-framecompose-r3`), glue K1–K7 on the real weights **proven** (`w14comp-glue-*`); that the network satisfies the 8 facts is a written chain over the component proofs, **not machine-checked** (C1; five smaller named assumptions) [^comp] | same, incl. signed DIV/MOD [^pclose] | heads, U1–U5, embed/unembed (`-r2`); step core **proven** (r4 split, 8 records); 153 outside cells **proven** [^mixC] | composed step, no step bound (v2) [^p64] | composed step, every step count [^p32] | step (4 shards), units, package units [^mixR] |
| Self-host speed (F: the network verifying a draft on GPU; R: the package) | v3+v4b spec GPU: one-liner 758 s, if/else 6,928 s [^spec05b]; v5i CPU 592 tok/s [^v5doom] | L2 on GPU 3,341 s (314K tok/s) [^shf]; host-free L2 2,371 s, L3b 2,495 s (361–380K tok/s) [^shhf] | L2 on GPU 3,481 s (301K tok/s); selfio L2 2,363 s (488K tok/s) [^shf]; host-free L2 2,656 s, L3b 2,568 s (340–351K tok/s) [^shhf] | host-free L2 1,737.6 s (519K tok/s, GPU) (`frames_mixed-plan_selfhf_gpu_hf_l2.json`) [^mixW8] | L2 15,989 s [^shl2] | L2 24,783 s; L3b 14,865 s [^shl2] [^shl32] | L2 10,721 s; L3b 10,560 s (1 worker × 2 threads) [^w8rt] |
| Step anatomy | 35 tokens per step; stock KV cache 24 KiB per token (*derived*) [^kv] | 35 tokens per step; the frame-end row computes the step, the other 34 decode their position and emit one byte or marker [^census2] | same | same | no token stream | same | same |

Side note (mx, not a canonical model): the macro-instruction machine `llmvm-fp64-mx` cuts E1M1 from 19.09M to
7.39M steps per frame (old image), step **proven** (`rt2-mx-step-z3`, 316/316), 13.13 fps on 2 GPUs through
the ported pipeline [^rt2].

### 3.1 Speed: three different things, kept apart

*[draft — AI-written, pending review]* Rebuilt 2026-12-21 from the speed rows that used to sit in the main table
(their per-round history is in [^fns] … [^fns11] and `FRAMES_DOOM_FAITHFUL.md` §3.11–§3.25). Three different
computations are timed here and they must not be read as one scale:

* **(1) The network generating on its own** (the plain loop): one forward per token, the network's own argmax fed
  back, nothing proposed from outside. This is the checklist computation run the slow way.
* **(2) The network verifying a draft** (teacher-forced on a GPU): an untrusted draft proposes the token stream, the
  network evaluates long causal chunks of it, and every emitted token must equal the network's own argmax; the first
  mismatch stops the run. Still the token-level network, still "verified by the network"; faster than (1) because the
  steps are checked in parallel instead of generated one after another.
* **(3) A ported step function re-checks every step.** A Rust/CUDA/C copy of the fp64 (or fp32 / mixed) machine's
  step, flat memory, equal to the package by test battery. **This is not the network** and no row of (3) is a network
  rate.

A fourth kind, the runtime packages' own step code (R columns), is listed separately at the end; it is neither the
network nor the port.

**(1) The network generating on its own (plain loop).**

| | 0.5B | fp64 F | fp32 F | mixed F |
|---|---|---|---|---|
| tokens per second, plain loop | GPU B=1: Hugging Face generate 18.6–22.8 tok/s; lean loop 30.8–31.6; lean loop with a CUDA graph 283–318; CPU lean 38–41; onnxruntime 31–36 (4 threads) [^tp05] [^onnx05] | 358 tok/s = 10.2 steps/s (CPU, 1 thread) [^fspeed] | 245 tok/s (CPU, 1 thread) [^fspeed] | **not done** (CPU per-token) |
| longest plain-loop run | Doom boot run 4: 313 tok/s average (*derived*: 19,644,720 tokens in 62,670 s, stopped by owner decision) [^v5doom] | — | — | — |

**(2) The network verifying a draft on the GPU** (every emitted token == the network's argmax; seeded runs start from a
host copy of the reference checkpoint's memory, fed in as store frames).

| workload | fp64 F | fp32 F | mixed F | 0.5B |
|---|---|---|---|---|
| Doom title boot → HALT (3,568,231,241 tokens, evaluator v2) | 3.10M tok/s, 1,153 s decode [^fdf] | 3.07M tok/s, 1,161 s [^fdf] | 1.56M tok/s, 2,294 s (plan, shared GPU) [^mixP] | **not done** (boot stopped by owner decision) |
| Faithful E1M1 image `b0737433`, at the start (evaluator v2, 2026-12-18/19) | 0.0067 verified fps (script 1–25; 139–160 s per frame); walk_7 / combat_7 0.0096–0.0101 [^fdf] [^fdx] | 0.0081–0.0104 [^fdf32] [^fdx] | 0.0072–0.0084 [^mixW8] [^fdc] | — |
| Faithful image, best now | **1.89** verified fps one GPU (script 1–25, evaluator v14, loop v4) [^fns13]; 0.165 before (v9 path) [^fns8] | **5.41** on one GPU and **7.75 / 7.59** on two GPUs by decode span (7.52 / 7.35 with warm-worker start-up) on a quiet machine, walk_7 1–110, 110/110 frames == refvm, evaluator v14; 3.80 and 7.01 / 5.56 on the shared machine (§3.27, §3.28) [^fns13]; 3.46 on one GPU (script 1–25, v13) [^fns11] | **2.31** verified fps one GPU (script 1–25, v14) [^fns13]; 0.158 before (v9 path) [^fns8] | — |
| **Fewer-steps images (opt-in, not canonical), best now** — `e8d9b910` 3.61M / `ff751b71` 3.24M steps per walk_7 frame | **v14: one GPU 6.93–7.76 / 6.96–8.55; two GPUs 12.9–14.5 / 16.0 by decode wall, 11.5–13.6 / 14.6–15.0 with warm-worker start-up** (walk_7 1–110, 110/110 frames; quiet machine, §3.28: one GPU 7.69 / 8.58–8.61, two GPUs 14.5–14.7 / 16.2–16.3; 7.63 against 0.693 on the recorded scripted 1–10 stream) [^fns13]; before v14: 0.693 one GPU (v9, `e8d9b910` scripted); 0.985 two GPUs (v8, decode) [^fns6] [^fns7] | **one GPU 21.46 / 23.75; **With a persistent worker pair started on a quiet machine (sixth window, 2026-12-24, 15:14–15:20; persistent pair `PERSIST=1 NS15_LIVE_DRAFT=1`, merged 2026-12-24, gates 40 / 40 PROVEN): frames 1–110 at 39.67 / 38.72 fps on `e8d9b910` and 42.38 / 43.52 on `ff751b71` by decode wall, 37.08 / 36.42 and 39.06 / 40.48 with warm-worker start-up, and — through the same workers — 39.30 / 39.53 fps with 16 GB and 35 GB of memory held resident around them (36.48 / 35.87 with start-up), where fresh workers started under 16 GB give 31.75; start-up through a pair 0.20–0.28 s, the back-to-back long-run hang fixed** (`FRAMES_DOOM_FAITHFUL.md` §3.32). Fresh workers: two GPUs on a quiet machine (2026-12-24, fifth window: queue frozen, nothing else running, memory mostly free, the leaked blocks removed): **walk_7 frames 1–110: `e8d9b910` 38.97 / 38.18 / 37.94 fps by decode wall and `ff751b71` 35.82 / 43.15 / 38.38 — three consecutive runs at 35 or more on both images**, each device at 95–98 % of the one-GPU rate (20.0–20.5 / 21.6–23.2 fps); with warm-worker start-up 32.61 / 31.27 / 32.16 and 30.88 / 35.85 / 30.79; over frames 1–1099 (550 / 549 per GPU, seam at 550 equal) **53.45 / 51.81** fps on `e8d9b910` and **58.01 / 57.12** on `ff751b71` by decode span / with start-up; with 16 GB of memory held resident the 110-frame run gives 31.75 (recovers to 37.8 within two runs of the release)** (v14; earlier windows gave 28.0–37.5 on the heavy 110 frames: 31.4–35.2 on 2026-12-23, 32.2–40.8 and 28.0–31.2 on 2026-12-24 — §3.28; what the rate follows is resident memory and the allocator's state, §3.31; `FRAMES_DOOM_FAITHFUL.md` §3.28, §3.31; 38.1–38.5 / 40.6–41.8, 33.7–34.2 / 35.9–36.5 in the three runs of 2026-12-22, §3.26, not reproduced in 32 later runs that night; v13: 13.52 / 14.99 and 24.44 / 26.83 [^fns11]) | **v14: one GPU 7.15–9.22 / 9.60–10.35; two GPUs 16.7–17.4 / 18.9–19.0 by decode wall, 15.5–16.2 / 17.4 with warm-worker start-up** (walk_7 1–110, 110/110 frames; 9.18 against 0.641 on the recorded scripted 1–10 stream; quiet machine, §3.28: one GPU 9.29–9.30 / 10.37–10.38, two GPUs 17.5–17.6 / 19.5–19.6; the gate comparison on both devices re-run in round 14, every static check and every negative control passed — 31 of 31 gate controls after the one that §3.28 found uncaught was shown to be vacuous and replaced by one removed cell per float32 part, §3.30) [^fns13]; before v14: 0.641 one GPU (v9); 1.053 two GPUs (v9, decode, contended) [^fns7] | — |
| self-host L2 (compiler compiles itself, ~0.9–1.05G tokens) | 314K tok/s (3,341 s); host-free 361–380K [^shf] [^shhf] | 301K; selfio 488K; host-free 340–351K [^shf] [^shhf] | 519K (1,737.6 s) [^mixW8] | — |
| other | chunked CPU verify 29–41× the plain loop [^fspeed] | — | GPU teacher-forced 0.89–1.57M tok/s per chunk (`ec3f93d1`) [^mixF] | speculation B=1 515–1,096 tok/s; 3,893–7,939 tok/s at 64 lanes [^tp05]; v5 runner with eviction + speculation 712–840 tok/s (CPU, 1 thread) [^v5] |

Caveats on the fp32 best row, all from `FRAMES_DOOM_FAITHFUL.md` §3.25: **fp32 is the only network near realtime** (since round 13, evaluators v11–v14 exist for fp64 and mixed too, at 6.9–10.4 fps on one GPU, `FRAMES_DOOM_FAITHFUL.md` §3.27: their float64 kernels cost 2.1–2.5× fp32's per step); on an **optimised Doom image** (`e8d9b910` /
`ff751b71`, same frames as the faithful image, fewer steps, opt-in word-hex frame line), not the faithful one; **seeded
at frame 0** (and frame 55 for the second GPU's segment); **replayed walk_7 keys**, not live input; the one-GPU rate is
counted from the end of the first frame (the run's whole loop took 11.5 s for 110 frames, 36.1 s with seeding and
start-up); the two-GPU "with start-up" figure uses pre-warmed persistent workers; no other GPU work during the
measurement. **The exactness standard changed in round 6** (evaluator v8, `FRAMES_DOOM_FAITHFUL.md` §3.17): before it
every residual lane of every row was computed and gated bit-identical to v2; from v8 on, specialised rows compute only
the lanes a static proof on the real weights says are read, those are gated bit-identical, and the unread lanes are
covered by the static proof (proven exactly +0 or never read), not computed. **Run-time premises** (the role one-hot,
the emission head's value range, the certificates of the attention lookups, the store's visibility rule) are checked
on every chunk, and a chunk whose premise fails is re-run on the safe path (since v13 in ≤ 2.1M-row pieces). 35 fps by decode wall is
**reached on a quiet machine on 2026-12-24**: in the fifth window (13:40–13:48: queue frozen, nothing else running, the leaked drafter blocks
removed, memory mostly free) two GPUs give **38.97 / 38.18 / 37.94 fps on `e8d9b910` and 35.82 / 43.15 / 38.38 on `ff751b71`** by decode wall,
each device at 95–98 % of the one-GPU rate; with warm-worker start-up counted 30.9–32.6 / 30.9–35.9. Earlier windows gave 28.0–40.8 on the
same frames (§3.28). **What the rate rests on (§3.31):** the host-side cost per step follows resident memory and the allocator's state, not
the code (A/B), the core sets, the GPU order, the worker index, the segment, huge pages or CPU frequency: 16 GB held resident took a 110-frame
run from 37.9–39.0 to 31.75 fps and it recovered to 37.8 within two runs of the release; filling memory *during* a run does not slow the
running workers, so it is the pages new workers and drafters get at start-up; one leaked 147 MB block per worker per run (127 of them, 19 GB)
had filled `/dev/shm` and is fixed. Operational rule: run with the machine quiet and its memory mostly free; the first runs after a pause are
the fastest, successive runs in a tight-memory window decline. **A persistent worker pair started on a quiet machine keeps its speed whatever is
loaded afterwards** (sixth window: 39.30 / 39.53 fps by decode wall with 16 and 35 GB held resident around the same pair, against 39.1–39.4
before; §3.32), and its per-run start-up is 0.20–0.28 s, so 35 fps with start-up counted is reached through a pair (five of six short runs
on `e8d9b910`, six of six on `ff751b71`; a pair's first run is the exception). The first quiet window (2026-12-23) gave
31.4–35.2 and 38.1–41.8 was measured in three runs on 2026-12-22 and not reproduced in the 38 runs of that night. Program-specialised evaluation was evaluated and not
built (≤ ~1.15×, [^fps7]).

Per-round history, fp32 one GPU, verified fps (image changes marked): v2 ~0.01 (faithful) → v3 0.021 (faithful) →
v4 0.0865 (`dd7124e4`) → v5 0.208 → v6 0.563 (`e8d9b910`) → v7 0.800 → v8 1.286 → v9 1.538 → v10 1.754 → v11 5.172 →
v12 10.34 → v13 12.5 (scripted 1–10) / 13.52 (walk_7) [^fns] … [^fns11] → v14 21.46 (walk_7, §3.26).

**(3) A ported step function re-checks every step — not the network.**

| configuration | rate | source |
|---|---|---|
| native pipeline, rule C1′ (opt-in), faithful image, walk_7 600 frames == refvm; 24 CPU verifier threads with 2 GPUs attached that checked 9,860 steps (padded) / 16,762 (compact) of 7.5·10^9 / 5.2·10^9 drafted steps per run and 0 on the lean image (`gpu[*].gpuSteps`, `contended_walk7/tp9`, `quiet/qw_c1p/tput/b8_*`); **best of two runs** (2026-12-20) | **121.7 fps** contended / **137.3** quiet; compact translation 161.5 / 178.8; lean image 187.2 / 178.1. Before the speedup on the same metric: 59.5–70.0 | [^dnf] |
| same pipeline's default rule C0–C7 (`doom_rt`), 26 scripted frames; **CPU only**: 20 verifier threads + 8 expanders, no GPU; **medians** (3 contended, 2 quiet runs) | faithful 24.7 → **40.1** contended (39.8–42.3), 30.5 → **46.7** quiet (45.2–48.2); lean 79.2 (63.3–79.7) / 73.2 (68.3–78.1) | [^dnf] |
| same, fewer-steps images, CPU only (2 verifier threads) | `ff751b71` 78.6 fps, `e8d9b910` 67.5 (same session) | [^dso3] |
| 10-minute bot soak (compact faithful) | 60,769 frames == refvm at 101.3 fps; latency p50 25.8 / p95 32.4 ms | [^dnf] |
| earlier metric (26 frames, faithful, C1′) | 63.92 contended / 75.25 quiet | [^mir] |
| browser (local build, not deployed), WebAssembly fast pass + expanders | 5.67–6.24 checked fps, frames 0–25 == native | [^bf] |
| GPU port kernels, old image, 1 GPU | fp64 6.15, fp32 5.44, mixed 6.73 fps; in-kernel 182M / 892M / 822M steps/s | [^rt2] |
| side note: macro-instruction machine `llmvm-fp64-mx` (not canonical) | 13.13 fps on 2 GPUs | [^rt2] |

**(4) The runtime packages' own step code (R columns; not the network, not the port).**

| | fp64 R | fp32 R | mixed R |
|---|---|---|---|
| serial `step()`, CPU, 1 thread | 793–810 steps/s [^bench] | 43.1–44.5 [^bench] | 73.2–77.0 (`rmixed-bench-mixed-r2`); same-session 68.9–71.4 vs fp64 720–767, fp32 39.5–42.0 [^mixP] [^w8rt] |
| sound pipelined speculation, GPU | 381K–511K accepted steps/s [^spec] | 315K–406K [^spec] | **not done** |
| Doom title boot → HALT | 1,885 s, fixed verifier [^doom64] | 1,393 s [^doom32] | 4,027 s queue wall [^mixR] |
| faithful E1M1 under the package's own verifier | 72–79 s per frame [^w8rt] | 554–581 s per frame [^w8rt] | 340–354 s per frame [^w8rt] |

## 4. Acceleration (all opt-in; no package default changed unless stated)

| technique | 0.5B | fp64 F / fp32 F / mixed F | fp64 R / fp32 R / mixed R |
|---|---|---|---|
| Incremental decode | KV loop; lean runner caches only non-zero K/V [^fast] | KV cache; fast evaluator keeps only rows that can carry weight [^fspeed] | n/a |
| KV eviction | exact (**proven**); composes with speculation [^kv] [^spec05b] | (D) + (Z) eviction **proven** exact (U4/U5); `EvictBatchRunner` == `core.Runner` bit-identical (`fdoom-*`, `fmixed-batchu-*-r2`) [^fub] [^fdoom] | n/a |
| Memory reads | attention over emitted MEM rows | exact-match attention over emitted MEM rows (latest wins by underflow margins, **proven**) | CAM cell [^mem] |
| GPU evaluator | n/a | `gpu_frames2.GpuFrameRunner2`, non-zeros only, fused kernels; int64 key defect past 2^35-row spans found and fixed (0cbb035d9); no recorded run was affected [^hz]. *(2026-12-20)* opt-in **v3** `gpu_frames3` (winner-first attention with a per-query exactness certificate in one fused kernel, incremental eviction merge, reused residual, batched support flags, masked full-row FFN parts) + pipelined verify loop: every residual lane bit-identical to v2 on corpus88 + battery for all three builds (`w8ns-gate-*` 12/12 PASS), faithful script 1–25 and lean 1–10 stream hashes == the recorded ones on all three builds; 1.84–2.2× per GPU. Two GPUs: segment-parallel with explicit VM-state seams (row split exact but no gain) [^fns]. *(round 2)* opt-in **v4** `gpu_frames4` (residual compacted by row role: 283 of 1,261 fp32 lanes on every row, the rest on step rows only; mixed's two-precision FFN sublayers in the v3 form; 699 → 109 host syncs per chunk; fused FFN activations): corpus88 + battery bit-identical to v2 on all three builds, script 1–25 / lean 1–10 stream hashes == recorded; GPU-only fp32 17.8–19.5M tok/s (v3 11.4M), peak 4.4 GiB per 2.1M rows (v3 12.0). CUDA-graph path's Doom failure diagnosed (capture on a non-current device) and fixed; gate extended to a non-current device [^fns2] *(round 3)* opt-in **v5** `gpu_frames5` (fused per-row kernels generated per build with bit-exact literal weights, fused unembedding/argmax, exact certificate for identical-key groups + fast/safe retry, fused constant-query heads, two-level memory/fetch caches, 123 → 20 host syncs per chunk; extension builds content-addressed, start-up 88 s → 0): corpus88 + battery bit-identical to v2 on all three builds on cuda:0 and cuda:1 and in forced safe-retry mode; script 1–25 / lean 1–10 / steps-opt 1–10 hashes == recorded; GPU-only fp32 43–46M tok/s (4.2M rows) [^fns3] *(rounds 4–11, 2026-12-20/21, all opt-in, no build change)* v6 (warp-split step kernels, device token check) + loop v3 [^fns4]; v7 (store-first lanes, drafter process) [^fns5]; **v8 role-specialised rows** under a static per-class proof on the real weights (`check_roles`; from here the unread lanes are covered by proof, not computed) [^fns6]; v9 opcode-class step rows (`check_steps`) [^fns7]; the fast draft: 32-byte per-step records expanded to tokens on the device (loop v4) [^fd8]; v10 step rows as generated register kernels (`check_v10`) [^fns8]; **v11** one thread per VM step, structural attention (`check_v11`, `check_front11`) [^fns9]; **v12** device-resident hash-table memory store (`check_store12` 8/8 vs the real eviction code) [^fns10]; **v13** lazy acceptance with a device-guarded store write (`check_lazy13`) [^fns11]. v10–v13 fp32 only. Rates: §3.1 (2). | n/a |
| Draft → verify | greedy chunked verify on every 0.5B workload [^tp05] | chunked sound verify (30/30 gates) [^fspeed]; GPU teacher-forced chunks with the reference as draft | sound C0–C7; C1′ (opt-in) control **proven** (`mirror-c1prime-control-z3`) [^spec] [^mir] |
| Native Doom pipeline: ported-step check (base ISA) | n/a | n/a | **measured** (2026-12-20): integer fast path of the ported fp64 step (same step: battery 136,419 fast cases 0 mismatches, lockstep 610.7M steps no difference; tampers C1′ CPU 17/17, GPU 17/17, C0–C7 11/11): 25.9 → 11.9 ns/step per CPU thread. Draft (untrusted): mirror `--opt` + PGO, faithful fast pass 14.6–15.0 → 7.1 ms/frame (PUTCHAR now in C). Compact translation (faithful 15.06M → 10.36M steps/frame) and the lean image on the pipeline. Bound now: CPU checking threads (faithful), fast pass + checking + orchestrator (lean); GPUs idle [^dnf] |
| fp16 / bf16 | **unsound** (0/11, 4/11) [^fast] | n/a | n/a |
| Mixed precision | n/a | mixed F dtype plan (864 fp32 cells at 24 bits): step core under the plan **proven** (`fmixed-stepcore-z3-plan-r4-*`); the other 153 fp32 cells (memory-query addresses, memory keys, emission gates, I/O flags) **proven** exact under the plan (`mixcells-doom-outside`; in_wrap I/O builds `mixcells-iw-{neural,tool}-outside`) [^mixC]; **evaluator that runs the fp32 cells in float32** (CPU, batched, GPU, ONNX): every residual lane bit-identical to the all-fp64 evaluation on corpus88 (CPU and GPU), all gates PASS, Doom title HALT [^mixP] | mixed R: step **proven** in the code's order (`rt2-mixed-step-z3-s*of4`) [^pclose]; the package already evaluates its fp32 cells in float32 (no plan needed); opt-in dtype audit, corpus 1,096 [^w8rt] |
| Macro instructions | n/a | n/a | side note in §3 |

d3200 was removed from the canonical set on 2026-11-23. Legacy builds, not canonical: the #923 token
pipeline, the 8-bit builds (and the July ONNX/bundle/quine work on them, `CHK2`/`CHK4`/`CHK5`), the retired
Qwen2 Doom model, the nibble VM, and the 1096 compiler-DSL model.

## 5. Open cells (the owner's list)

*[draft — AI-written, pending review]* Rebuilt from scratch on 2026-12-21 from the cells of §1–§3.1: exactly the
cells (or parts of cells) that are **pending** or **not done**, nothing else. "Does not fit", "infeasible" and
"stopped by owner decision" are kept apart from plain "not done" because no run can close them on the current build.

**Pending (running now):** none of this list. *(2026-12-24)* The wave-14 open-cell jobs (`w14oc-*`) that closed the cells marked "*(2026-12-23/24)*" below have all finished — the last was combat_7 on the faithful image under the fp32 R package verifier (`w14oc-faithful-combat7-fp32`, PROVEN 2026-12-24 12:27; `CHECKLIST_ONNX_BUNDLER_QUINE.md` §12, `FRAMES_DOOM_FAITHFUL.md` §3.29) — and the two-worker speed work of §3.31 is merged; the queue is shared and was not re-snapshotted here.
**Not done (could be run or built on the current builds):**
* **0.5B:** the C4-C runtime on the reference VM beyond program 100000 (and its I/O path there); Doom E1M1 (old or faithful image); browser demo; MoE (the stock config is dense; owner decides
  whether that satisfies "MoE").
* **0.5B certifier, open classes on `7621d7b1`** *(wave 14; `REBUILD_05B_V5_MUL.md` §8.3; both certify on the v5c
  line)*: the four 2-instruction corpus88 programs 1012, 1013, 1031, 1032 (`w14-cifs-c88-{1012,1013,1031,1032}`
  INCONCLUSIVE, −inf at every position: the L2 fetch query carries its selector on the partner lanes at the
  seed-frame rows); the four result-byte tokens of a signed DIV/MOD with a negative dividend and a non-negative
  divisor (`w14-cifs-divgate`: 25 of 34 programs; `w14-cifs-mem`: `chained`). Not attempted: a certifier run on plain
  v5 `b64acf40` or on v5i+mul `380633b4`.
* **fp64 F:** the C4-C runtime on the reference VM beyond the 5-program sample 100000–101026 (1,091 programs; one program
  takes 1–3 h there); *(2026-12-23)* the bundler gate over the whole corpus is closed (1,096/1,096); *(2026-12-23)* L5a closed (`addsi` / `cnt5` / `sum` PROVEN;
  `FRAMES_DOOM_FAITHFUL.md` §3.29); stock-Qwen2 code (softmax1 + ALiBi);
  own-forward (emulation A); host-embed (D); fitting a named host (census only); SGD stability; training from random;
  browser demo; packaging (proposal pending owner); CPU plain-loop Doom (not attempted; the GPU verify path is the
  Doom path).
* **fp32 F:** as fp64 F (the C4-C runtime on the reference VM: 5-program sample, outside a bundle; the bundler gate over
  the whole corpus closed *(2026-12-23)*, 1,096/1,096); *(2026-12-23)* ISA depth 3 on the
  unbounded build closed (`w14oc-isa-depth3-fp32-unbounded` PROVEN); the reduced-data quine gate through the C4-C
  runtime has no record.
* **mixed F:** the C4-C runtime on the reference VM beyond the 5-program sample 100000–101026 (1,091 programs); a
  bundle itself on the reference VM is closed (`w14oc-bundle-refvm-mixed-100000`); the all-fp64 graph as one streaming
  ONNX graph (it stands at 896/896, dense only; the plan graph is done, row 3); stock-Qwen2 code; own-forward;
  *(2026-12-23)* closed: L5a, ISA depth 2/3, the unseeded boot, walk_7 1–110 seeded and the whole 1,100-frame walk_7
  from the boot, the script 0–25 from the boot and the old image's script 0–25 (`FRAMES_DOOM_FAITHFUL.md` §3.29);
  host-embed; fitting a named host; SGD stability; training from random; browser demo; CPU plain-loop throughput; packaging.
* **MoE variants of the frame networks (fp64 F, fp32 F, mixed F):** the ONNX graph with the routing in the C4-C
  runtime (`c4onnx.c` has no `Equal` kernel); the MoE graphs on the dense path beyond 24 local programs per build.
  The base (non-Doom) variants of the three frame networks have no ONNX run at all.
* **Faithful E1M1 on the frame networks:** combat_7 past frame 200 on fp64 F and mixed F (fp32 F: frames 0–1099 done);
  walk_7 0–1099 from the boot (the whole trace) and the script 0–25 from the boot: done on all three frame networks, one
  token stream each (2026-12-23/24, `FRAMES_DOOM_FAITHFUL.md` §3.29); combat_7 through the fp32 R package, frames 0–60: measured (`w14oc-faithful-combat7-fp32` PROVEN TEST, 61/61);
  live keyboard input through the frame networks (all runs replay key traces; the human-facing front-end and the
  session-directory interface exist since wave 15 — `analysis/doom_live`, `DOOM_MIRROR_DRAFT.md` §22 — measured against a
  CPU mock driver and against the ported pipeline's `doom_play` through an adapter; the GPU driver's live-key mode on fp32 F is merged *(2026-12-25, `718c25528`)* with pass / fail gates on a loaded machine and no quiet-machine timing — the note at the top of this file; fp64 F and mixed F: not done).
* **Network Doom speed (§3.1 (2)): 35 fps through the network is reached by decode wall in three consecutive quiet runs on both fewer-steps
  images (2026-12-24, fifth window), and over frames 1–1099 at 53–58 fps — under conditions the machine does not keep by itself; with a
  persistent worker pair started on a quiet machine it is also reached with start-up counted on the 110-frame run (36.4–37.1 fps on
  `e8d9b910`, 39.1–40.5 on `ff751b71`) and held with 16 GB and 35 GB of memory loaded afterwards (39.3 / 39.5 fps); the hang on back-to-back
  long runs is fixed and the sustained gate passes (§3.32).** fp32,
  two GPUs: `e8d9b910` 38.97 / 38.18 / 37.94, `ff751b71` 35.82 / 43.15 / 38.38 fps, each device at 95–98 % of the one-GPU rate; with
  warm-worker start-up 30.9–32.6 / 30.9–35.9 (the stretch is not met on the 110-frame runs); long runs 53.45 / 58.01 by decode span,
  51.81 / 57.12 with start-up, 1099/1099 frames, seams equal (`FRAMES_DOOM_FAITHFUL.md` §3.31; earlier windows 28.0–40.8, §3.28). What holds the rest down (§3.31, `decomp.py` over every two-GPU run of both windows): not a stagger between
  the workers (run starts 0.00–0.04 s apart in 33 of 36 segments) but what sits inside each segment's run — the first frame at 0.21 s
  after the run start (the first chunk at 0.118 s: the next drafter's spawn sat on the main thread), the seam computation after the loop
  (0.03–0.04 s in 11 probed runs, 0.26–0.55 s in 4 of 8 unprobed ones: the drafter's page-unlocking raced it), and the seed phase
  before the run (0.3–0.7 s; a 150 MB page-lock registration in the drafter's pre-start blocked the process's CUDA calls for ~90 ms).
  The first quiet window (2026-12-23) gave 31.4–35.2 and the night's 38 runs never exceeded 35.2; 38.1–38.5 / 40.6–41.8
  (33.7–34.2 / 35.9–36.5) in three runs on 2026-12-22 (§3.26). Measured cause of the two-worker host slowdown (`wave14-netspeed-two-workers`):
  memory-system congestion from the two workers' combined traffic (per frame per worker: record decode 16 → 27–41 ms, hash 7 → 10–13 ms,
  drafter 3 → 14–19 ms on 2026-12-23; a dose–response with streaming readers on the other CCDs, 16 compute burners change nothing); that
  night's lower figures were the second worker slot running 16.7–18.9 fps in every run (not the GPU's temperature, not which GPU it
  drove), unexplained since. Start-up fixes (pooled page-locked drafter slots primed at the worker's warm-up, the drafter's shutdown after
  the seam, the next drafter prespawned by a thread, a 5 ms job poll), measured on the loaded machine only: first chunk 0.118 → 0.025 s
  after the run start, first frame 0.21 → 0.13, run start 0.305 → 0.24 s after the job. The rate's state variable is resident memory and
  the allocator's state (§3.31): 16 GB held → 31.75 against 37.9–39.0 fps, recovering within two runs of the release; it acts on the pages
  new workers get, not on running ones (a mid-run fill changed nothing); not huge pages (`NS14_THP=off` is not slower), not frequency; the
  mechanism is not identified. One leaked 147 MB drafter block per worker per run (127, 19 GB of `/dev/shm`) is fixed and checked by the
  runner. **The consequence built (§3.32):** a persistent worker pair (`runs15.sh`, `PERSIST=1`) and a persistent drafter reset in place
  for each segment (`NS15_LIVE_DRAFT=1`, `fd_reset`); through one pair started quiet, 16 GB and then 35 GB held resident gave 39.30 / 39.53 fps
  against 39.1–39.4 before (fresh workers started under 16 GB: 31.75), and a 1,099-frame run after all that 53.62; start-up per run through
  a pair 0.20–0.28 s (seed phase 0.15–0.18 s with the 0.05 s reset, first frame 0.13–0.16 s, seam 0.02 s); the hang on the second long run
  (a wait by round index over the 16,384-slot round ring, never satisfiable after a long run) is fixed with `fd_sync`, jobs time out and a run
  without an accepted result fails and stops the pair; gates: the persistent drafter 18 / 18 landed PROVEN incl. its control, the sustained
  gate (two 1,099-frame jobs back to back through one worker) PROVEN; the fix commit's set 21 / 21 PROVEN. Realtime start: the driver starts the pair
  first, on a quiet machine with its memory mostly free, after a pause, checks it with one short run, keeps it for the session. Not in these
  figures: live input, the unseeded boot; the start state's identity is not known (no no-reboot reset shown). One GPU 21.46 / 23.75 (reproduces). fp64 and mixed have evaluators v11–v14 since round 13
  (§3.27) but are not realtime: one GPU 7.7–8.6 / 9.3–10.4, two GPUs 14.5–16.3 / 17.5–19.6 by decode wall on the quiet machine, their
  kernels costing 2.1–2.5× fp32's per step (float32-exact lanes not evaluated in `float`); the mixed network's record-mode comparisons,
  loop controls and all 47 of its negative controls passed (its one uncaught control of §3.28 was vacuous — the removed cell's
  output is 0 on every IMM row — and is replaced by one removed cell per float32 part, each caught: 25 of the 31 gate controls by the comparison, 6 by a
  run-time premise only, §3.29); v14's record-mode paths are tested, not proven; the faithful image on two GPUs is measured for fp32 only (7.75 / 7.59 by decode
  span on the quiet machine; 5.41 on one GPU), and for fp64 / mixed not past scripted frame 25.
* **fp64 R:** a literal forward of the R step itself (for a stricter L5b on R).
* **fp32 R:** a literal forward of the R step; browser demo; combat_7 on the faithful image past frame 60 (frames
  0–60: **measured** 2026-12-24, `w14oc-faithful-combat7-fp32` PROVEN TEST, 61/61).
* **mixed R:** own-forward; ISA depth 2/3; host-embed; fitting a named host; stock-code (vanilla) carrier; census
  (shape, non-zero parameters); SGD stability; training from random; package fast-path throughput; browser demo; a
  literal forward of the R step; combat_7 on the faithful image past frame 60 (frames 0–60 done 2026-12-24,
  `w14oc-faithful-combat7-mixed` PROVEN).

**Cannot be closed on the current build:**
* 0.5B: self-host L2 and above (does not fit: 36,951 input rows > N_MAX 1,024 on v3); L5b (does not fit); ISA depth 3
  (`code_set_too_large`); the full-size quine (infeasible: 1,024-row input section; ~3.3·10^10 tokens, *derived*);
  positions past 2^24 without rebasing.
* The quine through the C4-C runtime at full size on fp32 F and mixed F: infeasible as built (> 19 days, *derived*:
  the runtime attends over every data row on every token); fp64 F not estimated. The reduced-data gate is done on
  mixed F (`w8mx-quine-cmodel-reduced-mini10` PROVEN).
* fp64 R / fp32 R: no runnable carrier fits a named host (static census only).

**Stopped by owner decision, not results:** the 0.5B Doom title boot (run 4, exact to 26,485,971 emitted tokens, WAD
opened, no WAD read; not to be resumed unless the owner reverses that); the CPU re-runs of the frame Doom title (fp64,
fp32) and of the old-seed frame L2 (fp64 bounded, fp32 unbounded).

**Closed since the 2026-12-19 list** (for the record): fp32 R L5b `cnt5` 771/771 (`w8rt-l5b-fp32R-cnt5`, 22:15
12-19); faithful walk_7 121/121 under the mixed and fp32 package verifiers (`w8rt-faithful-walk7-{mixed,fp32}`, 12-20
02:34 / 11:13); combat_7 201/201 under fp64 R (`w8rt-faithful-combat7-fp64`); the 0.5B C4-C runtime on the reference
VM (`w8-c4onnx05b-refvm-c0-r2`, 19:32 12-19); mixed F checklist items 7–10 and premise (H); combat_7 1–100 on fp32 F and
mixed F; the unseeded boot → walk_7 0–110 on fp64 F / fp32 F (written up, `FRAMES_DOOM_FAITHFUL.md` §3.9); *(wave 14,
2026-12-23)* the 0.5B C4-C driver's I/O input section and code paging (18/18, 4/4), the C4-C bundler on the reference VM
(`w14-c4bundler05b-refvm-100000` PROVEN TEST), and the corpus88 certifier run on the v5i line (84/88 on `7621d7b1`; the
streamed certifier got through the nine longest programs, which were KILLED_MEMORY whole-stream).; ONNX with the top-1
MoE routing on fp64 F, fp32 F and mixed F, and one ONNX graph for the whole corpus on the three frame networks
(`w14-onnx-moe-*`, `w14-onnx-single-*`; §1 rows 3 and 10) [^w14onnx].

**Closed since the 2026-12-21 list** *(2026-12-23/24, wave 14; `CHECKLIST_ONNX_BUNDLER_QUINE.md` §12)*: the bundler gates over the
whole corpus on fp64 F and fp32 F, 1,096/1,096 each (`w14oc-bundlers-{fp64,fp32}-all-{0..7}of8`); the C4-C runtime on the
reference VM beyond program 100000 on a stated sample — fp64 F 5/5 (100000, 100100, 100150, 100200, 101026), fp32 F 4/4 and
mixed F 4/4 (100100, 100150, 100200, 101026) (`w14oc-c4onnx-refvm-*`); a bundle on the reference VM on mixed F
(`w14oc-bundle-refvm-mixed-100000`); `COVERAGE_CHECKLIST.md` §G brought in line with this matrix.

**Closed since the 2026-12-21 list** (wave 14, 2026-12-23/24, branch `wave14-open-cells-gpu` [^w14ocg]): fp32 F ISA depth 3
on the unbounded build, and depth 2 + 3 on mixed F's unbounded build; L5a at the token interface on fp64 F, fp32 F and
mixed F (`addsi`, `cnt5`, `sum`); combat_7 from the boot, frames 0–200, on fp64 F and mixed F and 0–1099 on fp32 F;
unseeded script streams 0–25 on fp64 F and mixed F (fp32 F: the seeded script through v14); walk_7 from the boot
0–1099, the whole trace, on fp32 F, fp64 F and mixed F (one token stream, `5fd4d128…`); combat_7 frames 0–60 under
the mixed R package verifier (`w14oc-faithful-combat7-mixed`); mixed F walk_7 1–110 and the unseeded boot → walk_7 0–110; the old image from the boot, script 0–25,
on fp64 F, fp32 F and mixed F. Not a speed result: all on a shared box without the bench lock.

## 6. Disagreements found in this pass and how they were resolved

Rule: the queue record wins over prose; a newer result file wins over an older table in the same doc.

| # | where | disagreement | resolution here |
|---|---|---|---|
| 1 | `CLOSEOUT_2026_12_18.md` §1; the coordinator's brief | `close-c4onnx-fp64-sel-c1096-100734` listed as queued; fp64 C4-ONNX "1,095/1,096" | record PROVEN 2026-12-18 08:31 (292,916 tokens): **1,096/1,096** |
| 2 | `CLOSEOUT_2026_12_18.md` §6 | `fmixed-stepcore-z3-{plan,allfp64}-r3` "queued" | `-plan-r3` INCONCLUSIVE 08:54; `-allfp64-r3` running |
| 3 | previous matrix | ONNX F 896 / 1,032 of 1,096 | `pcl-fonnx-*-long-*` records: 1,096/1,096 both (`PROOF_CLOSE_2026_12.md` §3) |
| 4 | previous matrix | fp32 F signed DIV/MOD step core INCONCLUSIVE; Doom `-nodiv` pending | `-div-r2`, `-mod-r2`, `-nodiv` PROVEN on both fp32 builds |
| 5 | previous matrix | 0.5B `sdm-05b-l2` 18/32, 6 REFUTED | 32/32 PROVEN via `-r2` / `-r2-h*` records; the six 12-06 REFUTED records stand in the queue but are void (crash window, `PROOF_CLOSE_2026_12.md` §4) |
| 6 | previous matrix | v5+mul "unmerged"; MoE `iosets-tool` "in progress"; L5b "IN PROGRESS" on R | merged b2901d160; `fmoe-*-iosets-tool` PROVEN 6/6; L5b was built only for the F columns (R: not done) |
| 7 | `ONNX_05B.md` §3 | "full 1,096 corpus not run" | done: 1,096/1,096 (`CLOSEOUT_2026_12_18.md` §5) |
| 8 | `LLMVM_MIXED.md` §4, §5.3, §6 | `rmixed-e1m1-12frames` and the `-r2` gates "queued" | records PROVEN / PASS (§1–3 above) |
| 9 | `CHECKLIST_ONNX_BUNDLER_QUINE.md` §0, §3.1, §4, §5, §7 | unfilled placeholders (`__Q1096__`, `__REFVM__`, `__BUNDLE10__`, `__QCMODEL__`, …); §8 says long6 running and fp64 shards queued | used the records (§8 table and queue). `__QCMODEL__` (quine through the C4-C runtime, reduced data) has no record: shown as not recorded |
| 10 | `SELFSIM_L5B.md` §5.1 table vs §0 | §5.1 still says fp64u cnt5 "queued" and fp32u cnt5 "running"; §0 says PASS | result files `s4_fp64u_cnt5.json`, `s4_fp32u_cnt5.json`: `pass: true` (22,642,301,046 and 27,718,828,061 outer tokens). §0 is right |
| 11 | `HORIZONS.md` §3.3 | "L5b fp64u cnt5 (running) ~22.6·10^9 expected" | finished: 22,642,301,046 (< 2^35 span, so unaffected by the GPU key defect) |
| 12 | `SELFHOST_LEVELS.md` §2 table | L5b row lists imm2 + addsi only | cnt5 also passes on the unbounded builds (`SELFSIM_L5B.md` §0) |
| 13 | old TODO, `LLMVM_MIXED.md` | rmixed boot→HALT wall 4,019 s (script's own) | queue record `wall_s` 4,026.8; the matrix gives the queue wall |
| 14 | old TODO "Known limits" | bounded fp64 memory lost past 2^34 − 24 rows (proof bound) | `HORIZONS.md` pins it exactly: exact at d ≤ 2^34 − 1 (tested), weight 1 proven on [0, 2^34 − 2] |
| 15 | old matrix vs `FRAMES_DOOM_FAITHFUL.md` | Doom title live cache "~977K rows" | not a conflict: the old figure was the CPU run at 416M tokens; at HALT on GPU it is 2,909,342 rows |
| 16 | `PROOF_CLOSE_2026_12.md` §3 vs `CLOSEOUT_2026_12_18.md` §1 | longest stream 293,295 tokens vs program 100734 "292,916 tokens" | resolved (follow-up pass): same program, different counts. 293,295 = the Doom-variant prompt (379 tokens, fetch24) + 292,916 emitted tokens, the length `onnx_export.py` filters on; 292,916 = emitted tokens only, the count every result file and the 0.5B ONNX record use. Note added to `PROOF_CLOSE_2026_12.md` §3 |
| 17 | §1 row 10, §2 "Vanilla implementation", §3 ONNX row (mixed F) | ONNX "896/1,096", "200 not done" | §1 row 3 and records `fmixp-onnx-c1096-*of4` + `fmixp-onnx-long-*of2` (PROVEN TEST): **1,096/1,096** under the plan |
| 18 | §1 row 2, §3 number format (mixed F) | "every run evaluated the whole network in float64; the plan was never executed" | superseded by the mixed-precision evaluator (`LLMVM_MIXED.md` §5.5, `fmixp-*` records): the fp32 cells run in float32 |
| 19 | §3 Whole ISA, Proofs (mixed F) | step core "pending" | §2 and the 8 r4 records (`fmixed-stepcore-z3-{plan,allfp64}-r4-*`, all PROVEN 12-18 09:27–09:54): **proven** |
| 20 | §3 Corpus row (mixed R) | "not done (88/88)" | `rmixed-corpus1096-{0..3}of4` (274 each) and `w8rt-mixed-dtype-audit-c1096-*of8` (137 each): **1,096/1,096**. Both record sets read INCONCLUSIVE by design ("shard passed"; the shards are a disjoint cover) |
| 21 | §1 row 6, §3 KV row (mixed F) | "no run past 10M tokens on `1b63ba67`"; "no long run" | `title_mixedplan_gpu.json`: 3,568,231,241 tokens to HALT, 2,909,342 cached rows; E1M1 walk_7 41.7·10^9 tokens |
| 22 | §1 rows 7–8 (fp64 F, fp32 F); old TODO item 8 | fp64 "a bundle on the reference VM not done"; fp32 bundle passes "only with the `__heap_ptr` preset"; "code fix recommended, not made" | `hp-bundle-refvm-fp64-100000` and `hp-bundle-refvm-fp32-100000` PROVEN (TEST) without any preset, using the opt-in `above_data` loader of commit 2aa6cb4be (`CLOSEOUT_2026_12_18.md` §2.2). The default layout is unchanged; making `above_data` the default is an owner decision |
| 23 | §1 row 6, §3 Doom title (0.5B); old TODO "running"; `COVERAGE_CHECKLIST.md` §G item 6 | 0.5B Doom boot run 4 "pending / running", 20,419,173 tokens at 08:51 | `REBUILD_05B_V5_UNBOUNDED.md` §12.6 final record: stopped by owner decision 2026-12-18 17:44, 26,485,971 emitted tokens exact, WAD opened, no WAD read. Fixed in all three places |
| 24 | §2 self-host and §3 Doom title (fp64 F, fp32 F); old TODO; `COVERAGE_CHECKLIST.md`; `FRAMES_DOOM_FAITHFUL.md` §2, §6; `SELFHOST_LEVELS.md` §11 | CPU re-runs of the title and the old-seed L2 "running / pending" | stopped by owner decision; removed from "running" everywhere; not results |
| 25 | `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.3 vs record | 0.5B reduced quine printer "158 printed bytes" | record `w8-quine05b-printer-reduced-plain` and `gates/quine05b_reduced_plain.json`: **164** bytes. Doc corrected |
| 26 | §1 row 1 (mixed R) vs `TODO_2026_12_18.md` / `LLMVM_MIXED.md` §2.1 | "472,412,784 float32 ops … 0 differ" vs "0 of 468.7M shadowed ops differ" | both right, different counts: summed over the 8 records, 472,412,784 ops outside the islands (all float32), of which 468,712,662 were shadow-re-evaluated, 0 differ. Cell reworded |
| 27 | records `w8rt-mixed-selfhost-l2-r2`, `-l3b` | result line says "L2 fp32 runtime" for a mixed-runtime claim | not a conflict: the driver is run as `--machine fp32` with `LLMVM_RUNTIME=mixed`; the result files record `runtime: mixed`, `lane_vm_class: MixedFullISAVM` (`SELFHOST_LEVELS.md` §13) |
| 28 | `FRAMES_DOOM_FAITHFUL.md` §3.5 | lean fp32 "0.0125 verified fps" vs 10 frames / 814.6 s wall = 0.0123 | not changed: the doc defines its rate over frames 1 → last; noted only |
| 29 | §3 MoE row (mixed F), 12-19 matrix | "not done" | §1 row 10 and records `w8mx-moe-check-allfp64`, `w8mx-moe-check-plan-h` PROVEN: MoE variant `d9005919` **proven**. Cell fixed (2026-12-21 pass) |
| 30 | §3 "ONNX runtime in C4 C" row, 12-19 matrix | mixed F "not done"; 0.5B cell without the reference-VM result | §1 row 7 and records `w8mx-c4onnx-native-*`, `w8mx-c4onnx-refvm-100000` PROVEN (mixed F 1,096/1,096 native + 1 program on the reference VM); `w8-c4onnx05b-refvm-c0-r2` PROVEN 2026-12-19 19:32 (0.5B). Row fixed |
| 31 | §3 faithful-image row (fp64 F) vs `FRAMES_DOOM_FAITHFUL.md` §3.22, §3.25 | `ff751b71` "not run through the network" | true for the fp64 network only; the fp32 network ran it (10/10 at 1.940 verified fps in round 8; walk_7 1–110 at 14.99 in round 11). Reworded |
| 32 | `TODO_2026_12_19.md` "Running now" | `w8rt-l5b-fp32R-cnt5`, `w8rt-faithful-walk7-{mixed,fp32}` "running" | records PROVEN: 2026-12-19 22:15, 2026-12-20 02:34 and 11:13. `TODO_2026_12_21.md` lists nothing running |
| 33 | blog "Self-hosting, by level" table and "What is not done" | fp32 package L5b "`cnt5` not run" | `w8rt-l5b-fp32R-cnt5` PROVEN (771/771, 791,966,516 outer steps). Blog fixed |
| 34 | blog, two paragraphs (Self-hosting; Bundling) | the 0.5B C4-C runtime on the reference VM "in progress" | `w8-c4onnx05b-refvm-c0-r2` PROVEN (176/176 tokens, stdout == native, 50,452 s; the first run REFUTED by the VM's unsigned division in `f32_sqrt`, kept). Blog fixed |
| 35 | blog "What is not done" | runtime / bundler / quine "not done … on llmvm-mixed"; "llmvm-mixed has no MoE variant" | records `w8mx-*` (items 7–10 closed 2026-12-19). Blog fixed |
| 36 | blog, Long Division section | "since been replaced by the log-sink divide" | false for the 0.5B (radix-16 long division in layers 2–23, `REBUILD_05B_V2.md`, `AUTONOMOUS_DIVIDE_05B.md`) and for fp32 (32-round restoring division); true for fp64 and mixed. Blog fixed |
| 37 | blog, Doom on the frame networks | combat_7 "through frame 100 on float64 and 60 on float32"; unseeded boot "write-up pending" | combat_7 1–100 on all three networks (`FRAMES_DOOM_FAITHFUL.md` §3.10, result files `e1m1_combat7_{fp32_100,mixedplan}_gpu.json`, `exact: true`, 100/100); the unseeded run is written up in §3.9. Blog fixed |
| 38 | blog speed table and "What is not done" | ported step function "64–75 fps", "roughly 5,000–10,000 times faster than the network" | `DOOM_MIRROR_DRAFT.md` §20 (121.7–187.2 fps under C1′, walk_7 600 frames) and §3.25 (the network: 24.44 / 26.83 verified fps on two GPUs on a fewer-steps image; 3.46 on one GPU on the faithful image). The ratio is now ~3× on the fewer-steps image (port CPU-only 78.6 fps on `ff751b71` vs the network 26.83 on two GPUs) and ~35–50× on the faithful image (port 121.7–178.8 vs the network 3.46 on one GPU), *derived*, different hardware configurations; not thousands. Blog fixed |
| 39 | `FRAMES_DOOM_FAITHFUL.md` §3.25 one-GPU rate vs result file | 13.52 verified fps vs `walk110_fin.json` loop wall 11.5 s for 110 frames (9.6 fps), 36.1 s with seeding | not a conflict: the field is `verified_fps_frames_after_first` (frames 2–110 over the time after frame 1), the doc's definition since §3.4; the two-GPU "with start-up" figure (`wall_all_s` 4.9 s) uses pre-warmed served workers. Both stated in §3.1's caveats |
| 40 | `PROOF_CLOSE_2026_12.md` §3 | kept cache "peaked below 1,000 rows on every program" | that doc's own result files `analysis/proof_close/onnx_long_{fp64,fp32}_{0,1}of2.json` and the wave-14 files peak at 1,270 rows (programs 100750, 100754, 100766, 100772, 10,361 tokens each); the longest stream (100734) peaks at 893. The sentence holds for the longest stream only. `CHECKLIST_ONNX_BUNDLER_QUINE.md` §11.3 gives the numbers from the files; the older doc is not edited |
| 41 | `FRAMES_E1M1_MOE.md` §5; `COVERAGE_CHECKLIST.md` §G item 10 | "ONNX of the MoE routing itself" not done | `w14-onnx-moe-{fp64,fp32,mixedplan}-c1096-{0..3}of4` PROVEN (TEST): 1,096/1,096 on all three MoE builds with the routing in the graph; route-mutant controls REFUTED 0/11, as intended. Both places updated 2026-12-23 [^w14onnx] |
| 42 | `COVERAGE_CHECKLIST.md` §G (12-18 text) vs this matrix; `TODO_2026_12_21.md` To do 1–2 | §G still listed as open what the 12-21 matrix had closed (mixed R corpus, mixed F float32 evaluation and ONNX long streams, I/O-build ONNX, mixed F print / stdin sets, faithful E1M1 on fp32 F / mixed F and under the R packages, mixed F step core r3, L5b on R and mixed F, mixed F quine and MoE) | §G rewritten against this matrix on 2026-12-23 (wave 14): every row cites its matrix cell; the wave-14 results it adds are in `CHECKLIST_ONNX_BUNDLER_QUINE.md` §11. Fixed |

## Footnotes (2026-12-18)

[^cl]: `CLOSEOUT_2026_12_18.md` §1–6 and the records it names: `io05b-gpu-gate-neural` PROVEN (TEST) 17/17,
    998,742 tokens, 2026-12-18 07:24; recfib `v4-recfib-lean-cpu-{727,730,735,741,746,749}` and
    `ogmul-recfib-lean-cpu-*` 6/6 each; v5i+mul+cmp edge set 10,200 + 10,202 (`~/c4_runs/v5_mul/gates/n_edge_{a,b}.json`);
    bundle on the reference VM §2.1 (local; `~/c4_runs/closeout/bundle_refvm_fp32_100000_heapfix.json`) and §2.2
    (`hp-bundle-refvm-{fp32,fp64}-100000` PROVEN TEST, opt-in `above_data` loader, no preset).
[^onnx05]: `ONNX_05B.md` §1–2 (graph, float caveat, every-20th gates) and `CLOSEOUT_2026_12_18.md` §5
    (full corpus: `onnx05b-v5c-c1096-{0..11}of12` 1,089 programs + `onnx05b-v5c-c1096-{728,732,734,737,743,745,747}`;
    coverage check `analysis/closeout/onnx05b_coverage.py`: 1096/1096, 2,819,436 tokens, missing []). The
    I/O builds need a per-row position mask input (`ONNX_05B.md` §3).
[^fonnx]: `PROOF_CLOSE_2026_12.md` §3: dense `fonnx-{fp64,fp32}-c1096-{0..3}of4-r2` (896 each), streaming
    `pcl-fonnx-{fp64,fp32}-long-{0,1}of2` (101 + 99 each; 1,235,881 + 1,156,429 tokens). The host only selects
    kept rows (support + proven-exact eviction). fp32 also 1,032 at ≤ 8,000 tokens dense
    (`fonnx-fp32-c1096-*of4`). TEST, not proof. Graph op list: `FRAMES_E1M1_MOE.md` §5.
[^c4onnx]: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §3, §8; `CLOSEOUT_2026_12_18.md` §1–2. The corpus runs use the
    native gcc `-m32 -O2 -fwrapv` build of the C4-C source (`softfloat.c + exp64.c + c4onnx.c`); the claim is
    tokens equal to the reference and to onnxruntime, not bit-equal logits. fp64 records: `obq-c4onnx-fp64-sel-c1096-{0,1,3}of4`
    (274 each), `close-c4onnx-fp64-sel-c1096-2of4-short` (273), `close-c4onnx-fp64-sel-c1096-100734` (PROVEN
    2026-12-18 08:31, 7,116 s). `obq-c4onnx-fp64-sel-c1096-2of4` NO_RESULT_LINE (per-program timeout; record kept).
[^w8]: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9 and `ONNX_05B.md` §4 (branch `wave8-05b-onnx-bundler-quine`); result files
    `~/c4_runs/w8_05b_obq/gates/`. TEST records, not proofs; exact on these runtimes (onnxruntime 1.23.2 / the C4-C soft-float
    runtime's own summation order), not proven for every order.
[^w14drv]: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.6, `ONNX_05B.md` §5, `IO_05B.md` §7 (branch `wave14-05b-certifier`);
    result files `~/c4_runs/w14_cert/driver/gates/`. TEST records (`w14-c4onnx05b-io-{asm-argv,print-*,stdin-*}`,
    `w14-c4onnx05b-paging`, `w14-c4onnx05b-regress-every100{,-r2}`, `w14-c4onnx-regress-{fp32,fp64}-every100`,
    `w14-c4onnx05b-refvm-probe512`, `w14-c4bundler05b-identity-{0..3}of4`, `w14-c4bundler-identity-{fp32,fp64,mixed-plan}`,
    `w14-c4bundler05b-refvm-100000`), all PROVEN: the C4-C runtime's own summation order, not every order.
[^w14cif]: `REBUILD_05B_V5_MUL.md` §8 (branch `wave14-05b-certifier`); result files `~/c4_runs/w14_cert/`. Records
    `w14-cifs-c88-<id>` (84 PROVEN, 4 INCONCLUSIVE), `w14-cifs-c88-<id>-v5c`, `w14-cifs-divgate` and `w14-cifs-mem`
    (INCONCLUSIVE: 9/34 and 10/11 programs certify), TEST `w14-cifs-compare-*` PROVEN 5/5. A PROVEN record certifies
    every emitted token of that program for every execution in F′ (A4 narrowed to exact-max softmax on the two readout
    heads, lemma RDO range [33, 2^24)); INCONCLUSIVE means the bound was too weak at the listed positions, never a
    wrong token.
[^bq]: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §4, §5, §8; `analysis/checklist_obq/quine{,64}_gpu_full.json`,
    `quine{,64}_{native,refvm}.json`. The C4-C bundler takes the listing printed by the c4 compiler
    `system_prompt.c`; it does not compile C itself. Bundle on the reference VM: `CLOSEOUT_2026_12_18.md` §2.1
    (stdlib `__heap_ptr` at 0x20000 lies inside the bundle's data segment; preset to 0x1000008).
[^mixF]: `LLMVM_MIXED.md` §5 and `CLOSEOUT_2026_12_18.md` §6. Records on `1b63ba67`: `fmixed-heads-r2`,
    `-unbounded-check-r2`, `-embed-unembed-exh-r2` PROVEN; `-battery-r2` 1,334/1,334; `-negdiv` 272/272;
    `-c1096-*of4-r2` 4 × 274; `-c88-row{16773216,2147483653,1099511627783}-r2` 88/88 each;
    `-batchu-c88-*-r2` 88/88; `-io-gate-r3` 1/1; `-iosets-tool-r2` 6/6; `-onnx-c1096-*of4-r2` 896/896.
    `fmixed-stepcore-z3-{plan,allfp64}` REFUTED (on `ec3f93d1`, a network defect, fixed), `-r2` INCONCLUSIVE,
    `-plan-r3` INCONCLUSIVE (2026-12-18 08:54), `-allfp64-r3` running at the time; r4 split PROVEN in both configurations (8 records). GPU chunks: §5.4 (pre-fix build,
    same cells and shape).
[^mixP]: `LLMVM_MIXED.md` §5.5 (2026-12-18, branch `mixed-precision-evaluator`): the mixed-precision
    evaluator (`core.Compiled(plan=...)`, kind `mixed-plan`); weights and fingerprint unchanged (`1b63ba67`).
    Records: `fmixp-vs64-c88-*of4`, `fmixp-batchu-c88-*of4`, `fmixp-c1096-*of4`, `fmixp-battery`, `fmixp-negdiv`,
    `fmixp-gpu-c88-*of2`, `fmixp-onnx-c1096-*of4`, `fmixp-onnx-long-*of2`, `fmixp-neural-io-*`, `fmixed-neural-io-*`,
    `fmixp-io-gate`, `fmixp-iosets-tool`, `rmixed-corpus1096-*of4`, `rmixed-bench-*-r2`; Doom title
    `analysis/llmvm_mixed_plan/title_mixedplan_gpu.json` (detached run, not a queue record).
[^w8rt]: *[draft — AI-written, pending review]* Wave 8, branch `wave8-runtime-mixed-selfhost-l5b-doom`; wave 8b (2026-12-20, branch `wave8b-runtime-longruns`: fp32 R L5b cnt5, walk_7 on fp32 R / mixed R, combat_7 on fp64 R; resumable runs) queue records `w8rt-*`, results `analysis/runtime_w8/results/`. Dtype audit: `LLMVM_MIXED.md` §2.1. Self-host on mixed R: `SELFHOST_LEVELS.md` §13. L5b on R: `SELFSIM_L5B.md` §7. Faithful image on the packages: `DOOM_PORT_FIDELITY.md` §5.5. These verify the packages' step code; "verified by the network" does not apply to the R columns.
[^mixC]: `LLMVM_MIXED.md` §5.6 (2026-12-18, branch `proof/mixed-cells-inbuild-inventory`): the 153 fp32
    cells outside the step-core slice, by group (119 step-row query-address/io-flag, 26 memory-key, 8 emission-gate),
    PROVEN exact under the dtype plan in any summation order: `mixcells-doom-outside` (`1b63ba67`),
    `mixcells-iw-{neural,tool}-outside` (`610c8e98` / `9583209d`); the mixed builds' own reciprocal lemma
    `mixcells-{doom,iw-neural,iw-tool}-recip`. In_wrap mixed step core PROVEN in both configurations:
    `mixcells-iw-{neural,tool}-stepcore-{plan,allfp64}-{nodivmod,divmod}` (`HORIZONS.md` §2.4).
[^mixW8]: `LLMVM_MIXED.md` §5.7 (2026-12-18, branch `wave8/mixed-frames-closeout`), all under the mixed-precision plan on `GpuFrameRunner2` (cuda:1), every token checked: host-free chain `SELFHOST_LEVELS.md` §12.3 (`analysis/selfhost_levels/results/frames_mixed-plan_*_gpu_hf_*.json`, I/O build `08271248`); E1M1 `FRAMES_DOOM_FAITHFUL.md` §3.6 (`analysis/frames_doom_faithful/e1m1_*_mixedplan_gpu.json`, `1b63ba67`); L5b `SELFSIM_L5B.md` §6 (`c4_min/selfsim_l5b/results/{native_gate_mixpu_1096,s3_mixpu_*,s4_mixpu_*}.json`, `13c24264`); fp64 F walk_7 1–80 `FRAMES_DOOM_FAITHFUL.md` §3.7 (`e1m1_walk7_fp64_gpu.json`). Detached GPU runs, not queue records.
[^mixH]: `LLMVM_MIXED.md` §5.10 (2026-12-19, branch `proof/mixed-premise-h`): premise (H) of the dtype plan (every residual lane below float32 max / 4 on every row; dense, fast and routed evaluations) PROVEN on `1b63ba67`, `d9005919`, `08271248`, `e9fdcdd8`, `610c8e98`, `9583209d` (`ph-mixed-*` records; `proofs/check_premise_h.py`: lemmas on the DIV/MOD island's remainder/quotient lanes by structure + check_recip + plan exactness + Z3 per sign case, then skip-aware intervals; negative controls refuted); MoE under the plan unconditional `w8mx-moe-check-plan-h`.
[^mixW8b]: `LLMVM_MIXED.md` §5.8–5.9, `CHECKLIST_ONNX_BUNDLER_QUINE.md` §10, `FRAMES_E1M1_MOE.md` §4.5 (2026-12-19, branch `wave8-mixed-obq-moe`): queue records `w8mx-*`, result files `analysis/w8_mixed_obq/` (MoE: `moe/`).
[^w14onnx]: *[draft — AI-written, pending review]* `CHECKLIST_ONNX_BUNDLER_QUINE.md` §11 (2026-12-23, branch `wave14-onnx-single-moe`): `w14-onnx-single-{fp64,fp32,mixedplan}-c1096-{0..3}of4` and `w14-onnx-moe-{fp64,fp32,mixedplan}-c1096-{0..3}of4` PROVEN (TEST), 274 programs each, 1,096/1,096 programs and 2,819,436 tokens per gate, one streaming-KV graph per build (opset 17, standard operators; the MoE graphs add `Equal` for the router's step-row test). Negative controls `w14-onnx-ctl-routemutant-{fp64,fp32,mixedplan}-c1096-every100` REFUTED, 0/11 programs pass, as intended. Result files `analysis/w14_onnx/gates/`; union and corpus check `analysis/w14_onnx/coverage.json` (0 missing, 0 extra, against the corpus itself). onnxruntime 1.23.2, CPU, optimisations off, this box: exact there, not proven for every summation order. Builds: the Doom variants and their MoE variants (opt-in).
[^mixR]: `LLMVM_MIXED.md` §2–4: package tests 88/88 and the 200,225-pair cell battery; `rt2-mixed-units`,
    `rt2-mixed-step-z3-s{0..3}of4`, `mixed-pkg-units` PROVEN (the step shards ran on the research copy
    `c4_min/mixed_precision/machine.py`, byte-identical to the package code modulo the module name); self-host
    L1 `analysis/selfhost_levels/results/fp32_l1_mixed.json`; `rmixed-doom-boot-halt`, `rmixed-e1m1-12frames`
    PROVEN (TEST, fixed sound verifier, frozen package copy `llmvm-mixed-frozen-0b4081066`).
[^hz]: `HORIZONS.md` headline, §1 table, §2.3 (I/O cases), §5 (queue `hz-*`: `hz-int64-horizons` PROVEN;
    `hz-{fp64,fp32,mixed}u-c88-*` 9/9 and `hz-{fp64,fp32,mixed}doom-c88-*` 9/9 PASS; `hz-fp64doommoe-c88-row2p62m1000`
    PASS; `hz-fp64b-c88-row2p53m1000` REFUTED as a planned negative control), §6 (0.5B).
[^l5b]: `SELFSIM_L5B.md` §0, §5; result files `c4_min/selfsim_l5b/results/s4_*.json` (fp64 imm2 3,163,212,396 and
    addsi 8,889,897,276 outer tokens on the bounded build; fp64u cnt5 22,642,301,046, 5,950 s; fp32u imm2
    3,626,336,771, addsi 10,764,047,946, cnt5 27,718,828,061, 6,527 s; fp64 bounded cnt5 REFUTED at token
    17,180,474,436). Local GPU runs, not queue jobs.
[^shf]: `SELFHOST_LEVELS.md` §2, §11, §11.1, §11.2 (`results/frames_fp64_self_gpu.json`, `frames_fp32_self_gpu_unb.json`,
    `frames_fp64_{oneliner,ifelse,loop}_gpu_l3a.json`; fp32: `frames_fp32_selfio_gpu_unb_libcc4.json`,
    `frames_fp32_{oneliner,ifelse,loop}_gpu_unb_l3a.json`, 816,411 / 3,439,381 / 3,933,756 tokens exact, exits 42 / 10 / 45). L3a links C1 with compiler32's symbol table for four
    addresses (host assist). The CPU re-runs are independent checks, started before the GPU results.
[^fdf]: `FRAMES_DOOM_FAITHFUL.md` §0, §2, §3 (`analysis/frames_doom_faithful/`). Doom variants, unbounded,
    (D)+(Z) eviction, GPU `cuda:1` shared. CPU runs: `~/c4_runs/frames_doom/{fp64,fp32}/log.jsonl`, `bad: null`.
[^fdf32]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.5 (`e1m1_faithful_fp32_gpu.json`,
    `e1m1_walk7_fp32_gpu.json`, `e1m1_lean_fp32_gpu.json`), branch `wave8/fp32-frames-l3a-e1m1`; same evaluator and checkpoints as the fp64 runs,
    nothing changed in the build.
[^fdc]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.10, branch `wave8-doom-combat100`
    (`e1m1_combat7_fp32_100_gpu.json`, `e1m1_combat7_mixedplan_gpu.json`): seeded once at frame 0 as [^fdx]; frame hashes,
    token positions and stream hash == the fp64 combat_7 1–100 run.
[^fns]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.11, branch `wave8-doom-netspeed`: GPU
    evaluator v3 (`gpu_frames3.py`, `cuda/ns3.cu`) and pipelined verify loop (`fast_verify.py`); gates `netspeed_gate.py`
    (queue `w8ns-gate-{fp32,fp64,mixed-plan}-s{0..3}of4`, TEST PASS); two GPUs `fast_segments.py` (seams) and
    `fast_verify2.py` (row split). Not realtime: ~0.02 verified fps per GPU on the faithful image.
[^fns2]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.12, branch `wave8-doom-netspeed2`:
    evaluator v4 (`gpu_frames4.py`), the CUDA-graph device fix, the steps-opt image through the networks; gates
    `w8nsv4b-gate-*`, `w8ns-gate-graph-cuda1-*` (queue TEST). ~400× (one GPU) / ~235× (two GPUs) from 35 fps.
[^fns3]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.14, branch `wave8-doom-netspeed3`:
    evaluator v5 (`gpu_frames5.py`, `gen5.py`, `lsm.py`, `cuda/ns5.cu`), long-lived segment workers; gates `w8ns3f-gate-*`
    (queue TEST, both GPUs + safe retry). ~170× (one GPU) / ~100× (two GPUs) from 35 fps.
[^fns4]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.15, branch `wave8-doom-netspeed4`:
    evaluator v6 (`gpu_frames6.py`, `gen6.py`, `cuda/ns6.cu`) and verify loop v3 (`fast_verify3.py`: asynchronous
    prediction checks, a request's input rows at the head of the next chunk, printf requests inside a chunk with a device
    visibility check), opt-in; gates `w8ns4-*` (queue TEST: corpus88 + battery on both GPUs + safe retry, merge gates and
    controls). On the fewer-steps image `e8d9b910` (127M tokens per frame), *derived* gap to 35 fps: ~62× (one GPU, fp32),
    ~35× (two GPUs).
[^fns5]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.16, branch `wave8-doom-netspeed5`:
    evaluator v7 (`gpu_frames7.py`, `gen7.py`, `cuda/ns7.cu`: store-first lanes instead of the zero fill, per-entry
    certificate scores, generated unembedding with an exact quadratic-readout fast path, one-kernel flag-cache commit),
    the drafter in a spawned process with page-locked shared-memory slots (`draft_proc.py`), numpy seeding, persistent
    segment workers (`e1m1_faithful gpu-serve`, `fast_segments --serve`), all opt-in; gates `w8ns5-*` (queue TEST:
    corpus88 + battery on both GPUs + safe retry with NaN-poisoned storage, store-first / merge / weight-flip controls,
    unembedding check). On `e8d9b910` (127M tokens per frame), *derived* gap to 35 fps: ~44× (one GPU, fp32), ~26× (two GPUs).
[^fns6]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.17, branch `wave8-doom-netspeed6`:
    role-specialised rows — `proofs/check_roles.py` (per build, on the real weights: per row class the cells not
    evaluated / provably ±0, the lanes provably 0, the lanes a reader needs, the unembedding candidates; mask verifier;
    negative controls refuted; queue `w8ns6-roles-*` PROVEN) and evaluator v8 (`gpu_frames8.py`, `gen8.py`,
    `cuda/ns8.cu`: per class only the needed cells, in registers; step / unclassified rows through v7); float32-exactness
    proofs for fp64 / mixed (`proofs/check_f32lanes.py`, `w8ns6-f32lanes-*` PROVEN; not used by an evaluator); native-slot
    draft and native host decode; all opt-in; gates `w8ns6-*` (queue TEST). On `e8d9b910` (127M tokens per frame), *derived* gap to 35 fps: ~27× (one GPU, fp32), ~14× (two GPUs, walk_7).
[^fns8]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.22, branch `wave8-doom-netspeed8`:
    evaluator v10 (`gen10.py`, `gpu_frames10.py`, opt-in `--ev v10`): the step rows of a chunk as four generated
    kernels (one thread per step row, lanes in registers) under the intersection of the END role mask and v10's 13
    opcode classes; `proofs/check_v10.py` (queue `w8ns8-v10mask-fp32`) PROVEN with negative controls; gates `w8ns8-*`
    (queue TEST, `netspeed_gate10`). fp32 only: fp64 / mixed run v9's path in the v10 runner (sink cells / two-part
    plan). *Derived* gap to 35 fps: ~20× one GPU; the two kernel families alone cost ~52 ns per step against a 15.7 ns
    two-GPU budget; ~20 A5000s at the reached rate by segment-parallelism (throughput, not latency).
[^fns7]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.20, branch `wave8-doom-netspeed7`:
    opcode-class step rows — `proofs/check_steps.py` (per build, on the real weights: per opcode the step cells provably
    ±0 under a runtime-checked OPC one-hot premise; per opcode family the computed cells and live lanes; verifier;
    negative controls refuted; queue `w8ns7-steps-*` PROVEN) and evaluator v9 (`gpu_frames9.py`, `gen9.py`,
    `cuda/ns9.cu`: per-(step run, class) kernels; the memory cache's commit in per-entry kernels; no per-chunk
    materialisation of the memory cache); all opt-in; gates `w8ns7-*` (queue TEST). On `e8d9b910`, *derived* gap to
    35 fps: ~23× (one GPU, fp32). The per-step bound is now the CPU dispatch of the dense path and the step rows'
    attention lookups / entry bookkeeping, not the step FFN.
[^fns9]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.23, branch `wave9-doom-netspeed11`:
    evaluator v11 (`gen11.py`, `gpu_frames11.py`, opt-in `--ev v11`; loop v4 records mode `NS11_REC=1`), fp32 only.
    Static proofs `w9ns11-v11static-fp32` and `w9ns11-front11-fp32` PROVEN (queue, negative controls refuted); gates
    `w9ns11*` (`netspeed_gate11`, per-class coverage in every record). 35 fps remains 6.8× (one GPU) away; the bound is
    the memory cache's bookkeeping and the per-chunk cost at tool requests, not the network's evaluation (13.9 ns/step).
[^fns10]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.24, branch `wave10-doom-netspeed12`:
    evaluator v12 (`gpu_frames12.py`, `htstore.py`, `cuda/ht12.cu`, `gen12.py`; opt-in `--ev v12`), fp32 only. Store
    algorithm vs v2's rules `w10ns12-store12-*` 8/8 PROVEN (bounded exhaustive, real eviction code and parameters);
    `check_v11` / `check_front11` re-PROVEN on the frozen commit; gates `w10ns12*` (`netspeed_gate12`: every recorded
    lane and cache state == v2, the store's table mapped to v2's cache state; 10 controls caught per GPU; merge gates
    incl. the visibility-violation control). Bound now: the network's kernels (12.7 ns/step), the request chunks'
    input-row feeds through the dense path (~21 ms/frame), per-chunk fixed cost.
[^fns11]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.25, branch `wave11-doom-netspeed13`:
    evaluator v13 (`gpu_frames13.py`, opt-in `--ev v13`, loop v4 records mode), fp32 only, v12's kernels unchanged.
    `w11ns13-lazy13-static` (the store-write guard, real sources) PROVEN; `check_v11` / `check_front11` re-PROVEN;
    gates `w11ns13*` (`netspeed_gate12 --ev v13` 4 shards per GPU + safe-retry shards, controls on both GPUs, merge gates,
    the guard test on the real store, loop controls: rollback / piecewise retry exact, three controls caught).
[^fns13]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.27, branch `wave14-netspeed-fp64-mixed`: evaluators v11–v14 on the fp64 `cc937c27` and mixed `1b63ba67` frame networks (type-generic kernels, the sink cell inline, the float32 parts of mixed's sublayers); walk_7 1–110 on `e8d9b910` / `ff751b71`, seeded at frames 0 and 55, replayed keys, every frame == refvm, stream hashes == round 11's; measured on a shared machine on 2026-12-23 (the queue's CPU jobs and another agent's runs on cuda:1), so the ranges are wide.
[^fd8]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.21, branch `wave8-fastdraft`: the draft for
    the through-the-network path as fast pass + expanders (`fastdraft.c`, `gen_fastpass.py`: the frame program compiled
    to C with `frref.c`'s semantics, a store log per round, a recording mirror for the expanders), per-step records
    expanded to tokens and compared with every prediction on the device (`cuda/fdx.cu`, `fast_verify4.py`), host decode
    from the records, native printf for the tools (host's checked against `doom_frames.printf`); all opt-in. Draft
    inputs / chunk boundaries == round 6's on `e8d9b910`, `ff751b71` and the faithful image; through v9: `e26b99eb…`,
    `8c883187…`; wrong record rejected at its index; tampered seam rejected. The draft is no longer a bound (one
    drafter ~330–400M steps/s; two at once ~200M each, ≥ 3.5× beyond 10× today's verify rate, *derived*); the stream hash
    (~34 core-ns per step of sha256) is the largest host item.
[^fps7]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.18, branch `wave8-progspec`: partial evaluation of the frame network on the static Doom program evaluated and rejected. Block profile of `e8d9b910` scripted frames 1–10 (top block 40.7% of 36.3M steps, 38 blocks 80%); taint analysis on the real fp32 spec: 21 of 1,283 step cells depend on (code, PC) only (opcode decode gates data, so fixing the PC prunes rather than folds); timing-only knock-out of all step FFN runs + the fetch sublayer: 84–92 → 73–80 ms per 8.4M-row chunk. No evaluator, build or default changed.
[^dso]: *[draft — AI-written, pending review]* `DOOM_STEPS_OPT.md`, branch `wave8-doom-steps-opt`: opt-in `src/c4opt.py` (default compiler output unchanged, 1,096/1,096 listings identical; optimized corpus 1,096/1,096 identical on the reference VM) and hot-loop rewrites; frame gates 26/26 scripted, walk_7 / combat_7 1,100/1,100 each. Not canonical.
[^dso2]: *[draft — AI-written, pending review]* `DOOM_STEPS_OPT.md` §8, `FRAMES_DOOM_FAITHFUL.md` §3.13, branch `wave8-doom-steps-opt2`: word-hex frame line (printf `%08x`; host decoders `--wordhex` / `LLMVM_DOOM_WORDHEX=1` / `REFVM_WORDHEX=1` / `C4_DOOM_FRAME_FMT=word`), rotated colormap, FixedMul rewrite (battery + Z3 PROVEN), visplane / seg-loop rewrites; gates 26/26 scripted (both translations), walk_7 / combat_7 1,100/1,100; corpus 1,096/1,096 and default listings unchanged. Not canonical.
[^dso3]: *[draft — AI-written, pending review]* `DOOM_STEPS_OPT.md` §9, branch `wave8-doom-steps-opt3`: ×8 span loop with rotated flat copies (x term one shift; Z3 PROVEN), column / seg-loop / visplane / memcpy / R_GetColumn rewrites, constant-address frame-line printf arguments, opt-in c4opt level 3 `kconst` (corpus 1,096/1,096, torture 38/38, negative controls caught); gates 26/26 scripted (both translations), walk_7 / combat_7 1,100/1,100; default listings unchanged. Native pipeline, CPU only (`doom_gpu --gpus none`, 2 verifier threads; a ported step function re-checks every step, not the network): 26/26, walk_7 600/600 == refvm, 78.6 fps (`e8d9b910` 67.5 in the same session). Remaining room in steps per frame ~1.2× (*derived*, §9.5). Not canonical.
[^fdu]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.9, branch `wave8-doom-unseeded`
    (`e1m1_boot_walk7_{fp64,fp32}_gpu.json`, `compare_boot_vs_seeded_walk7_{fp64,fp32}.json`): from the program prompt,
    no seed or reference checkpoint; frames 1–110 have the same hashes and token positions as the seeded runs. mixed F:
    `e1m1_boot_mixedplan_gpu.json` (frames 0–1).
[^fdx]: *[draft — AI-written, pending review]* `FRAMES_DOOM_FAITHFUL.md` §3.8, branch `wave8-doom-frames-ext`
    (`e1m1_walk7_fp64_110_gpu.json`, `e1m1_combat7_fp64_100_gpu.json`, `e1m1_combat7_fp32_gpu.json`, `e1m1_walk7_fp32_110_gpu.json`,
    `e1m1_boot_fp64_gpu.json`); same driver and evaluator as [^fdf]; every frame run except the boot run is seeded once at
    frame 0 from a host copy of the reference checkpoint's memory. ~0.01 verified fps (~100 s per frame): not realtime.
[^fid]: `DOOM_PORT_FIDELITY.md` §1 (image sha256 `b0737433…`, 580,533 instructions, 38 patches). Making it the
    canonical E1M1 image is an owner decision.
[^w14ocg]: *[draft — AI-written, pending review]* Branch `wave14-open-cells-gpu` (2026-12-23). Doom on the frame
    networks: `FRAMES_DOOM_FAITHFUL.md` §3.27, results `analysis/wave14_open_cells/results/e1m1_*_gpu.json` (+ logs),
    cross-run check `xcheck.py`, boot-vs-seeded `compare_boot_vs_seeded_walk7_mixedplan.json`; all unseeded runs
    `--ckpt boot`, cuda:1, fp64 / mixed through evaluator v9 + loop v3, fp32 through v13 + loop v4; shared box, no
    bench lock (rates are not speed measurements). ISA depth 2 / 3 on the unbounded builds: `SPEC_FRAMES.md` §4.2.1,
    queue records `w14oc-isa-depth{2,3}-*` PROVEN (tamper control REFUTED as intended). L5a on the frame networks:
    `SELFHOST_LEVELS.md` §14, queue records `w14oc-l5a-*` (addsi, cnt5, sum × fp64 / fp32 / mixed) PROVEN (tamper
    control `w14oc-l5a-fp32-pshli-tamper-ctl` REFUTED as intended); `results/queue_verdicts.json` has the 17 records
    (the seventeenth: `w14oc-faithful-combat7-mixed`, combat_7 frames 0–60 under the mixed R package verifier, PROVEN).
[^dnf]: `DOOM_MIRROR_DRAFT.md` §20 (a ported step function re-checks every step, equal to the package by battery;
    flat memory; not the network computation; results `analysis/doom_realtime/results/mirror/faster/`) and §21
    (native gcc Doom as the draft: scoped, not prototyped; a free draft would add +0 % on the faithful image and
    ≤ +15 % on the lean image at today's checking rate, *derived*).
[^mir]: `DOOM_MIRROR_DRAFT.md` §19 (faithful image; port verifier, flat memory; equal to the package by battery,
    not the network) and §13–15 (old image, 41.02 fps contended). Proof `mirror-c1prime-control-z3` PROVEN.
[^rt2]: `DOOM_REALTIME_2.md` §1, §4–6: base ISA one GPU fp64 6.15, fp32 5.44, mixed 6.73 fps (old image);
    in-kernel fp64 182M, fp32 892M, mixed 822M steps/s; mx 13.13 fps on 2 GPUs. `rt2-mx-step-z3` PROVEN.
[^pclose]: `PROOF_CLOSE_2026_12.md` §1 (fp32 DIV/MOD step cores), §2 (`rt2-mixed-step-z3` shards), §3 (ONNX),
    §4 (0.5B L2 signed setup).
[^sdm05b]: `PROOF_CLOSE_2026_12.md` §4 (`sdm-05b-l2-*of32`: 18 first-run + 3 `-r2` + 11 shards as `-r2-h{0,1}`
    halves, all PROVEN on `c92176ac`); `CLOSEOUT_2026_12_18.md` §4 (`sdm-05b-l23-r2`, `-gpu-corpus88-r3`,
    `-cpu-battery`, `-gpu-edge`); `sdm-05b-gpu-464`, `-battery5200`, `sdm-05b-l12` (2026-11-25).
[^v5mul]: `REBUILD_05B_V5_MUL.md` (merged b2901d160): v5c+mul `78075c1e`, v5i+mul `380633b4`: corpus 1,096/1,096
    each, DIV/MOD 464, 5,200, edge 20,402, jumps (v5i+mul 16.7M 182/184), proofs re-run PROVEN;
    `v5mul-cif-divgate-1of4` PROVEN. corpus88 CIF on v5c+mul 71/79 PROVEN (8 comparison-flag class,
    `CLOSEOUT_2026_12_18.md` §3). Research `cmp`: v5c+mul+cmp 24/24 proofs, v5i+mul+cmp 29/29, corpus 1,096/1,096
    each (§4.5). Non-zeros v5c 863,971, v5i 891,634 (§1).
[^v5doom]: `REBUILD_05B_V5_UNBOUNDED.md` §12 (merged 51925de4): v5i-tool `ea314623`; `05b-v5c-paging-regress` 6/6,
    `05b-v5c-tool-gate-r2` 5/5; long input 3,608,501 tokens; self-host one-liner 935,796 tokens at 592 tok/s.
    Doom boot §12.6: runs 1–3 diverged on host paging bugs (fixed); run 4 (`--rebase-above 16,000,000`, "rebase: host
    re-rotates cached keys; pending owner ruling") **stopped by owner decision** 2026-12-18 17:44, final record §12.6:
    756,742 steps, 26,485,971 emitted tokens exact, WAD open reached at step 728,686, 10 tool calls == reference, no WAD
    read; `~/c4_runs/v5c_input/doom/doom_v5_rebase.{ck,log}`.
[^fc1096]: Base `mpframes-{fp64,fp32}-c1096-*` (`MINPARAM_35BYTE_FRAMES.md` §4, 2,819,436 tokens); I/O §10;
    unbounded + eviction [^fub]; signed `sdm-frames-{fp64,fp32}-c1096-*of8`; Doom `fdoom-*-c1096-{0..3}of4`;
    MoE `fmoe-*-c1096-{0..3}of4`.
[^moe]: `FRAMES_E1M1_MOE.md` §4: `fmoe-fp64-check` / `-r2` PROVEN; `fmoe-fp32-check` REFUTED (checker interval
    overflow), `-check-r2` PROVEN; battery 1,334/1,334, corpus 1,096, `fmoe-*-iosets-tool` 6/6 each.
[^fio]: `MINPARAM_35BYTE_FRAMES.md` §10: neural asm + argv 6/6, print 6/6, stdin 6/6, tool 5/5, `tool_cat_file`
    1/1, corpus 88/88 and 1096/1096; `mpfio-*-heads`, `-embed-unembed-exh`, `-stepcore-z3-r2/r3`,
    `mpfio-fp64-*-recip-bound` PROVEN.
[^fdoom]: `FRAMES_DOOM.md` §1–6 and `PROOF_CLOSE_2026_12.md` §1: `fdoom-{fp64,fp32}-heads`, `-unbounded-check`,
    `-embed-unembed-exh`, `-battery`, `-c88-row*`, `-batchu-c88-*of4`, `-io-gate-r2`, `-iosets-tool`,
    `fdoom-fp64-recip-bound`, `fdoom-fp64-stepcore-z3`, `fdoom-fp32-stepcore-z3-{nodiv,div-r2,mod-r2}` PROVEN.
[^e1m1]: `DOOM_REAL_VERIFY.md` §0.1 (old image, fp64 Doom build, frames 1–3, seeded once from the frame-0
    checkpoint); fp32 GPU gate §3.1.
[^census2]: `MINPARAM_35BYTE_FRAMES.md` §2, §9; `FRAMES_DOOM.md` §2; `LLMVM_MIXED.md` §5.1.
[^fpkg]: `MINPARAM_35BYTE_FRAMES.md` §9, `FRAMES_UNBOUNDED_EVICTION.md` §8.
[^fproofs]: `MINPARAM_35BYTE_FRAMES.md` §5, §10; [^fub]; [^fdoom]; [^moe]; `SELFHOST_LEVELS.md` §2 note
    (`batch_unbounded_check`, 149/149).
[^shl32]: `SELFHOST_LEVELS.md` §2 `[^l3b32]`, `[^l4r32]`.
[^shhf]: *[draft — AI-written, pending review]* `SELFHOST_LEVELS.md` §12 (branch `selfhost-frames-l3b-l4`): self-contained compiler source `c4_min/minparam_frames/selfhost_hostfree.c`, so no host link step (no symbol table, site rewriting, data-length patch or stdlib append). Host roles left: the c4 loader (signed-24 imm decode, `abi.tag_syscalls`), data / stdin rows, prompt building, routing, parsing the decimal listing. Every token == reference (`gpu_frames2.GpuFrameRunner2`, cuda:1); results `analysis/selfhost_levels/results/frames_*_gpu_hf_*.json`.
[^ffemu]: `MINPARAM_35BYTE_FRAMES.md` §4; `SPEC_FRAMES.md` §4.2, §6.
[^emu05]: `EMULATION_05B.md`; L5a `cnt5` on v3: `SELFHOST_05B_LEVELS.md` §5.1.
[^io05b]: `IO_05B.md` §0; proofs `io05b-p1/p2/p3-*` PROVEN.
[^doom32]: `FP32_DOOM_AND_SGD.md` §1 (fixed verifier, 2026-11-25).
[^sgd32]: `FP32_DOOM_AND_SGD.md` (SGD sections, battery only).
[^fspeed]: `MINPARAM_35BYTE_FRAMES.md` §6; `SPEC_FRAMES.md` §3, §6; `DOOM_REAL_VERIFY.md` §3.1.

[^blogev]: *[draft — AI-written, pending review]* `BLOG_EVIDENCE_2026_12_23.md` §1 (branch `wave14-blog-evidence`): `examples/blog_examples_frames.py`, `gpu_frames2.GpuFrameRunner2` on cuda:0, teacher-forced causal chunks; single runs (TEST); results `analysis/blog_evidence/results/`. The same doc: memory-head margins of the 0.5B `7621d7b1` on corpus88 (§3a), its one-ulp basin (§3b), and the sources of the blog draft's history claims (§2).
[^gen15]: *[draft — AI-written, pending review]* `GENERALITY_2026_12_24.md` (branch `wave15-generality`, off `minflop-canonical` `f4be85375`): sources, C4IMG32 images, key files, tools and result files under `analysis/doom_generality/`; the stock `e1m1_faithful gpu` / `fast_segments` drivers with `--compact --wordhex`, seeded at a frame-0 reference checkpoint, 16.8M-row chunks unless said; the rule and its error are in that doc §4.

## Footnotes carried over (2026-11-25 / 2026-12-05)

[^census]: `examples/clever_fp64_machine_census.py` and queue `test-minparam-census` (11-23: fp64 21/217/444,
    fp32 26/332/2418); `docs/FP64_VS_FP32_AND_PYTHIA_FIT.md`.
[^v2]: `REBUILD_05B_V2.md` §1, §3; merge a07f1a1f.
[^pkg05]: `release/llmvm-qwen05b` 906e88d1 (v2 card); v4 package 29530e9a (`COVERAGE_CHECKLIST.md` §G). Not merged,
    not uploaded.
[^fp64v2]: `FIX_FP64_HORIZON.md` §2–5, merge de299fe8; re-gates `fp64h-*` all PASS.
[^pkg32]: `release/llmvm-fp32` 218b8934, verified 88/88.
[^van]: `VANILLA_MINPARAM_QWEN2.md` (a28384f7). Failures `loop_sum_0/1` at step 377. The carrier is the vendored
    pre-END-park engine, not a d64-shaped model.
[^sdiv]: `SIGNED_DIVMOD.md`: fp64 v3 sign cells PROVEN; `sdm-pkg-fp64-corpus1096`; battery 1,276/1,276; Doom
    title and E1M1 12/12 without the signed-divide bridge. fp32 v2: `sdm-pkg-fp32-{mag,restore}` PROVEN. Frame
    builds with `signed_divmod=True`: `dee00d9b` / `997d312c`.
[^div05]: The edge set is from 967356b8.
[^c05]: 11-24 96be2f83: 1,065 plain + 31 with compaction, on v1 5bccf8bb (`analysis/corpus1096_05b/`).
[^c64]: `SPECDECODE_E2E_THROUGHPUT.md`; fixed-verifier re-runs `svfix-rerun-corpus-fp64/-fp32`; fp64 v2
    `fp64h-corpus-perstep-s0..3`.
[^age]: `PROOF_05B_MEMORY_READ_PATH.md`, `REBUILD_05B_V2.md` §2, `KV_EVICTION_05B.md`; compaction
    `AUTONOMOUS_VM_LONGRUN.md`, `PROOF_05B_COMPACTION.md`.
[^embed]: `ZOO_HOST_EMBED_VALIDATION.md`; checklist E.
[^sgd]: `SGD_FULLISA_ATTRACTOR.md`.
[^doom64]: boot→HALT 6abc37a5; fixed verifier `svfix-rerun-doom-boot-halt` (97,552,051 accepted, stdout `f2a03561`,
    title line `2e883404`, 1,885 s); v2 `fp64h-doom-boot-halt`; E1M1 `svfix-rerun-e1m1-12frames` PROVEN (434,534,400
    steps); serial plain run `analysis/doom_fp64_continuous/result_2026-12-17.json` (205,302 s, resumed 3 times).
    Driver-side, not cells: the byte-coherent memory shim, the I/O boundary, ABI translation.
[^web]: `WEB_CANONICAL_DEMO.md` (merge dcbfee5c). It is not a transformer forward.
[^bf]: `BROWSER_FAITHFUL.md` (branch `wave8-browser-faithful-doom`); results `analysis/doom_realtime/results/browser_faithful/`. Not the network; the network's rate on this image is the faithful-image row (0.0067–0.0125 fps).
[^live]: `DOOM_MIRROR_DRAFT.md` §22 (branch `wave15-live-front`); code `analysis/doom_live/`, results `analysis/doom_live/results/` (the `doom_play` run in `doom_play_e2e/`, the sustained sessions per key source, `gpu_driver_sessions/`; §22.6). The mock's fps are the mock's chosen rate, not any pipeline's; the `doom_play` figures are 4 threads on a contended box, not a speed measurement.
[^p05]: `REBUILD_05B_V2.md` §4; `PROOF_LEDGER_2026_11_24.md` §3; REFUTED `ca-cif-ordercex-divgate-posfirst/-negfirst`.
[^p64]: `PROOF_LEDGER_2026_11_24.md` §1, `PROOF_CA_mpstep.md`; v2 `fp64h-op-fp64-*` 36/36, `fp64h-units-fp64`,
    `fp64h-compose-v2`; DIV64 `minparam-div64-s0..7`.
[^p32]: `ca-mpstep-step-fp32` (172/172), `ca-mpstep-compose`, `ca-mpstep-units`, `ca-mpstep-camfetch-r3`.
[^fit]: `CANONICAL_MODELS.md` zoo fits (static) and `ZOO_HOST_EMBED_VALIDATION.md`.
[^tp05]: `SPEC_05B_EVERYWHERE.md` §2, §3, §8 (contended GPUs, rates vary ~2× run to run).
[^bench]: `analysis/bench_variants/cpu_2026_11_18.json`.
[^spec]: `SPECULATION_ALL_MODELS.md` §1, §3; `FIX_SPEC_VERIFIER_SOUNDNESS.md`.
[^kv]: `KV_EVICTION_05B.md` (merge 78cc1448), on v2; proofs `kvevict05b-*`. 24 KiB per token = 24 L × 2 kv heads
    × 64 × (K+V) × 4 B.
[^fast]: `CANONICAL_FASTPATHS.md` §1–2, §6; `ca-opt-05b-lean-support-v2`.
[^mem]: The CAM cell's read semantics (latest write wins; never-written reads 0) come from its code: an exact-match
    gate and a hard argmax over matching rows (`PROOF_OPTIMIZATIONS.md` O1′; `PROOF_BYTE_MEMORY.md`;
    `ca-mpstep-camfetch-r3`). R columns only.
[^og]: `REBUILD_05B_ORDER_GAPS.md` §1–5; `ogmul-mul-order-free`, `ogmul-npz-provenance` PROVEN.
[^v5]: `REBUILD_05B_V5_UNBOUNDED.md` §1–8 (v5c), §10 (v5h), §11 (v5i), §12; `05b-v5hio-selbank-*` 16/16, readouts
    8/8, memcam, `05b-v5iio-l0g0-veto` PROVEN.
[^comp]: `COMPOSITION_THEOREM.md`: `analysis/composition/FrameCompose.lean` (`whole_run`, `halts`, `mem_log`, `regs_inv`,
    `Model.model_facts`); `proofs/check_compose.py` K1–K7 (35 cells that no earlier proof covered, incl. the
    reciprocal's 9 nibble cells over all b < 2^32; the program-gather heads' fractional rows); base build N ≤ 490,853,404
    steps (*derived* from the 2^34 − 24 row memory horizon), unbounded + eviction no step bound; open: C1–C6 there.
[^fub]: `FRAMES_UNBOUNDED_EVICTION.md`: `a0edd29c` / `514959f5`; U1–U5 PROVEN (`fub-*-unbounded-check`); long runs
    3/3 (10,749,621 tokens each).
[^shl1]: `SELFHOST_LEVELS.md` §2 (one-liner / if-else / loop; code and data == compiler32).
[^shl2]: `SELFHOST_LEVELS.md` §2, §3.1.
[^shl3]: `SELFHOST_LEVELS.md` §2 (`[^l3r]`, `[^l4r]`).
[^shl5]: `SELFHOST_LEVELS.md` §6. L5b was built only for the frame networks (`SELFSIM_L5B.md`).
[^sh05l]: `SELFHOST_05B_LEVELS.md` §0–§6.
[^spec05b]: `SPEC_05B_EVERYWHERE.md` §5, §6, §8.
[^tfu]: `TRAIN_FOLLOWUPS.md` §1–3; `TRAIN_BYTEEXACT_FROM_RANDOM.md`.
[^of]: `OWNFORWARD_SELFEMU.md`, `FIX_SPECVERIFY_AND_OWNFORWARD.md`; `fixsv-ownforward-tv` PROVEN;
    `rp-fp64v2-ownforward-array-r2` PROVEN (TEST, v2, 2026-12-18).
[^d23]: `test-fp64-selfemu-depth2`, `test-fp64-selfemu-depth3-machine`, `test-fp32-selfemu-depth2`;
    `svfix-rerun-selfemu-fp32`, `svfix-rerun-selfemu-fp64-r2` PROVEN.
[^w14oc]: *[draft — AI-written, pending review]* `CHECKLIST_ONNX_BUNDLER_QUINE.md` §12 (2026-12-23, branch `wave14-open-cells-cpu`):
    queue records `w14oc-*` (author `wave14-open-cells-cpu`; TEST jobs, 1 thread each, in a frozen worktree of
    `minflop-canonical` ce8a9c65c); result files `analysis/w14_open_cells/` (`results/`: one file per item with every
    shard and program's verdict line verbatim; `queue_records.json`: the done records verbatim). The queue was frozen
    23:25–23:46:30 that night; the wall times of the jobs running then include the 21.5-minute pause.
