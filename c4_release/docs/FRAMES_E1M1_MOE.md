# E1M1 gameplay on the 35-byte frame networks; MoE-expert organisation; ONNX export

*[draft — AI-written, pending review]*

Branch `feat/frames-e1m1-moe` (worktree `/home/alexlitz/c4_wt/frames-e1m1-moe`), off `minflop-canonical`
with `feat/frames-doom` merged. Code: `c4_min/minparam_frames/` (`doom_e1m1.py`, `e1m1_reference.py`,
`e1m1_lanes.py`, `moe.py`, `onnx_export.py`, `proofs/check_moe.py`), `analysis/frames_e1m1/`
(`lean/build_lean.py`, `moe_work.py`; results). Queue jobs ran from the frozen worktree
`/home/alexlitz/c4_wt/frames-e1m1-q`.

Everything here is **opt-in**. The default builds keep their fingerprints (fp64 Doom `cc937c27`, fp64
base `67c15c67`, fp32 Doom `8b5d4fe1`), and the title program's translation is unchanged (`f39bd534`).
No package under `hf_release/` was touched. The frame networks are the Doom variant of
docs/FRAMES_DOOM.md: fetch24, ext_io, tool I/O, signed DIV/MOD and unbounded positions with eviction.
That variant is itself not yet approved by the owner.

## 0. Short answer

| | result |
|---|---|
| E1M1 frame reference, original image `34e412e3` | **26/26 frames == committed c4vm32 hashes**: 709,320,010 steps, frame 0 at step 231,919,048 |
| tokens per E1M1 frame (original image) | **19.21M steps ≈ 672M tokens** (frames 1–25: 18.85–19.48M steps) |
| network lanes (fp64 Doom build `cc937c27`, CPU evaluator, eviction on): from the start | **exact**: 30,016 steps, 1,050,560 tokens |
| lane seeded from the frame-0 checkpoint | **exact**: 30,016 steps, 1,050,560 tokens; seed 613,276 memory frames (21.5M tokens, 656 s) |
| lane seeded from step 150M (WAD loading) | **exact**: 60,006 steps, 2,100,210 tokens, 2 tool requests, 852 mid-run input rows |
| live KV rows | 894,438 fetch + 1.75M–2.13M memory + ~40 others (§2.4) |
| lean image (different program image; no new opcodes) | **9.2–9.5M steps ≈ 330M tokens per frame** (fix0+out+mem+loop, compact), frames 0–3 == committed; each change alone in §3 |
| MoE organisation | proven (queue) fp64 `68fc2cb9` and fp32 `3adb06f6` (§4); routing removes **42% of FFN units** per step row on E1M1's opcode mix; weights: 14% including router, 40% excluding (§4.3) |
| ONNX | the frame network exported from standard ONNX ops runs in onnxruntime: corpus 1,096 **896/896 pass on fp64 and fp32** (programs ≤ 3,000 tokens; 200 longer ones not checked) |

## 1. E1M1 on the frame network

### 1.1 Program

`doom_e1m1.load_program()` translates the E1M1 image of the realtime pipeline
(`analysis/browser_webgpu/web/doom_interactive_level32.c4img`, sha256 `34e412e3…`, 574,721 c4vm32-ABI
instructions) with `doom_frames.prepare`. That is the title program's ABI translation plus result stubs,
with no signed-divide bridge (the frame builds divide signed). Result: 894,438 frame instructions, translation sha256
`2ae52471…`.

One change from the title program. E1M1's level load delivers more than 2^20 input rows: 1.89M by
frame 0. The stubs' cursor word at 0xD00000 then lay inside the delivered rows, and Doom died with
"W_ReadLump: short read". For E1M1 the cursor word is at **0xBFFFFC**, just below the input section.
The title program keeps 0xD00000, so its translation is unchanged. `Ref` asserts on every step that
Doom's own code never touches [0xBFFFFC, 0xE00000) and that no delivery reaches the cursor word.

### 1.2 Keyboard feed

fd-0 READ is a tool request like the WAD reads. The host answers it from a pending buffer, using the
rule of the realtime pipeline: the Rust `io.rs` `Host`, and `c4_min/doom_indefinite/common.Host`,
which was gated against the committed hashes.

1. Batch 0 is pending at the start.
2. When a frame line ends on the host's own stdout, the batch for the next frame becomes owed. A frame
   line is at least 100,000 characters with a hex prefix. Stdout holds the PUTCHAR bytes the network
   emitted plus the printf text the tool formatted.
3. The next fd-0 read takes its bytes from the pending buffer, then appends the owed batch.

The scan runs lazily at each fd-0 read. That is equivalent, because the owed batch only matters at the
next read. Frame bytes are the 64,000 decoded pixels; the hash is sha256 over them.

### 1.3 Reference result

`python -m c4_min.minparam_frames.e1m1_reference --frames 26 …` → `analysis/frames_e1m1/reference.json`:

- 26/26 frames equal the committed hashes, including frame 8, the first frame with a key event.
- HALT never occurs.
- From step 150M on (the run resumed there after a restart, for the opcode histogram):
  - requests: READ 93 and LSEEK 66;
  - 3,336,314 PUTCHAR output frames, which is the hex output.
- Steps between consecutive fd-0 reads, i.e. per game tic and frame:
  - frame 0's read is at step 231,919,048;
  - frames 1–25 take 18.85M–19.48M steps each, mean ≈ 19.1M;
  - so ≈ 668M–682M tokens per frame at 35 tokens per step.

  The canonical (bridged) pipeline measures 19.09M.

**Reserved input positions after 26 frames.** 1,910,455 of the 2^21 − 1 = 2,097,151 reserved input
rows are used: 35,280 data rows plus 1,875,175 delivered. 186,696 rows remain. After frame 1 the run
uses 335 rows per frame (fd-0 batches plus a few lump reads), so the reservation lasts about 557 more
frames (*derived*). The limit is the fp32 build's 2^21 input-row index (FRAMES_DOOM.md §1). Longer
runs need either a larger reservation, which is possible on fp64, or eviction of consumed input rows,
which is not built.

### 1.4 Checkpoint → KV-prefix seeding (the format verifier lanes load)

`e1m1_lanes.run_lane(kind, ckpt, steps, …)`. A **checkpoint** is a pickle `{"ref": Ref.state()}`.
`Ref.state()` holds:

- `pc, ax, sp, bp` (u32);
- `halted`, `steps`;
- `n_input` (input rows delivered so far, data rows included);
- `n_req`;
- `pages` (dict page → 65,536 bytes of byte memory);
- `tool`: the `E1M1Tool` state — WAD fds and offsets, `next_fd`, `stdout`, `n_calls`, the keyboard
  `pending`/`owed` buffers, the frame list, the scan position, and the drained-stdout hash chain.

`e1m1_reference` writes checkpoints `frameNN_read.pkl` (at the fd-0 read that detects frame NN) and
`stepN.pkl` (in `~/c4_runs/frames_e1m1/refck/`).

A lane's context, in position order:

1. **Program prefix**: BOS, the 9-token program entries (`codec.program_ids(code, fetch24=True)`) and
   the data rows `T_IB(b)`. This is 8,085,223 rows at positions 0…, identical for every lane. It is
   prefilled once; `--prefix-cache` pickles the evaluator state (0.53 GB; 257 s to prefill on CPU).
2. **Reserved input positions**:
   - Rows delivered *after* the checkpoint go to `pin + 1 + n_input + j`, with
     `pin = 9·len(code)` = the position of the last program-entry row, as in a run from the start.
   - Rows delivered before the checkpoint are now memory (item 3).
   - Input rows the stubs have already consumed, `[BASE, BASE + CUR)`, are dropped: Doom never reads
     the input section (asserted), and the stubs read from `BASE + CUR` on.
3. **Memory frames**, ending just before frame S. There is one ordinary 35-token store frame
   `PC=0, AX, SP, BP, STK (frame S's), MST a v, END` per 4-byte-aligned word `a` whose current bytes
   differ from what the prefix holds there (data rows, else 0).
   - The network computes the memory keys itself from these tokens.
   - The word is keyed whole, because code[0] is not SC.
   - Order does not matter, because the words are disjoint.
4. **A bridge frame** `PC = PC(S−1)` with no store, so that frame S's own store is keyed with the byte
   width of the instruction that produced it.
5. **Frame S** at its true position `seed_pos + 36 + 35(S−1) + t`, where `seed_pos = len(prefix) +
   reserved`. Its END token is the first input of the decode.

The lane picks S as the first frame after the checkpoint with no I/O event. Item 3 is a copy of the
checkpoint's memory. A lane takes the checkpoint as given; the verifier's segment chaining is what
makes it trusted. The host computes no value: it chooses which tokens to feed and where.
Equivalence of the seeded context is **checked, not assumed** — every emitted token is compared with
the reference.

**Host aliasing fix.** `E1M1Tool.load()` replaces the tool's stdout buffer. The lane now re-links
`host.stdout` afterwards (found by the GPU-verifier agent in its copy). Without the re-link, frame
detection after a mid-run seed would scan a stale buffer. Token equality was not affected: no lane
here crossed an fd-0 read.

### 1.5 Lane results (fp64, `EvictBatchRunner`, chunked verify with the reference as draft, eviction on)

| start | steps / tokens checked | tool requests (input rows) | seeding | decode | KV rows after seeding (memory) | token stream sha256 |
|---|---|---|---|---|---|---|
| start | 30,016 / 1,050,560 **exact** | 0 | — | 33.9K tok/s | 921,277 (26,800) | `fcea16cb…` |
| frame-0 checkpoint (S = 231,919,049) | 30,016 / 1,050,560 **exact** | 0 | 613,276 frames, 21.46M tokens, 2.11M live bytes, 656 s | 30.7K tok/s | 3,029,058 (2,134,581) | `8ef0a418…` |
| step-150M checkpoint (WAD loading) | 60,006 / 2,100,210 **exact** | 2 (852) | 489,581 frames, 17.1M tokens, 514 s | 22.3K tok/s | 2,641,586 (1,747,109) | `e0f4b41a…` |

KV rows by role: fetch 894,438 (one per instruction), memory (one per live byte), and ~40 more
(marker 1, gather_byte 24, gather_flag 3, prog_byte 7, prog_op 1, instart 1, emit 2).

Not run: a lane that crosses an fd-0 read (keyboard request plus frame line). The nearest such read
is about 19M steps (≈ 670M tokens) after any frame checkpoint, and CPU lanes cover ~1–2M tokens.
A checkpoint taken just before a read would test it; that is left to the GPU evaluator.

## 2. (reserved)

## 3. Lean E1M1 image (a different program image; the original stays the reference configuration)

`analysis/frames_e1m1/lean/build_lean.py` recompiles the same source with the same compiler
(`analysis/browser_doom/build_interactive_image.DoomCompiler`). With no patches it reproduces the
committed image byte for byte (`34e412e3`). It adds no opcodes and changes only the program and the
translation:

| patch | change |
|---|---|
| `fix0` | P_SpawnPlayer reads an uninitialised local `i` (the stale-stack read of DOOM_REALTIME_2.md §2.2). Measured on the original image: it reads **0** (step 179,120,313), so every key card is given. `fix0` sets `i = 0` explicitly. That keeps the committed frames on any stack layout, which the compact translation needs. (Doom's original deathmatch-only loop, `fix`, gives no cards and differs from the committed frame 0 in 141 status-bar pixels, `4ec9d5ca` — not usable against the committed hashes.) |
| `out` | I_FinishUpdate builds two NUL-free hex planes word-wise (4 pixels per iteration, SWAR nibble→hex) and prints them with **one** `printf("%s%s\n")`, i.e. one tool request per frame, instead of 128,000 putchar output frames. The line is still 128,000 lowercase hex characters plus newline, so the host's frame rule is unchanged. Frame bytes are decoded planar: pixel i = hex(line[64000+i])·16 + hex(line[i]) (`doom_e1m1.decode_frame_line`). |
| `mem` | Word-wise `c4_memcpy` (forward, when dst ≤ src or the ranges don't overlap — exactly when a forward word copy equals the forward byte loop), `c4_memmove`'s forward branch, and `memset`. Tails are copied byte-wise. |
| `loop` | The pixel loops of R_DrawColumn and R_DrawSpan: the transpiled do-while `__do_once0 \|\| (count--)` becomes `count = count + 1; while (count) { count = count - 1; …`. Same iteration count (count ≥ 0 there); count is dead after the loop. |
| compact translation | `doom_frames.translate(compact=True)` removes the stack-slot padding: one 4-byte slot per c4vm32 8-byte slot (PSH → PSH, no `ADJ 1` after pops, JSR → JSR, LEA/ENT/ADJ immediates in slots). Valid because the compiler allocates every local and parameter as one scalar slot. Syscall arguments are then 4 bytes apart (host tool `slot = 4`). |

Steps per frame, measured on the frame reference (steps between frame detections; every frame listed == committed; `fix`-free variants only):

| variant | image | frame 0 at step | steps / frame | tokens / frame |
|---|---|---|---|---|
| original image | `34e412e3` | 231,919,048 | 19.21M (frames 1–25 mean ≈ 19.1M) | ≈ 672M |
| fix0 | `589e692e` | 231,919,051 | 19.21M, 19.19M | ≈ 672M |
| fix0 + out | `5c503222` | 229,375,266 | 16.66M, 16.65M | ≈ 583M |
| fix0 + mem | `9ba7202b` | 191,524,299 | 16.95M, 16.93M | ≈ 593M |
| fix0 + loop | `69599b1e` | 231,467,204 | 18.76M, 18.74M | ≈ 656M |
| fix0, compact translation | `589e692e` | 163,352,333 | 13.30M, 13.30M | ≈ 465M |
| fix0 + out + mem + loop | `b1caaf1b` | 188,528,667 | 13.95M, 13.94M | ≈ 488M |
| **fix0 + out + mem + loop, compact** | `b1caaf1b` | 132,420,115 | **9.48M, 9.47M, 9.23M** | **≈ 330M** |

The realtime agent (perf/doom-mirror-draft, DOOM_MIRROR_DRAFT.md §14) found four sites in the E1M1 port
that do `x >> 19` on an angle without `& 8191`: lines 23727, 25797, 30754 and 36010 of
doom_interactive.c. They index finesine/finecosine negatively for angles of 180° or more, and on some
inputs the read leaves the arena. That fix changes program semantics, so it is **not** in any variant
here. It belongs to a separately labelled image once their patched reference exists.

## 4. MoE-expert organisation (`moe.py`, opt-in)

### 4.1 Construction

The frame builds evaluate every step cell on every step row: bit explosion, comparator, adders,
multiplier, divider, shifter and so on. The fetched opcode only selects results through dispatch gates.
`moe.moe_spec(spec)` reorganises the **same cells** as a standard top-1 MoE layer in every FFN
sublayer that holds step cells:

  y = x + FFN_shared(x) + Σ_e g_e(x)·FFN_e(x),  g = onehot(argmax_e(W_r x + b_r))

- **Experts are opcode families.** BIT (OR XOR AND SHL SHR), CMP (EQ…GE), ADDSUB, MUL, DIVMOD, and CTRL
  (every other opcode). There is also a NULL route with no cells, for step rows whose fetch matched
  nothing.
- **How cells are assigned.** Each step cell's live set is computed on the built weights: the opcodes
  for which it can influence any root (head q/k/v reads, the unembedding, non-step cells). A cell goes
  to expert e iff its live set is non-empty and inside e's opcodes; otherwise it is shared. A cell is
  dead at opcode o if it writes no lane live at o, or if its output is exactly 0 at o (a gate, relu,
  lin or round whose affine read of the opcode lanes is 0, resp. ≤ 0, at the one-hot e_o).
- **The router** reads only the fetched opcode's one-hot lanes `OPC_k`:
  - logit_e = Σ_{k∈e} OPC_k;
  - the NULL expert has bias ½.
- **Scheduling.** Expert cells are scheduled after `OPC` is ready (the router's input). The depth is
  unchanged: fp64 44 sublayers, fp32 222.

Evaluators:

- `core.Runner` (per token): routed = every unit evaluated, non-routed experts' outputs × 0. That is
  identical rounding to the all-cells matvec on live lanes.
- `batch.BatchRunner` / `EvictBatchRunner` (batched): step rows are grouped by route, and each group
  evaluates only its pack (non-step + shared + routed expert) in the exact layers. Inexact layers (the
  fp64 PWL-ln and sink cells) are evaluated row by row with the full matrices and the non-routed units
  set to 0.

| | fp64 Doom | fp32 Doom |
|---|---|---|
| base build | `cc937c27` | `8b5d4fe1` |
| MoE build | `68fc2cb9` (default builds unchanged) | `3adb06f6` |
| MoE layers / depth | 16 / 44 | 105 / 222 |
| step cells: shared / experts | 244 / BIT 135, DIVMOD 162, CTRL 40, CMP 13, MUL 8, ADDSUB 6 | (see check_moe_fp32_r2.json) |
| router weights | 720 (16 × 45) | 4,725 |

### 4.2 Proofs (queue, on the built weights) — `proofs/check_moe.py`

| job | claim | verdict |
|---|---|---|
| `fmoe-fp64-check` | S same cells; G router top-1 == family(op) for 44 opcodes + none × 16 layers (exact rationals and the float evaluation; margin ≥ ½); R every cell skipped by routing is dead at its opcode (14,163 (op, cell) pairs); F all lanes finite | **PROVEN** |
| `fmoe-fp32-check` | same, fp32 | **REFUTED** — the finiteness interval overflowed at sublayer 49. Cause: plain intervals cannot know that the divider's compare flag is 0 or 1, so each of the 32 restoring-division selects squared the bound. Not a real unbounded lane. |
| `fmoe-fp32-check-r2` | as above. F by an integrality-aware abstract interpretation: floor-difference lanes (bit/byte/wrap extraction, zero drift) bounded and integral; ge/is_eq detectors on an integer form are 0/1; gates on a 0/1 lane output exactly 0 or the gated value (silu(64) == 64 in float); complementary selects output exactly one of their inputs. It relies on the proven head one-hot property (fdoom-*-heads). A bound-only failure now prints INCONCLUSIVE. | **PROVEN** (105 layers, 4,725 gate cases, 37,264 dead pairs, lane bound 2.4e25) |
| `fmoe-fp64-check-r2` | same script, fp64 | **PROVEN** (lane bound 4.6e41) |

Float details the equality relies on:

- Exact-weight layers are exact in any summation order (the BatchRunner argument).
- Inexact layers use the same matvec in both modes.
- Adding ±0 never changes a float sum.
- Every op is continuous at ±0 (no division by a lane, no sign function), so the sign of a zero
  cannot change a token.

### 4.3 Work removed by routing, on E1M1's opcode mix

`analysis/frames_e1m1/moe_work.py` → `analysis/frames_e1m1/moe/work_fp64.json`. Counts are taken from
the built weights; frequencies are the opcode histogram of the frame reference, 559,320,010 executed
steps from step 150M to frame 25.

- **Family shares:** CTRL 89.2%, ADDSUB 5.6%, BIT 2.8%, CMP 1.5%, MUL 0.8%, DIVMOD 0.01%.
- **FFN units per step row:** 766 for all cells (158 non-step + 608 step) against a mean of **442.1**
  routed. That removes **42.3%**.
- **Non-zero FFN weights per step row:** 2,753 for all cells against a mean of 2,368 routed including
  the 720 router weights (−14.0%), or 1,648 excluding them (−40.1%). The per-layer router (45 weights
  × 16 layers) costs almost as much as the CTRL expert saves. One shared router computed once would
  cost 45, but that is not a standard MoE layer.
- Attention (56 heads) is untouched by routing.

### 4.4 Gates on the MoE variant (queue; every token == the signed reference)

| gate | fp64 | fp32 |
|---|---|---|
| batch_u: EvictBatchRunner (routed packs) == core.Runner (routed), bit-identical residuals, corpus88, 3 drafts | **4/4 shards PROVEN** (88 programs) | — |
| corpus88 from row 2^31+5 (unbounded positions + eviction) | **88/88** | **88/88** |
| operand battery incl. signed DIV/MOD corners | **1,334/1,334** | **1,334/1,334** |
| corpus 1,096 (4 shards) | **1,096/1,096** (4 shards PROVEN; 2,819,436 tokens) | **1,096/1,096** (4 shards PROVEN) |
| io05b tool sets asm + tool + argv (per-token evaluator, routed, eviction) | **6/6** (293,551 tokens; stdout == reference and gcc) | **6/6** (293,551 tokens) |

The mixed MoE variant's gates (under the dtype plan) are in `LLMVM_MIXED.md` §5.8.

## 5. ONNX export (`onnx_export.py`)

The frame network is written as a standard ONNX graph (opset 17, float64 for fp64 builds). It takes
inputs `tokens` and `positions` (int64) and produces `logits` and `next` (argmax token).

- Op types: Add, ArgMax, Cast, Concat, Div, Exp, Gather, GreaterOrEqual, MatMul, Max, Min, Mod, Mul,
  Neg, ReduceMax, ReduceSum, Relu, Sigmoid, Sub, Transpose, Unsqueeze, Where.
- Size: 1,531 nodes, 19.6 MB for the fp64 Doom build.
- Semantics are the **dense** evaluator's:
  - every row attends causally to every row with softmax1 and the clipped ALiBi distance;
  - every FFN unit is evaluated on every row (round as (z + C) − C, swiglu, sink);
  - the dense evaluator equals the fast one by the existing gates.
- onnxruntime 1.23.2 runs with graph optimisations disabled, so (z + C) − C is not folded.

Gate: each corpus program's reference stream is fed teacher-forced in one run, and every emitted
position's argmax must equal the next reference token. That is equivalent to greedy decoding, since
each step sees the same prefix. Dense attention is O(N²), so streams longer than 8,000 tokens are
skipped and counted. The KV-cache / eviction path is not part of the ONNX graph.

| | fp64 | fp32 |
|---|---|---|
| local smoke (every 300th program of 1,096) | 3/3 pass (1,648 tokens), 1 long skipped | — |
| corpus 1,096, 4 shards (queue `fonnx-*`) | **896/896 pass** (4 shards `fonnx-fp64-*-r2` PROVEN; 427,126 tokens; 200 programs > 3,000 tokens not checked). The first submission (`--max-tokens 8000`) was KILLED_MEMORY (dense N² attention); re-run as -r2 with 3,000. | **896/896 pass** (4 shards `fonnx-fp32-*-r2` PROVEN; 427,126 tokens; 200 > 3,000 tokens not checked) |

*Update 2026-12-23 (wave 14):* both are done. The top-1 routing is in the graph, with standard operators (router
MatMul + Add, `ArgMax`, a step-row test with `Equal`, a mask `Gather`, `Where`), and the whole corpus passes in
onnxruntime through one streaming-KV graph on all three MoE builds: 1,096/1,096 and 2,819,436 tokens each
(`w14-onnx-moe-{fp64,fp32,mixedplan}-c1096-{0..3}of4`; route-mutant controls REFUTED 0/11, as intended). The table
above, the dense graph on 896 programs, is the earlier state. Details: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §11.
Not done: this graph in the C4-C runtime (`c4onnx.c` has no `Equal` kernel).

### 4.5 MoE variant of llmvm-mixed, under its dtype plan (wave 8, 2026-12-19)

*[draft — AI-written, pending review]* Branch `wave8-mixed-obq-moe`. Details and records: `LLMVM_MIXED.md` §5.8.
`moe_spec` applied to the mixed Doom build `1b63ba67` gives the MoE build **`d9005919`** (opt-in; `1b63ba67`
unchanged). Two changes to the tooling:

- **Depth-keeping fallback in `moe_spec`.** Routing every expert cell would make mixed 46 sublayers deep instead
  of 44: two DIVMOD cells sit in sublayer 5, before the OPC lanes are ready. Only in that case, the expert cells that
  the base build schedules no later than the OPC-ready sublayer stay shared (73 cells: 68 BIT, 3 MUL, 2 DIVMOD).
  The fp64 / fp32 MoE builds never reach the fallback and keep `68fc2cb9` / `3adb06f6` (checked; the fp32 check
  re-ran PROVEN, `w8mx-moe-check-fp32-regress`).
- **Routing under the plan.** `core.Compiled(plan=...)` used to reject MoE specs. Now each plan pack (fp64, fp32)
  gets per-route unit masks. The router is evaluated on the float64 residual. `core.Runner` and
  `BatchRunner` / `EvictBatchRunner` evaluate every unit and set the other experts' outputs to 0 (the same "routed"
  semantics as `core.Runner` on fp64/fp32).

| | mixed MoE `d9005919` |
|---|---|
| MoE layers / depth | 16 / 44 (0 cells re-placed) |
| step cells: shared / experts | 411 / BIT 371, DIVMOD 168, CTRL 76, CMP 25, ADDSUB 14, MUL 8 |
| router weights | 720 (16 × 45) |

**Under the plan, now unconditional (2026-12-19, branch `proof/mixed-premise-h`).** `w8mx-moe-check-plan` was
conditional on premise (H): every residual lane below float32 max / 4. (H) is now proven for `d9005919`:
`ph-mixed-moe-d9005919`, and `check_moe --kind mixed-plan --premise-h` = `w8mx-moe-check-plan-h`, which proves the
two DIV/MOD island lemmas in the same run. Every lane is ≤ 6.34·10^29, MOD_lo reads ≤ 65,535 and AXN_lo reads
≤ 2.25·10^15. The interval analysis is skip-aware, so it covers the routed evaluation (non-routed experts' outputs
0) as well as the dense one. Details: `LLMVM_MIXED.md` §5.10.

## 6. What remains

1. A lane crossing an fd-0 read (keyboard request plus frame line) on the network. On CPU that is about
   670M tokens per frame; it needs the GPU evaluator (perf/doom-real-verify) or a checkpoint just
   before a read.
2. The lean image on the network (lanes), and its 26 frames. The lean reference covers frames 0–3.
3. The reserved-input limit (2^21 rows) after about 557 more frames (*derived*); consumed input rows
   are not evicted.
4. The angle-mask fix (§3): a separate image, once the realtime agent's patched reference exists.
5. Router cost (§4.3): a shared router would make routing a ~40% weight saving instead of 14%.

## 7. Commits

`e41766102`, `f744d3885`, `731332368`, `3a802b122`, `016358138`, `937bf7cd5`, `f3d450fb8`,
`edf0f2c46`, and the commit that adds this doc.
