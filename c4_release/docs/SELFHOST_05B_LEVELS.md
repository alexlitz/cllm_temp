# SELFHOST_05B_LEVELS — self-hosting levels on llmvm-qwen2.5-0.5b

*[draft — AI-written, pending review]*

Branch `feat/selfhost-05b-levels` (off `minflop-canonical` 903de11e). Level definitions:
`docs/SELFHOST_LEVELS.md` on `feat/selfhost-levels-minparam` (2a27f7f1; L1 compile a program,
L2 compile the compiler, L3 run the machine-made compiler, L4 no host compiler after the seed,
L5 self-simulation, L5a mechanism form / L5b literal forward). No stored weight and no package
file is changed here; the runs load existing sparse exports.

## Weights used

| label | what | state dict sha256 | sparse export |
|---|---|---|---|
| **v3+io** | v3 candidate e7aad237 (`rebuild/05b-v3-memhead`, not yet merged: memory-CAM age limit and prompt-reach limit removed, REBUILD_05B_V3.md) + the I/O wrapper `build_io('neural')` (IO_05B.md), built by the v3 agent | `cffb94054a880472e5a82a4179ed2a2304205882acf13196371e129b656e0249` (935,903 non-zeros) | `~/c4_runs/v3_memhead/io05b_v3b/llmvm_qwen05b_io_neural.sparse.npz` (file sha256 `d898b537…`) |
| **v3** | v3 candidate e7aad237 | `e7aad23703918b036c9097ab8801593958a43eb4c1770527ce26703fcb373900` (915,992) | `~/c4_runs/v3_memhead/v3b.sparse.npz` (file `4f94f8d9…`) |
| v2 | canonical package | `8306321d…` | package export |

v3 is the newest 0.5B weight set (v3 has not landed on `minflop-canonical`; it is used from
its branch's exports, which its own proofs and gates cover, REBUILD_05B_V3 §3–§7).

## 0. Level × weights table (0.5B column for SELFHOST_LEVELS.md §2)

Legend: **PASS** = every emitted token equal to the reference VM (I/O reference
`io05b_oracle` for I/O runs, byte-memory reference otherwise), with the result checked as
stated. **sim** = the same driver with a perfect stand-in model (`paged_longrun.RefEngine`, no
weights): a schedule measurement, not a model run. **—** = not run (reason given).

| level | v2 `8306321d` (canonical) | **v3 / v3+io** (newest, e7aad237) | limit that binds |
|---|---|---|---|
| **L1** compile a program, ORIGINAL READ/PRTF compiler, source as stdin rows, listing on stdout | one-liner: does not fit the proven read reach — sim at the v2 proven frame budget (11,000 tokens) stops `live_set_too_large` at step 7,962 of 26,564 (313 kept frames) | **one-liner PASS**: 929,741 tokens / 26,564 steps exact, stdout == reference, listing == host compiler (5 words, data), compiled program 176 tokens exact, exit 42 (§1) | — |
| L1, if/else and loop, same compiler | does not fit (as v3) | **does not fit**: working set 1,018 / 1,099 kept frames = 35,630 / 38,465 tokens > the 32,768-position window, before any code (sim, §1.3) | position window (live words × 35 tokens) |
| L1, memory-I/O compiler variant (SELFHOST_05B.md, for reference) | — (needs reach) | one-liner PASS on v3 (REBUILD_05B_V3 §5a); if/else, loop PASS on v2-reach (SELFHOST_05B §5) | — |
| **L2** compile the compiler | does not fit | **does not fit**: input section 36,951 rows (data 464 + source 36,486 + EOF) > N_MAX 1,024 and > the window; and the working set at step 3,000,000 is 73,127 kept frames (2.56M tokens, 78× the window) (sim, §2) | input section + live memory |
| **L3** run the machine-made compiler | blocked by L2 | blocked by L2 (no machine-made C1 on the 0.5B) | — |
| **L4** no host compiler after the seed | blocked by L2 | blocked by L2 | — |
| **L5a** self-simulation, mechanism form, depth 1 | **PASS, 5-step target** `pshli`: 1,571,571 tokens exact, emulated stream == the real 0.5B's (EMULATION_05B §A.2) | **PASS, 7-step target** `addsi` (store + load through the CAM): 2,603,511 tokens exact, emulated 246 tokens == the real 0.5B's stream (§5.1); **22-step `cnt5` PASS**: 9,872,451 tokens exact, emulated 771 tokens == the real 0.5B's stream | live words (kept frames ≤ window) |
| L5a, depth 2 | — | — (the simulated network would have to run the 2,683-instruction emulator: millions of emulated steps at 0.003 emulated steps/s) | time + live memory |
| **L5b** literal fp32 forward, even a 1-step target | does not fit | **does not fit**: ≥ 3,507 live words needed (measured on the real forward, ideal eviction, weights free as code immediates) vs at most 936 frames in the window (§5.2) | live memory, ≥ 3.7× |

## 1. L1 with the original compiler through neural I/O

### 1.1 Setup

* **Compiler**: `hf_release/c4-vm-minflop/handwritten/system_prompt.c` (sha256 `f479fcdf…`),
  the original compiler: `read(0, SRC + i, …)` for input, `printf("%c", …)` for the listing.
  Compiled once by the host (`io05b_link.compile_io(…, "neural")`: compiler32 + the neural
  libc, READ/PRTF sites linked to the libc's `read`/`printf`): **7,125 instructions**, 464
  data rows.
* **Input section** (IO_05B §1): the 464 data rows (T_IB), then the source bytes + NUL as
  stdin rows (T_IS), then T_IEOF. One-liner: 491 rows (N_MAX 1,024).
* **Output**: each listing byte leaves through a PRTF frame `… </think> BYTE <think> …`; the
  listing (NCODE, words, NDATA, data) is parsed from the **model's** stdout and compared with
  `compiler32.compile_c(src, link_stdlib=True)` (code words mod 2^32 and data bytes; the
  on-machine compiler lists 4 trailing zero data bytes the host omits, compared with trailing
  zeros stripped, as in SELFHOST_LEVELS §4.1).
* **Driver**: the self-host paged driver (`paged_longrun.run_paged`) with three opt-in hooks
  added here (defaults unchanged): the input section is placed between the resident program
  entries and SEED (exactly `build_prompt_io`'s layout); a frame ending in T_TOOL_CALL (a READ
  request) appends the next stdin block and rebuilds the context like a page miss; and R_Z keeps
  a zero-valued writer when a non-zero input row holds the same byte (otherwise that row, not
  the zero sink, would answer). Code paging (page 4, prefetch 2, ≤ 8,400 code tokens),
  frame-selection compaction (frames ≤ 22,000 tokens, R_Z), sound speculation (the I/O
  reference as untrusted draft; every kept token is the model's argmax in the plain paged
  loop's context). GPU (shared, `wait for ≥ 5 GiB free` loop).
* Runner: `c4_min/run_selfhost_05b_levels.py --task l1`.

### 1.2 Result (v3+io `cffb9405`)

| | one-liner `int main(){ return 6*7; }` |
|---|---|
| compile on the machine | **929,741 tokens / 26,564 steps, every token == the I/O reference, HALT** |
| stdout | 31 bytes, == reference |
| listing from the model's stdout | **== host compiler** (5 code words; data equal) |
| schedule | 627 rebuilds (504 page misses, 619 compactions), 14.24M prefill tokens, max context 30,997, max 565 kept frames (19.8K tokens), ≤ 1,048 resident instructions |
| speed (contended GPU) | 3,639.6 s wall (3,134.5 s prefill), 255.5 tok/s, 7.3 steps/s |
| compiled program on the machine (from the model's listing, data as T_IB rows) | **176 tokens exact, exit 42** |
| stream sha256 | `5ecd430f…` (compile), `d03abe4c…` (run) |

Result file: `analysis/selfhost_05b_levels/results/l1io_oneliner_v3b.json`.

Same compile with the source delivered in **two** stdin blocks (T_IE after the first; the
compiler's `read` loop issues a READ request frame ending in T_TOOL_CALL; the host appends the
second block + T_IEOF and rebuilds): **PASS**, 1 request, 935,796 tokens / 26,737 steps exact, stdout
== reference, listing == host, compiled program exit 42; 631 rebuilds, max 565 kept frames,
4,614.8 s (`results/l1io_oneliner_2blocks_v3b.json`, stream `ede1bbc1…`).

**Why v3 and not v2.** The kept frame region peaks at 565 frames = 19.8K tokens, so reads of
values written ~20K tokens earlier occur. v2's live hit is proven only to age 11,121 (robust)
/ 11,956 (real); at the v2-proven budget (frames ≤ 11,000 tokens) the schedule stops
`live_set_too_large` at step 7,962 (sim). v3 proves the live hit at every age ≤ 32,767
(REBUILD_05B_V3 §2–§3), so the frame budget is bounded only by the window. (v2-reach, proven
to 24,638, would also cover 19.8K, but no I/O build of v2-reach exists.)

### 1.3 if/else and loop do not fit (sim, original compiler)

Working set = kept frames right after a forced compaction every 100 frames, with unbounded
budgets (`--compact-every 100`, R_Z; `results/sim/l1_*_workingset.json`):

| source | steps | listing starts at step | live words at listing start → at exit | peak kept frames | tokens of frames alone |
|---|---|---|---|---|---|
| one-liner | 26,564 | 18,592 | 253 → 273 | 567 | 19,845 |
| if/else | 100,963 | 53,285 | 362 → 499 | **1,018** | **35,630** |
| loop | 115,034 | 60,394 | 382 → 540 | **1,099** | **38,465** |

The kept frames of if/else and loop alone exceed the 32,768 positions, so no code budget, page
size or weight set fits them in this frame representation (one 35-token store frame per live
word, plus its predecessor frame, PROOF_05B_COMPACTION). At budgets that fit the window
(frames 22,000–23,400, code 7,200–8,400, page 2–4) the sim stops `live_set_too_large` at
steps 27,779 (if/else) and 31,454–31,738 (loop).

Where the extra live words come from (`results/live_set_census.json`): the original compiler
spends half its steps printing the listing (if/else: 47,678 steps for 179 bytes) and its
`out_word()` does `t = malloc(16)` per listed word and never frees it; every digit is a 1-byte
SC store. That adds 137 (if/else) / 158 (loop) live heap bytes (page 0x5A000), each a separate
store frame, during the listing alone. The memory-I/O variant (bytecode via memory, opcode
constants inlined) needed 627 / 646 kept frames and fits (SELFHOST_05B §5).

**KV eviction does not extend L1.** Eviction preserves positions (KV_EVICTION_05B "What it
cannot do"), and the binding limit here is the 32,768-position window, not the cache size. On
v3, store keys are also no longer age-droppable (REBUILD_05B_V3 §6), so eviction cannot drop
the live words either.

## 2. L2: the compiler compiling itself

* **Input**: data 464 rows + `system_prompt.c` 36,485 bytes + NUL + T_IEOF = **36,951 input
  rows**: 36× N_MAX (1,024, the offset banks' proven range, IO_05B §4) and larger than the
  whole position window (the prompt alone would be > 32,768 tokens; sim: `positions_exhausted`
  before step 1). Delivering the source in READ blocks does not help: every delivered block
  stays in the input section (the row index is the count of earlier rows), so the section only
  grows.
* **Live memory**, measured anyway with the window lifted (sim, `results/sim/l2_self_workingset.json`,
  forced compaction every 1,000 frames, unbounded budgets): the kept set grows while the
  compiler copies its source into `SRC` (one 1-byte SC frame per source byte) and then lexes
  it: 4,173 kept frames at step 135,905, 22,025 at 733,905, 64,591 at 2,159,905, **73,127 at
  step 3,000,000** (2.56M tokens of frames; the sim was stopped there; the R-form self-compile
  is ≈ 21M steps, SELFHOST_LEVELS §3). That is 78× the 936 frames a 32,768-token window can
  hold at all.
* The memory-I/O variant does not escape this: the source would be 9,122 initial-memory words,
  one store frame each (≥ 319K tokens).
* **v3** removes the age limit but not the window; **KV eviction** keeps positions (above).
  Neither changes the verdict. What would: a memory representation denser than one 35-token
  frame per live word (AUTONOMOUS_VM_LONGRUN option (b), a multi-word memory frame) or a
  window past 32,768 positions (new RoPE / position weights).

**L3, L4**: need a machine-made compiler C1 from L2 on the 0.5B; blocked by L2. (A C1 made on
another machine would, if it equals C0 byte for byte as SELFHOST_LEVELS' fixed point requires,
give token-for-token the L1 run above; it is not a 0.5B L3 result and is not claimed.)

## 5. L5: self-simulation

### 5.1 L5a (mechanism form) on v3

The own-step emulator of EMULATION_05B §A (the 0.5B's fetch CAM, memory CAM with latest-wins
and zero sink, datapath, all 27 opcode bodies, as integer C code over a token context) runs on
the 0.5B through the paged driver. Gate: every token of the run == the reference trace of the
emulator, HALT, and the emulator's output context (decoded from the MST rows the 0.5B itself
emitted) == the target's prompt + the real 0.5B's own stream for the target
(`run_paged_emulation.py --npz`, same gate as EMULATION_05B).

| target | steps | v2 (frames ≤ 11,000) | v3 (this branch) |
|---|---|---|---|
| `pshli` IMM; PSH; IMM; LI; HALT | 5 | PASS (EMULATION_05B) | — (v2 suffices) |
| `addsi` IMM; PSH; IMM; SI; IMM; LI; HALT | 7 | does not fit: sim stops at frame 66,649, 313 kept | **PASS**: 2,603,511 tokens exact, 74,386 machine steps, emulated 246-token continuation == the real 0.5B's stream == reference; frames ≤ 18,000, max 320 kept, 552 rebuilds; 2,191 s (1,235 s prefill), 1,188 tok/s, 33.95 machine steps/s, **0.0032 emulated steps/s** |
| `cnt2` countdown loop, 2 iterations | 10 | — | sim fits (103,394 machine steps, 356 kept) |
| `cnt3` | 14 | — | sim fits (156,742, 436 kept) |
| `cnt5` | 22 | — | sim: does not fit at 18,000 (stops at 200,785, 513 kept); fits at 23,000 (282,070 steps, 594 kept = 20.8K tokens). Model run (GPU, frames ≤ 23,000, R_Z): **PASS**, 9,872,451 tokens exact, 282,070 machine steps, emulated 771-token continuation == the real 0.5B's stream == reference; max 594 kept frames (20.8K tokens, beyond v2's proven reach), 2,332 rebuilds; 23,078 s (16,316 s prefill), 428 tok/s, 0.00095 emulated steps/s (`results/l5a_ownstep_cnt5_v3b.json`) |

v3 extends L5a because the emulator's whole growing context is live memory: a larger target
needs more kept frames, and v3 lets the frame region grow to the window instead of v2's
~11K-token proven reach. Eviction does not help (positions, as in §1.3). The ceiling is again
the window: about 900 kept frames minus the resident code.

**Depth 2** (the simulated network runs the simulator) is not attempted: the emulator is 2,683
instructions and 74K+ machine steps for a 7-step target, so depth 2 would be ~10^4 emulated
steps per inner step on top of 0.0032 emulated steps/s, and its live set is the depth-1 run's
whole stream.

### 5.2 L5b (literal forward) does not fit, even for a 1-step target

`analysis/selfhost_05b_levels/l5b_live_words.py` runs the real forward (the lean runner's
arithmetic on the v3 export, compact attention, one causal pass over the target's whole stream;
argmax at every generated position == the next token, checked) and counts what a literal fp32
forward written as a c4 program must hold as live data words. Best case on every lever the
owner named:

* **sparse weight streaming**: weights are taken as code immediates in paged program pages (the
  same mechanism as code paging, SELFHOST_05B §2), so they cost **0** live words (915,992
  non-zeros → ≥ 915,992 IMM instructions of code; paging removes the program-size limit);
* **KV eviction**: an *ideal* oracle eviction: a K/V entry is dropped as soon as no later query
  of any head reading its group gives it fp32 weight > 0 (stronger than the merged policy,
  whose tail rule never drops entries younger than 70 tokens);
* **zero values are free** (R_Z);
* **v3**: no age limit, so the only bound is the window.

| target | steps | stream positions | non-zero K/V floats, all positions | live K/V floats, peak, ideal eviction | non-zero residual channels, max | **live words needed** |
|---|---|---|---|---|---|---|
| `halt` | 1 | 80 | 22,138 | 2,956 (at position 40) | 551 | **≥ 3,507** |
| `pshli` | 5 | 252 | 70,299 | 5,370 | 587 | **≥ 5,957** |

Available: each live non-zero word needs at least one 35-token store frame in the context, so
at most ⌊32,768 / 35⌋ = **936** live words fit even with an empty prompt; with compaction's
predecessor frames and resident code the measured fits peak at 565–666 kept frames. The 1-step
target needs ≥ 3.7× the absolute ceiling (≥ 6× the practical one). The input section is no way
out either (≤ 1,024 one-byte rows = 256 words, and it holds the program's data).
Recomputing K/V instead of caching them lowers the live set but needs a number of forward
evaluations that grows like C(S+L, L) for S positions and L = 24 layers (*derived*: ~10^23 for
the 1-step target's 80 positions), so it is not a runnable schedule.

L5b on the 0.5B needs the same thing L2 needs: a denser live memory than one frame per word, or
a longer window.

## 6. Proposed text

### SELFHOST_LEVELS.md §2, 0.5B column (Q form)

> | L1 | **PASS (v3+io)**: original READ/PRTF compiler, one-liner, source as stdin rows, listing
> on stdout: 929,741 tokens exact, listing == host, exit 42 (paging + compaction + sound
> speculation). if/else, loop: do not fit (working set 35.6K / 38.5K tokens > 32,768). Memory-I/O
> variant: one-liner/if-else/loop PASS (v2-reach). v2: does not fit the proven reach. |
> | L2 | does not fit: 36,951 input rows (> N_MAX 1,024, > window); working set 73,127 frames at
> step 3M (sim). v3 and KV eviction do not change it. |
> | L3, L4 | blocked by L2 |
> | L5a | PASS depth 1: 5-step target (v2), 7-step target (v3, 2.6M tokens exact); 22-step `cnt5` (v3, 9.87M tokens exact) |
> | L5b | does not fit: ≥ 3,507 live words for a 1-step target vs ≤ 936 in the window |

### FEATURE_MATRIX, 0.5B column

Self-host row (replaces the IN PROGRESS text):

> one-liner compiled on the machine with the **original READ/PRTF compiler through the neural
> I/O build** (v3 candidate + I/O wrapper, opt-in): 929,741 tokens exact, listing on stdout
> equal to the host compiler's, program exit 42 (docs/SELFHOST_05B_LEVELS.md). if/else and loop
> compile exactly with the memory-I/O variant (v2-reach, SELFHOST_05B.md); with the original
> compiler their live set exceeds the 32,768-position window. Compiling the compiler (L2) does
> not fit: one store frame per live word.

Emulation A row:

> mechanism-form own-step (L5a) PASS for a 5-step target on v2 and a 7-step target on v3
> (2,603,511 tokens exact, output equal to the real 0.5B's stream); literal float forward (L5b)
> does not fit: ≥ 3,507 live words for a 1-step target, ≤ 936 possible.

## 7. Files

* `c4_min/paged_longrun.py`: opt-in `input_tokens` / `input_mem` / `request_token` /
  `on_request` hooks (defaults = the existing driver, unchanged behaviour).
* `c4_min/run_selfhost_05b_levels.py`: L1 runner (original compiler, I/O reference, listing
  check, phase 2) and the schedule simulator (`--task sim`, `--compact-every` working set).
* `c4_min/run_selfhost_05b.py`: `Expected` keeps 16M tokens (was 1M; a complete 2.6M-token
  run failed its post-run compare with "draft request behind the buffer", attempt 1 of addsi).
* `c4_min/emulation05b/run_paged_emulation.py`: `--npz` (v2 or v3 sha accepted).
* `c4_min/emulation05b/run_ownstep.py`: targets `cnt2/cnt3/cnt5`.
* `analysis/selfhost_05b_levels/l5b_live_words.py`, `live_set_census.py`, `results/`.
* Run logs: `~/c4_runs/selfhost05b_levels/{runs,sim}/`.

