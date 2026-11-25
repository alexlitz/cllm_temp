# Emulation on llmvm-qwen2.5-0.5b (kinds A–D)

*[draft — AI-written, pending review]*

Branch `feat/05b-emulation` (off `minflop-canonical` `5ddb8078`, with v2; `minflop-canonical` `8bd1302b`, code paging, merged in). Weights: **v2**,
state dict `8306321d…` (915,996 non-zeros). The runners assert this hash on load. Every
gate compares every emitted token with the reference VM, and every rate below is a finished
run's tokens (or steps) divided by its wall time. GPUs were shared with other jobs and the CPU
load average was 28–100 on 64 logical CPUs, so all timings are *contended*.

Code: `c4_min/emulation05b/`. Results: `~/c4_runs/emulation05b/*.json` (copied to
`analysis/emulation05b/`).

| kind | what runs | status on the 0.5B |
|---|---|---|
| **A own-forward** | a c4 program ON the 0.5B computes the 0.5B's next tokens from a token context | **mechanism form: PASS on a 5-step target**: 1,571,571 tokens exact, and the output equals the real 0.5B's stream; 0.0027 emulated steps/s. Literal float forward: **does not fit** (§A.3) |
| **B ISA depth 2** | the 0.5B runs a C interpreter of its own compiled bytecode | **6/6 programs, 942,766 tokens exact, exits correct**; sum: 0.264 emulated steps/s vs 63.9 direct (§B) |
| **C ISA depth 3** | interpreter interpreting the interpreter | **blocked**: under paging the 0.5B ran 1,230 frames (43,050 tokens exact), then hit `code_set_too_large`/live set; 1,942 live words needed vs ~150–340 (§C) |
| **D host-embed** | the 0.5B VM inside the real Qwen2.5-1.5B, one 52-layer Qwen2 config | **VM: 11/11 battery, 88/88 corpus88, 1,054/1,054 corpus-1096 (≤ 9.5K tokens), every token exact; host: wikitext-2 perplexity 10.3591 → 10.3591, top-1 agreement 99.965 %** (§D) |

## Running long emulation programs on the 0.5B

All emulation programs keep state alive far longer than the 0.5B's read limit (a live value
read more than ~11,958 tokens after it was written can lose to the zero sink;
REBUILD_05B_V2.md §2, PROOF_05B_MEMORY_READ_PATH (a)). Their programs are also long (1,295–2,628
instructions = 10–21K prompt tokens). They are run through the self-host driver **unchanged**
(`run_selfhost_05b.run_code` → `paged_longrun.run_paged`, SELFHOST_05B.md §2), called by
`run_paged_emulation.py`. It does three things:
* **code paging**: only resident code pages are in the prompt; code ≤ 8,000 tokens, page 8,
  prefetch 2;
* **frame-selection compaction**: rules R1–R4, frames ≤ 9,000 tokens (B) / 11,000 (A);
* **sound speculation**: the reference is an untrusted draft, and every emitted token is the
  model's own argmax (SPECULATION_ALL_MODELS.md §2.1).

The lean runner uses the last-dim softmax layout. The device is a GPU shared with other jobs.

**Why paging is needed even where the prompt fits: a v2 prompt-reach limit found here.** On v2,
an instruction whose prompt row sits at an absolute position past ~12.1K tokens is not executed
correctly. `probe_prompt_reach.py` runs `JMP N+1; NOP×N; IMM 0x12345678; PSH; IMM 59; HALT`:

| N | prompt tokens | GPU dense (lean) | CPU CSR (lean) |
|---|---|---|---|
| 1,000 | 8,077 | exact | — |
| 1,500 | 12,077 | exact | exact |
| 1,550 | 12,477 | **step 1, offset 1 wrong** (PC byte 0: 0 instead of 0x10) | **same token wrong** |
| 1,600 / 2,000 / 3,000 | 12,877 / 16,077 / 24,077 | same failure | — |

The query is ~150 tokens from the row, so this is absolute position, not distance. A related
failure: with any prompt longer than ~12.9K tokens, the first frame's STK and MEM bytes are
wrong (a JSR's STK forward comes out as garbage).

The fetch lemma (`05bstep-fetch-lemma-comp-*-v2d`: L2 fetch heads, positions ≤ 32,767, under
H_F) is not contradicted: the failure is outside what it covers. The likely places are H_F
itself or the relay of the fetched fields; this was not localised. The previous unpaged
emulation runs met it. Depth-2 `cmp` and `sum` (prompt 12.5K) diverged at step 732 (PC byte 0)
the first time the program executed an instruction past index ~1,510, and the own-step
emulator (prompt 17.4K) failed in its first frame. Paging keeps every resident row below
8,000 tokens, so every run below is clear of the limit.

The earlier unpaged path (`run_isa_emulation.py`: `spec_qwen05b.spec_longrun`, rowblock 140,
chunked prefill) passed the four ALU programs, whose prompts are 10,397 tokens. Those runs are
kept as a second configuration.

**Reads older than ~12K tokens (lemma G6 / read-path (a)).** Census of the uncompacted
reference streams (`read_ages.py`; reads = LI address, every pop, LEV, and the STK field each
frame carries):

| program | steps | reads | oldest read (tokens) | reads older than 11,958 tokens |
|---|---|---|---|---|
| depth 1 (the target programs run directly) | 17–139 | 18–185 | 245–700 | **0** |
| depth 2, ALU programs (div/mod/mul/subneg) | 2,115–2,217 | 1,976–2,044 | 66,885–70,455 | 82–85 each |
| depth 2, cmp | 4,135 | 3,882 | 137,585 | 195 |
| depth 2, sum | 14,119 | 13,375 | 487,025 | 751 |
| own-step (A), `pshli` | 44,818 | 61,664 | 1,565,410 | 2,388 |
| own-step (A), `addsi` | 74,302 | 102,348 | 2,597,070 | 5,158 |

So every emulation run depends on compaction: without it hundreds to thousands of reads are
past the limit (and every run is also longer than the 32,768-position window). With it, every
kept frame lies in the frame region after the resident code, so a key's age is below the
frame budget (9,000 / 11,000 tokens). That is inside v2's proven live-hit reach (11,121 robust
tier, SELFHOST_05B.md §3.2), which is the condition PROOF_05B_COMPACTION.md §(a) checks.

Zero reads: v2 has an END sink in every frame and every selection keeps the last frames (lemma
G6, Lean `sink_run_kept`, `05b-compaction-lean-invariant-r3`), so the nearest zero sink is
within 24 tokens. Frame selection with paging is proven on the abstract machine
(`selfhost05b-paging-exh-len4-r2`). Small-gap latest-wins remains battery-only, as stated
there.

## A. Own-forward

### A.1 What the program computes

`ownstep_emulator.py` generates a c4 program that is given a token context of the 0.5B (the
prompt of a target program P, as token ids, packed 3 per word) and repeatedly computes the
0.5B's **next tokens** from that context, feeding them back, until it emits `T_HALT`. It
works on tokens, the way the network's mechanisms do. It does not work on a VM state:

* **frame clock** — the next token's frame offset is (context length − seed start) mod 35, and
  the previous frame is the 35 tokens before the current one (the network's distance-35 reads);
* **instruction fetch** — a scan over the prompt rows `[MIN, idx_lo, idx_hi, OP, imm0..3]`
  scoring an exact match against the previous frame's PC bytes, taking the arg-max (the fetch
  CAM);
* **memory read** — per byte address, a scan over every emitted frame whose marker token is
  `MST`. Each frame's address range is matched exactly; the width is 1 for SC and 4 otherwise,
  taken from the opcode fetched through *that* frame's predecessor's PC, as the network does.
  The latest match wins (recency) and no match reads 0 (the zero sink). The STK field
  forwards the same frame's own store, as the network does (its STK bytes precede its MEM row);
* **datapath** — next PC/AX/SP/BP, STK, MEM row, serialised as the 35 frame tokens; `T_HALT`
  after a HALT frame.

This is the designed-mechanism form, the same level as the fp64/fp32 own-forward emulators
(OWNFORWARD_SELFEMU.md: CAM score/arg-max + sink, one-hot commit), at the 0.5B's token
interface. It is **not** the float Qwen2 forward; see A.3.

Not covered: LC/SC values (the target programs use word memory only); I/O ops (the 0.5B has
none).

### A.2 Gate and result

`run_paged_emulation.py --what ownstep:pshli:full`:
1. The emulator E (the full datapath, all 27 opcode bodies) is compiled for the 0.5B standalone
   adapter. It is run on the 0.5B through the paged driver, and every token is checked against
   the reference trace of E.
2. E's output context is decoded from the MEM rows **the 0.5B itself emitted** while running E.
   Its continuation after P's prompt must equal the reference stream for P **and** the real
   0.5B's own stream for P (the same lean runner, greedy), token for token.

Target `pshli` = `IMM 7; PSH; IMM 65532; LI; HALT`. It exercises:
* the fetch, every step;
* a store with same-frame STK forwarding;
* an LI that reads an emitted MST row through the byte CAM.

The target is 5 steps, 176 tokens.

| | result |
|---|---|
| emulator | 2,628 instructions, 44,902 steps on the 0.5B |
| 0.5B run | **1,571,571 tokens, every one equal to the reference**, HALT |
| emulator output | context 253 tokens = P's 77-token prompt (equal) + **176 tokens equal to the real 0.5B's stream for P** (which equals the reference) |
| config | GPU (shared), paging (code ≤ 8,000), frames ≤ 11,000 tokens, R_Z; 632 rebuilds, max context 19,132, max 268 kept frames |
| time | 1,833 s (1,280 s of it prefill), 857 tok/s, 24.5 machine steps/s |
| **emulated rate** | **0.00273 emulated VM steps/s** = 0.096 emulated tokens/s; 8,980 machine steps per emulated step |

**GATE PASS** (`paged_ownstep_pshli_full.json`).

Two measured limits:
* **Without R_Z** the same run stops `live_set_too_large` at frame 44,714 of 44,902, with
  every one of its 1,564,990 tokens exact (`paged_ownstep_pshli_full_noRZ_livesetstop.json`).
  The schedule simulator (`simulate_ownstep_schedule.py`, reference engine, same driver)
  reproduces that stop at the same frame. It shows R_Z fits: 268 kept frames.
* **The 7-step target `addsi`** (`IMM 300; PSH; IMM 42; SI; IMM 300; LI; HALT`) does not fit,
  even with R_Z. The simulator stops `live_set_too_large` at frame 66,649 with 313 kept frames.
  The emulator holds the whole growing context as live words. On the reference engine it
  reproduces the stream (74,302 steps).

So the mechanism-form own-step runs on the 0.5B for targets of about 5 steps; the live-memory
horizon is the binding limit.

### A.3 The literal float forward does not fit the 0.5B

"Own-forward" in the strict sense is a c4 program computing the Qwen2 forward (RMSNorm, RoPE,
softmax attention, SiLU MLP, tied head) in software float32 on the 0.5B's own sparse weights.
Counted from the v2 sparse export (`weights/llmvm_qwen05b.sparse.npz`):

* the forward needs ~304K weight values from the layers alone (gate 132,197, down 86,388,
  up 37,070, norms 43,904, q/k/v/o 5,254), plus 4,671 non-zeros in the 308 VM embedding rows.
  There are 26,041 distinct values;
* the 0.5B holds program **data** only as live memory words, one kept store frame (35 tokens,
  usually plus its predecessor) per live word. The frame budget is bounded by v2's live-read
  reach (11,121 tokens robust), which is ~314 kept frames, i.e. ~150–300 live words. The
  own-step run above peaked at 268 kept frames, and `addsi` hit 313. v2-reach (SELFHOST_05B.md
  §3.2) doubles this to ~340 words.
* Paging removes the program-size limit, not this one. Without a data segment the weights must
  also be written by code (≥ 1 store per value), and every value would then be a live word.

The live-memory limit is about three orders of magnitude short. The 26,041 distinct values
alone exceed the horizon ~80×. A literal own-forward needs a machine
with a much larger live memory (option (b) of AUTONOMOUS_VM_LONGRUN.md, an in-model memory
sweep, a frame that carries more than one word, or a longer-reach CAM). It is not attempted
here. The mechanism form above is what fits.

## B. ISA depth 2

`isa_emulator.py` reuses the fp64/fp32 emulator unchanged: `_BODIES`/`_dispatch` from
`hf_release/c4-vm-minflop/tests/test_selfemu.py`, the complete 27-opcode compiler-ABI
interpreter. Only the 0.5B adapter changes: no `malloc` (MALC is an I/O syscall on the 0.5B),
so the op/imm tables and the emulated memory sit at fixed addresses (0x100000, 0x200000,
0x400000); there is no data segment; `main()` takes no arguments. Programs: the same `SRC`
(sum 1..5 = 15) and the five ALU programs as the fp64 gate. The gate is every token of the
0.5B's run equal to the reference trace of the emulator program, HALT, and exit (final AX) ==
the emulated program's expected value.

Paged driver, GPU (shared), frames ≤ 9,000 tokens (`paged_depth2_*.json`):

| program | emulated steps | machine steps | tokens (all exact) | exit | rebuilds / compactions | max context | max kept frames | wall | tok/s | machine steps/s | **emulated steps/s** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sum (1..5) | 139 | 14,119 | **494,166** | 15 ✓ | 159 / 158 | 17,137 | 139 | 526.0 s | 939 | 26.8 | **0.264** |
| cmp | 35 | 4,135 | 144,726 | 2 ✓ | 77 / 76 | 17,078 | 139 | 220.6 s | 656 | 18.7 | 0.159 |
| div | 17 | 2,211 | 77,386 | 14 ✓ | 46 / 45 | 15,814 | 89 | 87.2 s | 887 | 25.4 | 0.195 |
| mod | 17 | 2,217 | 77,596 | 2 ✓ | 45 / 44 | 15,750 | 89 | 75.5 s | 1,028 | 29.4 | 0.225 |
| mul | 17 | 2,115 | 74,026 | 83,810,205 ✓ | 44 / 43 | 14,425 | 89 | 72.9 s | 1,016 | 29.0 | 0.233 |
| subneg | 17 | 2,139 | 74,866 | 4,294,967,294 ✓ | 44 / 43 | 14,429 | 89 | 72.9 s | 1,027 | 29.3 | 0.233 |

**6/6, 942,766 tokens, every one equal to the reference; HALT and exit correct in all six.**

Baseline, the same driver running `sum` directly (depth 1): 139 steps, 4,866 tokens exact,
exit 15, 2.2 s = **63.9 steps/s** (`paged_depth1_sum.json`). Depth 2 therefore costs
14,119 / 139 = 101.6 machine steps per emulated step, and 63.9 / 0.264 ≈ 242× in wall time.
For comparison, fp64 is ~214× (FEATURE_MATRIX).

Second configuration, unpaged (`spec_longrun`, rowblock 140, chunked prefill, one shared GPU;
`depth2_{div,mod,mul,subneg}_gpu.json`): div/mod/mul/subneg 4/4 exact with exits correct,
748–833 tok/s. cmp and sum fail on that path because of the prompt-reach limit above.

## C. ISA depth 3: blocked, measured (paging attempted)

E2 = emulator(emulator(SRC)) compiled for the 0.5B adapter (`run_isa_emulation.py --depth 3
--plan`):

| | E1 = emulator(SRC) | E2 = emulator(E1) |
|---|---|---|
| instructions | 1,563 | **22,397** |
| prompt tokens | 12,541 | **179,213** (window 32,768; v2 fetch proven to 32,767) |
| reference run | 14,119 steps, exit 15 | **1,375,488 steps, exit 15** (48.1M tokens) |
| distinct words written | 69 | **1,942** |

Two independent blockers:

1. **Program size.** The prompt alone is 5.5× the position range. The bulk is E1's bytecode,
   which E2 must load as data: 1,563 instructions × (op, imm) stores.
2. **Live memory.** Any depth-3 run must keep E1's code readable for the whole run. That is at
   least one live word per E1 instruction (1,563, or ~780 if two are packed per word) against a
   horizon of ~150–340 words.

Compaction bounds run length, not program size or live memory.

Code paging (`feat/05b-selfhost-paging`, SELFHOST_05B.md §2) removes blocker 1: the prompt
holds only resident pages. It does not touch blocker 2:
* compaction keeps one store frame, plus usually its predecessor, per live word;
* so E1's 1,563-instruction code table alone needs ≥ 1,563 kept frames (≥ 54,705 tokens), and
  the 1,942 non-zero words written need ≥ 67,970 tokens. R_Z (zero bytes need no key) does not
  help here, because these words are non-zero;
* that is more than the 32,768-position window, and 2.8× the v2-reach proven read reach
  (24,638 tokens ≈ 340 live words, SELFHOST_05B.md §3.2; v2: 11,121–11,956).

**Attempted on the 0.5B under paging** (`run_paged_emulation.py --what depth3:sum`: sound
speculation, R_Z, frames ≤ 11,000, code ≤ 8,000). The run emitted **1,230 frames = 43,050 tokens,
every one exact**, then stopped `code_set_too_large` (41.9 s; `paged_depth3_sum.json`). That is
0.09 % of the 1,375,488 steps, and the run is still inside E2's straight-line loader of E1's code:
* each live store frame's fetch PC must stay resident (paging rule P1);
* the loader's PCs are all distinct, so the code budget fills.

The schedule simulator (`simulate_depth3_schedule.py`, the same driver on the reference engine)
stops at the same frame. With code ≤ 12,000 (the most that the v2 prompt-reach limit above
allows) it gets to frame 1,705 and then stops `live_set_too_large` at 313 kept frames.

This is the wall that stops Doom in SELFHOST_05B.md §6. Depth 3 needs a denser memory
representation: an in-model memory sweep, or a frame that carries more than one word. The
depth-3 reference run is exact (exit 15).

## D. Host-embed: the 0.5B VM inside Qwen2.5-1.5B

`host_embed.py`. Host: the real **Qwen2.5-1.5B** checkpoint (hidden 1,536, 28 layers, 12q/2kv
heads of 128, FFN 8,960, vocabulary 151,936, tied, θ = 1e6).

**What the combined model is, exactly.** It is **not** the stock 1.5B config. It is a new
52-layer Qwen2 config (`Qwen2ForCausalLM` architecture, every layer the stock
`Qwen2DecoderLayer`) built as follows:

* **Layers.** The checkpoint's real 28 layers are stacked on top of the VM's 24 layers: VM
  layers 0–23, then the host layers 24–51.
* **Residual width.** 3,584. The host owns dims 0–1,535, the VM owns dims 1,536–2,431, and
  dims 2,432–3,583 are zero. No dim is shared. Each model's weights read and write only its
  own dims. The only coupling is RMSNorm's mean over all 3,584 dims.
* **Host values.** Every host weight value is the checkpoint's (bf16 → fp32, exact), placed
  into larger zero-padded matrices. Its 12 q heads go to slots 0–5 and 7–12 of 14.
* **The one host modification.** Every host RMSNorm weight (2 per layer + final) is multiplied
  by √(1536/3584) to undo the wider mean. **So the host's layers are not byte-unmodified:
  their norm weights change; all other host values are unchanged.**
* **Vocabulary.** The host's 151,936 rows are unchanged in the host dims and 0 in the VM dims.
  308 new rows hold the VM's tokens.
* **VM values.** VM norm weights are ×½, VM q_proj is ×√2, and the VM's heads are re-laid
  into 128-dim heads.

| | value |
|---|---|
| hidden | 3,584 (= 4 × 896): host dims 0–1,535, VM dims 1,536–2,431, 2,432–3,583 zero |
| layers | 52: **0–23 the VM's layers**, **24–51 the host's layers** |
| heads | 14 q / 2 kv, head_dim 128 (host: q heads 0–5 → kv 0, 7–12 → kv 1; 6 and 13 unused) |
| FFN | 8,960 (VM uses units 0–4,863 in its layers) |
| vocabulary | 152,244 = the host's 151,936 + 308 new ids for the VM's tokens (VBASE + k → 151,936 + k), tied |
| RoPE / eps | θ 1e6, eps 1e-6 (both models' values) |

Why the stacking. The VM has no q/k/v biases, so on text positions (VM dims 0) its layers add
**exact zeros**. The host does have biases, so if both ran in the same layers the host would
write into the residual at VM positions and change the VM's RMSNorm. Putting the VM first and
the host after it keeps the VM's residual untouched until its last layer. The host then writes
only host dims, and the final logits for VM ids are VM-row · VM-dims over a positive common
normaliser.

What is exact and what is not:
* RMSNorm now averages over 3,584 = 4 × 896 dims, so the VM's norm weights are halved, a
  power of two (exact as long as eps is negligible against the VM's anchored mean square).
* The VM's 64-dim heads sit in 128-dim heads with dim i → 2i and i+32 → 2i+64. Those carry the
  identical RoPE frequency (θ^(−i/32)), and the cos/sin tables are bit-identical.
* The score scale 1/√128 vs 1/√64 is folded into q_proj as ×√2. **This is not exact** (each q
  weight is rounded); the gate decides.
* The host's norm weights are scaled by √(1536/3584) (**not exact**: rounding, and eps no
  longer scales). It is measured below.

Execution. This is literally transformers 4.57's `Qwen2DecoderLayer` / `Qwen2RMSNorm` /
`Qwen2RotaryEmbedding` with dense fp32 combined weights. The layers are materialised one at a
time on the GPU (all 52 dense would be ~23 GB), the whole batch passes through layer L before
layer L+1 is built, SDPA uses the memory-efficient kernel with the causal mask written out,
and TF32 is off. The VM gate is **teacher-forced**: the argmax at every position of prompt +
reference trace must equal the next reference token. That is the full-chunk verify rule (equal
to greedy generation, with the same float-shape caveat as SPECULATION_ALL_MODELS §2.1). The
VM's prompt and frames use only the new ids.

| gate | result |
|---|---|
| VM, builder battery | **11/11 programs, 1,831/1,831 tokens exact** |
| VM, corpus88 | **88/88 programs, 130,218/130,218 tokens exact** (454 s, one shared GPU) |
| VM, 1,096 corpus: every program with prompt + trace ≤ 9,500 tokens | **1,054/1,054 programs, 1,291,084 tokens exact** (incl. DIV/MOD; 15,968 s on a shared GPU, 4 programs per layer pass) |
| VM id vs best host-text id, at every VM position | min margin **791,677** logits; VM top-1 vs top-2 min gap 439,827 (over all 1,054 + 88 + 11 programs) |
| host, wikitext-2-raw test, 64 windows × 1,024 tokens (65,472 scored), vs the unmodified fp32 host | **perplexity 10.35913 → 10.35907; top-1 agreement 65,513 / 65,536 = 99.965 %; mean KL 7.2e-7; max \|Δ log p\| 0.118**; a VM id never comes near the top on text (best VM id ≥ 11.2 logits below the host's top) |

Negative controls (battery, `EMU05B_ABLATE`):
* without the ×½ VM norm compensation: **0/11** (every program wrong at its first token). The
  gate has teeth;
* without the ×√2 q scale: **11/11**. The VM's attention is hard enough that the √2 temperature
  change does not move any argmax on the battery, so the inexact ×√2 rounding is not load-bearing
  there.

The 23 top-1 flips on text are host near-ties moved by the norm rescale and the wider GEMMs.
The VM layers add exact zeros on text, so they are not the cause.

Not done: an autoregressive KV-cache generation loop on the combined model (the dense combined
model does not fit the GPU; a block-sparse runner would be a different float order, so it would
need its own gate); hosts other than 1.5B; text benchmarks other than wikitext-2.

## Proposed FEATURE_MATRIX text (0.5B column)

* **Emulation A — own-forward:** `Mechanism form, v2 (2026-11-25): a c4 program ON the 0.5B
  computes the 0.5B's next tokens from a token context (frame clock, fetch-CAM scan, byte
  MEM-row CAM with latest-wins and zero sink, datapath). For the 5-step target IMM/PSH/IMM/LI/HALT:
  1,571,571 tokens, every one exact; the program's output is equal to the real 0.5B's stream (176
  tokens). 0.0027 emulated steps/s (8,980 machine steps per emulated step), paging + compaction
  + R_Z + sound speculation, shared GPU. A 7-step target exceeds the live-memory horizon
  (simulated). The literal float forward does not fit (~304K weight values vs ~150–340 live
  words). EMULATION_05B.md`
* **Emulation B — ISA depth 2:** `yes (2026-11-25, v2): the fp64 27-opcode emulator (malloc
  replaced by fixed addresses) on the 0.5B, 6/6 programs (sum + 5 ALU), 942,766 tokens all exact,
  HALT and exits correct. sum: 494,166 tokens in 526 s, 0.264 emulated steps/s vs 63.9 direct
  (~242×; 101.6 machine steps per emulated step). Code paging + compaction + sound speculation,
  shared GPU. Every run needs compaction: 82–751 reads per program are older than the
  ~12K-token limit.`
* **Emulation C — ISA depth 3:** `blocked, measured: under paging the 0.5B ran 1,230 frames
  (43,050 tokens, all exact) of 1,375,488, then code_set_too_large inside the E1-code loader. A
  simulated run with the largest usable code budget hits live_set_too_large at frame 1,705.
  Needs ~1,942 live words vs ~150–340. Reference run exact (exit 15).`
* **Emulation D — host-embed:** `yes (2026-11-25): the v2 VM inside the real Qwen2.5-1.5B as one
  52-layer Qwen2 config:
  - layers: VM 0–23, then the host's 28 real layers as 24–51;
  - width: hidden 3,584 = host dims 0–1,535 + VM dims 1,536–2,431 + zero;
  - heads 14q/2kv × 128; vocabulary +308 ids for the VM;
  - host weight values unchanged except its RMSNorm weights, which are scaled by √(1536/3584).
  VM teacher-forced token-exact: 11/11 battery, 88/88 corpus88, 1,054/1,054 corpus-1096 programs
  ≤ 9.5K tokens (1,291,084 tokens). Host wikitext-2: perplexity 10.3591 vs 10.3591 unmodified,
  top-1 agreement 99.965 %.`

**Proposed addition to the 0.5B column's limits row:** `v2 prompt-reach limit (2026-11-25): an
instruction whose prompt row is past ~12.1K tokens is executed wrongly (PC byte 0 → 0), on GPU
and CPU. A prompt over ~12.9K tokens also breaks the first frame. Workaround: code paging.
Root cause not localised; the L2 fetch lemma still holds. EMULATION_05B.md`

## Proposed STATUS_MAP text

> 0.5B emulation (feat/05b-emulation, v2):
> * A: own-step mechanism form PASS on a 5-step target, 1.57M tokens exact.
> * B: depth 2 6/6 token-exact (942,766 tokens).
> * C: depth 3 blocked by the live-memory horizon (1,230 frames exact, then
>   code_set_too_large).
> * D: host-embed in Qwen2.5-1.5B, VM 1,054/1,054 + 88/88 exact, host perplexity 10.3591 vs
>   10.3591.
> * New: a v2 prompt-reach limit at ~12.1K tokens.

## Files

* `c4_min/emulation05b/isa_emulator.py` — depth-2/3 emulator source (reuses test_selfemu).
* `c4_min/emulation05b/run_paged_emulation.py` — the A/B/C driver on the 0.5B (paging +
  compaction + speculation, via `run_selfhost_05b.run_code`).
* `c4_min/emulation05b/run_isa_emulation.py` — the unpaged B driver; `--plan` gives sizes.
* `c4_min/emulation05b/ownstep_emulator.py` — A; `run_ownstep.py` is the unpaged driver,
  superseded by the paged one.
* `c4_min/emulation05b/simulate_ownstep_schedule.py`, `simulate_depth3_schedule.py` — schedule
  simulators (reference engine, same driver).
* `c4_min/emulation05b/host_embed.py` — D (`--stage vm|host`, `EMU05B_ABLATE`).
* `c4_min/emulation05b/read_ages.py` — the read-age census.
* `c4_min/emulation05b/probe_prompt_reach.py` — the prompt-reach probe.
* `c4_min/fast_qwen05b.py` — the opt-in `softmax_lastdim` layout (the same diff as the self-host
  branch).
* `analysis/emulation05b/` — result JSONs.
