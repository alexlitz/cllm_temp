# Running the 0.5B VM past its context window

*[2026-11-23; branch feat/vm-longrun; AI-written, pending review. Measured results are in
the last section; everything above it is design.]*

## The problem

One VM step is a 35-token frame. The stock config has 32,768 positions, and the build's
positional mechanisms have shorter measured reach (phase compensation is compiled for a
20,000-position horizon; corpus runs used a 16k context). A one-line compile on the
system-prompt compiler is ~19,800 steps (~690K tokens), a depth-2 self-emulation ~29K
steps, Doom tens of millions. All machine state lives in emitted tokens: registers in the
latest frame, memory as `MST addr val` rows scattered through history, the program in the
prompt. So long programs need the history to be shortened without losing state.

## Options

**(a) Context compaction by frame selection (chosen).** At a frame boundary, restart
generation from `prompt + a subset of the already-emitted frames, verbatim, in order`.

- What the host does: decodes PC/address byte tokens to integers, looks up each frame's
  opcode in the program (to know whether a store is 1 byte or 4), tracks which emitted
  frame is the latest writer of each byte address, and selects frames. It then re-runs
  the stock prefill on the shorter token list.
- What the host does not do: it never creates a token. Every token in the compacted
  context was emitted by the model (or is the original prompt). No register or memory
  value is computed, altered, or re-encoded by the host.
- Rule strained: "no host state". The host holds no VM state the model lacks, but it
  does decide which of the model's own tokens stay visible. This is the same kind of
  work as KV-cache eviction, done on token ids. It is host-side and should be described
  that way.
- Cost: one prefill per compaction over `prompt + kept frames`; context size is bounded
  by live memory, not run length.

**(b) In-model memory sweep.** The model itself periodically re-emits every live
`(addr, val)` so plain truncation loses nothing. No host selection at all. Costs: new
opcodes or a sweep mode in the frame protocol, an in-model iterator over live addresses
(a CAM "next key after X" primitive that does not exist), and sweep tokens proportional
to live memory on every pass. Strains the 35-token frame rule unless sweeps are expressed
as ordinary frames. This is the cleaner end state and is not built here.

**(c) Sliding-window KV eviction.** Drop the oldest KV entries. Correct only if every
live byte was written inside the window, which stack and global data violate at once
(a variable written once and read 10k steps later). Rejected as incorrect without (a)'s
liveness tracking; with it, it is (a) plus position bookkeeping, and stock
`DynamicCache` eviction would leave RoPE positions non-contiguous.

## Why plain selection is not enough: the op is not in the frame

A store row is a CAM key only if the frame's opcode is a store, and the frame's opcode is
fetched through the **previous frame's PC** (distance-35 copies). A store frame copied
without its true predecessor would fetch the wrong opcode: its keys may vanish, or a
non-store frame may be read as a store and write junk keys (an SI mis-read also forwards
an early key addressed by the previous frame's STK). An MNP frame's row 33 is also the
"emitted-zero" sink, which carries the row's input byte.

A kept frame is **faithful** when its true predecessor is the frame before it in the
compacted stream. A faithful frame recomputes exactly as it did originally (same tokens
at every fixed distance it reads). Stale stores that are faithful are harmless: every
byte they wrote has a later live writer, and order is preserved.

## Selection rules

Frames are numbered 1..L in emission order; 0 is the seed frame (always in the prompt).

- **R1 tail.** Keep L, L-1, L-2 (the next frame reads L; L must be faithful).
- **R2 live stores.** Keep every store frame that is the latest writer of at least one
  byte address (SC covers 1 byte, other stores 4).
- **R3 left closure.** If a kept frame is a store frame, keep its predecessor. So every
  run of kept frames starts with a non-store frame (or frame 1, whose predecessor is the
  seed), and every kept store frame is faithful.
- **R4 right closure.** If frame k is kept (or k = 0) and frame k+1 is a store frame,
  keep k+1. So the frame that originally followed the end of any run is a non-store
  frame.

Consequence: the first frame H of each run is a true non-store frame whose opcode is
mis-fetched as `code[PC(X)]`, X being the last frame of the previous run. That opcode is
the op of X's original successor, which R4 makes a non-store. H therefore enables no
store keys, and its row-33 zero sink sees a zero byte because H is a true MNP frame.
Everything else in the stream is faithful.

Compaction triggers when the context reaches a token limit (default 9,000, inside the
measured ~10.4k phase-compensated reach), or every N frames when forced for testing. If
the kept set alone exceeds the limit the run stops with an explicit `live_set_too_large`
verdict: live memory is bounded by the positional horizon, about 100–250 live words.

## Limits that remain

- Live memory must fit the horizon. A program with thousands of live words cannot run
  under this scheme; option (b) or a longer-reach CAM is needed.
- No initial data segment and no I/O opcodes in this build (see the compile-on-machine
  section below).
- Each compaction re-prefills; positions restart at 0. Throughput cost is small next to
  the per-token loop.

## Compile-on-machine (self-host): not attempted, blocked on four measured items

Checked 2026-11-23 against the fp64 package's system-prompt compiler
(`hf_release/c4-vm-minflop/c4vm_minflop/system_prompt.json`, the program
`compile_on_machine` runs for `int main(){ return 6*7; }`):

| requirement | compiler needs | this build has |
|---|---|---|
| program in the prompt | 6,383 instructions = 51,065 prompt tokens (8 per instruction) | 32,768 positions total; fetch verified to a few hundred instructions |
| opcodes | 32 distinct; all wired except **READ** (2 sites) and **PRTF** (2 sites) | no I/O opcodes |
| initial memory | 460 cells (456-byte data segment + argv block at 0x10000..0x18004) | no initial-memory serialisation in the prompt |
| start state | SP = BP = 0x400000, `main(argc, argv)` prologue | seed frame SP = BP = 0x10000, no arguments |
| live memory | 765 cells at exit (305 written + 460 initial) | compaction horizon ~100-250 live words (each live store costs 35-70 context tokens) |

The first row alone rules it out: the compiler does not fit in the position range
before a single step runs. Compaction addresses run length, not program size or live
memory. Getting self-host on the 0.5B needs, in order: a denser program encoding or a
fetch path that does not hold the whole program in context, READ/PRTF, an
initial-memory section in the prompt, and a memory representation whose context cost
per live word is much lower than one frame.

## Measured results (2026-11-23, build `autonomous_qwen05b_divmod_endpark.py`)

Every emitted token is compared after generation against the reference trace
(PC, AX, SP, BP, STK, MEM marker/address/value, END per frame, then HALT). A forward
guard asserts the model only ever receives `input_ids`, `past_key_values`, `use_cache`.
Reports are in `analysis/autonomous_longrun/`.

| gate | result |
|---|---|
| long program (`loop_mix`, n=60): 2,859 steps = **100,066 tokens**, 3.05x the 32,768-position window | **pass, every token exact**; 12 compactions at the 9,000-token trigger, max context 8,969 tokens, at most 19 frames kept; 6,805 s on a shared GPU 0 |
| 88-corpus, 72 programs of <=1,500 tokens, compaction forced every 4 frames (CPU) | **72/72 pass**; 38 programs compacted at least once, 88 compactions in total (the rest halt in under 5 frames) |
| 88-corpus, the 16 programs of >1,500 tokens, compaction forced every 20 frames (GPU 0) | **16/16 pass**; 136 compactions, 100,746 tokens |
| ids 450 / 451 / 750 (the former long-context failures) | all pass under forced compaction (22 / 21 / 14 compactions) |

So the 88-corpus is **88/88 with compaction forced**, split across two forcing intervals
because a 20-frame interval never triggers on the short programs. The word-memory and
byte-coherent references were checked equal on the long program before the run.

Live-set sizes seen: at most 19 kept frames on loops, 95 on the deepest recursion in the
sample (`rec_sum`, id 750, max context 4,309 tokens). Recursion depth is what grows the
kept set, since each live stack word keeps one or two frames.

Not measured: runs beyond 100K tokens; programs whose live memory approaches the
horizon; an uncontended throughput number (both GPUs were shared throughout).
