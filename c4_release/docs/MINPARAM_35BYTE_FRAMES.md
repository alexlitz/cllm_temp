# llmvm-fp64 / llmvm-fp32 behind the 35-byte-token frame

*[draft — AI-written, pending review]*

Branch `feat/minparam-35byte-frames` (off `minflop-canonical` 33b9847f), 2026-11-24.
Code: `c4_min/minparam_frames/`. No stored weight of any existing package was changed;
the framed machines are new builds with their own census. All runs on CPU; the machine
was shared (load average 80–150 on 64 logical CPUs) throughout, so wall times are
upper-bound-ish and vary between runs.

## 1. What was built

Two new designed-cell networks, **llmvm-fp64-frames** (`fp64.py`, one float64 per
32-bit value) and **llmvm-fp32-frames** (`fp32.py`, float32 16-bit half-limbs), that
speak the 0.5B's 35-byte-token step frame:

* **Input = token ids only.** The prompt is the 0.5B prompt, id for id (`BOS`; one
  8-token entry per instruction `[MIN, idx lo, idx hi, OP, imm b0..b3]`; `SEED`; the seed
  frame). Then the plain greedy loop: one forward per token, argmax, feed the argmax back
  (`run.generate`). The host computes nothing else.
* **Output = the next frame, one token per forward**: `PC`+4 bytes, `AX`+4, `SP`+4,
  `BP`+4, `STK`+4 (the word at the new SP), `MST`/`MNP` + 4 address + 4 value bytes,
  `END`; after the frame of a `HALT` step the network emits `HALT`. Ids are the 0.5B's
  (100,000 + local id); the vocabulary is the 308 ids of the codec.
* **Causal.** A row reads only itself and earlier rows (attention over a KV cache).
* **The byte work is in the weights.** byte → value is the token embedding (byte `b` →
  lane `X = b`); value → byte is round cells + emit-select cells + the unembedding
  (logits `2b·x − b²` over the 256 byte tokens, one gain per marker token).
* **Memory = the token history.** Reads are exact-match attention heads over the MEM rows
  that earlier frames emitted (latest write wins, a never-written address reads 0). The
  min-param CAM cell is **not** used on the frame path, and there is no host-side store.
* **Every unit is evaluated as its designed cell.** Fetch, add/sub carry, compare,
  shifts, bitwise, MUL, DIV/MOD, dispatch and all byte cells are units of the network
  (§3). Nothing on the frame path calls the packages' state-vector runtimes; those stay
  as the fast path.

### 1.1 How one step runs (per-token form)

All rows run the same network; a row's role is decoded from the token stream:

1. **Embedding**: byte tokens → `X`; marker tokens → a type one-hot; opcode tokens → an
   opcode one-hot. Positional lane `P` = position (exact integer; float32: < 2^24).
2. **Frame position decode**: a recency head finds the latest marker (type + position);
   `dist = P − P_marker`; exact relu detectors give `ROLE(type, dist)` one-hots.
3. **Step row** = the row whose input is `END`/`SEED` (`ROLE(END,0)`): recency heads keyed
   on roles pick the previous frame's 28 bytes and the store flag; the fetch head finds the
   prompt entry whose index equals PC (keys are built on the entry's last row); memory
   heads read `mem[AX]`, `mem[BP]`, `mem[BP+4]` and `mem[SP′]`; ALU, dispatch and byte
   cells produce the next frame's 28 bytes, the store flag and the halt flag. The step row
   itself emits `PC` (or `HALT` if the frame that just ended was a HALT step).
4. **The other 34 rows**: a recency head reads the latest step row's 28 bytes + flags; the
   row's role picks one byte (emit-select cells) or a marker gain; unembedding → argmax.

Every attention head is a softmax1 head with ALiBi whose constants make the selection
exact in floating point: the target row's weight is exactly 1.0 and every other weight
underflows to exactly 0.0 (proof `check_heads.py`). Latest-wins memory comes from the
ALiBi slope (two writes to one address are ≥ 35 rows apart), miss-reads-0 from the
softmax1 sink — not from a hard argmax in code.

**Two evaluators, same weights.** *dense* runs every cell on every row and every head over
every cached row (the literal network). *fast* skips step-scoped cells on non-step rows and
sums each head only over rows whose weight can be non-zero. Fast == dense is gated
bit-for-bit (all residual lanes on step rows, all non-step-scoped lanes on every row) on
the full 88-program corpus for both builds (§4).

**Per-token vs whole-frame.** Only the per-token form was built; it is exact and cheap
enough (§6): the step's work happens once per frame at the step row, the other 34 rows run
decode + emission. A whole-frame form (35 tokens out of one forward) would not meet "one
forward per emitted token"; it was not built, so nothing is measured for it.

### 1.2 Frame codec — BLOG_SPEC disagreement (0.5B followed, as instructed)

`BLOG_SPEC.md` §Registers describes a **30-token** step: PC/AX/SP/BP (marker + 4 bytes
each), one MEM marker + 8 bytes, STEP_END. The 0.5B emits **35**: it adds a `STK` field
(marker + the 4 bytes of `mem[SP]` after the step), splits the MEM marker into `MST`
(store) / `MNP` (no store, 8 zero bytes), ends the seed frame with `SEED` instead of `END`,
and emits `HALT` after the halt frame. BLOG_SPEC's prompt (raw bytecode bytes with
separators, then argv strings) also differs from the 0.5B's 8-token instruction entries.
Both framed machines follow the 0.5B; `codec.check_codec_matches_05b()` asserts every id,
the prompt builder and the reference frame encoder against the 0.5B module.
(The machine embeds `END` and `SEED` identically — both mean "frame ends here".)

### 1.3 ABI (same as the 0.5B corpus runs)

Instruction-index PC (16-bit fetch: programs ≤ 65,536 instructions), LEA/ENT/ADJ in slot
units, word memory at byte addresses, `SP = BP = 0x10000`, no data segment, no argv, no
I/O; DIV/MOD unsigned (÷0 → 0), compares signed, SHR arithmetic — the
`standalone-noargs-empty-data` adapter of `validate_autonomous_corpus88.py`.
**Not wired in the base builds**: `LC`/`SC` and the I/O opcodes. **The I/O builds (§10)
wire both, with the 0.5B I/O build's protocol.
Horizons: memory latest-wins up to 1.7·10^10 rows (fp64; precisely: a word last written ≤ 2^34 − 24 = 17,179,869,160 rows earlier reads exactly, at 2^34 it reads half its value, beyond 2^34 + 23 it reads 0 — measured on a real run and reproduced on the CPU evaluator, SELFSIM_L5B.md §5.2; the unbounded build caps the distance and has no such limit) / 3.4·10^7 rows (fp32);
float32 positions are exact below 2^24 = 16.7M tokens (≈ 479k frames), which is the
fp32 build's binding limit.

## 2. Census (non-zero weights)

`python -m c4_min.minparam_frames.census` → `analysis/minparam_frames/census.json`.
*Unrolled* = every physical weight position. *Stored* = cells with an identical weight-value
signature counted once (weight tying across byte / bit / round / field replicas). Stored is
computed mechanically, so it is not directly comparable to the packages' 217 / 332.

| | llmvm-fp64-frames | llmvm-fp32-frames |
|---|---|---|
| **stored / unrolled** | **1,999 / 3,521** | **1,898 / 7,531** |
| distinct values | 800 | 692 |
| layers (attention + FFN pairs) | 18 | 104 (32-round long division) |
| heads / FFN units / residual lanes | 45 / 532 / 480 | 45 / 1,071 / 979 |
| build fingerprint (sha256 of every weight + schedule) | `67c15c67…` | `6844352e…` |

By area (stored / unrolled):

| area | fp64 | fp32 |
|---|---|---|
| token embedding (255 byte values, 11 marker/type rows, 40 opcode one-hots) | 258 / 308 | 258 / 308 |
| unembedding (256 parabola rows + 9 marker gains) | 512 / 528 | 512 / 528 |
| frame position decode (latest-marker head, 9 dist detectors, 42 role ANDs) | 141 / 305 | 141 / 305 |
| previous-frame gathers + word assembly | 19 / 252 | 17 / 265 |
| program-entry gathers + fetch keys | 92 / 127 | 92 / 127 |
| fetch head | 104 / 104 | 104 / 104 |
| memory heads (+ address squares) | 30 / 180 | 32 / 188 |
| emission (emit head, byte select, marker gates) | 69 / 177 | 69 / 177 |
| step core (ALU, dispatch, next-frame bytes) | 774 / 1,540 | 673 / 5,529 |

The frame interface (everything except the step core) is ~2,000 unrolled weights. The
shipped packages' 217 / 332 count cells that exchange whole values with host code and run
several units as host arithmetic, so they contain none of it.

## 3. Units: designed cell? evaluated as cell on the frame path? proof

"Package" = the shipped state-vector runtime (README "How it executes (honest)").

| unit | package | frame path (both builds unless noted) | proof (queue id, `~/c4_runs/proof_queue/done/`) |
|---|---|---|---|
| token embedding (byte→value, markers, opcodes) | none (host passes values) | **new cell, evaluated** | `mpframes-{fp64,fp32}-embed-unembed-exh-r2` (EXH) |
| frame position decode (latest marker, dist, roles) | none | **new, evaluated** | same job, part E2 (every dist < 2^24 × every type) + `mpframes-*-heads` |
| previous-frame byte gathers | none | **new heads, evaluated** | `mpframes-*-heads` |
| fetch (instruction at PC) | host lookup | **new exact-match head, evaluated** | `mpframes-*-heads` (EXH per byte term) |
| memory read | CAM cell read by hard-argmax code | **new exact-match heads over emitted MEM rows, evaluated** (softmax1, no hard argmax) | `mpframes-*-heads` (latest-wins and miss-reads-0 by underflow margins) |
| word assembly / byte extraction | none | **new round cells, evaluated** | `mpframes-*-stepcore-z3` (byte-cell lemmas) |
| ADD / SUB / LEA / SP±4 / ENT / ADJ / LEV (carry, wrap) | host arithmetic | **new cells, evaluated** (fp64: add + magic-round wrap; fp32: 2-stage carry normaliser) | `mpframes-*-stepcore-z3` |
| compare (signed) | host arithmetic | **new cells, evaluated** (sign bits + relu step detectors) | `mpframes-*-stepcore-z3` |
| bitwise AND/OR/XOR | fp64: SiLU per-bit cell, bits by host shifts; fp32: host | **cells, evaluated** (bits by round cells) | `mpframes-*-stepcore-z3` (+ BV identities) |
| SHL / SHR | host arithmetic | **new, evaluated** (fp64: gated 2^n chain + magic floor; fp32: 5-stage bit barrel shifter) | `mpframes-*-stepcore-z3` (all 32 counts + counts ≥ 32) |
| MUL | fp64: §593 half-product cell; fp32: limb SwiGLU | **cells, evaluated** (fp64: 3 half products; fp32: 10 byte products + byte carry chain) | `mpframes-*-stepcore-z3` (cell == schoolbook; ring identity + LIA) |
| DIV / MOD | fp64: log-sink cell (ran as cell); fp32: host long division | **cells, evaluated** (fp64: softmax1 log-sink reciprocal with PWL ln keys + one ±1 corrector; fp32: 32-round restoring long division) | fp64: `mpframes-fp64-recip-bound` + `…-stepcore-z3`; fp32: `…-stepcore-z3` (every round + assembly) |
| dispatch (one-hot commit) | host mux | **SwiGLU gates on the fetched one-hot, evaluated** | `mpframes-*-stepcore-z3` |
| STK′ (own write wins, else mem[SP′]) | host | **cells, evaluated** | `mpframes-*-stepcore-z3` |
| HALT | host | **cells, evaluated** | `mpframes-*-stepcore-z3` + emission proof |
| emission + unembedding | none | **new, evaluated** | `mpframes-*-embed-unembed-exh-r2` (E3/E4) |

**Float exactness.** The Z3 model is exact rational arithmetic. For each opcode,
`check_alu.py` also proves, for every cell that can influence the outputs (zero-gated value
paths excluded — their outputs are exactly 0 for any finite input), that every weight×input
product and every dot-product partial sum stays below 2^53 (fp64) / 2^24 (fp32) times its
granularity, every magic-round argument is in range and never a tie, and every gate is a
non-negative integer (0/1 where used as a switch); so the float evaluation equals the exact
model in any summation order. The deliberately inexact path is the fp64 reciprocal
(`RECIP`, `a·RECIP`), covered by the rigorous bound in `check_recip.py` (relative error
≤ 1.3·10⁻¹¹, |a·RECIP − a/b| ≤ 0.055 < ½ for all a, b < 2^32).

## 4. Gates

Reference = the 0.5B's: `validate_autonomous_corpus88.reference` + `frame_tokens`
(`codec.frame_tokens` is asserted identical). Every emitted token is compared, including
markers, zero memory fields and the final `HALT`. Per-program results are copied to
`analysis/minparam_frames/gates/commit_<sha>/` (the frozen worktree each queue job ran in;
weights identical across these commits — same build fingerprints) and the queue verdicts to
`analysis/minparam_frames/gates/queue_verdicts/`.

| gate | llmvm-fp64-frames | llmvm-fp32-frames |
|---|---|---|
| 88-program corpus, dense evaluator, every token | **88/88**, 130,218 tokens (`mpframes-fp64-c88-both-*`) | **88/88**, 130,218 tokens (`mpframes-fp32-c88-both-{0,1}of8`, `…-{2..7}of8-r2`) |
| fast == dense (bit-identical residuals, 88 programs) | **88/88** | **88/88** |
| full 1,096 corpus, fast evaluator, every token | **1096/1096**, 2,819,436 tokens = 80,524 frames + 1,096 HALT; longest program 293,257 positions, no compaction (`mpframes-fp64-c1096-*of16`; 12,558 s decode summed over 16 processes) | **1096/1096**, same 2,819,436 tokens (`mpframes-fp32-c1096-*of32`; 9,469 s summed over 32 processes, newer fast evaluator) |
| operand battery (16 binary ops × edge + random operands, 8 memory/call/branch programs) | **1,320/1,320** (`mpframes-fp64-battery-*`) | **1,320/1,320** |
| self-emulation depth 2 (machine runs a C interpreter of its own bytecode; frame ABI, no malloc) | **sum: exit 15, 13,651 steps, 477,786 tokens all equal**, 1,958 s; ALU programs div/mod/subneg/mul/cmp **5/5** | **sum: same, 1,848 s**; ALU **5/5** |
| self-host one-liner | **not done** — §7 | **not done** |

Neither 1,096 run needs the 0.5B's context compaction: the frame machines have no
RoPE reach limit (memory horizon above).

## 5. Proof verdicts

| queue id | verdict | what |
|---|---|---|
| `mpframes-fp64-embed-unembed-exh-r2` | **PROVEN** (290 s) | 308 embedding rows; role decode for every position difference < 2^24 × 9 type states (8 marker types + none); 28 emit-select units × 256 × 2; 57,456 emission cases (35 offsets × 256 bytes × STORE/HALT), argmax == codec token, min logit margin 1. (First submission TIMEOUT at 3,600 s; the check was made faster, unchanged logic.) |
| `mpframes-fp32-embed-unembed-exh-r2` | **PROVEN** (100 s) | same statement for float32. First submission REFUTED: the *check* placed positions up to 2^24 + 1000, beyond float32's exact-integer range; it now uses P − PM with P < 2^24 (the stated domain). No weight changed. |
| `mpframes-fp64-heads`, `mpframes-fp32-heads` | **PROVEN** (5 s each) | 45 heads each select exactly one row; underflow U = 747.7 (fp64) / 104.3 (fp32); content heads exact on all 256×256 byte-term pairs; memory latest-wins horizon 1.7·10^10 rows (fp64) / 3.4·10^7 rows (fp32) |
| `mpframes-fp64-recip-bound` | **PROVEN** | stored-constant error 2.9·10⁻¹⁴, dot error 3.2·10⁻¹², RECIP relative error ≤ 1.3·10⁻¹¹, \|a·RECIP − a/b\| ≤ 0.055 < ½ for all a, b < 2^32; b = 0 → Q0 = 0 |
| `mpframes-fp64-stepcore-z3-r3` | **PROVEN** (905 s) | all 30 wired opcodes equal the reference step for all 32-bit inputs; next-frame byte cells exact; float evaluation exact on live cells; negative controls ADD-as-SUB, PSH-no-store, LT-unsigned, JSR-ret-pc refuted. (Earlier submissions withdrawn while the checker was being completed; the weights never changed.) |
| `mpframes-fp32-stepcore-z3-r3` | INCONCLUSIVE overall; **28/30 opcodes PROVEN** (every opcode except DIV, MOD) with float32 exactness (6,148 s) | the DIV/MOD round goals timed out (Z3 `unknown`, round 4/5) |
| `mpframes-fp32-stepcore-z3-r5-divmod` | **PROVEN** (1278 s) | DIV and MOD: every one of the 32 rounds (floor lemmas + div-free goals, case split on the compare), assembly, dispatch, float32 exactness; negative controls. Same weights; only the DIV/MOD checker changed. Together with r3: all 30 opcodes PROVEN for fp32. |

Negative controls (in the step-core jobs): ADD specified as SUB, PSH without its store,
LT unsigned, JSR storing PC instead of PC+1 — each must produce a counterexample.

## 6. Speed (plain, CPU, 1 thread, B = 1)

`python -m c4_min.minparam_frames.bench` on corpus88 programs 501 (203 steps, 7,106
tokens), 900 (149 steps) and 575 (17 steps); load average 137–145 during the runs.

| | ms / token | tokens / s | VM steps / s |
|---|---|---|---|
| fp64 frames, fast evaluator | 2.79 | 358 | 10.2 |
| fp32 frames, fast evaluator | 4.08 | 245 | 7.0 |
| fp64 frames, dense evaluator | 14.8 | 67 | 1.9 |
| fp32 frames, dense evaluator | 14.3 | 70 | 2.0 |

Dense cost grows with context (every head sums over every row); fast cost does not. The
1,096 runs (fast, longer contexts, loaded) averaged 4.45 ms/token (fp64, commit 4ffe09ac
evaluator) and 3.36 ms/token (fp32, commit 76b53041 evaluator, which keeps only rows that
can carry weight).
For scale (not measured here; quoted from FEATURE_MATRIX and SPECULATION_ALL_MODELS §1,
other load conditions): the packages' state-vector `step()` runs 793–810 (fp64) and
43–45 (fp32) steps/s; the 0.5B's CPU one-token loop runs 3 tok/s (package) / 69 tok/s
(lean runner), 1 thread. So the frame path is roughly 80× (fp64) / 6× (fp32) slower per VM
step than the state-vector fast path, and faster per token than the 0.5B on CPU.

## 7. Self-host and self-emulation through the frame path

**Self-emulation depth 2: done** (table in §4). The emulator (`selfemu.py`) is a C
interpreter of the frame ABI (instruction-index PC, slot-unit LEA/ENT/ADJ, word memory)
that keeps its tables at fixed addresses instead of `malloc`, and loads the guest's
bytecode with explicit stores, so it needs no data segment or I/O. 981 instructions;
fetch is exact for any program below 65,536 instructions (the 0.5B verifies 256).

**Self-host one-liner (base builds): not possible; see §10 for the I/O builds, which do it.**
The on-machine compiler (`system_prompt.c`) uses
globals and string literals (a data segment), `char` loads/stores (`LC`/`SC`, byte memory),
`malloc`, and `read`/`printf` (I/O). The 35-byte codec as the 0.5B defines it has no data
segment tokens, no I/O tokens and no byte-coherent memory rows; neither model can run the
compiler through its frame today. Needed, in order: (a) a data-segment section in the
prompt (address + value tokens, read by the existing memory heads — same mechanism as
frame MEM rows); (b) byte-coherent reads for `LC`/`SC` (4 heads, one per byte lane of the
emitted rows, plus a recency compare); (c) an input region in the prompt and an output
convention (bytes written to a reserved address range appear in the MEM rows, so the
emitted stream already carries them).

## 8. Sound speculation on frames

The 0.5B's rule (`SPECULATION_ALL_MODELS.md` §2.1: feed `[e_last, d_n … d_{n+S−2}]`, accept
the draft prefix the network itself predicts, append the network's own next token, roll
the KV cache back) applies unchanged: the framed machines are causal token models, and
`Runner.truncate` gives the rollback. `run.speculate` implements it. Measured soundness:
on corpus88 programs 575 and 900, both builds, four drafts each (the honest reference
stream; empty; every 97th token flipped; shifted by one) the output equals plain decoding
token for token in 16/16 runs; the honest draft is accepted ~35 tokens per round.
**No speed-up is claimed**: this evaluator processes the chunk's rows one after another,
so verifying costs the same as decoding. A batched-row evaluator (all chunk rows through
each sublayer together, causal mask inside the chunk) is what would make it faster; not
built. The state-vector tier-2 verifier (C0–C7) checks machine states, not tokens; it would
verify frames only after decoding them, which the frame path does not need.

## 9. Proposed FEATURE_MATRIX text (the owner decides)

Package update proposal: ship the frame builds as new versions next to the existing ones
(`llmvm-fp64` v2 = state-vector runtime + `frames/` with its own census; same for fp32),
keeping 217 / 332 as the state-vector cell count and reporting the frame build's census
separately. Not done here (no package files were changed).

* **Step frame** — fp64 and fp32: "**35 byte tokens** (frame build, branch
  `feat/minparam-35byte-frames`): same codec and ids as the 0.5B; every token equal to the
  0.5B reference stream on 88/88 and 1096/1096 (2,819,436 tokens) for both fp64 and fp32;
  embed/unembed proven exact (EXH), heads proven exact, step core proven per opcode (Z3);
  the state-vector `step()` stays as the fast path."
* **Step anatomy** — "35 tokens per VM step, one forward per token. The frame-end row
  (input END/SEED) computes the whole step with step-scoped cells; the other 34 rows decode
  their position and emit one byte or marker. Memory is read from MEM rows earlier frames
  emitted (exact-match attention, latest wins). No KV eviction or compaction needed on the
  1,096 corpus (longest 293K positions)."
* **Step format** — "35 byte tokens per VM step, one forward per emitted token (frame
  build); one state-vector `step()` per instruction (fast path)."
* **Program enters via** — "Program and seed frame as prompt tokens (0.5B format, 8 tokens
  per instruction); thereafter only the model's own emitted tokens (frame build). Host
  loader / compiler-as-system-prompt for the state-vector runtime."
* **Parameters: non-zero** — add "frame build: fp64 1,999 stored / 3,521 unrolled; fp32
  1,898 / 7,531".


## 10. The shared frame + I/O protocol (I/O builds) *[draft — AI-written, pending review]*

Added 2026-11-25 on the same branch (merged `feat/05b-io` for the protocol and its host loop).
`fp64.build(io=MODE)` / `fp32.build(io=MODE)`, MODE ∈ {`neural`, `tool`}, implement the
0.5B I/O build's extended frame protocol (`docs/IO_05B.md` §1, §5) as cells, token for token:

* **Vocabulary** = the 0.5B I/O ids (856 local ids; `codec.check_io_codec_matches_05b()`
  asserts every id and base address against `autonomous_qwen05b_io`).
* **Input section** between program and `SEED`: `T_IB(v)` → byte v at `0x10000+i`, `T_IS(v)` →
  `0xC00000+i`, `T_IE`/`T_IEOF` → 1/2 at `0xE00000+i`. Each row computes its own index i with
  a long-reach recency head (the last program-entry row; ALiBi slope 128 / 32) and becomes a
  byte-memory key; no N_MAX bank: rows < 2^23 (fp64) / 2^21 (fp32); the host loop's 1,024-row
  assert is the 0.5B's limit, bypassed only for self-host (same layout).
* **Byte-coherent memory.** Keys are rows, not frames: the row whose input is value byte j of
  a store frame holds key (frame address + j) and value = its own byte token (j ≥ 1 only for
  word stores; SC stores one byte — the frame's opcode is read early from the step row), and
  every input row holds its own key. A byte read is one exact-match head (latest wins by
  ALiBi, miss → 0 by the softmax1 sink); a word read is 4 byte heads (16 per step: AX, BP,
  BP+4, SP'). STK' is assembled byte-wise (this step's store wins where it covers SP'+k).
  This matches the 0.5B's byte oracle (`io05b_oracle`), including unaligned and overlapping
  word/byte stores.
* **LC/SC** wired (sign-extended byte load; one-byte store, frame `MST addr AX&255`).
* **Neural stdout**: a PRTF frame is `PC AX SP BP STK </think> BYTE(AX&255) <think> 0×6 END`
  (registers as NOP; `</think>` sits at the MEM marker's offset and is a MEM-type marker for
  the role decode). **Requests**: READ (neural) / OPEN READ CLOS PRTF (tool) frames end in
  `TOOL_CALL` (an END-type marker), registers as NOP; the host appends input rows and
  re-prefills.
* The host loop is the 0.5B's own (`io05b_run.run_io`) with a frame-machine engine
  (`io_gate.FrameEngine`): same re-prefill, tool runner and replay-consistency check; no
  compaction is needed (`compact_tokens` effectively off).

**Census (stored / unrolled).** fp64-io: neural 3,012 / 6,079, tool 3,016 / 6,078 (18 layers,
55 heads). fp32-io: neural 2,826 / 10,317, tool 2,830 / 10,316 (104 layers, 55 heads).
Build fingerprints: fp64 neural `74cb0371`, tool `bd21c0c4`; fp32 neural `fe150408`, tool
`ffb07cc1`. The base builds (`67c15c67`, `6844352e`) are unchanged.

**Gates (queue; every emitted token vs the reference stream the 0.5B I/O build is gated
against — `io05b_run.reference` → `io05b_oracle`; stdout vs reference and gcc).** The 0.5B I/O
gate JSONs store per-program `exact` flags, not the streams, so "byte-identical to the 0.5B"
here means: both equal the same reference stream on the same program (the 0.5B passed the
asm, print, stdin, argv and tool sets it ran; our asm stream totals 1,230 tokens, the 0.5B
asm gate's total).

| gate (io05b set) | fp64 | fp32 |
|---|---|---|
| neural asm (5) + argv (1) | **6/6**, 24,331 tokens | **6/6** |
| neural print (6: hello, ints, chars, loop sum, widths, strings) | **6/6**, 612,856 tokens | **6/6** |
| neural stdin (6, incl. interactive: 3 re-prefills) | **6/6**, 384,656 tokens | **6/6** |
| tool: flag_read, tool_hello, tool_missing, tool_stdin, argv_echo | **5/5**, 85,055 tokens | **5/5** |
| tool: tool_cat_file (22 tool calls, each a full re-prefill, ~2.8M token forwards) | **1/1**, 208,496 tokens (4,299 s) | **1/1** (6,099 s) |
| 88 corpus on the I/O builds (no input rows) | **88/88** | **88/88** |
| 1,096 corpus on the I/O builds | **1096/1096**, 2,819,436 tokens | **1096/1096**, 2,819,436 tokens |
| fast == dense, 12 asm I/O contexts incl. generated frames (`mpfio-dense-check`) | PROVEN | PROVEN |

Every row also checks stdout == reference == gcc, request/tool-log equality and replay
consistency across re-prefills. Queue ids `mpfio-*`; per-program JSONs in
`analysis/minparam_frames/gates/io_commit_50505774/`. (The first tool job
`mpfio-*-tool-asm-tool-argv` hit its 5,400 s timeout inside `tool_cat_file` — re-prefill
cost is quadratic in tool calls — and was re-run split as `-tool-small` + `-tool-catfile`.)

**Proofs (queue).**

| queue id (each × fp64/fp32 × neural/tool) | verdict |
|---|---|
| `mpfio-*-heads` | **PROVEN** 4/4: all 55 heads exact (incl. the input-start head up to 2^23 / 2^21 rows and the 16 byte-memory heads) |
| `mpfio-*-embed-unembed-exh` | **PROVEN** 4/4: 856 embedding rows; I/O emission cases (output and request frames); input-row keys, 3 kinds × every index < 2^23 (fp64) / 2^21 (fp32) |
| `mpfio-*-stepcore-z3-r2` (fp64), `-r3` (fp32) | **PROVEN** 4/4: all 36 opcodes (30 + LC SC PRTF READ OPEN CLOS) for all 32-bit inputs and read bytes; byte-memory key cells; STK' byte override; float exactness; negative controls refuted. Earlier attempts (`-stepcore-z3`, fp32 `-r2`) ended NO_RESULT_LINE on checker crashes (missing I/O lanes in the bit-substituted models; tuple claims on the fp32 DIV path) — fixed in the checker only |
| `mpfio-fp64-*-recip-bound` | **PROVEN** 2/2 |

**Self-host through the frame path (neural I/O build).** The original READ/PRTF compiler
(`hf_release/c4-vm-minflop/handwritten/system_prompt.c`, linked by `io05b_link.compile_io`:
7,125 instructions, 464 data rows) runs with the C source (+ `\0`) as stdin rows and EOF; its
listing leaves as `</think> BYTE <think>` frames. Pass = every token equal to the reference,
words parsed from the **model's own stdout** equal to the host compiler32's (data equal up to
the 4 trailing zero bytes the on-machine compiler lists and the host omits — known, see
FEATURE_MATRIX), and the compiled program run on the frame machine exact with its exit code.
No paging, compaction or memory-I/O compiler variant is needed (contrast `SELFHOST_05B.md`).

| program | fp64 | fp32 |
|---|---|---|
| one-liner `return 6*7` | **pass**: 929,741 tokens exact, 5 words == host, compiled program exit 42 (2,633 s) | **pass** (3,268 s) |
| if/else | **pass**: 3,533,706 tokens exact, 34 words == host, exit 10 (10,218 s) | **pass** (13,764 s) |
| loop | **pass**: 4,026,191 tokens exact, 39 words == host, exit 45 (12,053 s) | **pass** (15,348 s) |

Run locally (nice 10, frozen worktree `50505774`, same command as the queue jobs, which were
withdrawn because ~110 jobs were ahead of them); JSONs in
`analysis/minparam_frames/gates/io_commit_50505774/selfhost_*.json`. Speed ≈ 2.8–3.8 ms/token.

### 10.1 BLOG_SPEC disagreement and proposed update

`BLOG_SPEC.md` §Registers still describes a **30-token** step without STK. Proposed
replacement for that table (the owner decides; BLOG_SPEC itself is not edited here):

| Tokens | Content | Purpose |
|---|---|---|
| 1 + 4 | `REG_PC` + PC bytes | program counter (instruction index), little-endian |
| 1 + 4 | `REG_AX` + AX bytes | accumulator |
| 1 + 4 | `REG_SP` + SP bytes | stack pointer |
| 1 + 4 | `REG_BP` + BP bytes | base pointer |
| 1 + 4 | `REG_STK` + bytes of the word at the new SP | stack top, read after this step's store |
| 1 | `MEM_STORE` / `MEM_NONE` | this step stored / did not store |
| 4 + 4 | address + value bytes (zeros on `MEM_NONE`; SC: value = AX & 255, one byte stored) | the store |
| 1 | `STEP_END` (`SEED` ends the seed frame) | end of step |
| **35** | | after the frame of a HALT step the model emits `HALT` |

with the I/O variants: an output step replaces the MEM marker, address byte 0 and address
byte 1 by `</think> BYTE <think>`; a request step replaces `STEP_END` by `TOOL_CALL`; the
prompt is `BOS, 8-token instruction entries, input section, SEED, seed frame`, the input
section rows being `T_IB`/`T_IS`/`T_IE`/`T_IEOF` memory writes at fixed bases. The text "we
end up writing 30 tokens for each VM step" becomes 35.

### 10.2 Proposed FEATURE_MATRIX text (I/O and self-host rows)

* **I/O** (fp64, fp32): "Frame I/O builds (`build(io=neural|tool)`): the 0.5B I/O protocol
  byte for byte — input-section rows, `</think> BYTE <think>` stdout, TOOL_CALL frames, argv
  via data rows + start stub, LC/SC — as cells; driven by the 0.5B's own host loop; gated
  token-exact vs the shared reference on the io05b gate sets (`MINPARAM_35BYTE_FRAMES.md`
  §10)."
* **Self-hosts** (fp64, fp32): add "and through the 35-byte frame path: the original
  READ/PRTF compiler compiles the one-liner / if-else / loop on the frame machine,
  bytecode == host (§10)."
