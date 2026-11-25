# llmvm-fp64 / llmvm-fp32 behind the 35-byte-token frame

*[draft — AI-written, pending review]*

Branch `feat/minparam-35byte-frames` (off `minflop-canonical` 33b9847f), 2026-11-24.
Code: `c4_min/minparam_frames/`. No stored weight of any existing package was changed;
the framed machines are new builds with their own census. Machine load during every run
below: load average 120–150 on 64 logical CPUs (other agents' jobs), CPU only.

## 1. What was built

Two new designed-cell networks, **llmvm-fp64-frames** (`fp64.py`) and
**llmvm-fp32-frames** (`fp32.py`), that speak the 0.5B's 35-byte-token step frame:

* **Input** = token ids only. Prompt = the 0.5B prompt exactly (`BOS`, one 8-token entry per
  instruction `[MIN, idx lo, idx hi, OP, imm×4]`, `SEED`, seed frame). Then the plain
  greedy loop: one forward per token, argmax, the argmax is the next input. The host
  computes nothing else (`run.generate`).
* **Output** = the next frame's 35 tokens, one per forward: `PC`+4 bytes, `AX`+4,
  `SP`+4, `BP`+4, `STK`+4, `MST`/`MNP` + 4 address + 4 value bytes, `END`; after the
  frame of a `HALT` step the network emits `HALT`. Token ids are the 0.5B's ids
  (VBASE 100,000 + local id); the vocabulary is the 308 ids the codec uses.
* **Causal.** Each row reads only itself and earlier rows (attention over a KV cache).
* **Byte work is in the weights.** Byte → value is the token embedding (byte b → lane
  `X = b`); value → byte is the round cells + the emit-select cells + the unembedding
  (parabola logits `2b·x − b²` over the 256 byte tokens, one gain per marker token).
* **Memory is the token history.** Reads are exact-match attention heads over the MEM rows
  of earlier frames (latest write wins, never-written reads 0). There is no CAM cell and no
  host-side store; the min-param CAM cell is not used on the frame path.
* **Every unit is evaluated as its designed cell** (no host arithmetic on the datapath):
  fetch, add/sub carry, compare, shifts, bitwise, MUL, DIV/MOD, dispatch and the byte
  cells are all units of the network (§3 table). The existing state-vector runtimes
  (`hf_release/c4-vm-minflop` and the fp32 package) are untouched and remain the fast
  path; nothing in the frame path calls them.

### 1.1 How one step runs (per-token form)

Every row runs the same network. A row's role is decoded from the tokens:

1. **Embedding**: byte tokens → `X`; marker tokens → a type one-hot; opcode tokens → an
   opcode one-hot. Positional lane `P` = position.
2. **Frame position decode**: a recency head finds the latest marker (type + position);
   `dist = P − P_marker`; exact relu detectors give `ROLE(type, dist)` one-hots.
3. **Step row** (input `END`/`SEED`, i.e. `ROLE(END,0)`): recency heads keyed on roles pick
   the previous frame's 28 bytes and flags; the fetch head finds the prompt entry whose
   index equals PC; memory heads read `mem[AX]`, `mem[BP]`, `mem[BP+4]`, `mem[SP′]`; the
   ALU, dispatch and byte cells compute the next frame's 28 bytes, the store flag and the
   halt flag. The step row itself emits `PC` (or `HALT`).
4. **Other 34 rows**: a recency head reads the latest step row's 28 bytes + flags; the
   role picks the byte (emit-select cells) or the marker gain; unembedding → argmax.

Step-scoped cells are evaluated only on step rows by the *fast* evaluator. The *dense*
evaluator runs every cell on every row; fast == dense is gated bit-for-bit (§4).

**Per-token vs whole-frame.** Only the per-token form was built: it is exact and its cost
is reasonable (the step work happens once per frame at the step row; the other 34 rows run
decode + emission). A whole-frame form (35 tokens per forward) was not built, so no
comparison is measured; it would not satisfy "one forward per emitted token".

### 1.2 Frame codec: BLOG_SPEC disagreement (reported, 0.5B followed)

`BLOG_SPEC.md` §Registers describes a **30-token** step: PC/AX/SP/BP (marker + 4 bytes each),
one MEM marker + 8 bytes, STEP_END. The 0.5B (the target) emits **35** tokens: it adds a
`STK` field (marker + the 4 bytes of `mem[SP]` after the step), splits the MEM marker into
`MST` (store) / `MNP` (no store, 8 zero bytes), ends the seed frame with `SEED` instead of
`END`, and emits `HALT` after the halt frame. BLOG_SPEC's prompt layout (raw bytecode bytes
with separators, then argv strings) also differs from the 0.5B's 8-token instruction
entries. Both framed machines follow the 0.5B (`codec.check_codec_matches_05b()` asserts
every id, the prompt builder and the reference frame encoder against the 0.5B module).

### 1.3 ABI (same as the 0.5B corpus runs)

Instruction-index PC (16-bit fetch, programs ≤ 65,536 instructions), LEA/ENT/ADJ in slot
units, word memory at byte addresses, `SP = BP = 0x10000`, no data segment, no argv, no
I/O. DIV/MOD unsigned (÷0 → 0), compares signed, SHR arithmetic. This is the
`standalone-noargs-empty-data` adapter of `validate_autonomous_corpus88.py`.
**Not wired:** `LC`/`SC` (needs byte-coherent memory; the corpus gates use none) and the
I/O / library opcodes (no I/O tokens in the codec — same as the 0.5B).

## 2. Census (non-zero weights)

`python -m c4_min.minparam_frames.census` (`analysis/minparam_frames/census.json`).
*Unrolled* = every physical weight position. *Stored* = cells with an identical weight-value
signature counted once (weight tying across byte / bit / round / field replicas) — the
same intent as the packages' "stored" basis, but computed mechanically, so the numbers are
not directly comparable to 217 / 332.

| | llmvm-fp64-frames | llmvm-fp32-frames |
|---|---|---|
| **stored / unrolled** | **1,999 / 3,521** | **1,898 / 7,531** |
| distinct values | 800 | 692 |
| layers (attn+FFN pairs) | 18 | 104 (32-round long division) |
| heads / FFN units / residual lanes | 45 / 532 / 480 | 45 / 1,071 / 979 |
| build fingerprint (sha256 of every weight + schedule) | `67c15c67…` | `6844352e…` |

By area (stored / unrolled; fp64; fp32 differs only in the step core):

| area | fp64 | fp32 |
|---|---|---|
| token embedding (255 byte values + 13 marker/type + 40 opcode one-hots) | 258 / 308 | 258 / 308 |
| unembedding (256 parabola rows + 9 marker gains) | 512 / 528 | 512 / 528 |
| frame position decode (latest-marker head, 9 dist detectors, 42 role ANDs) | 141 / 305 | 141 / 305 |
| previous-frame gathers + word assembly | 19 / 252 | TBD |
| program-entry gathers (+ index squares) | 92 / 127 | 92 / 127 |
| fetch head | 104 / 104 | 104 / 104 |
| memory heads (+ address squares) | 30 / 180 | TBD |
| emission (emit head, byte select, marker gates) | 69 / 177 | 69 / 177 |
| step core (ALU, dispatch, next-frame bytes) | 774 / 1,540 | TBD |

The frame interface alone (embedding, unembedding, position decode, gathers, emission,
fetch, memory heads) is ~1,600 unrolled weights; the shipped packages' 217 / 332 count
cells that exchange whole values with host code and evaluate several units as host
arithmetic, so they had none of it.

## 3. Units: cell? evaluated as cell on the frame path? proof

"Package" = the existing state-vector runtime. Proof ids are queue ids
(`~/c4_runs/proof_queue/done/<id>.json`) or local runs noted as such.

| unit | package: designed cell? | frame path: cell, evaluated as cell? | proof |
|---|---|---|---|
| token embedding (byte → value, markers, opcodes) | no (host passes values) | **new cell, yes** | `mpframes-{fp64,fp32}-embed-unembed-exh` (EXH) |
| frame position decode (latest marker, dist, roles) | no | **new, yes** | same job (E2: every dist < 2^24 × every type) + `check_heads` |
| previous-frame byte gathers | no | **new heads, yes** | `check_heads.py` (EXH margins) |
| fetch (instruction at PC) | no — exact host lookup | **new exact-match head, yes** | `check_heads.py` (EXH per byte term) |
| memory read | CAM cell, but read by hard-argmax code | **new exact-match heads over emitted MEM rows, yes** | `check_heads.py` (latest-wins + miss-reads-0 by underflow margins; horizon) |
| word assembly / byte extraction | no | **new round cells, yes** | `check_alu.py` byte-cell lemmas (Z3) |
| ADD / SUB / LEA / SP±4 / ENT / ADJ / LEV (carry, wrap) | no — host arithmetic | **new cells, yes** (fp64: add + magic-round wrap; fp32: 2-stage carry normaliser) | `check_alu.py` (Z3, all 2^32 inputs) |
| compare (signed) | no — host arithmetic | **new cells, yes** (sign bit from the bit explosion; relu step detectors) | `check_alu.py` |
| bitwise AND/OR/XOR | fp64: SiLU per-bit cell (bits by host shifts) | **cells, yes** (bits by round cells) | `check_alu.py` |
| SHL / SHR | no — host arithmetic | **new, yes** (fp64: gated power-of-two chain + magic floor; fp32: 5-stage bit barrel shifter) | `check_alu.py` (32-way case split on the count) |
| MUL | fp64: §593 half-product cell; fp32: limb SwiGLU | **cells, yes** (fp64: 3 half products; fp32: 10 byte products + byte carry chain) | `check_alu.py` (cell == schoolbook formula, Z3; formula == a·b mod 2^32: ring identity + LIA) |
| DIV / MOD | fp64: log-sink cell (runs as cell); fp32: host long division | **cells, yes** (fp64: softmax1 log-sink reciprocal with PWL ln keys + one ±1 corrector; fp32: 32-round long division) | fp64: `check_recip.py` (rigorous bound, all a, b) + `check_alu.py`; fp32: `check_alu.py` (each of 32 rounds) |
| dispatch (one-hot commit) | host one-hot mux | **SwiGLU gates on the fetched opcode one-hot, yes** | `check_alu.py` |
| STK′ (own write wins, else mem[SP′]) | host | **cells, yes** | `check_alu.py` |
| HALT | host | **cells, yes** | `check_alu.py` + emission proof |
| emission + unembedding | no | **new, yes** | `…-embed-unembed-exh` (E3/E4) |

Float exactness: the Z3 model is exact rational arithmetic. `check_alu.py` also proves,
per unit and in schedule order, that every weight×input product and every dot-product
partial sum stays below 2^53 (fp64) / 2^24 (fp32) times its granularity, every round-unit
argument is inside the magic-constant range and never a tie, and every gate is a
non-negative integer — so the float evaluation equals the model, in any summation order.
The one deliberately inexact path is the fp64 reciprocal (`RECIP`, `a·RECIP`), covered by
the rigorous error bound in `check_recip.py`.

## 4. Gates

TBD (filled in below as queue jobs finish).

## 5. Proof verdicts

TBD

## 6. Speed (plain, CPU, 1 thread, B = 1, loaded machine)

TBD

## 7. Self-host and self-emulation through the frame path

TBD

## 8. Sound speculation on frames

TBD

## 9. Proposed FEATURE_MATRIX text (the owner decides)

TBD
