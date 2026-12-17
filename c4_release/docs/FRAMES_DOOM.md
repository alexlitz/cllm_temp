# Doom on the fp64 / fp32 35-byte frame networks

*[draft — AI-written, pending review]*

Branch `feat/frames-doom` (off `minflop-canonical` 1f330a48), 2026-12-17.
Code: `c4_min/minparam_frames/` — `frame.py`, `codec.py`, `fp64.py`, `fp32.py` (new build
options), `doom_frames.py` (program, reference VM, tool runner, prompt), `batch_u.py`
(evicting batched runner), `doom_run.py` (the Doom driver), gates `doom_io_gate.py`,
`batch_u_check.py`, `doom_corpus_gate.py`, `io_gate.py --doom`, proofs `proofs/* --doom`.
Results: `analysis/frames_doom/`.

**This is an opt-in variant. The owner has not approved the design change** (a 9-token
program entry, four new opcode tokens, mid-run input rows at reserved positions). Every
existing build keeps its fingerprint (§2), no package under `hf_release/` was touched, and
nothing here changes the 0.5B codec.

## 0. Short answer

| | fp64 frames | fp32 frames |
|---|---|---|
| Doom variant build | `cc937c27` (3,192 stored / 6,303 unrolled weights, 22 layers, 56 heads) | `8b5d4fe1` (3,048 / 10,782, 111 layers, 56 heads) |
| Doom title boot → HALT, every emitted token vs the reference | IN PROGRESS: 427,332,990 / 3,568,231,241 tokens (12.0%; 12,209,514 steps) exact, no mismatch, 18 requests served, at 2026-12-17 18:21 (§7) | IN PROGRESS: 469,625,310 / 3,568,231,241 tokens (13.2%; 13,417,866 steps) exact, no mismatch, 18 requests served, at 2026-12-17 18:21 (§7) |
| proofs (queue) | heads, unbounded-check, recip-bound, embed-unembed-exh, stepcore-z3 (40 opcodes): **PROVEN 5/5** | heads, unbounded-check, embed-unembed-exh: **PROVEN 3/3**; step core: DIV/MOD first run INCONCLUSIVE (assembly query timeout), reruns `fdoom-fp32-stepcore-z3-{div,mod}-r2` and `-nodiv` queued (`PROOF_CLOSE_2026_12.md`) |
| gates | all queue gates PASS (§5): I/O gate 1/1, batch_u 88/88, corpus 1,096/1,096, battery 1,334/1,334, rows 3×88/88, io05b sets 6/6 | all queue gates PASS (§5): same counts as fp64 |

The reference stream for the title run (the frame protocol's reference VM on the translated
program) is **101,949,464 steps = 3,568,231,241 tokens**; its stdout is byte-identical to the
c4vm32 title run (sha256 `f2a03561…`, framebuffer line `2e883404…`).

## 1. What blocked Doom, and what was added

`SPEC_FRAMES.md` §4.3 measured two blockers: the translated program has 863,695 instructions
but the prompt entry carries a 16-bit index, and the program uses LSEEK (40), FSTAT (41),
GETCHAR (64) and PUTCHAR (65), which the frame vocabulary lacked. A third one showed up while
designing: Doom reads its WAD through **631 READ + 630 LSEEK requests (1,015,546 bytes
delivered)**, and the tool protocol answers a request by re-prefilling the whole stream
(quadratic: up to 3.6·10^9 tokens per request).

New build options (`fp64.build` / `fp32.build`; defaults unchanged):

* **`fetch24=True`** — 9-token program entries `[MIN, i0, i1, i2, OP, imm0..3]` (24-bit
  instruction index, ≤ 16,777,216 instructions). One more program-entry gather head (`I2`), its
  square, and a third byte term in the exact-match fetch head; PC byte 3 must be 0 (the
  fetch query's zero term). The input-section start head keys on the entry's last row
  `(MIN, 8)`. With `unbounded=True` the input-row index becomes
  `INIDX = (P − PIN − 1) mod 2^22` (two relu cells `NEGX = [P − PIN − 1 < 0]`, then
  `P − PIN − 1 + 2^22·NEGX`), because Doom's 7.8M-row prompt puts the input section past a
  multiple of the positional period 2^22.
* **`ext_io=True`** (tool mode only) — opcode one-hots and tokens for LSEEK, FSTAT, GETCHAR,
  PUTCHAR at local ids 581–584 (free in the 0.5B I/O vocabulary; **not** in the 0.5B codec).
  LSEEK/FSTAT/GETCHAR are tool requests like OPEN/READ/CLOS/PRTF: registers as NOP, the frame
  ends in `TOOL_CALL`. PUTCHAR is an output frame `PC AX SP BP STK </think> BYTE <think> 0×6
  END` with `BYTE = mem[SP] & 255` and `AX ← mem[SP]` (c4vm32: `putchar(argv[0])` returns its
  argument; the argument is the word at SP).

The Doom builds are `build(io="tool", signed_divmod=True, unbounded=True, fetch24=True,
ext_io=True)`: tool I/O, c4.c signed DIV/MOD (Doom's ABI; no signed-divide bridge), unbounded
positions with capped memory distance.

### 1.1 Mid-run input without re-prefill

A request's result is delivered as input rows `T_IS(v)` — 4 bytes result, little endian, then
the READ bytes or the FSTAT size word — exactly as in the tool protocol, but **at positions the
prompt reserved** instead of by re-prefilling (the rule of the 0.5B v5i build,
`REBUILD_05B_V5_UNBOUNDED.md` §11.3):

* The prompt is `BOS, entries, data rows (T_IB), [reserved positions], SEED, seed frame`. The
  data rows are input rows 0 .. n_data−1; the reserved positions are the input rows
  n_data .. 2^21−2 (Doom needs 1,015,546 of them). The seed frame is the 0.5B's with
  `SP = BP = 0x10000000` (the c4vm32 stack top).
* When the network emits `TOOL_CALL`, the host performs the call and feeds the result rows at
  the next reserved positions **before** feeding the `TOOL_CALL` token as the next input.
* Attention is causal by position: a row attends to cached rows at positions ≤ its own. An
  input row therefore sees only the prompt and earlier input rows; every later frame row
  sees it. Every row also only sees rows that were fed before it. The network computes the
  row's index itself (`INIDX`) and keys it as memory byte `0xC00000 + INIDX`.
* What a re-prefill would have recomputed — earlier frame rows with the new input rows in
  view — is unchanged: no recency head has input rows as support, and the program never
  reads an input byte before its delivery (the stubs read only delivered bytes). This is an
  argument, checked by the frame stream equalling the reference.
* The host computes nothing the network should: it reads the call's arguments from **its own
  copy of the memory the network's tokens wrote** (data rows, input rows, MST frames; the
  frame's opcode is `code[PC of the previous frame]`), runs the call, and routes the result
  tokens; each delivery must also equal the reference's (checked).

### 1.2 The program side: result stubs

The tool protocol returns results as input rows, so the program must load them. The Doom
bytecode goes through the same mechanical ABI translation as `test/doom-on-minparam`
(`translate.py`) with one addition: each request syscall is followed by `JSR` to a stub
appended after the program (`doom_frames.stubs`):

| syscall | translated | stub |
|---|---|---|
| OPEN, CLOS, PRTF, LSEEK, GETCHAR | `op argc; JSR RES` | `AX = word at 0xC00000+n_data+CUR; CUR += 4` |
| READ | `op argc; JSR RD` | `n = RES()`; if `n > 0` copy `n` bytes to `buf` (16-byte, 4-byte, then 1-byte loops); `CUR += n` |
| FSTAT | `op argc; JSR FST` | `r = RES()`; size word; `CUR += 4`; if `r == 0` store the size at `stbuf` |
| PUTCHAR | `op argc` | — (output frame) |

`CUR` is a word at `0xD00000`; the reference VM asserts on every step that Doom's own code
never touches `0xC00000–0xDFFFFF`. Translated program: **864,032 instructions** (863,695 + the
inserted JSRs + 254 stub instructions), sha256 `f39bd534…`.

## 2. Builds and fingerprints

| build | fp64 | fp32 |
|---|---|---|
| tool + signed + unbounded (baseline, existing options) | `951795af` 3,153 / 6,237 | `71640b16` 3,009 / 10,706 |
| + fetch24 | `74e48b35` 3,165 / 6,266 | `b949400e` 3,021 / 10,735 |
| + fetch24 + ext_io (**Doom variant**) | **`cc937c27` 3,192 / 6,303** | **`8b5d4fe1` 3,048 / 10,782** |
| same, bounded positions | `805d262b` | `aed101de` |

(stored / unrolled non-zero weights; `analysis/frames_doom/census.json`.) Existing builds,
rebuilt from this branch: base `67c15c67` / `6844352e`, I/O `74cb0371` `bd21c0c4` /
`fe150408` `ffb07cc1`, unbounded `a0edd29c` `958136bd` `a4c0c7f0` / `514959f5` `b0b4387d`
`ba3d8acd`, signed fp64 `dee00d9b` — all unchanged.

## 3. The reference

`doom_frames.Ref` is the frame protocol's reference VM for the translated program: byte
memory, the frames' ISA with signed DIV/MOD, PUTCHAR as an output event, requests answered by
a `DoomTool` (c4vm32's syscall services as in `m2_probe.syscall`, files = `doom1.wad`
sha256 `1d7d43be…`) reading the arguments from its own memory. It asserts every shift count
is < 32 (the frames' SHL/SHR differ from c4vm32's `& 31` above that; Doom never does it).

`python -m c4_min.minparam_frames.doom_frames analysis/frames_doom/reference_title.json`:

| | |
|---|---|
| steps to HALT | 101,949,464 (the bare translation: 97,552,051; +4.5% for the stubs) |
| tokens | 3,568,231,241 |
| requests | OPEN 8, CLOS 1, PRTF 186, READ 631, LSEEK 630; PUTCHAR output frames 128,001 |
| input rows | 24,032 data + 1,015,546 delivered = 1,039,578 (< 2^21) |
| stdout | 135,377 B, sha256 `f2a03561113d068a…` == the c4vm32 title run; framebuffer line `2e883404…` |
| wall | 366 s (pure Python) |

## 4. The runner: `batch_u.EvictBatchRunner`

The 3.6·10^9-token run needs both chunked verify (`SPEC_FRAMES.md`) and proven-exact
eviction (`FRAMES_UNBOUNDED_EVICTION.md`); the merged code had them in two different
runners. `EvictBatchRunner` combines them:

* `core.Runner(fast, evict=True)` semantics, evaluated in batched chunks (the
  `BatchRunner` grouping: gathered weight matrices, row-by-row evaluation of the inexact fp64
  reciprocal layers);
* positions `pos mod 2^22` for the lane, exact integer ALiBi distances clipped to the head's
  cap (as `core.Runner`; the old `BatchRunner` used float positions and no cap);
* (D) dominance and (Z) zero-word eviction applied **after** each chunk (a dominated row may
  still be read by chunk rows older than its dominator), logged so rollback restores them;
* explicit row positions and `feed_gap` for mid-run input rows (position-causal attention);
* the 16 byte-memory heads have bit-identical key/value projections and share one cache (every
  insertion is asserted equal across them), so memory costs one entry per live byte;
* truncation only looks at rows fed since the last commit (the fetch head holds 864,032
  entries).

Equivalence to `core.Runner(fast, evict=True)` one token at a time is a gate (§5,
`batch_u_check`: identical tokens and every residual lane of every row, with honest, every-97th
-flipped and empty drafts). Eviction on vs off with mid-run input rows: `doom_io_gate
--residuals` (every residual lane of 385,860 rows bit-identical on fp64).

## 5. Gates

Local sharded samples first (run on the shared box, nice 10), then the full sets on the proof
queue (frozen worktree `8b72018a`, `/home/alexlitz/c4_wt/frames-doom-q`). Every emitted token
is compared with the reference stream; the signed reference (`LLMVM_SIGNED_DIVMOD=1`) for the
corpora.

| gate | fp64 | fp32 |
|---|---|---|
| Doom-ABI I/O program (open/read/lseek/fstat/close/printf/getchar/putchar, compiled with the Doom compiler): reference == native c4vm32 (stdout, exit), network every token == reference, residuals evict on/off equal (`doom_io_gate`) | local **1/1** (373,626 tokens, 41 requests, 321 input rows; residuals 385,860 rows equal) · queue `fdoom-fp64-io-gate-r2` **PASS 1/1** (r1 KILLED_MEMORY) | queue `fdoom-fp32-io-gate-r2` **PASS 1/1** (r1 KILLED_MEMORY) |
| EvictBatchRunner == core.Runner per token, corpus88 (`batch_u_check`, 3 drafts, residuals) | local 8/8 sample · queue `fdoom-fp64-batchu-c88-{0..3}of4` **PASS 88/88** (honest, flip97, empty drafts; residuals bit-identical) | local 3/3 sample · queue `fdoom-fp32-batchu-c88-{0..3}of4` **PASS 88/88** (same) |
| corpus 1,096, drafts honest + flip97 (`doom_corpus_gate`) | local shard 0/64: **18/18** · queue `fdoom-fp64-c1096-{0..3}of4` **PASS 1,096/1,096** (2,819,436 tokens) | queue `fdoom-fp32-c1096-{0..3}of4` **PASS 1,096/1,096** (2,819,436 tokens) |
| operand battery incl. signed DIV/MOD corners | queue `fdoom-fp64-battery` **PASS 1,334/1,334** (235,344 tokens) | queue `fdoom-fp32-battery` **PASS 1,334/1,334** (235,344 tokens) |
| corpus88 from rows 2^24−3,000 / 2^31+5 / 2^40+7 | queue `fdoom-fp64-c88-row{16773216,2147483653,1099511627783}` **PASS 3×88/88** | local shard 0/16 at 2^40+7: **6/6** · queue `fdoom-fp32-c88-row{16773216,2147483653,1099511627783}` **PASS 3×88/88** |
| io05b tool sets asm + tool + argv (0.5B host loop with re-prefill, 9-token-entry prompts) | local asm **1/1** · queue `fdoom-fp64-iosets-tool` **PASS 6/6** (293,551 tokens; stdout vs reference and gcc) | queue `fdoom-fp32-iosets-tool` **PASS 6/6** (293,551 tokens) |

## 6. Proofs (queue, on the built weights)

| job | verdict |
|---|---|
| `fdoom-{fp64,fp32}-heads`: all 56 heads one-hot, incl. the 3-byte fetch head (content terms exhaustive over 256×256 per byte) | **PROVEN 2/2** |
| `fdoom-{fp64,fp32}-unbounded-check`: U1 position audit; U2 diff vs the bounded Doom build (only wrap tents, INIDX wrap cells, memory cap); U3 dist decode and `INIDX = (P−PIN−1) mod 2^22` for every raw value in (−2^22, 2^22); U4 dominance gaps; U5 bounded-cache reads | **PROVEN 2/2** |
| `fdoom-fp64-recip-bound` | **PROVEN** |
| `fdoom-{fp64,fp32}-embed-unembed-exh`: 856 embedding rows incl. the 4 new opcode tokens; role decode incl. (MIN,8) for every dist < 2^22; emission incl. PUTCHAR output frames; input-row keys for every index < 2^21 × 3 kinds × both index placements (wrap / no wrap) | **PROVEN 2/2** |
| `fdoom-fp64-stepcore-z3`: 40 opcodes (incl. LSEEK FSTAT GETCHAR PUTCHAR) == reference step, signed DIV/MOD, float exact, negative controls | **PROVEN** (512 s) |
| `fdoom-fp32-stepcore-z3-{divmod,nodiv}` | `-divmod` **INCONCLUSIVE** (2,511 s: the signed assembly goal, stated with div/mod over the 32-term quotient sum, timed out at 900 s for signs (0,0)); `-nodiv` queued. Reruns with the assembly goals restated linearly (`PROOF_CLOSE_2026_12.md` §1): `fdoom-fp32-stepcore-z3-{div,mod}-r2` queued |

## 7. The Doom runs

`python -m c4_min.minparam_frames.doom_run --kind fp64 --out ~/c4_runs/frames_doom/fp64` (frozen
worktree `/home/alexlitz/c4_wt/frames-doom-run`, nice 5, 1 thread). Prefill of the 7.80M-row
prompt, then chunked verify with the reference stream as the draft (chunk ≤ 1,120 rows),
eviction on, a checkpoint every 30 min (`ckpt.pkl`, ~0.5 GB; re-running the command resumes),
progress in `log.jsonl`. The run stops at the first token that differs from the reference.

Status at 2026-12-17 18:21 (`log.jsonl`, one progress line per minute; both processes alive):

| | fp64 | fp32 |
|---|---|---|
| tokens verified exact | 427,332,990 (12.0% of 3,568,231,241) | 469,625,310 (13.2%) |
| VM steps | 12,209,514 | 13,417,866 |
| first mismatch | none | none |
| requests served / input rows | 18 / 20,308 | 18 / 20,308 |
| stdout bytes so far | 208 | 208 |
| cache rows (fetch / memory) | 982,136 (864,032 / 118,065) | 987,204 (864,032 / 123,133) |
| rows evicted (dominated) | 464,888,044 | 510,070,624 |
| wall since start | 19,644 s | 19,296 s |
| throughput (last segment) | 21,754 tok/s | 24,338 tok/s |

The prefill of the 7.80M-row prompt took about 5 minutes. At the measured segment rates the
remaining 3.1G tokens take about 40 h (fp64) and 35 h (fp32): *derived*, not measured. No
verdict on the title run is claimed until the run reaches HALT.

## 8. What remains

* The two title runs (§7) must reach HALT with every token equal; then stdout sha256 and the
  framebuffer line can be compared with c4vm32 (`f2a03561…`, `2e883404…`).
* fp32 step core: `fdoom-fp32-stepcore-z3-{div,mod}-r2` and `-nodiv` (queued). Until they pass,
  the fp32 Doom step core is BATTERY-level for DIV/MOD (1,334/1,334 battery, corpus 1,096).
* ONNX of the Doom builds: 896/1,096 (fp64, 3,000-token cap) and 1,032/1,096 (fp32, 8,000 cap)
  in onnxruntime. Streaming KV-cache export for the rest: `PROOF_CLOSE_2026_12.md` §3.
* The design change (9-token entries, four opcode tokens, reserved input positions) still needs
  the owner's approval.
