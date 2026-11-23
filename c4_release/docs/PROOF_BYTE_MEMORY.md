# Byte-addressed memory on the min-param machines: what is proven

*[draft — AI-written, pending review]*

Branch `proof/bytecell-and-shim` (worktree `.claude/worktrees/proof-bytecell-and-shim`).
Targets: (a) the designed byte-memory cell `c4_min/bytecell/bytecell.py`
(`ByteMemoryCAMCell`, `ByteRowMemory`; design in `docs/BYTECELL_MEMORY.md`);
(b) the driver-side byte-coherent shim `c4_min/doom_minparam/bytecam.py`
(`ByteCells`, `ByteCoherentCAM`, `HalfLimbByteCoherentCAM`). Neither file was
changed; the one proposed fix is a separate file in a separate commit.

Verdicts below come from the proof queue (`~/c4_runs/proof_queue/done/<id>.json`).
A queue id marked **queued** had not finished when this was written; its claim is
not counted as proven here.

__STATUS_TABLE__

## Artifacts

| file | what |
|---|---|
| `analysis/proof_byte_memory.py --part P` | exhaustive checks against the built objects (parts: `local`, `sweep --shard i/8`, `fp32`, `cellseq-wrap`, `cellseq-page`, `shim`, `shim-wrap`, `shim-wrapfix`, `shim-objects`, `shim-fp32`) |
| `analysis/proof_byte_memory_z3.py --group G` | Z3 lemmas (`logic`, `seq`, `fp64`, `fp32`, `shim-wrap`); constants read from the built cell |
| `analysis/proof_byte_memory.lean` + `analysis/proof_byte_memory_lean_check.sh` | Lean 4 core refinement theorem (no Mathlib) |
| `analysis/proof_byte_memory_margin.py` | latest-wins margin for a softmax select with write-ordinal keys (design lemma) |
| `c4_min/doom_minparam/bytecam_wrapfix.py` | proposed fix for defect D1 (not installed) |

Each script ends with one `PROOF_RESULT:` line and exits 0 only for PROVEN.
`--smoke` runs reduced bounds and always prints INCONCLUSIVE. Rerun any item with
the `cmd` in its queue JSON, from `c4_release/` of the worktree, e.g.
`python3 analysis/proof_byte_memory.py --part sweep --shard 3/8 --procs 2`.

## (a) The byte cell

### Statement A

Let a run be any finite sequence of stores — word stores (SI, PSH, JSR, ENT,
word-valued I/O) and byte stores (SC, file READ) — at arbitrary 32-bit addresses,
including overlapping, unaligned and wrapping (a+k taken mod 2^32), interleaved with
word reads (LI, pop, LEV frame reads) and byte reads (LC). Then every word read the
cell returns, `read_word(rows, q)`, equals the little-endian word of bytes
q, q+1, q+2, q+3 (mod 2^32) of a zero-filled flat byte array to which the same
stores were applied in order. LC = low byte of that word.

Domain: all 2^32 addresses, all 2^32 values, any run length. Dtype: float64, the
built constants (place 1, 2^8, 2^16, 2^24; offsets 0..3; 1/256; −256; gate (+1, −1);
8 match lanes of 1; temperature 40).

### The composition

The cell's operations are (i) store: `decompose(v)` → 4 bytes,
`row_addresses(a)` → 4 addresses, `row_active(wact, SC)` → which of the 4 rows are
appended; (ii) byte read: `MemoryCAMCell.read` (nibble-match score, select the last
row with the maximum score, return its value if the score is 8 else 0); (iii) word
read: `read_word` = Σ place[k] · byte read at `(q + offset[k]) mod 2^32`.

| lemma | statement | method / artifact | queue id |
|---|---|---|---|
| L1 decompose | for every v in [0, 2^32): the 3 floor rounds give the LE bytes of v; every intermediate is exact | EXH over all 2^32 v (8 shards) + Z3 binary64 one-round lemma for every 32-bit x | `bytemem-sweep-{0..7}of8`, `bytemem-z3-fp64` |
| L2 offsets | for every a in [0, 2^32), k = 0..3: the fp64 expression `(a+k) − 2^32·floor((a+k)/2^32)` equals (a+k) mod 2^32, every intermediate exact | EXH (same shards) + Z3 binary64 | same |
| L3 width gate | rows 1..3 active ⇔ wact = 1 and SC = 0; row 0 active ⇔ wact = 1 | EXH (4 cases) + Z3 | `bytemem-local`, `bytemem-z3-logic` |
| L4 match score | the score of query q against row address a is the number of equal nibbles; = 8 ⇔ a = q | EXH per lane (8×16×16, keys one-hot) + Z3 over all (a, q) in 2^32 × 2^32 | `bytemem-local`, `bytemem-z3-logic` |
| L5 select | `MemoryCAMCell.read` returns the value of the last row whose address equals q, else 0 | EXH: every row list of length ≤ 5 over the 9 score classes; general length by the argument below | `bytemem-local` |
| L6 refinement | last-match over the append-only row log = flat byte memory, for every finite sequence (byte and word level) | Lean 4 (`cell_byte_refines_flat`, `cell_refines_flat`); Z3 inductive step + base (`ZI`) | `bytemem-lean`, `bytemem-z3-logic` |
| L7 compose | for every byte 4-tuple, Σ place[k]·b_k is exact in binary64 and equals the LE word, in left-to-right, right-to-left, pairwise and torch-`sum` order | EXH (all 2^32 tuples) + Z3 binary64 | `bytemem-sweep-*`, `bytemem-z3-fp64` |

Composition step (written out; it is finite and uses only the lemmas): a store of
v at a appends the rows (row_addresses(a)[k], decompose(v)[k]) for the k with
row_active = 1, i.e. by L1–L3 exactly the rows ((a+k) mod 2^32, byte k of v) for
k < 4 (word) or k = 0 (byte), which is `Op.rows` of the Lean model with
`off k a = (a+k) mod 2^32`. A byte read at x returns, by L4 and L5, `readLast rows x`.
By L6, `readLast rows x` = flat[x] for every x after every finite run. A word read
at q is Σ place[k] · flat[(q+k) mod 2^32], which by L7 is exactly the LE word. ∎

L5 for any number of rows: the scores are integers 0..8 computed exactly (each is a
dot product of 0/1 one-hot vectors with 8 nonzero products, L4).
`sel = (S−1) − argmax(flip(score))`; with `torch.argmax` returning the first index
of the maximum (documented torch behaviour; this is an assumption about the
library, exercised by E6 and E8), `sel` is the last index of the maximum score;
`matched` holds iff that maximum is 8, iff some row address equals q (L4); and then
the last index of the maximum is the last row with address q. The exhaustive E6
covers every pattern of score classes for up to 5 rows.

Direct cross-checks of the whole statement (not needed by the composition):

- `bytemem-cellseq-wrap`, `bytemem-cellseq-page` (EXH, real code): the real cell on
  the real row log (`_Lane(audit=True)`: every word read evaluated through
  `read_word`, compared to the runtime shortcut and to an independent dict memory),
  every sequence of ≤ 4 stores (16 choices per store) at 2^32−2..1 (wrap) and of
  ≤ 3 stores (24 choices) at the 64 KiB page boundary 0xFFFD..0x10002, word reads
  at every address within 3 of the window. Bounded: this is a bounded exhaustion,
  not the general theorem.
- `bytemem-z3-seq6` (bounded model check): every sequence of 1..6 symbolic word/byte
  stores at any 32-bit addresses and values; the 4-read compose equals the flat LE
  word at every q.

Assumptions of Statement A: float64 with round-to-nearest-even (torch CPU);
`torch.argmax` first-index semantics; the addresses and values reach the memory as
integers in [0, 2^32) (the machine's own datapath that produces them — `addr.round()
& MASK` — is outside this target); the SC lane of the decode one-hot is the store
width (that it is set correctly for every opcode is the decode proof's job, not
this one).

What the runtime does: `ByteRowMemory` without `audit` does not run the cell; it
keeps a sparse byte array (`_Lane.pages`) that is by inspection a flat byte memory
(`_wb`, `_rw_shortcut`). Statement A says the cell equals that array. With
`audit=True` every read is evaluated through the cell as well (gates 1 and 2 in
`docs/BYTECELL_MEMORY.md`; those are BATTERY evidence of the same fact on real runs).

### The softmax and the latest-wins margin

The built read does not use its softmax: the select is the hard argmax above. The
softmax it computes (temperature 40, no recency term) is not latest-wins:
two stores of 1 then 2 at one address give a soft read of **1.5** (`bytemem-local`,
note line); a row one nibble off gets weight 4.2e-18.

If the select were realised as a softmax with a write-ordinal key — logit
T·score_j + λ·j for row j = 1..N, plus a value-0 sink row with logit 7T + λ(N+1) —
then (`bytemem-margin`, design lemma, not the built cell):

- M1 (Z3, N symbolic): if T ≥ λ(N+1) and λ ≥ 1, the intended winner (last
  score-8 row, else the sink) beats every other row by at least λ, for every N.
- M2 (exact rationals, e^−λ ≤ 2^−⌊1.4426λ⌋): read error < 1/2 with
  λ = 19 (N = 119,076, gate-2 corpus rows), 20 (N = 293,199, gate-3 Doom window
  rows), 21 (N = 2^20), 27 (N = 390,200,000, an upper bound of 4 rows × 97.55M
  title-run steps). Assumes exp correct to 1 ulp and bounds the fp64 summation
  error by γ_{N+8}.
- M3: all logits are integers; they stay binary64-exact up to N = 4.41×10^12 rows
  and binary32-exact only up to N = 98,111 rows.
- M4: with the built temperature T = 40, the conditions hold only for N ≤ 3 rows.

So: an ordinal-key softmax CAM is latest-wins exact over every step range above
in fp64 if T is raised to λ(N+1) (≈5.9×10^6 for the Doom window); at the built
T = 40 it is not.

### fp32: the same cell is not valid

`bytemem-fp32` (REFUTED, concrete) and `bytemem-z3-fp32` (Z3 models):
2^24 + 1 = 0x01000001 is not a binary32 number. At dtype float32 the built cell gives
`decompose(0x01000001) = [0, 0, 0, 1]` (want [1, 0, 0, 1]);
`row_addresses(0x01000001) = [2^24, 2^24, 2^24+2, 2^24+4]`; reading bytes 01 00 00 01
composes 0x01000000; and a byte stored at 0x01000000 is returned by a read at the
never-written 0x01000001 (address aliasing). The failure starts at 2^24 + 1, the
smallest integer binary32 cannot hold; any address or value above 2^24 can be hit.
A 16-bit-half variant (as the fp32 package does for its registers) would need its
own decompose/compose/offset-with-carry lemmas; a float32 check of those limb-local
lemmas passes (`E7b` note in the `bytemem-fp32` log) but the variant is not built,
so this is not claimed as a proof.

## (b) The driver-side shim

### What the machine does and what the driver does

| | machine (unchanged weights / package code) | driver (`bytecam.py`) |
|---|---|---|
| store address, value, active flag | computed by the machine's step | — |
| store width | the SC lane of the machine's own decode one-hot | copied to `mem.byte_lane` by a `step` override |
| memory state | — | byte pages (ground truth) + composed word cells `cells[c]` = LE word of bytes c..c+3 |
| store | — | `write_word` / `write_byte` / `write_bytes`: write the bytes, then recompute the cells a−3..a+n−1 (7 for a word, 4 for a byte) |
| read | the package's `read`, unchanged (`SortedWholeCAMMemory.read`: bisect on the sorted keys, ZFOD 0; fp32: `HalfLimbCAMMemory.read`, two 16-bit halves) | — (the read sees the cells the driver keeps) |
| I/O stores | the I/O boundary of the package | `io_write_bytes` / `io_write_word` with explicit width |
| checkpoint start | — | `bulk_load_pages` builds every cell whose window holds a nonzero byte |

The fan-out and the byte pages have no counterpart in the weights.

### Statement B

Invariant: for every address c, `read(c)` (= `cells.get(c, 0)`) equals the LE word
of bytes c..c+3. Every store preserves it and the empty state satisfies it, so
every read after any run of stores equals the flat byte memory's word — **in the
no-wrap domain**: every store has a + n ≤ 2^32 and every read has c ≤ 2^32 − 4.

| item | method / artifact | queue id |
|---|---|---|
| B1 invariant step + base, no-wrap domain, every store size n | Z3 over a transcription of `ByteCells` (64-bit range arithmetic so the as-written integer loop bounds are modelled) | `bytemem-z3-logic` |
| B2 the real `ByteCells` | EXH: every sequence of ≤ 4 stores (word tagged/zero, byte tagged/zero, 3-byte bulk; 40 choices per store) in 4 windows (0x1000..7, 64 KiB page boundary 0xFFFB..0x10002, 0..7, top 2^32−8..−1 with non-wrapping stores), reads at c ≤ 2^32−4 within −4..+8 | `bytemem-shim` |
| B3 the fp64 torch object the machine holds (`ByteCoherentCAM`, parent read verbatim) | EXH ≤ 3 stores, 2 windows; write-lane selection; `bulk_load_pages` with every placement of ≤ 3 nonzero bytes in a 12-byte page-crossing window, then a word store | `bytemem-shim-objects` |
| B4 the fp32 package object (`HalfLimbByteCoherentCAM`) | EXH ≤ 3 stores, 2 windows | `bytemem-shim-fp32` |

B1 is a proof for every address and every store size, but about a transcription of
the code, not the code. B2–B4 run the code but are bounded (window, length). The
code is translation-invariant except at 64 KiB page boundaries and at 2^32, and both
are among the windows; that argument is not machine-checked, so B2–B4 count as
bounded exhaustion.

### Defects found

**D1 — address wrap in `ByteCells` (REFUTED on the full domain).** `_refresh` walks
integer addresses a−3..a+n−1 and clips at 0; it does not wrap. Counterexample
(`bytemem-shim-wrap`, real code): `write_word(0xFFFFFFFD, 0x14131211)` writes byte
0x14 at address 0 but leaves cell 0 absent: `read(0)` = 0, flat memory 0x14.
Z3 gives the same for word and for byte stores at a = 0 (cell 2^32−1, whose window holds byte 0, is not refreshed)
(`bytemem-z3-shim-wrap`). Z3 also proves the as-written refresh misses a cell only
when the store or the read window wraps (`bytemem-z3-logic`). Proposed fix
(`bytecam_wrapfix.ByteCellsWrapFix`, separate commit, not installed): refresh the
n+3 cells (a−3+i) mod 2^32. Z3 proves the invariant step with that modular range on
the full domain (`bytemem-z3-logic`); the real fixed class passes every sequence of
≤ 3 stores at 2^32−4..3 with reads everywhere nearby (`bytemem-shim-wrapfix`).
Reach: the Doom runs keep the stack at 0x10000000 and the data low, so no recorded
run stores within 3 bytes of 2^32; the gates never exercised it (`BYTECELL_MEMORY.md`
says the same for the byte cell).

**D2 — `bulk_load_pages` wrap.** Seeding with byte 0 nonzero does not build cells
2^32−3..2^32−1 (`max(..., 0)`): `read(0xFFFFFFFF)` = 0, flat 0x7E00 (`S4b` line in
the `bytemem-shim-objects` log). Same reach as D1. Fix: the same modular range.

The byte cell (a) has neither defect: its addresses are reduced mod 2^32 by L2, and
the wrap window is in `bytemem-cellseq-wrap` and in the symbolic `ZS`/`ZI` lemmas.

## What stays battery-only, and why

- The machine-level runs (gate 1 small-C, gate 2 corpus 1096/1096, gate 3 Doom
  window, and the shimmed 97.55M-step title run): they check that the machine's
  datapath feeds the memory the right addresses, values and widths. This target
  proves the memory given those inputs; the datapath and decode are other targets.
- E6b: one 20,000-row select table (sampled). Not needed: L5 covers any length by
  the argmax argument.
- B2–B4 beyond their windows and lengths (see above). A full proof of the code
  would need a mechanised translation-invariance argument or a verified
  transcription.
- Runs seeded from a checkpoint on the byte cell (`bulk_load_pages` writes pages
  without a row log, so Statement A does not cover the seeded prefix; it covers
  every store after the seed if the seed is taken as an initial flat memory, which
  the Lean model can express only for the empty start).

## Proposed rows for `docs/INTERP_PROOF_COVERAGE.md` (not applied)

```
### B-mem. Byte-addressed memory — `docs/PROOF_BYTE_MEMORY.md`
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| byte cell decompose / compose / offsets (fp64, built constants) | __R_SWEEP__ | ➖ | ➖ | __R_Z3FP64__ | ➖ (integer lemma compose_decompose ✅) |
| byte cell width gate, nibble match, last-match select | __R_LOCAL__ | ➖ | ➖ | __R_Z3LOGIC__ | ➖ |
| byte cell refines flat memory (any run, overlap/unaligned/wrap) | __R_CELLSEQ__ bounded | ➖ | ➖ | __R_Z3LOGIC__ inductive step; __R_Z3SEQ__ BMC ≤6 | __R_LEAN__ any run |
| byte cell at fp32 | ❌ REFUTED (0x01000001) | ➖ | ➖ | ❌ REFUTED (models) | ➖ |
| ordinal-key softmax latest-wins margin (design) | ➖ | ➖ | ➖ | __R_MARGIN__ | ❌ |
| bytecam shim refines flat memory, no-wrap domain | __R_SHIM__ bounded | ➖ | ➖ | __R_Z3LOGIC__ (transcription) | ❌ |
| bytecam shim full domain | ❌ REFUTED (wrap, D1/D2); fix __R_WRAPFIX__ bounded | ➖ | ➖ | ❌ REFUTED as written; ✅ modular fix | ❌ |
```

## Proposed text for the "Proofs" row of `docs/FEATURE_MATRIX.md` (not applied)

fp64 column, append: "Byte memory (`docs/PROOF_BYTE_MEMORY.md`): the designed
byte cell (variant, not shipped) refines flat byte memory for any run of
LI/SI/LC/SC at any 32-bit address — every 2^32 value exhausted for its fp64
arithmetic, Lean refinement for unbounded runs, Z3 for the match and the step;
the driver-side Doom shim is proven only away from the 2^32 wrap (wrap defect
found, fix proposed)." fp32 column, append: "The byte cell is not valid at
float32 (0x01000001 counterexample); the driver shim's fp32 object passes bounded
exhaustion."
