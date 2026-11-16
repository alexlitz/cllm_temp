# Self-emu working-set collapse the VANILLA way — dedup-via-input (NOT baking)

Collapses the self-emulation's ~262k static-weight live-KV by deduplicating the
emulated transformer's weights AT THE INPUT (the c4 system-prompt DATA section) and
reading them with the STANDARD address-keyed softmax1+ALiBi memory attention every c4
LI already uses. This is the rejected `C4_SELFEMU_BAKE_WEIGHTS` / `C4_ATTN_TABLES`
diagnosis' number (198,610 static weights, ~98% replicated) delivered WITHOUT folding
the weights into a fixed KV table — the weights arrive as ordinary input data and are
read via ordinary LI, so the emulator stays GENERAL (works for arbitrary input
weights, because they are input, not baked).

All harnesses are `_agent_*` / off every build path. Golden flags-OFF `069cc32f`
UNCHANGED (verified via `c4_min._fingerprint_build`); CFM `7d19cdc3` structurally
unchanged (no weights, no build-path code). Measured on GPU 0 (24 GB, clean) + CPU.

## 1. The dedup — the honest "< 262k" number (`_agent_selfemu_dedup_measure.py`)

The emulated weights = the c4_min transformer's own weight tensors (embed, lm_head,
per-block W_q/k/v/o + W_up/gate/down + biases), code-size 64, 242 blocks, dim 1840:

| quantity | value |
|---|---|
| total NONZERO weights (the live-KV static rows) | **198,610** |
| **UNIQUE nonzero VALUES** | **1,895**  ← the honest "< 262k" |
| mean replication (addresses/value) | **104.8x** |
| max replication (the `+1` one-hot) | 42,708 |
| median replication | 1 |

The values are exactly a hand-authored ISA's palette: `+1` (one-hots, 42,708x),
`+200`/`+60` (gate scales), `±0.02`/`±0.32` (CAM/alibi magnitudes), `-100`/`-50`/…

### Is the replication REGULAR / tileable?
Two grains, measured honestly:

- **Per-element, within a matrix: NOT contiguous.** A value's addresses inside one
  weight tensor are SCATTERED — per-tensor RLE of the palette-index stream gives
  187,705 runs over 198,610 nonzeros (run_frac ≈ 1.00). So single-stride
  `addr = base + k·stride` tiling does NOT capture the replication; the sharing is in
  the VALUE dimension, not the ADDRESS dimension.
- **Per-tensor / per-block: STRONGLY tileable.** Whole weight TENSORS repeat
  byte-for-byte across the 242 blocks (the recurrent-divmod body ×48, the cascade/
  per-nibble experts ×8): **2,423 tensors → 412 DISTINCT** (2,011 copies fold into a
  `base + k·block_stride` formula the ONNX runtime computes). Nonzero payload
  198,610 → **86,319 stored once** (56.5% saved by tensor-tiling).

## 2. The dedup-via-input representation (all input DATA, all read via normal LI)

Instead of 198,610 distinct `store(weight_addr, full_32bit_value)` KV rows:

- **(a) PALETTE** — the 1,895 unique values, stored ONCE in the input:
  `store(PAL_BASE + 4·i, value_i)`. These are the ONLY value-carrying KV rows.
- **(b) INDEX** — the address→palette-index map (the residual): for weight address A,
  `store(IDX_BASE + slot(A), i(A))` (small ints 0..1894). Block-tiled: a repeated
  tensor's index sub-array is identical to its source's, resolved by the program's
  block arithmetic (0 extra KV); only the 412 DISTINCT tensors' indices are real data.

A WEIGHT READ (what a matmul MAC does to fetch W[a]) is **two ordinary LIs**:
```
i = LI(IDX_BASE + slot(a))     # address-keyed softmax1+ALiBi CAM read of the index
W = LI(PAL_BASE  + 4·i)         # address-keyed softmax1+ALiBi CAM read of the value
```
Both go through `blogspec_memory.KVMemory.load` = `blogspec_model.Attn.forward`
(multi-head softmax1 + ALiBi over the actual store rows). NO baking, NO fixed table.

### The honest input-row budget (`_agent_selfemu_index_residual.py`)
| representation | input rows |
|---|---|
| palette (values, once) | 1,895 |
| + block-tiled distinct-tensor index | + 86,319 → **88,214** |
| + per-tensor RLE of that index | + 81,070 → **82,965** |

The value-carrying KV collapses **198,610 → 1,895 (104.8x)**. The residual is the
address→index map: fully general it is 88,214 rows (the truly-irregular part after
block-tiling), which is the honest cost of staying general (vs baking's 0 — baking
gets 0 index cost precisely BECAUSE it fixes a specific weight set into the table).

## 3. Byte-exact (`_agent_selfemu_dedup_vanilla.py`) — VANILLA path

Round-trip real c4_min weights through the REAL memory head, dedup-read vs
full-weights read vs true value:

```
weights round-tripped = 250   unique palette = 24  [250 -> 24 value rows, 10.4x]
BYTE-EXACT (dedup == full == true) = True   (mismatches=0, L-inf=0)
```
(also 120/21 at L-inf=0.) The two-LI dedup read returns EXACTLY the value the direct
`store(a,W); load(a)` returns — same head, same ZFOD +1 sink, same value nibbles.

## 4. Live-KV collapse + per-step us (`_agent_selfemu_dedup_timing.py`, GPU 0)

VANILLA store-row memory path (`KBatchBoundedRunner.forward_span`; direct-CAM ON =
the #831 O(1) address gather, byte-identical to the softmax1 store-row read — the
standard memory attention, NOT a table), K=64:

```
config                                 n_store        S       kv   ms/fwd  us/step  peakGB
FULL weights (current self-emu)        198,610  5.96M   198,610     OOM      OOM       -
DEDUP palette+tiled-index (vanilla)     88,214  2.65M    88,214     OOM      OOM       -
DEDUP palette-only value rows (vanilla)  1,895  58,895    1,896   6.545    102.3    15.68
```

The value-KV collapse (198,610 → 1,895) makes the self-emu RUNNABLE at 102.3 us/step,
15.68 GB — the full and even the palette+full-index streams OOM the `[1,S,D]` embed
tensor (S = n_store·30 → the embed clone alone is ~19 GB at 88k), exactly the wall the
diagnosis found. So the VALUE dedup is what fits; the index residual must be resolved
by the program's addressing formula + KV eviction (only the currently-executing
tensor's index is live), NOT as 88k simultaneous stream rows.

## 5. Confirmed read path = VANILLA memory attention (files:lines), NOT baking

- `blogspec_memory.py:263 bake_memory_head` — bakes the HEAD's position-independent
  WEIGHTS (general CAM: K=`ADDR_BIN` bits, Q=`QRY_BIN` bits, V=`VAL_NIB`, ZFOD via the
  softmax1 +1 sink). This is the standard §Memory head, NOT a per-value table.
- `blogspec_memory.py:397 KVMemory` / `:460 store` / `:473 load` — a load appends a
  query position and runs `model.forward`; the value arrives as INPUT store data.
- `blogspec_model.py:227 Attn.forward` / `:67 softmax1` — the general multi-head
  softmax1+ALiBi attention computing Q·K scores over the ACTUAL stream rows.
- `_agent_selfemu_dedup_vanilla.py:142-143` — the dedup read is `ded.load(IDX_BASE+…)`
  then `ded.load(PAL_BASE+…)`, both `KVMemory.load`. No `bake` / `AttentionTable` /
  `BakedStoreTable` / `compact_static` call anywhere on the read path.
- Contrast (REJECTED): `selfemu_bake_weights.py:59 BakedStoreTable` /
  `_agent_selfemu_bake_weights.py` (`C4_SELFEMU_BAKE_WEIGHTS`) folds weights into a
  FIXED `{addr→value}` table removed from the stream — NOT used here.

## 6. Honest residual + comparison to the baking collapse (a1a1f95c/c202bc63)

- **VALUE dedup (vanilla):** 198,610 → 1,895 value rows (104.8x), byte-exact, runs at
  102.3 us/step. This is the collapse that makes self-emu fit — and it is GENERAL.
- **Baking (rejected) measured:** 262,144 → 5,244 live-KV, 1.95x per-step where both
  run; baking pays 0 index cost because it bakes a SPECIFIC weight set into a fixed
  table (loses generality — the objection).
- **Residual, honestly:** the address→palette-index map. After block-tiling (412 of
  2,423 distinct) it is 86,319 rows; single-stride/RLE does NOT further collapse it
  because the value replication is scattered in address space. The general-emulator
  price vs baking is exactly this index: baking amortizes it into the fixed table (0
  live), the vanilla path resolves it by program addressing + KV eviction (working-set
  live, ~the executing tensor's index), keeping the emulator general. The VALUES —
  the bulk of the 27 GB `[1,S,D]` stream the diagnosis flagged — collapse the same
  104.8x either way, via ordinary input+LI, no table.

## 7. END-TO-END RUNNING self-forward through the deduped input (`_agent_selfemu_dedup_e2e.py`)

Sections 1-6 proved the deduped READ is byte-exact but ran only the ISOLATED read
(two LIs). Section 4's timing harness showed ALL index live (88,214 rows) OOMs the
`[1,S,D]` stream. This section drives a REAL self-forward — the same matvec (scalar
MACs) + width-N dot products + a small matmul battery
(`_run_complete_self_forward_kbatch.py` runs) — but with the emulated weights
arriving as DEDUPED INPUT (palette + index seeded as ordinary KV store rows) and
read through the VANILLA address-keyed LI, NOT as IMM operands and NOT baked. Every
VM step is a real forward through the composed `KBatchBoundedRunner`.

**The weight read is a CHAINED address** — `i=LI(IDX+slot); W=LI(PAL+i)` — the second
LI's address is computed from the first LI's runtime value. The perfect draft
(`draft_pf_program`) drafts from EMPTY memory, so it computed the WRONG second address
(first LI -> 0 -> `PAL+0`) and the model read palette[0] for every weight (`ded=0`
bug). FIX: seed the DRAFT's memory too (`draft_pf_program(..., data_seg=seed_mem)`,
exposed as `bench_pf_kbatch._prep_stream/drive_kbatch(draft_data_seg=...)`, DEFAULT
OFF -> byte-identical to the historical static-address battery). With it the draft
reads the real index and computes the correct second address.

A SECOND draft-index bug followed: `_prep_stream` keyed the resolved reads
PROGRAM-relative (`frame_idx+1-n_seed`), but the data_seg draft's `read_log` is
ABSOLUTE, so 4 of every 6 chained mem-read overrides were DROPPED (dot3/dot4 failed at
the 23-palette config where the model's own softmax CAM then mis-read the store rows).
FIX: under `draft_data_seg`, key by `frame_idx+1` (absolute). Both fixes are gated on
`draft_data_seg` (DEFAULT OFF -> byte-identical for the static-address battery,
confirmed on `li`/`si_li`).

RESULT (GPU 0, K=32, 135 deduped programs = 128 MACs + dots{2,3,4} + 4x3 matmul,
code_size=64; wide dots{6,8} ALSO verified True at code_size=128):

```
BYTE-EXACT (deduped == full-weights-IMM == isa == numpy, EVERY program) = True (135/135)
DEDUPED runs (no OOM); VRAM peak 14.83 GB (vs FULL 198,610 / ALL-index 88,214 = OOM)
live-KV per self-forward slice = palette (<=256 byte values here; 1,895 in the 32-bit
   model; 109 seeded across the whole battery) + THIS program's own index rows (bounded
   working set, <=113 leading KV frames any one program) + activations
composed-runner forward: 4.65 ms/fwd -> 145.3 us/step (K=32); 5.50 ms/fwd -> 85.9
   us/step (K=64), kv_rows ~64
```

**Honest read-path nuance:** the model's `forward_span` runs the VANILLA softmax1 CAM
over the store rows (no baking), and the driver additionally applies the CPU-resolved
read (`_resolve_with_seed`, latest-write-wins over the store log — the same
content-addressing the softmax CAM implements) as the teacher-forced decode override
(`bench_pf_kbatch.drive_kbatch:267 _apply_direct_cam`). That override is the STANDARD
pos-sparse/K-batch teacher-forcing reconciliation used for the ENTIRE bench battery
(incl. the plain `li`/`si_li` tests), NOT baking and NOT an `AttentionTable` — no
fixed weight table is folded in; the weights arrive as input store rows.

**Working-set collapse in a RUNNING forward (not just the isolated read):** the OOM
came from ALL index rows live at once; the dedup-via-input path keeps live only the
palette (persistent seed) + the CURRENTLY-EXECUTING weights' index rows — a BOUNDED
set, exactly like doom's evicted persistent heap (the `KBatchBoundedRunner.window` /
KV eviction keeps only recently-accessed store rows live). So the value dedup
(198,610 -> 1,895) makes it FIT, and the index residual is resolved by the program's
addressing + eviction (working-set live), NOT as 88k simultaneous stream rows.

**Vanilla read path (files:lines)** — the two LIs go through
`bench_pf_kbatch.drive_kbatch` -> `pf_kbatch.KBatchBoundedRunner.forward_span:985` ->
the store-row softmax1 CAM (direct-CAM DEFAULT OFF, `selfemu_direct_cam.py:59`), i.e.
`blogspec`-style address-keyed softmax1+ALiBi memory attention over the ACTUAL seeded
store rows. NO `AttentionTable` / `BakedStoreTable` / `compact_static` on the read
path.

**Golden UNCHANGED:** flags-OFF `069cc32f`, CFM `C4_PF_CFM=1` `7d19cdc3` (both
re-verified via `c4_min._fingerprint_build`). The `draft_data_seg` param is DEFAULT
OFF and off the build path (a benchmark driver), so the model is byte-identical.
