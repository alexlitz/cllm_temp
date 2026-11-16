# Doom c4_min model — param-count / reduction / precision / flag audit (2026-08-05)

READ-ONLY audit. No build-path / weight changes. Golden `069cc32f` re-confirmed
unchanged (`CUDA_VISIBLE_DEVICES="" python -m c4_min._fingerprint_build`).
Probes: `c4_min/_agent_paramcount_audit.py`, `c4_min/_agent_reduction_audit.py`
(both read-only, gated tooling). Model built LEAN (CFM streaming, peak ~1.6 GB).

There are TWO doom builds sharing `dim=1416`, `vocab=267`, palette ~1885:

| build | entry | distinct blocks | weight nnz (+embed) | +FFN bias nnz | total learnable |
|---|---|---|---|---|---|
| **GOLDEN (non-recurrent long-div)** — defines `069cc32f` | `build_compact_sparse_streaming(code_size=32, recurrent_divmod=False)` | 242 | **163,204** | 34,445 | 197,649 |
| **PERF-FLEET (recurrent-divmod, CFM, addr32)** — the doom run path | `build_lib_model_streaming(recurrent_divmod=True, addr32=True)` + `C4_PF_CFM=1` | **95** | **77,385** | 16,221 | 93,606 |

The task's "~164K nnz, 242 blocks" = the **non-recurrent golden**; the
recurrent-divmod perf build is ~77K weight-nnz (recurrence weight-ties the
divmod loop: 242→95 distinct blocks). Both confirmed here.

---

## Q1 — PARAM-COUNT BREAKDOWN (perf-fleet recurrent build, dim=1416)

| component | nnz | dense params | share of nnz |
|---|---|---|---|
| attention (Q/K/V/O) | 754 | 761,921,280 | 0.8% |
| FFN weights (up/gate/down) | 75,884 | 85,466,020 | 81.1% |
| embed | 747 | 378,072 | 0.8% |
| lm_head | 0 (driver reads residual bands directly) | 378,072 | 0.0% |
| lm_bias | 0 | 267 | 0.0% |
| **weight-matrix total** | **77,385** | 848,143,711 | (matches `CompactionStats.nonzero_params`) |
| FFN biases (b_up/b_gate/b_down) | 16,221 | — | (bias band) |
| **TOTAL learnable nnz** | **93,606** | — | |

- density = 0.011% (77,385 nnz / 848M dense). Attention is 99.99% zero (754 nnz
  in 762M dense) — the baked-CAM Q/K/V/O are near-empty projections; **FFN is
  81% of nnz**. 91 of 95 blocks are zero-attention (`_ZeroAttn`).
- **95 distinct stored blocks**, applied 242× (recurrent divmod loop reuse).

### nnz by op-family (unique blocks)

| family | #blk | nnz | share | uniq vals | replication |
|---|---|---|---|---|---|
| **DIV/MOD** | 31 | 53,916 | **57.6%** | 30 | 1797× |
| MUL | 8 | 7,727 | 8.3% | 12 | 644× |
| ALU (add/sub/shift/bitwise) | 9 | 6,363 | 6.8% | 12 | 530× |
| callconv/stack (ENT/LEV/PSH) | 3 | 4,957 | 5.3% | 87 | 57× |
| mem (LI/LC/SI/SC prep+cam) | 5 | 1,391 | 1.5% | 26 | 54× |
| decode/dispatch | 3 | 666 | 0.7% | 10 | 67× |
| cmp (EQ/LT/GT/…) | 5 | 556 | 0.6% | 49 | 11× |
| ~40 singleton correctors (blk211-241, ingest/nibble/frame) | ~40 | ~24,000 | ~18% | — | — |

Dominant block: `alu-div-kb-round1` (20,610 nnz alone). DIV/MOD (~1% of the ISA)
is 57.6% of the model nnz — the base-16 long-division radix machinery.

### Replication ratio (nnz / unique VALUES)

**The ~1885 palette is NOT one homogeneous pool:**

| pool | nnz | unique values | replication |
|---|---|---|---|
| **weight matrices** (Q/K/V/O + up/gate/down) | 76,638 | **169** | **453×** |
| **FFN biases** | 16,221 | **1,785** | 9× |
| embed | 747 | 15 | 50× |
| **union (the "~1895 palette")** | 93,606 | **1,885** | 50× overall |

Key correction to the "~1895 unique" framing: the WEIGHT matrices use only
**169 distinct values** (huge 453× replication — the C-runtime palette lever's
real target); the palette is inflated to 1885 almost entirely by the **FFN
biases (1,785 near-unique values, only 9× replication)**. So value-dedup pays on
weights, barely on biases.

Confirm/correct vs the brief: **dim=1416 ✓; palette ~1885 ✓ (1,884-1,885);
"242 blocks" = applications ✓ but only 95 DISTINCT under recurrence; "~164K nnz"
= the NON-recurrent golden (163,204), the recurrent perf build is 77,385.**

---

## Q2 — PARAM-REDUCTION OPPORTUNITIES (beyond recurrence + C-runtime dedup)

Measured with `dedup_sparse_transformer` (whole-tensor byte-identical tie) +
palette accounting, on both builds:

| lever | on GOLDEN (non-rec) | on PERF (recurrent) |
|---|---|---|
| starting distinct W tensors | 1,694 refs | 665 (recurrence already tied) |
| **whole-tensor tie →** | **296 distinct** (nnz 161,983→**70,332, −56.6%**) | 279 distinct (nnz 76,638→**71,017, −7.3%**) |

**(a) Palette dedup extended to the MODEL build (currently C-runtime only).**
The `onnx_runtime_nibble_fixedpoint.c` `-DC4_DEDUP_WEIGHTS` path stores palette
INDICES (`tv[a][flat]`→`palette[idx]`) not values. Ported to the PyTorch model
after the whole-tensor tie: weight VALUE bytes 71,017 nnz × 4 B = 284 KB →
169-value palette + 16-bit index array ≈ 142 KB (**−50% of the value bytes**).
BUT for the actual sparse (COO) model the int64 COO indices dominate storage
(~16 B/nnz vs 2-4 B for the value), so palette-encoding saves only ~10-15% of
TOTAL model storage. **Verdict: real but small at model scale** — the dispatch
profile already found weight traffic is 0.006% of bytes/step, so this is a
storage/ONNX-size lever, not a VRAM/latency one. Byte-exact (`palette[idx]==value`).

**(b) Further whole-block weight-tying across all 242.** The recurrence flag
(id-dedup 49→42, value-hash 42→37 in the neural_vm framing; here 242→95 distinct)
already captures the divmod loop. The **whole-tensor tie finds only +7.3% more nnz
tie-able on the recurrent build** (665→279 distinct tensors) — i.e. recurrence
left ~28 residual byte-identical tensor pairs (mul-carry / kb-precompute tiles,
per `weight_dedup.py`). On the golden non-recurrent build the tie is worth
**−56.6%** (it IS the recurrence win, done statically). **Verdict: ~7% headroom
remains beyond recurrence via whole-tensor tie; the big win is already banked.**

**(c) Shared attention structure.** Attention is 754 nnz total (0.8%). 91/95
blocks are already `_ZeroAttn` (no Q/K/V/O). Nothing meaningful to share —
already structurally empty.

**(d) Structurally-zero / removable blocks.** `ZEROATTN_DEAD_BLOCK_FUSION_856`
fuses 238/242 dead-attention blocks to `output=x`; the dead-FFN chain (49 blocks,
26 waves) is the runtime skip target. These are COMPUTE fusions (byte-exact,
runtime) not param removals — the FFN weights are still needed when their opcode
fires. `lm_head`/`lm_bias` are all-zero (driver reads residual bands) — **378K
dense params that are structurally 0 and could be dropped from the state_dict**
(cosmetic; already stored as zeros/COO-empty).

**Smallest byte-exact param estimate.** Floor after every byte-identical lever
(recurrence + whole-tensor tie + palette-index weights + drop zero lm_head):
- distinct weight nnz: **~70,332** (golden) / **~71,017** (perf) — they converge
  (the tie IS the recurrence).
- distinct weight VALUES: **169** (+ 1,785 bias values = 1,954 unique scalars).
- So the byte-exact model is **~71K nonzero weight entries drawing on 169 unique
  weight values + ~1,785 bias values + ~16K bias entries ≈ 87K nonzeros / ~1,954
  unique scalars**. That is the irreducible byte-exact floor; going below it
  requires a smaller DIVMOD gadget (family-(a) lean-81 divide) or dropping ISA
  ops — both change semantics, not byte-exact.

---

## Q3 — PRECISION PRESETS

**Do presets exist? NO unified selector.** There is no `C4_PRECISION` / `C4_DTYPE`.
Precision is ad-hoc:
- Model build is **fp32** throughout (`nn.Parameter(torch.zeros(...))`).
- **Selective fp64** exists but as a RUNNER API, not a preset: `KBatchBounded
  Runner(selective_fp64=True)` + `set_fp64_blocks(...)`, block-name-resolved via
  `FP_FRAGILE_BLOCK_NAMES=("lea-addr-nib",)` (`pf_kbatch.py:74`,
  `default_fp64_block_idxs` :77). Env knobs: **`C4_FP64_BLOCK_NAMES`** (comma-sep
  override) and **`C4_FP64_ALL=1`** (all-fp64). `analyze_fp64_blocks.py` PROVED
  exactly ONE block (`lea-addr-nib`, blk239) is fp-fragile (its 1-row fp32 GEMV
  flips the LEA `&0xFF` decode: fp32→−21 vs fp64→+12); every other block is
  fp32-safe. `baked_attention.py:56` hardcodes `_DTYPE=torch.float64` (the
  division staircase needs > fp32 unit step); `div_radix16_lean` uses fp64.
- **bf16** is proven decode-UNSAFE for activations (dispatch-profile finding:
  bf16 residual is chain-internal-only, non-byte-exact; "BYTE-EXACTNESS RISK:
  HIGH — bf16/int8 break the exact-fp nibble-decode contract"). bf16 residual
  gave **1.004× (no gain)** anyway — the chain is kernel-efficiency-bound, not
  BW-bound, so bf16 is not even a speed win here.

### PROPOSED `C4_PRECISION` preset (DESIGN ONLY — not built; scope below)

A single selector that wraps the existing block-name fp64 machinery + a VAL-lane
fp32 pin. Values / where each touches / byte-exactness:

| preset | dtype policy | what it touches | byte-exact vs golden |
|---|---|---|---|
| **`fp32_exact`** (DEFAULT = today) | all fp32 weights + `set_fp64_blocks({lea-addr-nib})` on the runner | nothing new (current behavior) | **BYTE-EXACT** (this IS `069cc32f` + the proven selective-fp64) |
| **`bf16_selective`** | residual/hidden bf16 EXCEPT the VAL lanes (PC/SP/BP value nibbles + high-AX nibbles) kept fp32, weights bf16 where nnz-safe | resident residual dtype + FFN hidden scratch; **must pin the decode-critical lanes fp32** (dynamic range: PC/SP/BP + AX high nibbles carry the integer address/value that the nibble-argmax reads) | **NOT byte-exact / GOLDEN-MOVING** — bf16 activations flip decode ties (proven). Only viable as a *speculative-draft* dtype behind a byte-exact fp32 verify; and it gave ~0 speedup, so LOW value. Ship only as an explicitly-non-golden research toggle. |
| **`fp64_capable`** | fp32 default + fp64 on the fp-fragile set AND enable the log-sink division path (`baked_attention` fp64 staircase, wide-divisor robustness) | `default_fp64_block_idxs` set + the div-radix fp64 blocks + (if wired) a log-sink divide variant | **BYTE-EXACT** where it's a superset of today's selective-fp64 (fp64 ⊇ fp32-decode); the log-sink-div swap is byte-exact by construction (same integer result) — but it's a DIFFERENT div gadget so the state_dict hash MOVES (like `C4_DIV_LONGDIV`). So: byte-exact *decode*, golden-*moving* *fingerprint*. |

Design notes / scope:
- Implement as `os.environ["C4_PRECISION"]` read once in `KBatchBoundedRunner.
  __init__` mapping to `(selective_fp64, fp64_block_names, resid_dtype, val_lane_
  pin)`; NO build-path change → `fp32_exact` stays `069cc32f`.
- The VAL-lane fp32 pin needs the residual-band positions for PC/SP/BP + AX high
  nibbles (available from `L`/`blogspec_layout`) — the one new piece of work.
- **Only `fp32_exact` is trivially safe (it's the default). Do NOT build the
  other two speculatively:** `bf16_selective` is golden-moving + ~0 gain;
  `fp64_capable` is a fingerprint move. Both are DESIGN/scope only per the brief.

---

## Q4 — CONFIGURABILITY / FLAG AUDIT

### (a)/(b) Registry coverage — MAJOR GAP

`docs/FLAG_REGISTRY.md` is scoped to **`neural_vm/` + `tools/` ONLY** (header:
"across neural_vm/ and tools/", generated 2026-07-03, golden `b4d2ab27`). It has
**ZERO** mention of `c4_min`, `doom`, `CFM`, or the perf-fleet. Diff:

- **109 production `C4_*` flags are read in `c4_min/` code** (via `os.environ`,
  excluding agent/bench/test scripts).
- **107 of those 109 are ABSENT from FLAG_REGISTRY.md.** Every doom perf/behavior
  lever is undocumented in the canonical registry, including all of the
  task-named ones and more:
  `C4_PF_CFM`, `C4_FFN_WAVE_BATCH`, `C4_ATTN_MEGABLOCK` (both `fused_megablock.py`),
  `C4_HASH_CAM` (`faithful_single_dispatch.py`), `C4_FFN_LINFOLD`,
  `C4_FFN_FUSED_HIDDEN`, `C4_STEP_BLOCK_SKIP`/`C4_BATCHED_BLOCK_SKIP`,
  `C4_DEAD_BLOCK_FUSION`, `C4_GRAPH_BLOCK0`, `C4_FUSED_FFN_MEGAKERNEL`,
  `C4_GRAPH_MEGAKERNEL`, `C4_FUSED_MEGABLOCK`, `C4_DIRECT_CAM_*` (5 flags),
  `C4_BANDED_LOCAL_ATTN`, `C4_FLASH_ATTN`, `C4_POS_SPARSE`, `C4_EXACT_EVICT`,
  `C4_SCHED_*` (6 flags), `C4_MULTIGPU_*` (2), `C4_DIV_LEAN`/`C4_DIV_LONGDIV`,
  `C4_MUL_LOOKAHEAD`, `C4_CFM_EMIT`, `C4_DOOM_DRAWSPAN`, `C4_SELFEMU_DIRECT_CAM`,
  `C4_FP64_ALL`/`C4_FP64_BLOCK_NAMES`, etc.
- Task-name vs actual code: `C4_LOGSINK_DIV` / `C4_MUL_RADIX` / `C4_BLOCK0_DK` /
  `C4_FFN_RECUR` / `C4_DEDUP_WEIGHTS` are NOT the live c4_min flag names — the
  live equivalents are `C4_DIV_LEAN`+`baked_attention` fp64 (log-sink),
  `C4_MUL_LOOKAHEAD`, `C4_BLOCK0_FUSED_FFN`/`C4_GRAPH_BLOCK0`, `recurrent_divmod`
  build-arg (no env flag), and the C-only `-DC4_DEDUP_WEIGHTS` gcc define.

**→ Recommendation: add a `c4_min` section to FLAG_REGISTRY (or a sibling
`FLAG_REGISTRY_C4MIN.md`).** The single source of truth for defaults today is the
per-flag docstring at each `_env(...)` site + `c4_min/DOOM_*` findings + the
`REALTIME_SETUP.md` recipe — not the registry.

### (c) Hardcoded levers that SHOULD be flags

- **`FP_FRAGILE_BLOCK_NAMES=("lea-addr-nib",)`** — the fp64 block set is a module
  constant (env-overridable via `C4_FP64_BLOCK_NAMES`, so OK) but the *policy*
  ("only lea-addr-nib") is hardcoded; a `C4_PRECISION` preset (Q3) would surface it.
- **`baked_attention._DTYPE=torch.float64`** (line 56) — the CAM staircase dtype
  is hardcoded fp64; not toggleable, no flag.
- **`INGEST_W`/window sizes**, `C4_MEGABLOCK_BLOCK_K` default tile, and the
  `_frozen_skip_cut` DIV-free carve-out boundary are constants inside the compose
  path (some flagged, some not).

### (d) Naming / interaction hygiene issues

- **COLLISION: `C4_WHOLE_STEP_GRAPH` vs `C4_WHOLESTEP_GRAPH`** — two DIFFERENT
  flags differing only by one underscore. `C4_WHOLE_STEP_GRAPH`
  (`whole_step_graph.py`, block-0 S-chunk collapse) vs `C4_WHOLESTEP_GRAPH`
  (`pf_kbatch.py`, FFN-span launch-collapse). A near-certain footgun; rename one.
- **Overlapping megakernel levers with precedence rules:** `C4_FUSED_MEGABLOCK`,
  `C4_GRAPH_MEGAKERNEL`, `C4_FUSED_FFN_MEGAKERNEL` (+ `C4_GRAPH_BLOCK0`,
  `C4_BLOCK0_FUSED_FFN`) all fuse/graph FFN spans; `pf_speculative.py:1663` notes
  one "takes PRECEDENCE over C4_GRAPH_MEGAKERNEL" — an undocumented dependency.
- **Mutually-exclusive build-family selectors:** `C4_DIV_LEAN` / `C4_DIV_LONGDIV`
  and `C4_MUL_LOOKAHEAD` pick the divmod/mul gadget; they MOVE the fingerprint
  (documented in `_fingerprint_build`) and interact (longdiv overrides lean).
- **Flags that only work together:** `C4_SCHED_PIPELINE` presupposes
  `C4_SCHED_GPU_BUILD`; `C4_FFN_WAVE_BATCH`'s win requires a bigger
  `C4_MEGABLOCK_BLOCK_K` (inert otherwise — findings doc); the whole composed
  attention stack requires `install_composed()` to be CALLED, not just the env
  flags set (the flags are read at forward time by rebound `.forward`s).

### (e) Composed "fast doom" preset — NO single toggle

There is **no single flag/helper** that turns on the whole winning stack.
Instead:
- `tight_attn_compose.install_composed(model)` bundles only the ATTENTION levers
  (dead-block-fusion + local-attn + flash + banded).
- The FULL stack (block-skip + wave-batch + attn-megablock + GPU-build + pipeline
  + fused-hidden + WAD/hash-CAM + direct-CAM + schedule) is assembled BY HAND —
  **22 distinct `COMPOSED=[...]` env-lists across the `_agent_*` scripts**, each
  re-listing 15-40 flags. The closest canonical recipe is `REALTIME_SETUP.md`:
  ```
  C4_PF_CFM=1 C4_SCHED_GPU_BUILD=1 C4_SCHED_PIPELINE=1 \
  C4_FFN_FUSED_HIDDEN=1 C4_MEGABLOCK_BLOCK_K=512 python -m c4_min._agent_continuous_frame
  ```
- **Recommendation: add a `C4_DOOM_FAST=1` composite** that sets the blessed set
  (+ calls `install_composed`), with per-flag escape hatches, so the winning
  stack is one toggle instead of a hand-copied 30-flag list. All members are
  DEFAULT-OFF and golden-byte-identical flags-off, so the composite is safe to add.

---

## Golden / safety
- Golden `069cc32f...c0ca` re-confirmed UNCHANGED (fingerprint run).
- This audit added only read-only tooling + this doc; no build-path/weight touch.
