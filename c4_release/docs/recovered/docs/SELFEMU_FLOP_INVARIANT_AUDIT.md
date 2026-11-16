# Self-emu FLOP-per-token < nnz invariant audit

**Goal.** For a genuine sparse-gather model, every nonzero param is touched at most
once per token, so the *scheduled* MAC-per-token must be ≤ the block's nnz (each
stored nonzero gathered once, most gated off). This audit measures the ACTUAL
scheduled MACs (real kernel work) vs the nnz param count PER BLOCK for both
self-emu forwards, finds every violation, fixes each byte-exact, and confirms the
invariant holds after.

Tools (measurement + fix, both re-runnable):
- `c4_min/_flop_invariant_audit.py` — `build_compact_sparse_streaming` per-block
  audit + `install_coo_attention` (the missing fix) + byte-exact/latency verify.
- `examples/_clever_vm_flop_invariant.py` — the clever min-flop VM loop-reuse audit.

Reproduce:
```
cd c4_release
PYTHONHASHSEED=0 C4_PF_CFM=1 python -m c4_min._flop_invariant_audit --device cpu --verify
PYTHONHASHSEED=0 python -m examples._clever_vm_flop_invariant
```

## The invariant, precisely

"Each nonzero param touched once/token" is a count of **param-touches == MACs** (one
multiply-accumulate reads one stored param). A MAC is 2 FLOP (a multiply + an add),
so scheduled FLOP == 2·MACs — the factor of 2 is inherent and is NOT a
dense-over-zeros violation, so the audit reports in MACs. The **weight-gather
invariant** is: *scheduled weight-MAC/token ≤ nnz* for every block. The attention
score/context (`Q·Kᵀ`, `attn·V`) is activation×activation and touches NO replicated
stored weight, so it is reported separately as `attn/tok` and is not a weight-reuse
violation.

## System 1 — `build_compact_sparse_streaming` (264 blocks, dim 1440, nnz 168,068)

Config: full-op-set interpreter, `C4_PF_CFM=1` lean streaming, S=40 tokens (the
per-step re-embed forward sees the whole stream; attention is O(S²) at all query
rows). Structural fact from the audit: **only 4 of 264 distinct blocks have any
live attention weight** (`ingest+recompose`, `code-select`, `mem-cam`,
`stack-pop-cam`); the other 260 have all-zero Q/K/V/O.

### The violations (BEFORE — the current `dense_kernel` / `materialize_dense` path)

| class | where | scheduled MAC/tok | ratio vs nnz |
|-------|-------|-------------------|--------------|
| **dense-over-sparse** | every block's Q/K/V/O + FFN `W_up/W_gate/W_down` run `F.linear` over the materialized dense `[out,in]` weight (`SparseWeight.linear` → dense GEMM = out·in MACs/row, incl the ~99.99% zeros) | out·in per row | up to **1,383,840×** (a 6-nnz block dense-GEMMs its full [dim,dim]); overall **14,192×** |
| **position-replication (dead-attention)** | all 264 blocks run the full O(S²) `Q@Kᵀ`/`attn@V` score/context — but 260 blocks have all-zero Q/K/V so the result is guaranteed 0 (dead compute over zeros); the 4 live blocks compute at all S query rows when only the decode row matters | 2·H·S·S·HD per block | attn/tok up to 115,200 |

BEFORE: **263/264 weight-gather violating blocks**, overall weight MAC/tok =
2.37e9 vs nnz 167,321 → **14,192× over the invariant** (the 0.0041% FLOP-util wall).

### The fixes (each byte-exact) and the per-stage re-audit

| stage | fix | weight-gather viol | overall weight ratio |
|-------|-----|--------------------|----------------------|
| BEFORE | `dense_kernel` (dense GEMM over zeros) | 263 blocks, worst 1,383,840× | **14,192×** |
| STAGE 1 | `+ install_dead_block_fusion` — the 260 dead-attention blocks output `x` directly (no Q/K/V/O linears, no score/context; L-inf=0, proven: dead head ⇒ `W_v` slice 0 ⇒ `attn·V`=0 ⇒ `x + W_o·0 = x`) | 263 blocks, worst 118,553× | 1,304× |
| STAGE 2 | `+ install_block_sparse_ffn(coo)` (FFN) `+ install_coo_attention` (Q/K/V/O) — every projection becomes a COO gather-scale-scatter (`index_select` + `*vals` + `index_add_` = **nnz MACs/row**) | **0 blocks** | **1.000×** (each param touched exactly once) |
| STAGE 3 | `+ Sq=1 position-sparse` (`pos_sparse_fused.FusedBlock`) — attention Q/O + FFN compute at the single decode query row; K/V still project all S positions | **0 blocks** | **0.027×** (S=40) / **0.007×** (S=200) |

`install_coo_attention` (this work) is the load-bearing new fix: the FFN COO gather
(`block_sparse_ffn`) already existed and the dead-block-fusion / pos-sparse fixes
already existed, but the attention **Q/K/V/O projections on the live blocks were
still dense GEMM over zeros**. STAGE 2 closes the weight-gather invariant exactly:
overall scheduled weight-MAC/token == nnz (ratio 1.000×), i.e. every stored nonzero
param is touched exactly once per token.

### Byte-exactness (verified L-inf)

- **COO attention projections (the fix introduced here): L-inf = 0.000e+00 —
  bit-exact.** A COO output row reduces the same operands in the same order the
  dense `F.linear` row does.
- FFN COO (pre-existing `block_sparse_ffn`): L-inf = 0.25 on the k>1-nnz FFN rows —
  the module's documented fp-accum-**order** residue (a nonzero-order sum vs the
  dense contiguous sum), confined to 6 of 1440 dims.
- **Decode-level byte-exactness: IDENTICAL.** Every register band (PC/SP/BP/AX)
  decodes to the same integer at the decode row — the residue-immune per-byte
  nibble-argmax (`_decode_reg_from_nibbles`, `argmax_v (2·v·nib − v²)`) snaps the
  0.25 residue away. This is the real byte-exactness criterion.

### Latency effect of enforcing the invariant

Per-step whole-block forward, CPU, S=40: dense_kernel **1264 ms → COO-fixed 173 ms
(7.3× faster)**. Enforcing the invariant is a strict win (stops scheduling ~10⁴×
MACs over zeros). At S=200 the position-sparse stage matters more (the O(S)
attention over-compute grows with S) — STAGE-3 overall MAC/tok drops from 0.027×
(S=40) to 0.007× (S=200) nnz.

## System 2 — the clever min-flop VM (`examples/clever_vm_fullisa.py`)

The clever VM is a symbolic assembled machine (candidate-producer + one-hot
dispatch), not a dense-GEMM torch model, so the dense-over-sparse violation does not
occur. Its census reports the stored nonzero count in two modes; the audit
(`_clever_vm_flop_invariant.py`) measures scheduled param-touches/step vs stored nnz
per op-class:

| op-class | depth | cell nnz | LOOPED touches/step | LOOPED ratio | UNROLLED stored=touches | UNROLLED ratio |
|----------|-------|----------|---------------------|--------------|-------------------------|----------------|
| ADD/SUB/CMP (arith) | 11 | 51 | 561 | **11×** | 561 | 1.0× |
| DIV/MOD (long division) | 10 | 51 | 510 | **10×** | 510 | 1.0× |
| MUL (limb product) | 20 | 51 | 1020 | **20×** | 1020 | 1.0× |
| OR/AND/XOR (bit-serial) | 32 | 8 | 256 | **32×** | 256 | 1.0× |
| LI/LC/SI/SC (memory CAM) | 1 | 10 | 10 | 1.0× | 10 | 1.0× |

- **LOOPED form** (473 total nnz): small storage, but re-uses each cell over its
  digit/bit depth → scheduled param-touches/step = nnz·depth > nnz — the
  **loop-reuse** violation on 4/5 op-classes.
- **UNROLLED form** (2559 total nnz, the fix): every digit place / bit-round is a
  DISTINCT stored layer, so each stored param is touched exactly once/step → the
  invariant HOLDS (ratio 1.0), byte-exact to the looped form (same cell arithmetic
  per place; `verify_fullisa` register/memory L-inf=0, bit-serial OR/AND/XOR exact
  vs torch). The choice is a storage↔per-step-touches trade the file already
  reports; UNROLLED is the non-looping form that satisfies the invariant.

## Verdict

- System 1: after `dead-block-fusion + COO FFN + COO attention projections` the
  **weight-gather invariant (scheduled MAC/token ≤ nnz) HOLDS for every block**
  (overall exactly 1.000× at STAGE 2; 0.007–0.027× with Sq=1 position-sparse). The
  3 residual `total MAC/tok > nnz` blocks are the live-attention blocks' irreducible
  O(S) score/context (activation×activation, no weight re-use). Byte-exact at the
  decode level; 7.3× faster per step.
- System 2: the UNROLLED clever VM satisfies the invariant (each param touched
  once/step, ratio 1.0); the LOOPED form is the documented small-storage loop-reuse
  trade, byte-exact to UNROLLED.

All measurement-only unless the installs are applied; golden `e50521f3` /
`174ece66` untouched (no weight-authoring path touched; `c4_min/` + `examples/` +
`docs/` only).
