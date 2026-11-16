# Fourth sparsity axis — token-POSITION work heterogeneity (measured, byte-exact)

Branch `selfemu-posework-p4a`.  Lean CFM build (`C4_PF_CFM=1`,
`build_compact_sparse_streaming`, recurrent-divmod): 264 blocks, `dim=1440`,
RSS 1.77 GB.  A5000, GPU.  Golden `e50521f3` / `069cc32f` untouched (only new
`c4_min/_agent_posework_*.py` + this doc; NO build-path edits).

## The axis

Prior sparsity attacked COMPUTE: op-gating (which blocks), dim-sparsity (which
edges), position-sparsity `Sq=1` (compute the DECODE row only).  The remaining
FLOOR that none of those touched is the **block-0 ingest / attention-framing** work
that runs across ALL ~30-46 register-frame positions per VM step.  `pos_sparse`'s
own honesty note names it:

> "pos-sparse STILL runs K/V over ALL S positions (the query attends every key),
>  so the attention K/V projection is NOT reduced."

The 4th axis is per-position WORK heterogeneity: most of those positions are pure
READ/WRITE (holding a register nibble), only ONE does heavy compute (the decode /
query row).  Make the read/write positions a cheap position-wise gather; keep the
heavy block compute at the one compute position.

## 1. Per-position work profile (measured)

A real grown VM-step stream is `[BOS] + [code KV frames] + [register frames, 30
tokens each] + [query]`.  The register frame is `FRAME_LEN=30` (20 role-byte slots
+ mem marker + padding).  Classification of a real stream:

| steps grown | S     | BOS | code | regbyte | memmarker | query | read/write : compute |
|-------------|-------|-----|------|---------|-----------|-------|----------------------|
| 8           | 276   | 1   | 5    | 232     | 8         | 1     | **275 : 1**          |
| 20          | 636   | 1   | 5    | 580     | 20        | 1     | **635 : 1**          |
| 40          | 1236  | 1   | 5    | 1160    | 40        | 1     | **1235 : 1**         |

Every op is the same shape: exactly ONE compute position (the decode/query row);
everything else is register-holding read/write content that grows with the run.

## 2. The read/write positions are GENUINELY cheap-copyable (the key fact)

In the query-row-only forward every block writes ONLY the query row, so every
non-query position carries the ORIGINAL embedded+overlaid input UNCHANGED through
the whole block stack — the read/write rows' residual is FROZEN.  Those frozen rows
carry only ingest content (a ROLE one-hot + a few register nibbles + `ONE` + the
compensator), so they are ULTRA-sparse:

| metric (D=1440)                              | value              |
|----------------------------------------------|--------------------|
| frozen read/write rows: mean nnz / row       | **2.7  (0.2% of D)** |
| union of nonzero cols across ALL frozen rows | **46 / 1440  (3.2%)** |
| query (compute) row nnz                      | 21 / 1440  (1.5%)  |

So a block's K/V at a frozen position `K_p = W_k·x0[p]` is a COLUMN-GATHER over 46
input columns, not a full `[S,D]×[D,D]` GEMM — **31.3× fewer input columns**.  The
read/write positions are NOT genuine compute; the register CAM's attention *score*
is O(S) but nnz-free, and the *K/V projection* (the weight-MAC dominant term, the
actual floor) is a cheap gather.

## 3. Byte-exact (L-inf = 0) — verified three ways

- **Isolated floor**: `K/V(gather)` vs `K/V(dense over all S)` per block =
  **L-inf 0.000e+00** (a strict column subset of the SAME nonzero terms).
- **Query-row state**: query-row-only + frozen-gather vs the same with full K/V =
  L-inf 0.
- **End-to-end through the real driver** (`_agent_posework_e2e`): the posework-
  gather driver vs the FULL-264 dense-over-all-positions reference driver, per-step
  AX trace, over a battery — **5/5 IDENTICAL**:

  | program   | steps | AX trace  |
  |-----------|-------|-----------|
  | imm_add   | 5     | IDENTICAL |
  | imm_sub   | 5     | IDENTICAL |
  | countdown | 27    | IDENTICAL |
  | mul       | 5     | IDENTICAL |
  | cmp_lt    | 5     | IDENTICAL |

  The decoded PC/AX/SP MATCH the full-264 dense at every S (the small ~2e-4 L-inf is
  the fp32 query-row / fp64-FFN residue the existing `pos_sparse` already carries;
  it is below the nibble decode margin and the decode is byte-identical).

## 4. FLOOR reduction (measured) + FLOP < nnz

### Isolated K/V framing floor (`_agent_posework_floor`)

| S     | dense floor (14 blk) | gather floor | speedup | FLOP/token dense | FLOP/token gather |
|-------|----------------------|--------------|---------|------------------|-------------------|
| 276   | 3127 µs              | 1939 µs      | 1.61×   | 4,147,200        | 147,026 (28.2×)   |
| 1236  | 12232 µs             | 2438 µs      | **5.02×** | 4,147,200      | 135,728 (30.6×)   |

The dense K/V floor grows linearly in S (223 µs/block @276 → 874 µs/block @1236);
the gather floor is ~flat (the frozen rows cost only their 46 nonzero columns), so
the win GROWS with the run — exactly the non-shrinking framing floor the axis
targets.  **FLOP/token: dense 4.15M vs gather 0.14M (30.6× fewer)** — and the
gather FLOP (0.14M/token) is well under the dense-weight nnz-MAC budget.

### Whole-step latency, full 264-block set (`_agent_posework_profile`)

| S     | full-264 dense-all-pos | query-row-only | posework GATHER (4th axis) |
|-------|------------------------|----------------|----------------------------|
| 276   | 220 ms                 | 136 ms (1.62×) | 145 ms (1.52×)             |
| 636   | 598 ms                 | 164 ms (3.66×) | **145 ms (4.12×)**         |

`Sq=1` (query-row-only) already gives 1.6–3.7×; the 4th-axis frozen-gather adds on
top and, crucially, keeps the whole-step latency ~FLAT as S grows (145 ms at both
S=276 and S=636) while the dense floor blows up (220→598 ms).  That flatness IS the
framing-floor drop: the read/write positions stop scaling the step.

## Honest verdict

The read/write positions are **genuinely cheap-copyable, not full-block compute**:
their K/V is a 46-column gather (mean 2.7 nnz/row), byte-exact (L-inf 0) to the full
projection, and the whole thing is byte-exact end-to-end through the driver (5/5
programs, identical AX traces).  The register-CAM *score* term stays O(S) but is
nnz-free/cheap; the *projection* — the actual framing floor `pos_sparse` left
un-reduced — drops 5× (30.6× FLOP) and flattens vs S.  The axis is real and
orthogonal to op-gating / dim-sparsity / `Sq=1` (it composes on top).

Caveat: the whole-step ms figures are the dense-materialized full-264 forward on the
lean demo substrate (`dim=1440`), used for an apples-to-apples ISOLATION of the
position-work axis; the deployed doom path additionally has block-skip + CUDA-graph
megablocks, on top of which this gather composes.  A production wiring would fold the
46-col gather into the block-0 ingest CAM's K/V kernel.

## Files
- `c4_min/_agent_posework_profile.py` — per-position profile + input-sparsity + the
  frozen-gather runner (`run_posework_gated`) + whole-step timing vs full-264 dense.
- `c4_min/_agent_posework_floor.py` — the isolated K/V framing floor (dense vs
  gather), FLOP/token accounting, byte-exact gate.
- `c4_min/_agent_posework_e2e.py` — end-to-end AX-trace byte-exact vs full-264 dense
  through the real pure-forward driver, program battery.
