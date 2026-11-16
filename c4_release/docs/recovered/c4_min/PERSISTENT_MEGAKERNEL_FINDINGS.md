# Persistent residual-on-chip megakernel — MEASURED (byte-exact, does NOT break the HBM wall)

Task: write a TRULY-FUSED persistent megakernel that keeps the `[K,D]` residual ON-CHIP
across all 31 dependency waves of the doom-active dead-FFN chain, to break the
42.6%-HBM residual-re-read wall (baseline 0.188 us/step @ 42.6% HBM = 32x the FLOP floor).
100% in the transformer, on-device, byte-exact, no fold, no host shortcut.
RTX A5000 (24 GB, ~768 GB/s HBM, ~100 KB shared/SM). Golden `174ece66` untouched.

Deliverable: `c4_min/persistent_megakernel.py` (`PersistentMegaChain`, `_persistent_chain_kernel`),
a NEW file off every build path. Verify/measure harness: `c4_min/_agent_persistent_verify.py`.

## BOTTOM LINE

**The residual-on-chip persistent megakernel is BYTE-EXACT (L-inf = EXACTLY 0) and DOES
eliminate the HBM residual traffic (%HBM drops from 42% to ~0 — it is no longer HBM-bound).
But it is ~250x SLOWER than the baseline (~47 us/step vs 0.188 us), so keeping the residual
on-chip across the 31 waves does NOT break the wall in Triton.** The bottleneck moves from HBM
bandwidth to a FAR more expensive on-chip gather-addressing compute. Full-render 100%-transformer
realtime @ 2-GPU is NOT reached by this lever (and it makes the per-step much worse, not better).

## WHAT WAS BUILT (byte-exact, works)

The doom-active dead-FFN chain = **50 blocks / 31 dependency waves (max-parallelism 4)**,
D=1656 (residual 6.6 KB/row fp32), ~30k total nonzeros. `PersistentMegaChain` runs the WHOLE
chain in ONE Triton kernel:

- Each program owns a TILE of `BLOCK_K` query-rows and holds the whole `[BLOCK_D=2048, BLOCK_K]`
  residual tile RESIDENT in SRAM.
- LOADS the residual from HBM **once**, runs all 50 blocks on-chip (numeric block order is a
  valid topological order), WRITES it back **once**.
- Per block, per active W_down output row, it RECOMPUTES the hidden values that row reads
  (fused-hidden, no `[Dff,K]` scratch) by gathering the up/gate inputs from the RESIDENT
  residual with `tl.gather` (an intra-tensor SRAM gather), silu-gates, MACs the W_down delta,
  and scatter-adds it into the same resident residual (block delta accumulated then applied
  after the block, so every recompute reads the pre-block residual — the snapshot semantics of
  the reference `_fused_hidden_delta_snap_kernel`).

**Byte-exact: L-inf = 0.000e+00 (EXACTLY zero, not just the nibble margin 0.5)** vs the
2-kernel `fused_megablock.MegaBlockChain`, on random AND structured doom input (large framing
register values up to 2.8e10 + nibble one-hots), at BLOCK_K ∈ {1,2,4,8,16}. The CSR walks are
runtime-bounded `for p in range(start,end)` loops in the identical col-sorted (ascending)
accumulation order as the reference kernels, so the fp32 result is bit-identical.

## THE MEASURED WALL (why it does not help)

| K | BLOCK_K | baseline us/st (%HBM) | persistent us/st (%HBM) | x baseline | x FLOP floor |
|---|---------|-----------------------|-------------------------|------------|--------------|
| 16384 | 1 | 0.209 (38%) | 153.8 (~0%) | 0.001x | 21815x |
| 16384 | 2 | 0.209 (38%) | 80.4  (~0%) | 0.003x | 11402x |
| 16384 | 4 | 0.191 (42%) | 41.7  (~0%) | 0.005x | 5915x |
| 8192  | 4 | 0.218 (37%) | 42.1  (~0%) | 0.005x | 5971x |

The persistent kernel is **~220x SLOWER** (best ~41.7 us/step at K=16384, BLOCK_K=4).
%HBM ~0 confirms the HBM residual traffic WAS eliminated — but the kernel is now
**on-chip-gather-bound**.

### Root cause — `tl.gather` from a resident tile is O(BLOCK_D) per element

Triton's `tl.gather(Y, col)` over a resident `[BLOCK_D, BLOCK_K]` tile does NOT lower to a cheap
indexed SRAM load; it lowers to a **shared-memory scan/shuffle across the WHOLE tile**, so each
gather costs O(BLOCK_D). Measured (256 programs, per gather, per program):

| BLOCK_D | BLOCK_K=8 | BLOCK_K=32 |
|---------|-----------|------------|
| 256  | 327 ns  | 1458 ns |
| 512  | 599 ns  | 2999 ns |
| 1024 | 1938 ns | 11549 ns |

Cost scales ~linearly with BLOCK_D and with BLOCK_K. D=1656 needs BLOCK_D=2048. With ~30k
nonzeros in the chain (× the fused-hidden recompute blowup), the per-K-tile on-chip gather cost
DWARFS the HBM round-trips it removed. This is a fundamental property of Triton's block-tensor
gather, not a tuning issue — smaller BLOCK_K (1-2) minimizes it but is still ~80-150 us/step.

### The dense-`tl.dot` alternative does not FIT shared memory

The other Triton-expressible on-chip form — replace per-nnz gather with a dense
`tl.dot(Wu[Dff, BLOCK_D], Y[BLOCK_D, BLOCK_K])` per block (tensor-core, weight dense over the
sparse rows) — needs both operands in shared memory: a `[Dff, 2048]` weight + `[2048, BLOCK_K]`
Y is **>2 MB, vs the A5000's ~100 KB/SM shared limit** (OutOfResources at BLOCK_K≥16, Dff≥128).
So the dense on-chip contraction is not feasible either.

## COMPOSED PER-STEP + fps (honest)

Composed = block-0 V4 (0.036) + persistent megablock (best 41.7) + sorted-KV (0.004)
= **41.74 us/step** (vs the baseline composed 0.228 us/step). fps at that per-step:

| config | steps | 2-GPU fps | @35 |
|--------|------:|----------:|-----|
| game-logic | 65,000 | 0.74 | N |
| full-render | 8,930,000 | 0.005 | N |
| full-render reg-ISA (1.57x) | 5,700,000 | 0.008 | N |

The TARGET (reg-ISA 5.7M @ >=35 fps 2-GPU needs per-step <= 10 ns) is NOT reached — the
persistent per-step is ~4174x the 10 ns budget. (The prior BASELINE composed 0.228 us/step is
itself ~23x that budget; even a hypothetical perfect on-chip kernel at the 0.00705-us FLOP floor
is 15.9 fps 2-GPU at 8.93M forwards, so full-render realtime is step-count-bound, NOT per-step-
bound — confirmed again here, consistent with MEGABLOCK_KSCALE_REOPEN_FINDINGS.md.)

## VERDICT

- **Does keeping the residual on-chip across the 31 waves break the HBM wall? NO.** It is
  byte-exact (L-inf=0) and removes the HBM residual traffic (%HBM 42% -> ~0), but Triton's
  on-chip `tl.gather` primitive costs O(BLOCK_D) per nonzero, so the per-step goes from
  HBM-bound 0.188 us to gather-compute-bound ~47 us (~250x WORSE). The dense-`tl.dot`
  on-chip alternative does not fit the 100 KB shared limit.
- **Does that + register-ISA reach 100%-transformer realtime full-render @ 2-GPU? NO.**
- **What is blocking (the honest limitation):** the residual-on-chip design is correct and
  expressible in Triton, but Triton has no cheap resident-SRAM random-access (indexed
  load/store into a live block tensor). `tl.gather` is a whole-tile data-parallel op, not an
  addressed load. Breaking this would need a scatter/gather-into-SMEM primitive Triton does not
  expose (or a CUDA-C persistent kernel with explicit `__shared__` addressing — out of scope
  for a Triton byte-exact drop-in), OR a model-build change to the residual structure so the
  chain is not a deep sparse-random-access dependency (out of scope for a perf lever).
- **The 42.6%-HBM baseline occupancy ceiling stands** as the honest best for this deeply-
  sequential sparse chain (per MEGABLOCK_KSCALE_REOPEN_FINDINGS.md); the residual-on-chip lever
  does not improve it.

Byte-exact L-inf=0 (random+structured). Peak RSS 2.53 GiB (< 4 GiB gate). Golden `174ece66`
untouched (NEW file, off every build path — verified state_dict fingerprint unchanged).
PYTHONHASHSEED=0. Local only.
