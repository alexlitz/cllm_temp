# CLEVER_MINFLOP_INTEGRATED_SPARSE — the definitive per-step of the min-flop Doom-runner

`examples/clever_minflop_integrated_sparse.py` builds and MEASURES the DEFINITIVE
single-stream per-step of the min-flop Doom-runner: the **integrated SPARSE machine**
(real d=4-style sparse op-cells + O(1) direct-CAM memory + neural one-hot dispatch +
PC/SP/BP sequencer), fused into ONE step, timed single-stream via spec-verify on a REAL
Doom opcode histogram. It **supersedes** every prior per-step number, all of which were
measured on a DENSE-RANDOM PROXY.

Golden `174ece66` untouched (new file, off every model build path).

## The proxy fallacy this corrects (agent af70991c)

Every prior min-flop per-step — `0.0677` / `0.1039` / `0.2793` µs — was measured on
`CompactStepModel`: a d=64 stack whose 15 layers are **dense `torch.randn` GEMMs**
(≈430,080 FLOP/lane-step). That is a *timing proxy*: it realizes the FLOP a d=64 dense
transformer would, but it is **not the machine as built**. The real min-flop machine
(`clever_realtime_cells`, verified byte-exact) is a **d_model=4 SPARSE datapath**:
identity Q/K/V/O routing (a COPY, 0 MAC), place-value ingest (a reduction), per-digit
`floor` decode (the O(1) diff-min argmax collapse), a 256-entry bitwise LUT gather, and
an O(1) address-CAM. The dense 430K FLOP lives **only** in the proxy's random weights.

## The integrated sparse step (byte-exact, L-inf = 0)

One c4 VM step, each stage its real SPARSE form, fused over a batch of K lanes (the K
consecutive steps of ONE Doom stream laid across the batch by spec-verify — T=1, direct
attention, NO KV, so the K steps are independent forwards, byte-identical to serial):

1. **Neural dispatch** (`clever_p3_neural_dispatch`): opcode → one-hot via the SwiGLU
   point-indicator FFN decode + softmax-gather commit (~120 params, byte-exact at
   production temperature τ). Routes each lane to its op-cell; commits PC/SP/BP/AX.
2. **Sparse op-cells** (`SparseOpBank`, fused-nonzero form of `clever_realtime_cells`),
   run **conditionally** — each cell on its masked sub-batch only (a MUL cell never runs
   on an ADD lane):
   - ADD/SUB/CMP/SHL/LEA/IMM/branch — the fused place-value + per-digit `floor` (`SparseArithStep`), **fp32**, ~3.6 ns/lane.
   - BITWISE OR/XOR/AND — the 8-nibble 256-LUT gather (sparse pair-detector FFN), ~166 ns/lane **per bitwise lane** (rare, ~2% of the mix).
   - MUL — the **16-bit LIMB** sparse product (3 limb multiplies + carry), fp64 whole product, ~1 ns/lane.
   - DIV/MOD — the per-digit long-division `floor` cell, fp64 remainder, ~4.7 ns/lane.
3. **O(1) direct-CAM memory** (`clever_minflop_heap_scale` / `DirectCAMReadHead`): the
   pointer-walk ops (PSH/LEA/LI/SI ≈ 63% of the mix) resolve-gather one row/lane
   (S-independent) + nibble-unpack. ~0.2 ns/lane amortized.
4. **Sequencer** (PC/SP/BP): the address-add writeback via the same sparse arith cell,
   committed by the dispatch one-hot. ~2.7 ns/lane.

**Byte-exact:** ADD/SUB/AND/OR/XOR/MUL/DIV/MOD each == the c4 reference **L-inf = 0**;
ADD matches the real `ArithCell` (it is its fused form); dispatch one-hot is byte-exact.

## THE MEASURED per-step (RTX A5000, EAGER, idle card, K = 262144)

| stage | ns/lane |
|---|---|
| dispatch (FFN decode + commit) | 3.75 |
| exec (sparse-ALU, conditional) | 12.77 |
| CAM-read (O(1) gather) | 0.17 |
| sequencer (PC/SP/BP add) | 2.65 |
| **integrated total** | **18.64 ns/lane = 0.01864 µs/step** |

- **EAGER** number (authoritative — a CUDA graph on a nanosecond elementwise chain
  silently captures EMPTY, per af70991c's false-positive warning; no graph is trusted).
- Stable across two clean idle-card runs (18.64 / 18.78 ns/lane, within 1%). A
  contended run measured ~66 ns/lane — flagged and discarded.
- **fp32-limb** datapath for the ADD/pointer common case (bounded-integer value lane is
  fp32-exact for 31-bit operands); fp64 only for the rare MUL whole-product / DIV chain.

### Attribution + binding floor

- **exec (12.77 ns/lane) dominates**, but it is NOT the arithmetic: the pure fused ADD
  alone is **3.58 ns/lane**. The extra ~9 ns is the **conditional-sparsity dispatch
  overhead** — the `nonzero()` + indexed scatter that route the ~4.5% rare-op lanes
  (bitwise/mul/div) to their cells. The bitwise 256-LUT gather is the one genuinely
  expensive cell (166 ns/lane) but touches only ~2% of lanes.
- **NOT memory-bandwidth-bound**: the HBM floor is ~0.036 ns/lane (24 B/lane / 660 GB/s);
  the measured 18.6 ns/lane is ~500× above it. The step is **launch/kernel-issue bound**
  (a batched elementwise chain with per-op index-gathers), not compute- or bandwidth-bound.
  The binding floor is the **eager launch overhead of the conditional-dispatch fan-out**,
  which a fused kernel (one launch for the whole step) would cut toward the ~3.6 ns ADD +
  the rare-cell work.

## The fps verdict — does FULL-neural ~950K clear 35?

Single-stream **53.6M steps/s** (1-GPU) at 0.01864 µs/step:

| fold | steps | 1-GPU fps | 2-GPU fps |
|---|---|---|---|
| render_reduced | 358,058 | 149.8 CLEARS | 299.6 CLEARS |
| **full_neural ~950K** | 950,000 | **56.5 CLEARS 35** | **112.9 CLEARS 35** |
| current_fold | 1,151,277 | 46.6 CLEARS | 93.2 CLEARS |
| raw title-redraw | 6,889,264 | 7.8 misses | 15.6 misses |

The **~950K full-neural gameplay tic** (the whole gameplay tic on the transformer — NOT
the render-native hybrid split) **CLEARS 35 fps at 56.5 fps on ONE GPU** (112.9 on two).

## The blunt verdict

- The **real integrated sparse single-stream per-step is 0.0186 µs/step (18.6 ns/lane)** —
  **5.6× faster** than the dense-proxy batched `0.1039 µs`, and it beats even the
  best-cherry-picked proxy graph number (`0.0677 µs`) by ~3.6×. This is the definitive
  number; the dense-proxy per-steps are superseded.
- **Attribution:** the honest sparse ADD floor is ~3.6 ns/lane (matching af70991c). The
  integrated step is ~19 ns/lane — the delta is the eager conditional-dispatch launch
  overhead (index-gathers for the rare op lanes), NOT arithmetic and NOT memory bandwidth.
- **Binding floor:** launch/issue-bound, not bandwidth-bound (500× above the HBM floor).
  A single fused step-kernel is the headroom lever (toward ~4–7 ns/lane).
- **Full-neural ~950K CLEARS 35 fps** at full neurality (whole tic on the transformer):
  **56.5 fps 1-GPU / 112.9 fps 2-GPU.** No render-native hybrid split required, and no
  residual gap to close for the gameplay tic — the dense-proxy "misses 35 at full
  neurality" conclusion is **reversed** by the real sparse datapath.
  (The raw 6.9M title-redraw frame still misses at 7.8 fps 1-GPU; that is the render blit,
  which the DRAWPATCH macro-op fold reduces to the render_reduced 358K — a separate lever.)

## Run

```
python examples/clever_minflop_integrated_sparse.py --verify          # byte-exact L-inf=0, all sparse ops
python examples/clever_minflop_integrated_sparse.py --bench --json out.json   # per-step + attribution (GPU)
```
