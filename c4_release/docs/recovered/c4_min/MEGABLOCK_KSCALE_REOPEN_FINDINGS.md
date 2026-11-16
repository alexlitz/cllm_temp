# Megablock occupancy lever RE-OPENED (block-0 now tiny) — MEASURED

Task: re-open the megablock occupancy lever now that block-0 is 22.7x smaller
(V4 0.036 us, was 0.815 us).  100% IN THE TRANSFORMER: on-device only, NO native render-fold,
NO host direct-CAM shortcut.  Byte-exact.  RTX A5000 (24 GB, ~768 GB/s HBM, 64 SMs).

Harness: `c4_min/_agent_megablock_kscale_reopen.py` (NEW file, off every build path).
Build: STOCK `build_compact_sparse_streaming` (dim=1656, 264 blocks) + dead-block-fusion +
block-sparse COO FFN — the Fix-B/megablock build where the schedule is byte-exact.  The
DOOM-ACTIVE dead-FFN chain (live-block union minus the DIV/MOD span) = **50 blocks**,
residual re-read **61,624 B/row**.  Golden `174ece66` untouched.  Peak RSS 2.61 GiB.

## THE HEADLINE — bigger K does NOT compound; the occupancy peak is at a SMALLER K

The isolated-chain finding (BLOCK0_DK_FINDINGS.md) said the dead-FFN chain DOUBLES its HBM
efficiency at bigger K (11.5% -> 22.4% @ 65K->131K) and blamed block-0 for eating the gain.
With the tiny block-0, the real whole-chain (50-block, graphed) K-scaling curve is:

| K       | eager us/st (%HBM) | 2k-graphed us/st (%HBM) | fused-hidden us/st (%HBM) | whole-step us/st | x floor | VRAM |
|---------|--------------------|-------------------------|---------------------------|------------------|---------|------|
|    8192 | 0.310 (25.9%)      | 0.209 (38.4%)           | 0.396 (20.2%)             | 0.249            | 35x     | —    |
| **16384** | **0.180 (44.5%)** | **0.188 (42.6%)**       | 0.248 (32.4%)             | **0.228**        | **32x** | 12.5 GB |
|   32768 | 0.180 (44.5%)      | 0.201 (40.0%)           | 0.201 (39.9%)             | 0.240            | 34x     | 13.4 GB |
|   65536 | 0.310 (25.9%)      | 0.329 (24.4%)           | 0.298 (26.9%)             | 0.338            | 48x     | 15.1 GB |
|  131072 | 0.377 (21.3%)      | 0.396 (20.3%)           | 0.355 (22.6%)             | 0.395            | 56x     | 18.6 GB |
|  262144 | OOM                | OOM                     | OOM                       | —                | —       | >23 GB |

(block_k=512; byte-exact 2k-vs-fused L-inf=0 at EVERY K; reproduced on both A5000s.)

**Bigger K makes the whole-chain per-step strictly WORSE and %HBM DROPS** (65K 27% -> 131K
23% -> OOM).  The isolated "K doubles efficiency" does NOT reproduce on the real 50-block
chain — because at doom K the persistent `[D,K]` residual (1656*K*4 B) is FAR bigger than L2
(6 MB): K=8192 residual = 54 MB, K=65536 = 434 MB.  As K grows the residual re-read spills
deeper into HBM and the L2 hit-rate the fusion relies on collapses.  So larger K is L2-BOUND,
not occupancy-starved, on the whole chain.

**The occupancy lever DID re-open — but by going to a SMALLER K (16-32K), not bigger.**
The peak is a genuine ~1.7x over the 65K baseline and ~4x over the isolated 11.5%:
* K=16384, block_k=512: megablock **0.188 us/step @ 42.6% HBM** (2k graphed, byte-exact) /
  **0.180 us @ 44.5%** (eager).  The eager path is faster here because the graph-pool
  allocation adds a fixed overhead a small K can't amortise; in the fully-composed production
  graph (block-0 + megablock + KV in ONE capture) the eager device time is the reachable one.
* Beyond K~32K efficiency FALLS monotonically (L2 spill); below K~8K it also falls
  (per-op launch overhead / SM underfill dominates the tiny sub-batches).

This is choosable for free: both game-logic (65K forwards) and full-render (8.93M) have far
more than 16K steps to batch, so K=16384 is the operating point.  It only fails to help by
"batching several frames into one giant chunk" — that path (bigger K) is now proven WORSE.

## Composed best per-step + distance to FLOP floor

Best byte-exact composed per-step (tiny block-0 V4 0.036 + megablock @ K=16384 0.188 +
sorted-KV 0.004):

* **0.228 us/step (byte-exact graphed) = 32x the 0.00705-us FLOP floor.**
* vs my own un-routed K=65536 baseline (0.338 us/step, 48x): **1.48x whole-step improvement**
  purely from the occupancy sweet-spot K (block-0 already tiny in both).
* The task's stated 0.227-us baseline used the ROUTED (Fix-B, opcode-sorted) megablock
  0.187 us; my 0.188-us megablock is the FULL un-routed 50-block chain per row — so the
  sweet-K un-routed number already MATCHES the routed baseline's megablock, at 0.5x its K.

## Arithmetic-intensity fusion — wave-batch — negligible (honest)

`C4_FFN_WAVE_BATCH` fuses each dependency wave's mutually-independent blocks into ONE
up/gate + ONE down-delta launch (more compute per resident-residual load).  Byte-exact
(L-inf=0).  Result at the sweet-spot K: **1.01x, 42.4% -> 42.8% HBM** — essentially nothing.
Root cause: the 50-block chain decomposes into **31 dependency waves with max-parallelism 4**
— it is deeply sequential (the residual RAW/WAR/WAW chain), so batching 4 blocks at a time
does not meaningfully raise arithmetic intensity above the tile floor.  The `linfold`
(vertical W_down->W_up fold) lever is a FLOP-for-occupancy trade with fill-in and was not
a win in prior measurement either.  **Verdict: no byte-exact AI-fusion lever beats the
~44% HBM tile ceiling on this deeply-sequential chain.**

## Routing (Fix B) does NOT compound with the sweet-spot K

Opcode-routing (sort K rows by opcode, run each op's sub-batch through only its live blocks:
PSH 4/50, LEA 7/50, LI 5/50, ...) at K=16384 is **0.78-0.87x — SLOWER** than the full-50
chain.  Splitting 16K rows into ~20 opcode sub-batches makes each sub-batch too small to fill
the SMs, so the block-skip savings are outweighed by lost K-parallelism.  Routing only helps
at LARGE K (where each sub-batch is still big) — exactly the K the L2 spill makes worse.
Routing and the occupancy sweet-spot K are ANTI-correlated: you get one or the other.

## 100%-transformer fps at the best composed per-step (0.228 us/step)

| config                          | steps      | 1-GPU fps | 2-GPU fps | @35 |
|---------------------------------|-----------:|----------:|----------:|-----|
| game-logic                      |     65,000 |  67.7     | 135.3     | Y/Y |
| full-render                     |  8,930,000 |   0.49    |   0.99    | N/N |
| title (render-folded)           |      4,796 | 917       | 1834      | Y/Y |

Game-logic is comfortably realtime (67.7 fps 1-GPU / 135 fps 2-GPU) and improved from the
65K-baseline's ~45/90 fps (1.5x).  **Full-render (8.93M forwards) is NOT realtime and cannot
be — it is FLOP/step-count-bound on the A5000 regardless of per-step**: even AT the FLOP
floor (0.00705 us/step) 8.93M forwards is 15.9 fps 2-GPU, and the honest per-step is 32x that
floor.  Full-render realtime needs a step-count reduction (render-fold / register-ISA), NOT a
per-step lever.  Reported honestly per the task's constraint.

## Byte-exact confirmation

L-inf=0 (EXACTLY zero, not just nibble-margin) for 2k-vs-fused-hidden, 2k-vs-wave-batch, and
graphed-vs-eager, at EVERY swept K, on BOTH random AND STRUCTURED doom-like input (large
framing register values up to ~2.8e10 + nibble one-hots).  block-0 V4 vs V0 gather L-inf=0.
The nibble-snap decode margin is 0.5; all residues are exactly 0.

## Bottom line

* **Does bigger K compound now that block-0 is tiny?  NO** — bigger K is L2-bound and strictly
  worse (0.338 -> 0.395 us -> OOM as K grows).  The isolated "2x at bigger K" does not
  survive on the real 50-block whole chain.
* **The occupancy lever nonetheless re-opened: the peak moved to a SMALLER K (16-32K)** —
  reachable now ONLY because the tiny block-0 no longer imposes a per-K penalty that a
  smaller K would otherwise pay.  megablock 0.188 us @ 42.6% HBM (byte-exact) / 0.180 @ 44.5%
  (eager), ~1.7x over the 65K baseline, ~4x over the isolated 11.5%.
* **Best composed per-step = 0.228 us/step = 32x floor** (1.48x over the un-routed 65K
  baseline).  Distance to the FLOP floor closed from 48x to 32x.
* Arithmetic-intensity fusion (wave-batch) = 1.01x (deeply-sequential chain, max-parallel 4);
  routing anti-compounds with sweet-K.  ~44% HBM is the honest occupancy ceiling of this
  chain — the remaining ~2.3x to peak BW is the deep residual dependency, not a tile/launch
  lever (would need a model-build change to the residual structure, out of scope for a
  byte-exact perf lever).
* fps: game-logic 67.7/135 fps (1/2-GPU), realtime.  Full-render 0.49/0.99 fps — FLOP/
  step-count-bound, NOT realtime, honestly.

VRAM ceiling on the A5000: the graphed 50-block chain OOMs at K=262144 (>23 GB); K=131072 fits
at 18.6 GB but is already past the efficiency peak.  Peak RSS 2.61 GiB.  Golden 174ece66
untouched (new file, off every build path).
