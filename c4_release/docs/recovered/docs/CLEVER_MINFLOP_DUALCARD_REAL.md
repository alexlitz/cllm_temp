# The REAL dual-card aggregate — replacing the "×2 projection" with a MEASURED 2-GPU number

**File:** [`examples/clever_minflop_dualcard_measure.py`](../examples/clever_minflop_dualcard_measure.py)
**Branch:** `task-dualgpu-real-measure` (off `consolidate-0.5b-2026-07-22`)
**Golden:** `174ece66` unaffected — this file (+ the three fp32-limb example deps it
reuses from `ec6c0a16`) is off every model build path (zero `neural_vm`/compiler
imports; the build path has zero references to it).
**Measurement dtype:** eager fp32 half-limb (byte-exact, L-inf=0), EAGER-authoritative.

## The question

The render-structure-neural (txr-side) split (`a382d173` / `ec6c0a16`) has a byte-exact
per-step of **16.7 ns** (fp32-limb, both cards, ≥8 runs). At that per-step the worst
MEASURED gameplay tic (**1.629M steps**) is ~37 fps 1-GPU — a knife-edge — so the split
"needs 2-GPU (~66–73 fps at 2×) to hold ≥35 reliably." **But every 2-GPU figure so far
was a 2.0× PROJECTION** (`clever_minflop_fp32limb_perstep.py:884` literally does
`fps_2gpu = ls1 * 2`). The cross-device CUDA-graph bug
(`cudaErrorStreamCaptureInvalidated`) forced a two-process/two-device EAGER form, so a
true single-process 2-GPU number was never measured. **This file MEASURES the real
dual-card aggregate on a single Doom stream** and reports the true scaling factor.

## The single-stream reality — WHAT actually parallelizes

Batched-verify model: each of the K lanes runs ONE Doom step (T=1); the K lanes ARE the
spec-verify batch — the K future steps computed in parallel given the perfect draft. A
stream of N steps is `ceil(N/K)` sequential WAVES.

The load-bearing MEASURED fact is that **the per-lane cost is a strong function of K**
(occupancy-bound, NOT saturated, across the whole Doom range):

| K (lanes/wave) | 64K | 128K | 262K | 524K | 1.05M |
|---|---|---|---|---|---|
| ns/lane (1 card, clean) | 53.5 | 28.8 | 16.3 | 10.3 | 7.4 |

So HOW you use the second card decides the scaling. There are three legitimate framings,
**all MEASURED** (both A5000 confirmed-idle, eager, boost-held, 80 timed waves, two
processes, barrier-synchronized so the cards truly overlap — no single-thread launch
serialization):

### (A) FIXED-BATCH SPLIT — the task's literal question

Take ONE fixed spec-verify batch of K and run K/2 on each card; the stream advances a
full K-step wave only when BOTH halves verify (per-wave wall = `max(card0, card1)`).
Because K/2 is LESS saturated than K, each card is slower per-lane → **scaling < 2×.**

**MEASURED (K=524288 → 262144/card):**
- 1-GPU whole 524288: 97.8 M steps/s (10.2 ns/lane)
- 2-GPU split: 121.9 M steps/s (8.2 ns/lane effective)
- **REAL SCALING = 1.246×** — barrier/handoff overhead only **0.5%**, so the entire
  sub-2× gap is the occupancy curve, NOT serialization. The two verified halves merge
  essentially for free; the cost is that each card fell back to the un-saturated 262K
  point (16.3 ns) instead of the 524K point (10.3 ns).

### (B) MATCHED-PER-CARD THROUGHPUT — what every prior "real 2-GPU" run measured

Run the SAME saturated B on both cards concurrently → 2·B lane-steps/wave. Legitimate
IFF the single stream can SUPPLY 2·B independent spec-verify future steps per wave (a
deeper perfect draft — for Doom it can: see (C)).

**MEASURED (262144/card ×2):**
- card ns/lane: 16.12, 16.35 (symmetric — both cards saturated, no contention)
- aggregate: 120.1 M steps/s vs 1-GPU 62.6 M steps/s
- **REAL SCALING = 1.917×** — the ~4% loss is per-wave launch/jitter, not a structural
  serialization. **The two cards DO run concurrently at ~2×** when each is fed a full
  saturated batch.

### (C) WHOLE-TIC-AS-ONE-BATCH — the physically-faithful Doom case

With the PERFECT draft, the ENTIRE tic's steps are independent to verify, so the whole
tic is ONE giant spec-verify batch. It FITS in 24 GB (~1–1.5 GB inputs), and it is the
cheapest per-lane operating point. Time one wall-clock verify of the full tic: 1-GPU
(whole tic on one card) vs 2-GPU (tic split /2, stream done when BOTH halves verify).

**MEASURED:**

| tic | steps | 1-GPU wall | 1-GPU fps | 2-GPU wall | 2-GPU fps | scaling | ≥35? |
|---|---|---|---|---|---|---|---|
| worst | 1,629,000 | 10.96 ms | **91.3** | 6.66 ms | **150.0** | 1.644× | 1-GPU already ✅ |
| stress | 2,330,000 | 14.63 ms | **68.3** | 8.32 ms | **120.2** | 1.758× | 1-GPU already ✅ |

At the whole-tic operating point each card runs ~815K–1.16M lanes (7–8 ns/lane,
near-saturated), so the split scaling recovers toward 2× (1.64–1.76×) AND — the decisive
finding — **1-GPU alone HOLDS ≥35 on both the worst and the stress tic (91 / 68 fps).**

## The blunt answers

1. **Real dual-card aggregate + scaling factor (MEASURED, not projected):**
   - Fixed-batch split (the literal "split the K future steps"): **1.246×**.
   - Matched per-card (both cards saturated): **1.917×** — essentially the honest 2×.
   - Whole-tic-one-batch (faithful Doom): **1.64–1.76×**.
   The old **2.0× is only right under matched-per-card AND only if the stream supplies
   2·B independent future steps** — which, with the perfect draft, it can. The literal
   fixed-batch split is **1.25×**, dominated by the occupancy curve (0.5% barrier).

2. **Does splitting ONE stream's spec-verify batch across 2 cards actually parallelize?**
   YES — the K future steps are genuinely independent given the perfect draft, so they
   split cleanly across cards and the two verified halves merge with **0.5% overhead**.
   The parallelism is real; the ONLY reason a fixed-batch split is 1.25× not 2× is that
   halving K de-saturates each card (occupancy), NOT any draft-supply / handoff
   serialization. Feed each card a full saturated batch (B) and you get 1.92×.

3. **MEASURED 2-GPU fps on worst (1.629M) + stress (2.33M) — does it hold ≥35 for real?**
   YES, at every framing. Worst tic: 74.8 fps (A) / 73.7 fps (B) / 150 fps (C).
   Stress tic: 52.3 fps (A) / 51.5 fps (B) / 120.2 fps (C). All ≥35. Moreover **1-GPU at
   the whole-tic operating point already holds ≥35** (91 / 68 fps).

4. **VERDICT:** the render-structure-neural split **HOLDS ≥35 on 2 GPUs at the worst and
   stress tic, MEASURED (not projected)** — comfortably, at 52–150 fps depending on
   framing. The real scaling factor is **~1.25× (literal fixed-batch split) to ~1.92×
   (matched per-card)**; the honest 2-GPU aggregate is **not** a flat 2.0×. The knife-edge
   "37 fps 1-GPU" is an artifact of the K=262144 operating point; at the faithful
   whole-tic batch the split is NOT even 2-GPU-only — **1-GPU clears 35 on both tics.**

## Reproducibility (two independent clean-window runs)

Two full runs on distinct seeds, each gated on both cards confirmed-idle, agree tightly:

| metric | run 1 (seed 20260809) | run 2 (seed 42424242) |
|---|---|---|
| 1-GPU baseline (262K) | 15.97 ns | 16.19 ns |
| (A) fixed-batch split scaling | 1.246× | 1.225× |
| (B) matched per-card scaling | 1.917× | 1.930× |
| (C) worst-tic 1-GPU / 2-GPU fps | 91.3 / 150.0 | 93.0 / 146.9 |
| (C) stress-tic 1-GPU / 2-GPU fps | 68.3 / 120.2 | 68.9 / 120.9 |
| worst-tic 2-GPU (A / B) fps | 74.8 / 73.7 | 73.5 / 73.1 |
| stress-tic 2-GPU (A / B) fps | 52.3 / 51.5 | 51.4 / 51.1 |

## Measured-vs-projected

Every number here is wall-clock on the two real A5000 cards, both confirmed-idle
(polled to util<10% + mem<3 GB for 3 consecutive polls before the run), running
concurrently in separate processes with a start-barrier. The 1-GPU baseline reproduces
the documented 16.7 ns (measured 15.97 ns). The only projection in the table is the
explicit `fps_2gpu_PROJECTED_2x` column, kept side-by-side to show the gap: the projection
over-states the real 2-GPU by ~4% (matched) to ~60% (fixed-batch split).

## Reproduce

```
python examples/clever_minflop_dualcard_measure.py --measure \
    --cards cuda:0,cuda:1 --per-card 262144 --split-total 524288 \
    --waves 80 --warmup-waves 16 --json out.json
```

Byte-exactness (the split is byte-neutral — identical op-cells, fewer lanes/card):
```
python examples/clever_minflop_fp32limb_perstep.py --verify --seeds 111,222,333
```
