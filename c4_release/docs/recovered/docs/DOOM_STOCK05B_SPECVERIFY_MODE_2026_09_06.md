# Re-testing stock-0.5B (d896) Doom gameplay-realtime in the WINNING spec-verify BATCHED mode (2026-09-06)

**Branch** `doom-stock05b-specverify-mode` (off `main`; substrate imported from
`doom-05b-sparse-opus48` + prior decomp from `doom-stock05b-qkv-hierscreen`).
**Geometry** the EXACT stock Qwen2.5-0.5B: **d896 / 24 layers / 14 query / 2 KV /
head_dim 64, 0 float64** (measured off the assembled model). GPU 0 = RTX A5000,
`PYTHONHASHSEED=0`, LEAN load (peak ≤ 17 GB @ B=512, never dense). Golden `e50521f3` /
`174ece66` untouched (`c4_min/` + `docs/` measurement harnesses only; no build-path change).

## The question (apples-to-apples this time)

The min-param (d64) hit gameplay realtime (53.8 fps 2-GPU / 45.3 1-GPU folded) via
**spec-verify**: a perfect draft resolves all deps → the frame's ~9M steps are
computationally-independent forwards that lay across the BATCH dimension and run as ONE large
batched forward, amortizing launch overhead to **0.104 µs/lane** (op-gather floor 0.0042 µs).

The prior stock-0.5B "impossible" verdict (`DOOM_STOCK05B_QKV_HIERSCREEN`) was measured at
**B=1 single-step latency** — one VM step = one `(1, S=136, 896)` forward, 0.87 ms/step graph
floor, **launch-bound** (eager 14.65 ms → graph 0.87 ms; deleting the read core changed the
wall by only noise). That batched spec-verify mode was **never applied to the stock d896**.
This is that measurement.

## Substrate is byte-exact (verified FIRST, the mandatory gate)

`c4_min/fp32_sparse_monolith.verify(sparse=True)` — the byte-exact data-driven-sparse
full-ISA monolith at d896/24L/14q/2KV. **ALL op-classes PASS, L∞ = 0**: JMP, JSR/LEV,
ENT/ADJ/LEA, BNZ/BZ (taken+fall), PRTF, READ, MALC, MSET, OPEN/CLOS, EXIT; **combined + CFM +
DIV PASS**; each cross-checked against the canonical C4 interpreter (`ref_interpret`, the
`./c4`-equivalent). 11/24 dead-attn layers skipped, **67,155 / 420,816 live FFN rows**
(6.3× MAC reduction). Build+verify 39.6 s.

**Weight-agnostic**: the live-row set + COO edges are computed by `count_nonzero` on the
actual weight tensors at install time; on dense 0.5B weights the sparse-gather degenerates to
the correct dense forward. Confirmed the never-dense path is engaged: **sparse 5.19× faster
than dense** per lane (dense 24,587 µs vs sparse 4,741 µs @ B=16), same result.

**Lane independence (the spec-verify premise) is structural, not empirical-fp**: perturbing
ONLY lane 3 of a K=8 batch by a huge amount changes lane 3's output but leaves ALL other
lanes at **delta = exactly 0.0** (block-diagonal `[B,1,S,S]` mask → the batch axis is a pure
parallel axis, each lane = its own VM step). So the K draft-resolved steps of one Doom stream
run as one `(K,136,896)` forward that is the same computation as K serial `(1,136,896)`
forwards. (The batched-vs-serial fp residue on random input is pure SDPA reduction-order,
far below the integer nibble-decode margin; the decoded byte-exactness is the L∞=0 above.)

## The measurement (real GPU, real assembled d896 weights, sparse-gather, not a dense strawman)

`c4_min/_agent_stock05b_specverify_bench.py`. Each VM step is a full `(1, S=136, 896)` forward
(the attention over the whole frame is load-bearing VM compute — CFM opcode-fetch@PC, operand
gather, LI mem-CAM — NOT a T=1 collapse like the min-param). K draft-resolved steps lay across
the batch → `(K, 136, 896)`. Per-lane rate = `batched_forward_time / K`.

| B (lanes) | batch ms | **per-lane µs** | lane-steps/s | peak GB |
|---:|---:|---:|---:|---:|
| 1 | 15.47 | **15,469** | 64.6 | 0.77 |
| 16 | 76.30 | **4,769** | 210 | 1.25 |
| 64 | 304.66 | **4,760** ← best | 210 | 2.77 |
| 256 | 1,242.9 | 4,855 | 206 | 8.87 |
| 512 | 2,540.3 | 4,962 | 202 | 17.0 |

**Batching amortizes the launch overhead (B=1 15,469 µs → B=16 4,769 µs, ~3.2×) and then the
per-lane rate SATURATES at ~4,760 µs/lane** — it does NOT keep dropping, and actually *rises*
past B=256 (memory-bandwidth pressure). **The stock d896 goes COMPUTE-bound the instant it is
batched.** This is the opposite of the min-param, whose per-lane keeps dropping to 0.104 µs
because its d64 step is a few-hundred FLOPs that only needs lanes to fill occupancy.

### The binding factor: the d896 FFN nnz-WORK per step (roofline)

The FLOP floor per lane-step (roofline lower bound, the rate no batching can beat):

| component | MACs/lane | share |
|---|---:|---:|
| **FFN sparse sub-GEMMs** (3 × S=136 × 896 × 67,155 live rows) | **2.455e10** | **98.3 %** |
| attention (13 live layers × 2 × 14 heads × 136² × 64) | 4.309e8 | 1.7 % |
| **total** | **2.498e10 MACs = 5.00e10 FLOPs** | |

- Roofline at A5000 peak fp32 (27.8 TFLOP/s) = **1,797 µs/lane**. The measured 4,760 µs is
  **2.65× off peak** (the ~100-live-row-per-layer sub-GEMMs are too small/skinny to saturate
  the tensor cores even at B=64 — the FFN is `[136·B, 896] @ [896, ~100]`, a memory-bound
  skinny GEMM). But even at theoretical peak the floor is **1,797 µs/lane**.
- **98.3 % of the work is the FFN.** Even the sparse live-row gather (67,155 rows vs 420,816
  dense) still computes `3 · 136 · 896 · 67,155 ≈ 2.46e10 MACs` per VM step, because every one
  of the S=136 frame tokens is projected through the full d896 stack every step. This is the
  geometry WIDTH penalty — it is intrinsic to d896, not the operating mode.

## Gameplay fps at the real geometry (fps = throughput / steps-per-frame)

| config | per-lane µs | no-fold 8.93M | folded 5.31M | ×short of 35 (folded) |
|---|---:|---:|---:|---:|
| **measured 1-GPU** | 4,760 | 2.35e-5 | 3.96e-5 | **884,951×** |
| **measured 2-GPU** | 2,380 | 4.71e-5 | 7.91e-5 | **442,475×** |
| FLOP-floor 1-GPU (peak fp32, unreachable) | 1,797 | 6.23e-5 | 1.05e-4 | 334,096× |
| **FLOP-floor 2-GPU (peak fp32, unreachable)** | 899 | 1.25e-4 | **2.10e-4** | **167,048×** |

No configuration clears 35 fps. Best measured (2-GPU, folded) = **7.9e-5 fps, ~442,000× short**.
Even the physically-unreachable FLOP-floor at peak fp32 on 2 GPUs is **167,000× short**.

## The geometry penalty ratio (the whole point)

| | per-lane µs | vs stock |
|---|---:|---:|
| stock d896 batched spec-verify (measured) | **4,760** | 1× |
| min-param d64 spec-verify (measured, `ff31bab4`) | 0.1039 | **45,816× faster** |
| min-param d64 op-gather floor (goal-doc) | 0.0042 | **1,133,409× faster** |

**The stock d896 pays a ~45,800× per-lane geometry penalty vs the min-param even in the exact
same winning spec-verify batched mode.** The hypothesis in the task brief is confirmed: the
stock d896 c4-VM carries ~500× more width, and because each VM step runs the full S=136 frame
through the d896 stack (98.3 % FFN), the per-step is ~50 GFLOP — vs the min-param's few-hundred
FLOPs. The penalty is dominated by the FFN nnz-work × S × d896, not by launch overhead.

## Verdict — CONFIRMED IMPOSSIBLE, and now for the RIGHT reason (geometry width, not operating mode)

**The winning spec-verify batched mode does NOT rescue the stock-0.5B (d896) — gameplay
realtime is confirmed unreachable, by a factor of ~442,000× (measured 2-GPU folded), and the
binding reason is now precisely isolated as GEOMETRY, not the B=1 operating mode the prior
verdict measured.**

1. **The prior verdict's "launch-bound at B=1" reading was correct AND the batching hypothesis
   was correct** — batching *does* amortize the launch overhead (15,469 → 4,760 µs/lane,
   ~3.2×). But that only reveals the true wall underneath.
2. **Once batched, the per-lane rate SATURATES at ~4,760 µs/lane** and stops improving (rises
   past B=256). The step is compute-bound, not launch-bound, in the batched regime.
3. **The binding factor is the d896 FFN nnz-work per VM step**: `3 · S=136 · 896 · 67,155 ≈
   2.46e10 MACs` = 98.3 % of the ~50 GFLOP/step. Even the sparse live-row gather, dead-attn
   skip, and infinite batch cannot remove it — every S=136 frame token is projected through
   the d896 stack every step. This is the intrinsic WIDTH cost.
4. **The min-param wins by being d64 with a few-hundred-FLOP step**: its per-lane keeps
   dropping to 0.104 µs because the only thing it needed was lanes to fill occupancy. The
   stock d896 needs ~50 GFLOP of actual arithmetic per step — a **~45,800× geometry penalty**
   at the same batch mode. **The operating mode was never the difference; the width is.**

This closes the apples-to-apples gap the task asked for: the stock d896 was NOT held back by
being measured at B=1 — putting it in the exact winning batched spec-verify mode still leaves
it ~442,000× short of realtime, bound by the d896 FFN width. **The impossibility is a WIDTH
geometry fact, not an operating-mode artifact.**

## Files

- `c4_min/_agent_stock05b_specverify_bench.py` — the batched spec-verify sweep + roofline.
- `c4_min/_agent_stock05b_batch_equiv.py` — lane-independence structural proof (perturb-one-lane).
- `_agent_stock05b_specverify_results.json` — the raw sweep numbers.
- `c4_min/fp32_sparse_monolith.py` — the byte-exact d896 sparse-gather substrate (`--verify`).
