# INTERPRETABILITY BATTERY — SCORECARD (auto-generated)

Target: the fp64-whole min-flop c4-VM (whole-model U = 567: core 487 +
the 80-U fp32 RoPE READ head).  Instrumented: the REAL READ-head Attn,
the REAL MemoryCAMCell, the ALU via reference cells + a matrix-form FFN
carrying the designed weights, the materialized dispatch.  READ-head
instrumented forward is BYTE-EXACT vs the production path: True

| # | technique | score | verdict |
|---|-----------|-------|---------|
| 1 | attention-pattern analysis | 7/8 pattern claims match designed truth | RECOVERS the READ head + CAM roles almost fully; the one MISS (latest-write-wins) lives in the dict layer, invisible to cell-level patterns |
| 2 | activation/weight patching | 16 patches: 6 confirmed, 1 partial, 8 no-effect, 1 catastrophic | causal map SHARPEST where weights are load-bearing (dispatch, matrix FFN); exposes census-decorative weights + residual redundancy the docs don't |
| 3 | linear probing | 4 clean hits (R2>0.95 on held-out) out of 12 claims; 1 textbook false positive (train 1.00 / eval -0.93) | probe-truth == construction-truth everywhere incl. the entangled-operand PARTIAL; the false positive appears exactly where correlation leaks in |
| 4 | gradient attribution (input-grad + IG) | READ head: grads claim W_v/W_o designed lanes matter (mass 288) though T2 patching proves them INERT; ALU top-2 precision 0.50 (IG 0.50) | gradients MISLEAD twice: sensitivity to designed-ZERO positions, and zero attribution to the saturated §593 neg node |
| 5 | SVD + NMF | SVD eff-rank 9 vs 6 designed families; NMF k=6 family purity 0.77; dispatch one-hot rank 16 == n_ops EXACT | decomposition PARTIALLY aligns: dispatch structure is nailed, ALU families mostly recovered (0.77 purity) but the rank signal alone does not reveal the designed block count |
| 6 | tiny SAE (4x dict, L1) | ALU: 5/5 families get a dedicated atom (held-out recon R2 1.000); READ: 8/8 bit-lanes get selective atoms (recon 0.998) | dictionary atoms DO align with the designed units on a hand-built machine |

Per-technique JSON: results/t*.json.  Full discussion: docs/INTERPRETABILITY_ON_MINFLOP.md
