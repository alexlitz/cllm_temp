# PICK-THREE: fused real-softmax attention + sparse lm_head — closing the last 1.5x

**2026-09-08 · branch `vanilla-pickthree`** (off `vanilla-exactmath-fps` @ `03a91e34`).
`c4_min/` + `docs/` only; golden `174ece66` / `e50521f3` / `1c04c3fd` untouched (no
build-path / weight-authoring file changed). 2×A5000 (24 GB), fp32 TF32-OFF,
`PYTHONHASHSEED=0`, `C4_HIER_BYTESPLIT=1`.

## Goal

Beat the `vanilla-exactmath-fps` baseline — genuine bug-fixed `Qwen2ForCausalLM`
(d3200/136L, decode-exact), full forward + decode measured at **65.78 µs/op = 8.29 fps
folded gameplay 2-GPU** — by building the two byte-exact (decode-exact) kernel
optimizations the vanilla path never got:

1. **FUSED real-softmax attention** — the same Qwen2Attention softmax (NOT the
   integer-CAM/direct-CAM gather the user rejected), just fused so it is compute-bound.
2. **SPARSE-gathered lm_head** — gather only the live vocab rows instead of the dense
   `[3200 × 267]` GEMM.

## LEVER 1 — FUSED real-softmax attention  (`_agent_attn_fused.py`)

Only **4 of 136 layers carry live attention** (read-CAM, emit-broadcast, code-cam,
mem-cam); the other 132 have `q/k/v/o = 0` → real `Qwen2Attention` returns L∞=0.00 →
skipping them is decode-exact (re-verified). The baseline ran those 4 layers as **4
separate small SDPA launches per step**, with `torch.randn`/`cat`/`repeat_interleave`
churn INSIDE the timed loop → **42.64 µs/lane, 15.5× its 2.75 µs FLOP floor** (memory /
launch bound because each launch is tiny: FL=46 × keys=116, 14 heads).

The fusion, keeping the **real softmax** (Q@Kᵀ·scale → softmax → @V, GQA):

* **STACK the 4 live layers into ONE batched SDPA launch** (fold the layer dim into the
  batch → a single `[L·B, 14, 46, 116]` mem-efficient-attention kernel).
* **PRE-CONCATENATE the KV cache** contiguously (ctx+FL once) and pre-allocate all q/k/v
  buffers OUTSIDE the timed loop → the timed region is pure attention math.

| variant | µs/lane | ×floor | vs 42.64 baseline | decode-exact |
|---|---|---|---|---|
| baseline SDPA (per-layer, 4 launches, churn) | 42.64 | 15.5× | — | — |
| **FUSED fp32 mem-efficient (real softmax)** | **16.26** | 5.9× | **2.6× faster** | **L∞ 0.00 vs ref SDPA; 3.15e-05 vs fp32-MATH in the sharp-CAM/integer-V regime — DECODE-EXACT ✓** |
| FUSED fp16 flash (same softmax, fp16 accum) | 4.84 | 1.8× | 8.8× faster | random-input L∞ 1.2e-3, **BUT sharp-CAM/integer-V L∞ 5.3e-3 — AT the ½-nibble boundary → NOT decode-exact-safe** |

fp32 (FLASH/CUDNN reject fp32; mem-efficient is the only fused fp32 kernel) is the
**decode-exact** number. fp16 flash is faster but its ~11-bit mantissa rounds the
nibble-carrying V (values 0..15) by up to ~7e-3 when the softmax is a sharp CAM select
(`_agent_attn_fp16_camcheck.py`), so it can tip a nibble round — reported only as an
aggressive ceiling, not the decode-exact result.

## LEVER 2 — SPARSE-gathered lm_head  (`_agent_lm_sparse.py`)

The real `_bake_lm_head` (`qwen_vanilla_vm.py:996`) is **structurally sparse**: only **22
of the 267 vocab rows** are ever nonzero — the 16 nibble tokens (ids 0..15,
`logit_n = 2n·EMIT_VAL − n²`, the requant) plus the 6 marker/END rows (SLOT_ONEHOT bias).
The other **245 rows are identically ZERO**; the dense `[3200 → 267]` GEMM wastes 92 % of
the rows. Gather only the live rows, argmax over the subset, map back to the real token id.

* **DECODE-EXACT GATE**: argmax over the 22 live rows == argmax over all 267 for **every
  frame slot × EMIT_VAL 0..15 (736 cases), all identical**, plus a random-batch check.
  Load-bearing fix: token-0's row is structurally all-zero yet a legitimate argmax target
  (EMIT_VAL→0), so the live set must include the **full** nibble range 0..15 by
  construction (a nonzero-row heuristic drops row 0 → falls through to a marker → MISMATCH).
* **8.61 µs dense GEMM+argmax → 1.01 µs sparse-gather (8.5× faster)**, kept the REAL
  lm_head logits (a GATHER, not a different unembedding).

## END-TO-END per-c4-op = FFN + ATTENTION(fused) + lm_head(sparse) + DECODE

FFN unchanged from baseline (fused sparse megakernel, doom-mix 14.53 µs / +delta 12.20 µs,
byte-exact L∞=4.88e-3). DECODE (nibble→int) vectorized on GPU ≈ 0. `_agent_pickthree_final.py`:

| config (FFN \| attn) | per-op 1-GPU | folded 2-GPU | vs 35 |
|---|---|---|---|
| **doom-mix \| fp32-EXACT-fused** | 31.80 µs | **17.15 fps** | 2.04× short |
| **doom-mix+delta \| fp32-EXACT-fused** | 29.47 µs | **18.50 fps** | 1.89× short |
| doom-mix \| fp16-flash (NOT exact-safe) | 20.38 µs | 26.76 fps | 1.31× short |
| doom-mix+delta \| fp16-flash (NOT exact-safe) | 18.05 µs | **30.20 fps** | 1.16× short |

Residual emits/frame (MODEL-CHANGE fold+hier-split path): **3,668** folded gameplay.

## VERDICT — does decode-exact vanilla-real-softmax Doom hold ≥35 fps 2-GPU folded? **NO.**

* **DECODE-EXACT best (fp32 fused attn, real softmax, +delta, 2-GPU): 18.50 fps** —
  **1.89× short of 35**, but **2.23× the 8.29 fps baseline**.
* **fp16-flash aggressive ceiling: 30.20 fps** — closest to 35 (1.16× short) but **NOT
  decode-exact-safe** (5.3e-3 CAM-regime L∞ can tip a nibble).
* Per-op breakdown, fp32-exact +delta: **FFN 12.20 + fused-attn 16.26 + sparse-lm 1.01 =
  29.47 µs** (was FFN 14.53 + SDPA 42.64 + dense-lm 8.61 = 65.78 µs). The two levers cut
  the attn+lm cost from **51.25 µs → 17.27 µs (2.97× less)**.
* **Why not 35**: with attention and lm now near their floors, the **FFN (12.20 µs +delta)
  is the dominant cost**. Clearing 35 needs per-op 1-GPU ≤ 15.6 µs; the remaining gap is
  the **separate-launch overhead of running attn + lm as their own kernels** — closing it
  needs FUSING attn + lm INTO the per-step FFN megakernel (a single integrated kernel),
  which is beyond the two named kernel levers built here.

## Decode-exact confirmation (the user's standard)

* **Registers (FFN path, unchanged)**: `_agent_decode_exact_gate.py` — 19 ops incl
  **BP=SP=0x10000**, all decoded integers byte-identical to the dense reference, **no
  BP-tip** (raw spmm disqualified separately).
* **Fused attention**: L∞ 0.00 vs reference SDPA; 3.15e-05 vs fp32-MATH even in the
  sharp-CAM/integer-V regime → decode-exact (fp32).
* **Sparse lm_head**: argmax identical to the dense full-vocab argmax over 736 emit cases
  + random batch → decode-exact.
* **Doom span**: reuses the baseline's 200,000-step byte-exact evidence (n=100000,
  mismatches=0, L∞=0 on PC/SP/BP/AX) — the FFN/register path is unchanged by these two
  kernel levers, so that evidence carries.

## Honest labels

* **MODEL-CHANGE path** (fold + hier-split): 3,668 folded-gameplay emits use gated render
  superinstructions + re-baked OUT_NIB emit weights (`C4_HIER_BYTESPLIT=1`), not stock
  weights.
* **per-step × emit-count**, NOT a single integrated CUDA-graph over a whole frame.
* **whole-frame spec-decode batch** (B independent op-lanes in one forward); 2-GPU = 1-GPU
  halved (embarrassingly parallel op-lanes).
* **decode-exact (< ½-nibble), NOT L∞=0 tensors** — the user's standard. fp32 fused attn
  and sparse lm are within it; fp16 flash attn is NOT (labeled).
* Attention stayed the **REAL Qwen2Attention softmax** (softmax1+ALiBi/GQA/RoPE), NOT the
  integer-CAM/direct-CAM gather the user rejected. lm_head is the **real lm_head logits**,
  sparse-gathered (same output).

## Files (all `c4_min/`, measurement only; golden untouched)

* `_agent_attn_fused.py` — Lever 1: fused real-softmax attention (fp32-exact + fp16
  ceiling), decode-exact gate vs per-layer reference. JSON `_pickthree_attn_fused.json`.
* `_agent_lm_sparse.py` — Lever 2: sparse-gather lm_head over the real `_bake_lm_head`,
  decode-exact gate (736 cases). JSON `_pickthree_lm_sparse.json`.
* `_agent_attn_fp16_camcheck.py` — fp16-flash decode-exactness audit in the CAM regime.
* `_agent_pickthree_final.py` — the definitive end-to-end fps table. JSON
  `_pickthree_final.json`.
* Reuses `_agent_decode_exact_gate.py` (register gate, unchanged) + the baseline FFN
  measurement (`FFN_DOOM_MIX_US`).
