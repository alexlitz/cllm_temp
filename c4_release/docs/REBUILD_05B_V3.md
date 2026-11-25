# REBUILD_05B_V3 — llmvm-qwen2.5-0.5b, v3 candidate: memory-CAM age limit removed

*[draft — AI-written, pending review]*

Branch `rebuild/05b-v3-memhead` (off `minflop-canonical` 78cc1448, which contains v2 8306321d and
the KV-eviction merge). One new build, **v3** = v2 + one construction change in the memory-read
head. Opt-in: `autonomous_qwen05b_divmod_endpark.build(version=3)` (default stays 2;
`LLMVM_05B_VERSION=3` switches the default for tools that call `build()` with no argument).

## Short answer

__SHORT__

## 1. Weights

| | v2 (canonical) | v3 candidate |
|---|---|---|
| builder | `endpark.build()` | `endpark.build(version=3)` |
| state-dict sha256 | `8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4` | `664819cda863d18523e6c301b0166200ff76762412bad1406c24ecb56fa552ad` |
| non-zeros | 915,996 | 915,996 (same sparsity pattern; 16 values change, all in L22) |
| channels, heads, FFN units, frame, vocab | — | unchanged |

**One label to note.** The first v3 build (commit d81407ce) wrote the k-55 row as −c × row 23. That
turned the row's zero entries into −0.0, so its state-dict hash, `8cbf4668…`, covered those signed
zeros. A sparse export keeps non-zeros only, so its arrays were the +0.0 model. Commit dbfaf2ca adds
`+ 0.0` and asserts there are no negative zeros. The state dict is now `664819cd…` and equals its
sparse export. Every runner (lean, package loop) and the memread dump load the sparse arrays. Those
arrays are **bit-identical** between the two labels; checked array by array, only the `meta` hash
string differs. Gate files written before the swap carry the label `8cbf4668`, those written after
it carry `664819cd`. They are the same weights.

Changed entries, all in L22 (query head 7 = the memory CAM, kv group 1):

| lane | v2 | v3 |
|---|---|---|
| q 22 (ONE), k 22 (BOS, G_MNPE, END) — sink level | √7.96·G = 6,206.96 | √σ·G = 6,194.80 |
| q 23 (ONE, LMQ), k 23 (ONE, BOS, G_MNPE, G_MEME, END) — recency | ±R, 2R with R = 800 | same pattern with R = 400.33 |
| k 55 (quadrature of 23) | −0.25 × k 23 | −c × k 23, c = 0.97545 |

`c4_min/autonomous_qwen05b_v3_fixes.py` asserts the v2 structure of exactly these entries before
patching, and that no other query head of the group reads lanes 22/23/54/55, so no other head's
output changes.

## 2. The construction (derived, nothing fitted)

On a load row the memory CAM's logits (before the 1/8 scale) are:

| key | score |
|---|---|
| exact hit, age a | 8 G² + R² r(a) |
| worst mismatch (one nibble off by one) | (7 + cos π/8) G² + R² r(a) |
| zero sink (END row of the previous frame, ≤ 24 tokens back) | σ G² cos(θ₂₂ s) + R² r(s) |

with r(d) = cos(θ₂₃ d) − c sin(θ₂₃ d) and G = 2,200.

**Why v2 fails past ~12k tokens.** v2 has R = 800, c = 1/4, σ = 7.96. Over 32,767 tokens r falls
from 1 to −0.275, a drop of 1.275 R² = 816,000 logits. The hit-over-sink margin is only
0.04 G² = 193,600 logits, so an exact hit older than ~12k tokens loses to the newest sink
(PROOF_05B_MEMORY_READ_PATH (a), KV_EVICTION_05B §5 bracket [11,956, 12,070], rec_fib).

**v3.** Everything follows from G, the fp32 θ₂₃ the model rotates with, and the horizon
H = max_position_embeddings − 1 = 32,767:

1. **c = cot(X/2), X = θ₂₃·H = 1.5956.** Then r(0) = 1 and r(H) = −1 exactly, and r is strictly
   decreasing on [0, H]. Its slope magnitude θ₂₃R²(sin x + c cos x) is smallest at both ends,
   where it equals cθ₂₃R². This is the most uniform recency one RoPE pair gives over the horizon:
   the latest-wins step per token is the same at age 1 and at age 32,767.
2. **2R² = κ·(1 − cos π/8)G², κ = 0.87.** The whole recency range is 87 % of the content gap
   between a hit and the worst mismatch (368,423 logits). R = 400.33, min slope 7.61 logits/token
   (v2: 7.79 at age 0).
3. **σ in the middle of what is left:** (8 − σ)G² − 2R² = (σ − 7 − cos π/8)G², σ = 7.92883. A hit
   of any age then beats the freshest sink, and the freshest sink beats every mismatch, by the same
   nominal 23,947 logits (2,993 nats). The remaining 13 % is the room the proof's slack needs
   (robust tier: ~20k logits per key, §3).

The v2 note "R_REC ≲ 430" (KV_EVICTION_05B §5) is the same idea with c = 1/4 and σ fixed; with
c = 1/4 the recency would have to shrink to R ≈ 390 and the per-token step to ~1.9 logits.
Choosing c = cot(X/2) and re-centring σ keeps the step at v2's level.

## 3. Proofs (queue, real built weights)

__PROOFS__

## 4. Latest-wins at small gaps: what can and cannot be proven

__DUPGAP__

## 5. Gates (v3 sha256 8cbf4668; every emitted token compared with the reference VM)

__GATES__

## 6. KV eviction on v3

__KVEVICT__

## 7. I/O wrapper

__IO__

## 8. Package

__PKG__

## 9. Proposed FEATURE_MATRIX / STATUS_MAP text (not applied)

__MATRIX__

## 10. Files and rerun

__FILES__
