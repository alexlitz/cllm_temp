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

All on the v3 memread dump `~/c4_runs/v3_memhead/memread_weights_v3`, weights.npz sha256
`7eb2d7c4…`, sparse sha256 `cd76aeea…`. Job ids are in `~/c4_runs/proof_queue/done/`.

| job | verdict | what |
|---|---|---|
| `05b-memread-dump-provenance-v3` | PROVEN (84 s) | dump == a fresh `build(version=3)`, array for array |
| `05b-memread-parks-v3` | PROVEN | END-park lemma, 63 heads, END score ≥ 0.99999 of full at every position (unchanged from v2) |
| `05b-memread-memcam-real-{0..7}of8-v3` | PROVEN ×8 | real-arithmetic tier, pq ∈ [0, 32768) |
| `05b-memread-memcam-robust-{0..7}of8-v3` | PROVEN ×8 | fp32 tier valid for every summation order, pq ∈ [0, 32768) |
| `05b-memread-dupgap-bound-v3`, `-v2d` | PROVEN | §4 lower bound |
| `05b-memread-memcam-{real,robust}-{0..7}of8-v2fix` | PROVEN ×16 | v2 re-run with the fixed script (§4), for comparison |

Merged frontiers (`merge_memcam.py`; shards contiguous over 0..32,767):

| quantity | v2 real | v2 robust | **v3 real** | **v3 robust** |
|---|---|---|---|---|
| (a) live hit wins at every age | age < 11,956 | age < 11,121 | **every age 1..pq, every pq ≤ 32,767** | **every age 1..pq, every pq ≤ 32,767** |
| smallest hit margin in the proven region | 1.8 nats (at the frontier) | 1.8 | **2,973 nats** | **605 nats** |
| (c) zero read: the nearest sink wins up to distance | 1,230 | 1,156 | 434 | 156 |
| (c) with the v2 END sink (≤ 24 tokens before every load row) | guaranteed | guaranteed | **guaranteed** | **guaranteed** |
| (b) latest-wins, smallest proven gap (list 1, 11, 15 … 50, 60, 70 … 3500, 7000) | 50 | 7,000 | **50** | **7,000** |
| phase-compensation residual max E | 3.0e-6 | 3.4e-4 | 3.0e-6 | 3.4e-4 |

* (a) is the target and holds in both tiers for every query position and every age. This is the
  first memory-read proof on the 0.5B with no age frontier.
* (c) The sink now sits lower (σ = 7.929 instead of 7.96), so the distance at which a lone sink
  still beats every mismatch shrinks from ~1.2k to 434 / 156 tokens. That bound is not used:
  v2's END sink is never more than 24 tokens before a load row (asserted in
  `prove_memcam.structure`, assumption END_SINK), and 24 < 156.
* (b) No worse than v2 once v2 is measured with the fixed script; see §4 for why small gaps cannot
  be certified.

Assumptions: unchanged from PROOF_05B_MEMORY_READ_PATH (E_RAW, FLAGS, RMSNorm identity, decode by
sign, END_SINK). The input envelope E_RAW = 2e-6 stays a battery-measured assumption.

## 4. Latest-wins at small gaps: what can and cannot be proven

**A bug in the v2 (b) proof.** `prove_memcam.py` computed the suffix log-sum-exp of older
duplicate scores as `log(cumsum(exp(hit_ub − max)))+max`, normalised by the GLOBAL max. Once the
older keys sit more than ~745 nats below the age-0 score (v2: older than ~770 tokens), `exp`
underflows to 0, the suffix becomes −inf, and the duplicate mass counts as **zero**. So (b) was
vacuous for every duplicate older than ~770 tokens. Commit 3483def1 replaces it with
`np.logaddexp.accumulate`. Effect on v2: the published "latest-wins gaps ≥ 1,400 (robust)" becomes
**≥ 7,000** (3,500 fails). The real-tier claim, gaps ≥ 70, holds (in fact ≥ 50). The `-v2fix` jobs
above are the corrected v2 record. PROOF_05B_MEMORY_READ_PATH and REBUILD_05B_V2 §4 should be
amended (proposed text in §9).

**Lower bound for any recency** (`analysis/rebuild_05b_v3/dupgap_bound.py`, jobs
`05b-memread-dupgap-bound-v3` / `-v2d`, PROVEN). In prove_memcam's model a hit and a one-nibble
mismatch are both store-class keys. Their non-content score is therefore the same function f(δ),
whatever weights the non-content lanes carry. Each key's content term is known only to within
±P, with P ≥ 2G²·min_p Esum(p). A certificate (W < 1/4) at query position 32,767 needs:

* (a) f(1) − f(a) < (1 − cos π/8)G² − 2P − 8 ln 4 for every age a;
* (b) f(a) − f(a + g) > 2P + 8 ln 4 for every age a.

Chaining (b) ⌊32,766/g⌋ times and closing with (a) gives the condition
⌊32,766/g⌋·(2P + 8 ln 4) + 2P + 8 ln 4 < (1 − cos π/8)G². G cancels. On the real E tables the
**smallest certifiable gap is 29 tokens (real tier) and 3,277 (robust tier), for any f**.

* The duplicate gaps that actually occur go down to 11 tokens: a MEM key at frame offset 33,
  then the next frame's SI early key at offset 9. **Latest-wins at gap 11 cannot be proven
  together with full-horizon live reads by any recency construction on this head, under this
  slack model.**
* In the real tier the slack P is dominated by the assumed raw-phasor envelope E_RAW
  (8 × 2e-6 per key).
* What would be needed:
  * a proven E_RAW below ~0.8e-6 (measured 1.13e-6, so even the measured value is not enough);
  * or a correlated-error proof showing that two keys with the same address carry the same raw
    phasor. That needs exact L5–L8 address-copy inputs, which is the unfinished `prove_heads.py`
    competitor analysis;
  * or a wider content code with a larger hit-vs-mismatch gap. That needs more residual channels,
    and 895 of 896 are used.
* v3 is at 50 against the bound of 29 in the real tier, and at ≤ 7,000 against 3,277 in the
  robust tier.
* Gaps of 11–49 tokens remain covered by batteries only, as in v1/v2: rec_fib, the 1,096 corpus,
  and the real-dupgap battery.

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
