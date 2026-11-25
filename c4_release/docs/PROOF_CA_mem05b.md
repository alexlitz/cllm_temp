# PROOF_CA_mem05b — 0.5B v2 memory CAM: hole H1, short duplicate gaps, census/dupgap status

*[draft — AI-written, pending review]*

Branch `proof/complete-all-mem05b`. Weights: llmvm-qwen2.5-0.5b **v2**, state-dict sha256
`8306321d…` (package `build_manifest.json`). The scripts read the sparse dump
`~/c4_runs/rebuild_05b_v2/memread_weights_v2d` and assert its sha (`33910110…`), its sparse sha
(`a7a4dc6c…`) and its non-zero count (915,996). Queue job `05b-memread-dump-provenance-v2d`
proved that this dump equals a fresh v2 build. The short-gap battery loads the package weights
directly. It asserts the manifest hash, and that the package's L22 head-7 Q/K equal the dump's.

Scripts: `analysis/proof_05b_h1/{prove_h1.py, prove_latest_wins.py, short_dupgap_runs.py}`.
They reuse `prove_memcam.structure / l8_clear_and_l10_rotation / spline_eps` and
`memread_lib` unchanged.

## Results

| item | verdict | exact claim / domain |
|---|---|---|
| **Hole H1** (gated-off non-key rows) | **PROVEN** `ca-mem05b-h1-nonkey-margin` (233 s) | See §1. ∀ load query position pq ∈ [0, 32768) and ∀ offsets δ ∈ [0, pq], take a non-key row whose ADRB has the worst-case phase (every nibble amplitude ≤ 1+E_RAW, aligned with the query). Its L22 head-7 score is **≥ 25,367 nats** below the worst zero sink in the END window (δ 1..24; BOS while pq ≤ 24). The summed mass of all such rows is ≤ exp(−25,367). Against a live exact key the mass is ≤ exp(−100) for every age < **18,810**, which is above the (a) frontier of 11,956 (real tier) / 11,121 (robust tier). Margins are robust fp32 bounds for any summation order, with FMA. |
| census "PROVEN … with hole H1" | **PROVEN** (static `05b-compaction-head-census-v2d` + numeric H1 above) | The census's one open read is now machine-checked on v2. Remaining hypotheses: S1/S3/E1 (as before) and the H1 hypotheses of §1. |
| `05b-compaction-head-census-v2` NO_RESULT_LINE | superseded, nothing to resubmit | It crashed on an assertion (`head_census.py:402`, the NMNP gate channel 894 was not yet accepted). The fixed script is PROVEN as `-v2r` (candidate 2a1b0264) and `-v2d` (final 8306321d). |
| short-gap grammar lemma | derived (§2) | The closest a different-valued same-address key can sit behind the newest one is **8 tokens**. Gaps 1..7 cannot occur. Feasible gaps < 70: 8..14, 32..38, 43..49, 67..69. |
| latest-wins, gaps ≥ g* (correlated bound) | QUEUED `ca-mem05b-latestwins-real-{0..3}of4` | See §3. Smoke results: g* = 24 for pq < 300 and 23 at pq ≈ 30,000, holding up to the (a) frontier. Real tier only. |
| latest-wins, gaps 8..14 | not proven (E_RAW-limited); BATTERY `ca-mem05b-short-dupgap-battery` | See §3–4. |
| `05b-compaction-real-dupgap` (140-token gap) | covered by a proof in the **real tier** | The memcam-real-v2d shards prove gaps ≥ 70 on the whole (a) region at every pq (`gap_ok["70"] = True` in all 8 real shards). The compacted dupgap context is < 9,000 tokens, so ages are below the 11,956 frontier. The **robust** tier still needs gaps ≥ 1,400, so it does not cover gap 140. The battery job stays a battery (it passes). |

## 1. Hole H1

**Setting.** The non-key row has G_MEME = G_MNPE = 0. It sits on rows 0..32 of a frame whose fetched
opcode is not a store, and this includes run heads after compaction. Its K vector is
`K·(ONE + ADRB)`, read from the weights.

**Key and query vectors.**
* Non-key row: pair 23 = −800, lane 55 = +200, and nothing on pair 22.
* Key row: +800 / −200.
* Sink (BOS = END = G_MNPE column): pair 22 = 6,206.96 (= √7.96·G, G = 2200), plus the key-row recency.
* Load query: pair 22 = 6,206.96, pair 23 = +800 (= ONE −800 + LMQ 1,600).

**Correction to the hand calculation.** The doc's figure was 2R² − 0.04G² ≈ 1.09M raw. That is
the δ = 0 case only. The non-key recency term is −R²cos(θ₂₃δ) + R²/4·sin(θ₂₃δ), and
θ₂₃·32,767 = 1.596 > π/2. So for far rows the term turns **positive** (+176k raw at
δ = 32,767). The worst margin is 25,367 nats (≈ 203k raw before RMSNorm scaling), at
pq = δ = 32,767. That is still overwhelming.

**Checked from the weights (asserted):**
* ONE and the norm anchors (ch 1/889/890 = 1.5·2²⁴, 2²⁴, 2²³) come only from the embedding, with no residual writer before L22, and are identical on every VM token.
* BOS and END are embedding one-hots with no writer before L22. END's only writer is L23, so both are exactly 0 on rows 0..32.
* Every ADRB writer before L22 is one of:
  * one of the 848 L7 units, each of which has G_MEME in its gate;
  * an L10 rotation unit.
* L22 RMSNorm weight = 2²⁰. With the anchors this gives an exact scale of 1 when the other channels are zero.

**Error model:**
* The RMSNorm scale is s ∈ [0.99993800, 1.00002712]. This uses R_MAX = 2³⁶ for the non-anchor sum of squares, γ₈₉₈ for the fp32 variance, 4u for rsqrt and 2u for the products.
* Projections: γ_nnz.
* RoPE: the measured table error.
* Compensated content: E_n(p) from memcam C1, robust tier.
* Dot product: γ₆₄.

**Hypotheses.** These are stated in the claim and not proven here:
* flag leak |G_MEME|, |G_MNPE| ≤ 1e-3 on the non-key row (tolerance printed: 5.9e-3);
* ADRB nibble amplitude ≤ 1 + E_RAW, with E_RAW = 2e-6 (memcam E_RAW, BATTERY). Tolerance printed: amplitude 1.0052. This tolerance is thin; see the note below;
* query FLAGS (ONE = LMQ = 1), as in memcam;
* END_SINK: an END row lies within 24 tokens before any load row, as in memcam v2.

*Note on the amplitude tolerance (derived, not proven).* A rigorous ADRB bound on gated-off rows
would need the row-enable table E1 (one-hot MSEL), which is BATTERY. With E1, plus BITB-convexity
of VALB (VALB is written only by L5 heads 10-13, whose V reads only the embedding BITB ∈ [−1.5, 1.5]),
the L7 writers' gate is ≤ −20 on G_MEME = 0 rows. That makes ADRB ≈ 1e-7, far inside the tolerance.

## 2. Which short gaps can occur (grammar lemma)

**Inputs.**
* Census key rules (identical for v1 and v2d): G_MEME rows = {PSH, JSR, ENT: 30..33; SI: 6..9, 30..33; SC: 6, 30}.
* absmachine K3: early key = (pred STK + j → own AX byte j); real key = (MADDR + j → MVAL byte j).

**Same frame.** A store frame's early key j and real key j have the same address and the same value: MADDR = pred STK and MVAL = AX for SI/SC. This holds on faithful frames, and key frames are faithful by the compaction lemma (run heads are non-store frames, H1). So a same-frame duplicate is never wrong.

**Different frames.** Take the newest key T and the nearest older key D with a different value. D lies in an older frame f, and its newest copy there is a real key at row 30..33. Then gap = 35k + row_T − row_D with row_T ∈ {6..9, 30..33}:
* k = 1: 8..14 and 32..38;
* k = 2: 43..49 and 67..73;
* k ≥ 3: ≥ 78.

Gaps 8..14 need T to be an early key of an SI/SC frame f+1, read by that same frame's STK read (rows 20..23, age 11..17).

**Realizations.** Each of 8..14 is realised by an ordinary program (`short_dupgap_runs.programs`):
* `sisi<d>` / `sisc<d>`: gap 11 − d;
* `scsi<d>`: gap 11 + d;
* `entsi`: gap 11, ENT value bp vs SI value ax.

## 3. Latest-wins: correlated bound

prove_memcam (b) bounds T and D independently. The query-side content error is then counted twice (≈ 58 nats in the real tier), which hides the recency slope (≈ 0.97 nats/token). That is why it stopped at gap 70.

Both keys carry the same address. So

`content(D) − content(T) = G² Re Σ_n conj(q̂_n)(k̂_D,n − k̂_T,n)`, with
`|k̂_D − k̂_T| ≤ |ĝ_n(p_D) − ĝ_n(p_T)|(1+E_RAW) + 2E_RAW|ĝ_n(p_T)|`.

* ĝ is the exact compensation residual phasor from the real L9 spline and fp32 RoPE tables. It is asserted equal to memcam C1, and its 1..69-token difference is precomputed exactly.
* Every prove_memcam (a) wrong row is still counted.
* Duplicates are placed at **every** older offset ≥ a + g.
* Decode criterion: W < 1/4.

**The remaining wall is E_RAW.** The 2E_RAW term alone is 2·2e-6·8·G²/8 ≈ 19.4 nats, which a
gap of about 22 tokens is needed to beat. So gaps ≥ ~24 are provable, and gaps 8..14 are not
provable from E_RAW = 2e-6. Proving them would need either:
* a per-key-row amplitude-difference bound |r_D − r_T| ≲ 5e-7, which needs an upstream input envelope for G_MEME/MSEL/VALB/KCARRY (owner: the units05b per-unit lemmas); or
* a measured E_RAW tighter than the battery's 1.13e-6.

The order-robust tier cannot help at small gaps: uncorrelated spline rounding is ~1e-4 per nibble, ≈ 1,000 nats.

Results: (filled from the queue below)

## 4. Short-gap battery on the real weights

(filled from the queue below)

## Proposed ledger rows (coordinator merges)

| item | EXH | BATTERY |
|---|---|---|
| H1 non-key rows vs END sink / live keys, ∀ pq ≤ 32,767 | ✅ `ca-mem05b-h1-nonkey-margin` (≥ 25,367 nats; hyp: flags ≤ 1e-3, ADRB amp ≤ 1+E_RAW) | |
| census (82 heads, 0 holes) incl. H1 | ✅ census-v2d + H1 | E1 |
| latest-wins gap ≥ g* | see §3 | |
| latest-wins gap 8..14 (min feasible 8) | ❌ (E_RAW-limited) | see §4 |
