# PROOF_05B_MEMORY_READ_PATH — the 0.5B VM's memory read over 32,768 positions

*[draft — AI-written, pending review]*

Branch `proof/05b-memory-read-path`. Model: `llmvm-qwen2.5-0.5b`, the END-park +
phase-compensation build (`c4_min/autonomous_qwen05b_divmod_endpark.py`).
Every constant comes from the real built weights and the real fp32 RoPE tables,
read from a sparse dump (`~/c4_runs/proof_05b_memread/weights/`, weights.npz
sha256 `89b2642e…`, sparse-weight sha256 `673e7d9a…`, 881,546 non-zeros).
Queue job `05b-memread-dump-provenance` checks that the dump equals a fresh
build, array for array: **PROVEN** (389 arrays, 72.6 s).

## Short answer

* **The memory read is not correct over all 32,768 positions.** Within the
  frontiers below it is proven, and every frontier has a concrete program
  shape that breaks it. Three of the four frontiers fall inside 32,768.
* **(c) A read of a never-written byte is guaranteed only while the nearest
  zero sink is < 1,231 tokens back (real-arithmetic tier) or < 1,181 tokens
  back (fp32 order-robust tier).** At query positions < 20,066 this holds for
  every position. Reaching 1,231 takes about 35 consecutive store frames. The
  real model, run teacher-forced on CPU, matches the frontier:
  `asm:pshgap34` (sink 1,197 back) is exact, and `asm:pshgap35` (sink 1,232
  back) emits one wrong token. So this is an observed counterexample, not only
  a lost guarantee.
* **(a) A live exact-match write wins for every age < 11,958 tokens (real
  tier) or < 11,392 (robust tier)**, at every query position < 20,066. Beyond
  that age, a zero sink 7 tokens before the load can win. The recency lane's
  cosine drop exceeds the 0.04·G² gap between a full match (8·G²) and the sink
  (7.96·G²). This is a prediction; no program was run.
* **The phase compensation is fitted only up to position 20,000.** Past that
  the spline extrapolates. The exhaustively computed per-nibble residual
  |g_n(p) − 1| goes from ≤ 1e-6 up to 20,000, to 6.1e-3 at 22,000, 3.4e-2 at
  25,000, and 0.167 at 32,767. The frontiers shrink from position ≈ 20,220
  onwards. From query position **22,067 (robust) / 22,150 (real)** to 32,767,
  not even an age-1 hit or a 7-token sink is guaranteed: a one-nibble
  mismatch elsewhere may outscore it. That is a lost guarantee. The bound
  does not show that such a failure actually occurs.
  The teacher-forced `src:loop_sum:34` trace (28,735 tokens, no compaction) is
  exact up to emitted token 24,661 and wrong from there on. That fits this
  frontier, but the frame has not been attributed.
* **(b) Latest write wins** (an older same-address key with a different value
  added to the wrong mass) is proven inside the (a) region, for query positions < 20,066, for
  every gap ≥ 100 tokens (real tier) or ≥ **3,500** (robust tier; this doc first said 1,400, see
  the erratum below). In the real tier, gaps ≥ 50 are proven for query positions < 16,384. The smallest admissible gap (11 tokens) is not proven in either
  tier and rests on the battery.
* **BOS-park / END-park:** for all 59 ONE-driven dead-query park heads, END
  re-anchoring keeps the park score ≥ 0.99999 of full at every one-frame
  distance and every position 0..32,767. The BOS-only park score first goes
  non-positive at position **13,603** in the real fp32 tables, which matches
  the documented zero crossing.

## The read mechanism (from the weights; asserted by `prove_memcam.py`)

L22, query head 7, kv group 1. q/k read only these channels: ONE, LMQ and
MQB0-15 (query); ONE, BOS, G_MNPE, G_MEME and ADRB0-15 (key). V carries
MBYTE_j − 1.5·BOS (±1.5 per bit) and G_MEME (→ LMATCH).

* Content: RoPE pairs 24..31, one per address nibble, gain G = 2200 on both
  sides. After the L10 pre-rotation by −θ·p and RoPE's +θ·p, the term is
  G²·Σ_n cos(2π(a_n − b_n)/16): 8·G² for a match and ≤ (7 + cos π/8)·G² for
  any mismatch.
* Sink / park: pair 22, √7.96·G on ONE (query) and on BOS + G_MNPE (key).
  Sinks are G_MNPE rows at frame offset 33 on non-store frames. Value = zero
  byte.
* Recency and load gate: pair 23 (and lane 55). R(δ) is strictly decreasing
  over all δ ∈ [0, 32767], with a minimum step of 7.79 logits per token.
* Structure checks (all asserted): the position scalar (ch 893) is written
  only by L0 head 4 (Q=0, V = BOS bit, O weight 1). The phase-coefficient
  channels are written only by L3/L4, cleared at L8 (16 units, pattern
  checked) and rewritten by the 906-unit L9 spline, which reads only ONE and
  the scalar. MQB/ADRB are written only at L7/L8 and by the 160 L10 rotation
  units. Nothing between L10 and L22 touches them.

## Method

`analysis/proof_05b_memread/prove_memcam.py` (EXH; nothing sampled):

1. **C1 compensation, every p ∈ [0, 32767].** The L9 spline is evaluated
   from the real fp32 weights at x = 1/(p+1) in float64. It is then composed
   with the L10 rotation and the real fp32 RoPE table at p to give a
   per-nibble residual phasor g_n(p). E_n(p) bounds the distance of the
   post-RoPE phasor from the ideal 16-ary phasor.
   * **robust tier:** adds fp32 bounds valid for every summation order. These
     cover the spline pre-activation, a SiLU Lipschitz bound over the rounding
     interval, the γ_908 down-projection, the L10 SiLU-difference products,
     the L8 clear residue, the RoPE multiply and the x-scalar error.
   * **real tier:** exact real arithmetic on the fp32 weights and tables, with
     no rounding slack.
   * Both tiers add the raw-phasor envelope E_RAW.
2. **C2 score bounds, every δ ∈ [0, pq].** Each key class gets [lb, ub] in
   nats:
   * Classes: hit, worst mismatch, sink, BOS, plain, and prompt rows with
     G_MEME=4.
   * Pairs 22/23 use the exact float64 relative-phase formula. Slack covers
     the exhaustively measured fp32 table error.
   * The content term carries ± G²·Σ_n(E_n(pq) + E_n(pk) + E_n(pq)E_n(pk)).
   * Robust tier only: adds γ_64·Σ|q_l k_l| for the dot product in any
     order.
3. **C3 softmax/decode.** With one row per position, the mass on
   wrong-valued rows is W ≤ Σ_δ exp(ub_wrong(δ) − lb_target). W < 1/4 keeps
   every LMV bit within 0.75 of ±1.5, so it decodes by sign.
4. Then, for every query position pq:
   * (a) every key age a ∈ [1, pq]. Wrong rows are mismatch, plain and
     meme4 rows at any δ, sinks at δ ≥ 7, and BOS at δ = pq.
   * (b) older exact-match duplicates at gap ≥ g, for g ∈ {1, 11, 35, 70,
     140, 350, 700, 1400, 3500, 7000}. These are added to the wrong mass
     from (a).
   * (c) every nearest-sink distance s ∈ [7, pq], and the BOS-only case.

   The script reports the first failing age, gap or distance per position.

`prove_parks.py` (EXH): checks the END re-anchor weights and evaluates the
park score with the fp32 tables at both positions for every query position
and δ ∈ [1, 35]. It also reports the BOS-only first non-positive position.

## Results

**Erratum (2026-11-25, docs/REBUILD_05B_V3.md §4):** the (b) check in `prove_memcam.py` normalised the duplicate suffix log-sum-exp by the global maximum and underflowed to −inf for duplicates more than ~745 nats below the age-0 score (older than ~770 tokens), so those duplicates were counted as zero mass. Re-run with the fix (commit 3483def1): jobs `05b-memread-memcam-{real,robust}-{0..7}of8-v1fix` on this dump (`89b2642e…`): (b) real tier ≥ 100 for pq < 20,066 (≥ 50 for pq < 16,384), robust tier ≥ **3,500** (the original 1,400 was vacuous for duplicates older than ~770 tokens). (a) and (c) are unaffected. The v2 weights are corrected the same way (REBUILD_05B_V2 §4).

Queue verdicts (all `PROVEN` = the frontier statement was computed over the
whole shard, nothing sampled). Merged by `merge_memcam.py`; shards are
contiguous over 0..32,767.

| job ids | what |
|---|---|
| `05b-memread-dump-provenance` | dump == fresh build |
| `05b-memread-parks` | park lemma, 59 heads |
| `05b-memread-memcam-robust-{0..7}of8` | fp32 order-robust tier, pq ∈ [0,32768) |
| `05b-memread-memcam-real-{0..7}of8` | real-arithmetic tier, pq ∈ [0,32768) |

| quantity | real tier | robust tier |
|---|---|---|
| compensation residual max E_n(p), p ≤ 20,000 | 3.0e-6 | 1.9e-4 |
| same, p ≤ 32,767 | 0.167 | 0.168 |
| (a) max guaranteed age, all pq < 20,066 | 11,957 | 11,391 |
| (a) frontier shrinks from pq | 20,222 | 20,218 |
| (a) no age guaranteed from pq | 22,150 | 22,067 |
| (c) max guaranteed sink distance, all pq < 20,066 | 1,230 | 1,180 |
| (c) no sink distance guaranteed from pq | 22,091 | 22,005 |
| (c) BOS-only (no sink) fails from pq | 1,231 | 1,184 |
| (b) gaps proven on the whole (a) region, pq < 20,066 (corrected, see erratum) | ≥ 100 (≥ 50 for pq < 16,384) | ≥ 3,500 (was stated as ≥ 1,400) |
| smallest margin inside the proven region | 1.48 nats | 1.46 nats |

The criterion is the wrong-row softmax mass W < 1/4, not a fixed logit
margin. The frontiers are where W reaches 1/4, so the margin near a frontier
is small by construction. Away from the frontiers, the hit-vs-everything
margin is ≥ 1,098 nats for pq < 11,585 (real tier).

Parks (`prove_parks.py`):
* All 59 ONE-driven park heads have K[21,END] == K[21,BOS]. These are L1
  g1, L2 g0, L3, L4, L5, L6 and L23 g0.
* The END park score over δ ∈ [1,35] at every position 0..32,767 is
  ≥ 0.99999127 of full.
* The BOS-only score first goes ≤ 0 at position 13,603 for every one of the
  59 heads.


## Coverage table

| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| dump == built weights | ✅ `05b-memread-dump-provenance` | ➖ | ➖ | ➖ | ➖ |
| L22 memcam structure (Q/K/V channels, L0 scalar, L8 clear, L9 spline inputs, L10 rotation pattern, write sets L0-L21) | ✅ asserted in every memcam job | ➖ | ➖ | ➖ | ❌ |
| phase compensation residual ∀ p ≤ 32,767 | ✅ both tiers (horizon defect located) | ➖ | ➖ | ❌ | ❌ |
| (a) live hit wins, ∀ pq, ∀ age | ✅ frontier: age < 11,958 / 11,392 for pq ≤ 20.2k; none past 22.1k | ➖ | ➖ | ❌ | ❌ |
| (b) latest-write-wins | 🟡 gap ≥ 100 / 3,500 proven (corrected); 11-token gap BATTERY | | | ❌ | ❌ |
| (c) zero read (sink/park wins) | ✅ frontier: sink < 1,231 / 1,181; counterexample pshgap35 (real model) | ➖ | ➖ | ❌ | ❌ |
| END-park / BOS-park lane, 59 heads | ✅ `05b-memread-parks` | ➖ | ➖ | ➖ | ❌ |
| full competitor analysis of L0-L6/L23 relay+park heads | ❌ `prove_heads.py` unfinished (over-coarse prompt model) | | | | |
| input envelope (E_RAW, flags, RMSNorm identity) | 🟡 BATTERY (38 traces) | | | | |


## Assumptions (stated, not proven here)

| id | statement | evidence |
|---|---|---|
| E_RAW | raw MQB/ADRB nibble phasors from the L7/L8 tables are within 2e-6 of the ideal 16-ary unit phasor | BATTERY: post-RoPE error ≤ 1.13e-6 over 9,000+ load/key rows below position 20,000 (38 traces, `capture_traces.py`) |
| FLAGS | (BOS, G_MNPE, G_MEME) ∈ {(0,0,0), (1,0,0)@pos 0, (0,1,0), (0,0,1), (0,0,4)@prompt}; LMQ = 1 on load rows | BATTERY: full inventory over all captured rows (≈110k). Sub-unit G_MEME values (0.97-0.99) appear only after the loop_sum:34 divergence |
| RMSNorm | RMSNorm is the identity (ONE == 1.0 exactly) at every layer input | norm anchors 2.5e7/1.7e7/8.4e6; BATTERY: exact in every capture |
| SINK_MIN_DELTA | sinks are ≥ 7 tokens before a load query (offset 33 vs 5..8/20..23) | builder `unit(3, msel(33)…)`; observed offsets |
| x scalar | L0 uniform head yields x = 1/(p+1) within 4u relative | single correctly-rounded division of an exact count; not checked per kernel |
| decode | downstream reads each LMV bit by sign (VBIT = 8/3·LMV) | `copy_units(..., mode="patx4")` |
| QAXB_MAX | \|QAXB\| ≤ 4 at the L8 clear | design range ±1.5 |

## Not covered / battery-only

* **Fixed-distance relay and park heads, full competitor analysis (L0-L6,
  L23).** `prove_heads.py` (from the earlier agent) builds key/query classes
  from captures. Its first-generated-frame model admits any prompt class at
  δ ≥ o+36, which is too coarse: the dev run reports spurious negative
  margins (e.g. L5 offset 0 vs δ=36). It is unfinished and was not
  submitted. Only the park-lane lemma above is proven for those heads.
* L0 heads 7-10 attend to BOS/END through marker-driven queries (not ONE).
  They are outside `prove_parks.py`.
* (b) at gaps below 70 tokens. Same-address writes with different values can
  be as close as 11 tokens (MEM key at offset 33, next frame's SI early key at
  offset 9). Here a duplicate is protected only by the recency lane
  (≈ 85 logits ≈ 10.7 nats). That is below the proven perturbation bound in
  either tier. BATTERY: 88/88 corpus, 1,070/1,096.
* The input envelope (E_RAW, FLAGS) is measured, not proven. Proving it needs
  exhaustive checks of the L7/L8 address-phasor tables. Those belong to the
  per-opcode GLM workers' stack/frame lemmas.

## Counterexamples

| guarantee | first failure | program shape | confirmation |
|---|---|---|---|
| (c) zero read | nearest sink ≥ 1,231 tokens back (real-tier W ≥ 1/4; robust 1,181) | `IMM low-1; PSH ×n; LC; HALT`, n ≥ 35 (`capture_traces.asm_programs` pshgap*) | real model teacher-forced: n=34 exact, n=35/37/41/45/61 one wrong token |
| (c) BOS-only | no sink at all and pq ≥ 1,231 (robust 1,184) | a load of an unwritten byte with no non-store frame in the history | follows from (c) |
| (a) live write | age ≥ 11,958 (robust 11,392) tokens with a sink 7 tokens back | store x; ≥ 342 frames with a non-store frame just before the load; load x | prediction only (no run) |
| compensation horizon | positions > 20,000: per-nibble error 6e-3 at 22k, 0.17 at 32,767 | any load whose key or query sits past ~21k | `src:loop_sum:34` wrong from emitted token 24,661 (consistent; not attributed) |

**Proposed fix (not applied; would change stored weights).** Compile the
phase-compensation spline with `horizon=32768` (more L9 units; L9 has 4,064
free). Also raise the sink relative to the mismatch level, or give sinks the
recency term on every frame, so that (c) does not depend on how far back the
last non-store frame is. One example: an END-anchored sink like the park fix,
where each frame's END row carries G_MNPE. (a) is fundamental to a decaying
recency lane at R_REC=800. Fixing it needs a slower pair or compaction (the
compaction work on `feat/vm-longrun` already bounds context).

## Rerun

```
cd c4_release
PYTHONPATH=. python analysis/proof_05b_memread/extract_weights.py ~/c4_runs/proof_05b_memread/weights   # ~4 GB RSS
python analysis/proof_05b_memread/verify_dump.py ~/c4_runs/proof_05b_memread/weights
python analysis/proof_05b_memread/prove_parks.py
python analysis/proof_05b_memread/prove_memcam.py --tier robust --pq 0:16384   # shards as in the queue
python analysis/proof_05b_memread/prove_memcam.py --tier real   --pq 0:16384
PYTHONPATH=. python analysis/proof_05b_memread/capture_traces.py OUT.npz asm:pshgap34 asm:pshgap35   # battery confirmation
```

## Proposed rows

INTERP_PROOF_COVERAGE.md, new section:

```
### A?. llmvm-qwen2.5-0.5b memory read path (L22 memcam + parks) — docs/PROOF_05B_MEMORY_READ_PATH.md
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| dump == fresh build | ✅ 05b-memread-dump-provenance | ➖ | ➖ | ➖ | ➖ |
| phase-compensation residual ∀ p<32768 | ✅ ≤3e-6 (real)/1.9e-4 (fp32-robust) to 20,000; 0.17 at 32,767 (horizon=20000 defect) | ➖ | ➖ | ❌ | ❌ |
| (a) live hit ∀ pq, age | ✅ age<11,958 (real)/11,392 (robust) for pq≤20.2k; no guarantee past pq 22,150/22,067 | ➖ | ➖ | ❌ | ❌ |
| (b) latest-write-wins | 🟡 gap≥100/3,500 proven (corrected); 11-token gap battery | | | ❌ | ❌ |
| (c) zero read | ✅ sink<1,231/1,181; REFUTED beyond (pshgap35, real model) | ➖ | ➖ | ❌ | ❌ |
| END/BOS park lane, 59 heads | ✅ END ≥0.99999 ∀ pos; BOS-only zero at 13,603 | ➖ | ➖ | ➖ | ❌ |
| relay/park heads full competitor analysis | ❌ | | | | |
```

FEATURE_MATRIX.md "Proofs" row, 0.5B column, append:

```
Memory read path (L22 CAM + parks) proven exhaustively over all 32,768 positions from the real weights, with frontiers: zero-reads need a sink <1,231 tokens back (pshgap35 fails on the real model), live writes are guaranteed only below age ~11,958, and nothing is guaranteed past position ~22,100 because the phase-compensation spline stops at 20,000 (docs/PROOF_05B_MEMORY_READ_PATH.md)
```

