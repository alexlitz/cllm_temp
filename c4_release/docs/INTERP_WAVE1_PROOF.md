# INTERP_WAVE1_PROOF — named lemmas + Z3 for the wave-1 instrumented substrate (W-A4)

`analysis/interpretability/proof_wave1.py` (this doc +
`analysis/interpretability/results/proof_wave1.json` are its artifacts).
Subject: `analysis/interpretability/common.py` — READ-ONLY (imported, never
modified):

* **`build_alu_ffn()`** — the §591/§593/§574/§597 constructions as one
  W_up/W_gate/W_down SwiGLU FFN (30 units, 124 designed nonzeros), the
  weight-space substrate of the wave-1 gradient/decomposition/SAE techniques;
* **`build_read_head()`** — the RoPE sink READ head, the verbatim mirror of
  `IOPositionBuffer._read_run_rope_sink` (80 designed weights, fp32),
  substrate of the attention/probing techniques.

This is wave **W-A4** of `INTERP_PROOF_COVERAGE.md` §A4. The battery
(`docs/INTERP_BATTERY_RETEST.md`) had verified both substrates on broad
seeded batteries; this wave upgrades that evidence to the house proof format
(`docs/INTERP_PROOF.md` + `analysis/interp_2mlp/proof_2mlp.py` style):
full-domain exhaustion **through the actual weight matrices**, named
per-component lemmas with dust/margin, and Z3 validity-by-unsat where the
pattern transfers.

**What "proof" means here** (same honest scope as INTERP_PROOF): exhaustion
over the full enumerable component domains (byte pairs 2^16·carry, half-pair
outer products 2^32 per unit, the zd difference domain via [−64,64] +
adversarial boundaries + the P1 linearity extension, all length-1 and
length-2 READ buffers, ALL position pairs per buffer length); compositional
reductions where the pair space is 2^64; IEEE-754 lemmas in Z3's floating
point theory; the transcendental boundary (silu saturation, σ(±10)) stays an
AXIOM/measured constant as everywhere else in the arc. Silu saturation is
**AXIOM P1**, proved in `analysis/interp_proof.py` **L1**; every lemma that
uses it names it. The §653 sink algebra the READ head shares (the
0-logit BOS sink normalization, `softmax1_via_bos_sink`) is already proved
in `interp_proof.py` **L9** (ε_r exhausted over all 2^32 divisors); this
wave proves only what is NEW in the RoPE head.

Reproduce (CPU-only, measured wall 1,026 s, peak RSS ≈ 0.7 GB, OMP 2
threads, torch 2.10.0+cu128, z3 5.4.1):

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= \
    python analysis/interpretability/proof_wave1.py
# PROOF_WAVE1_RESUME=1 keeps already-passed sections in the results JSON
```

**Bottom line:** exhaustion lemmas W1–W7 + R0–R4 ALL PASSED (0 violations,
every assert); Z3: **13/25 PROVEN by unsat + 9/9 ground decisions decided as
expected** (ZKO3×8 unsat, ZKO4 sat = refutation confirmed); the remaining 3
are solver-limited, not failures — each has cross-coverage (below).

## PART W — the ALU FFN (all exhaustion THROUGH the actual matrices)

The per-component subject is the unit's designed contribution
`h = silu(x@W_up+b_up) · (x@W_gate+b_gate)` times its `W_down` entry —
computed on `build_alu_ffn()`'s own rows, not on a re-derivation.

| lemma | component (§) | domain | result |
|---|---|---|---|
| **W1** | §591 add columns (`add_col0..3`) | every byte pair × carry × 4 columns (524,288 cases) | contribution == `u+v(+c)` **EXACTLY** (dust 0.0; the 0.5 snap margin is never needed) |
| **W2** | §574-style carry step (matrix form, `carry_col{k}_{+/0/−}`) | every byte triple × 4 columns (524,288 cases) | mid-node write == closed form `{±0.0 (s≤255), 0.0 (s==256), 1e4·(s−256) (s≥257)}` **EXACTLY**; thresholded `[>0.5] == [s≥257]` — the **s==256 hole** (battery-retest 2c) is part of the statement; the +/− nodes have all-zero W_down columns (unrouted, write nothing ∀ inputs) |
| **W3** | §593 half products (`mul_*_{pos,neg}` ×4+4) | **full 2^32 outer product per unit** (4×4,294,967,296) | every POS contribution == `u·v` **EXACTLY** (dust 0.0); every NEG unit identically ±0.0 (silu(−S·u) == ±0.0 on all 2^16 args, AXIOM P1) ⇒ dead for all 2^32 pairs by the exact-fp zero reduction |
| **W4** | §574 cmp zero detector (`cmp_zd_{plus,mid,minus}`) | d ∈ [−64,64] + every ±2^k, ±(2^k±1), ±(2^31), ±(2^32−1) (237 cases) + P1 extension | spare1 == closed form **EXACTLY**: 9.99909204262595 at d=0 (the torch fp64 `silu(10)+silu(−10)`; the real-arithmetic `10·tanh(5)` = 9.999092042625952 differs by 1.78e−15 ≈ 4 ulps — the transcendental boundary), `3e4·d` for every d ≥ 1, `−0.0` for every d ≤ −1; args ≥ 9990 ≥ 37 = P1 threshold for all \|d\| ≥ 1, so the form holds on the FULL signed-32-bit difference domain |
| **W5** | §593 per-bit products (`bit_prod_{pos,neg}`) | 2×2 (complete) | pos == `a AND b` **EXACTLY**; neg identically ±0.0 |
| **W6** | §597 shift passthrough (`shift_scale`) | n = 0..31 (complete) | contribution == `n` **EXACTLY** |
| **W7** | structure census | static | 30 units / 124 nonzeros; registry 214 = 80 read_head + 10 cam + 124 alu, every designed value verified in-matrix; per-family write support |

**Why every dust is 0.0 (the composition argument).** The byte/half lanes
carry RAW integer values (not /255 images), so the up-arg is the exact
integer `S·(u+v+c)` (ZW1b), silu saturates to exact linearity on it (P1),
the gate is the exact 1.0/`v`, and the fp64 product chain
`fl(fl(S·k)·m)` stays under 2^53 — the only non-dyadic step is the final
`·fl(1/S)`, and Z3 proves that round-trip EXACT on these domains (ZW1, ZW6;
ZW7 for the 2^32 product domain — see the Z3 tally). The recombine
`al·bl + 2^16·(al·bh + ah·bl)` is exact integer fp64 arithmetic (< 2^53,
ZW3c) and ≡ `a·b` mod 2^32 for all 32-bit pairs (ZW3b) — with W3 this makes
the matrix FFN's designed half-products a complete, exact MUL decomposition.

**Honest scope of the matrix form (named, not hidden).**

1. The cmp_zd triple writes spare1 with weights (+1, +1, +1) — the deployed
   `zero_detect` cell's **−2** mid weight and **/k** normalizer are NOT in
   the matrix form, so spare1 is `[d≥0]`-shaped (≈9.9991 at 0, `3e4·d`
   above, `−0.0` below), not `[d==0]`. The per-NODE activations are the
   designed ones (arg pattern `S·d ± S·e` verified exactly).
2. The carry +/− nodes are unrouted (all-zero W_down columns): only the mid
   node realizes the step, so the matrix-form detector fires iff `s ≥ 257`
   — the s==256 hole the deployed 3-node triple does not have (it reads
   exactly 1.0 there, `(silu(x)+silu(−x))/k = 1` in real arithmetic).
3. **spare1 dim collision**: `carry_col1_0` and all three `cmp_zd_*` write
   the same dim — the only dim written by two designed families (static
   census, W7).

## PART R — the READ head

| lemma | statement | method / domain |
|---|---|---|
| **R0** | fidelity: instrumented forward == production `read_run_neural`, byte-for-byte | gate on the 256-byte buffer |
| **R1** | ALL 256 one-byte buffers and ALL 65,536 two-byte buffers read byte-exact; seeded uniform families (N=16..4096) + all-00/all-FF/near-dup/wave-1-BUF clean | exhaustive ≤ 2 + families; the batched replica is proven BITWISE-equal to `build_read_head` (E0-style, sampled per length) |
| **R2** | self-gather + value-independence: W_q == W_k (identity on the 32 rotary lanes, ZERO on the 8 value lanes) ⇒ the attention pattern cannot see buffer values; Q rows == K rows BITWISE (the query IS its own key); BOS value lanes are 0 | static matrices + bitwise, N=256 |
| **R3** | **the all-buffers theorem**: for each N, over ALL (N+1)² causal position-pair scores (289 / 4,225 / 66,049 / 1,050,625 / 16,785,409 pairs): max leak (1 − w_self) = 7.2e−20 / 4.7e−18 / 6.6e−16 / 6.0e−4 / 6.07e−4, argmax == self on every row, min self-vs-best-cross gap = 44.1 / 40.0 / 35.4 / 7.51 / 7.51 logits, self-score ∈ [59.99998, 60.00003]. A 0-bit decodes to ≤ leak < 0.5 and a 1-bit to ≥ 1.0 (the residual carries it) — **so EVERY 256^N buffer of length N ≤ 4096 reads byte-exact** (the margin is value-independent by R2; the instrument is bitwise == the production forward; the bound is realized by the all-FF-minus-one-bit buffers: max adversarial 0-bit value 7.2e−20 ≤ bound) | exhaustion over the position domain per N |
| **R4** | knockouts: zero **W_v/W_o** ⇒ reads exact (50/50 + 50/50 random buffers at N=16/64, and the static argument: with W_v zero the attention block contributes exactly +0.0, verified `forward() == x` BITWISE — for ALL buffers); zero **W_q/W_k** ⇒ row o's weights are BITWISE-uniform over its o+3 visible columns {sink, BOS, bytes 0..o} (the uniform causal blend), and the §8a closed-form predictor agrees with **264/264** fresh-buffer observations on BOTH matrices (uniform 16/64 ×100 → 0 exact, all-FF 1/1, all-00 1/1, wave-1 BUF 1/1, bit-lane 0/30, tie-family 0/31) | families + tie constructions; see ZKO for the theorem |

**The closed form (battery-retest §8a) — now a theorem + a measured fp
boundary.** Z3 proves (ZKO1 per row, ZKO2 globally): in exact rational
arithmetic the uniform-blend read of a lane is byte-exact **iff** every
row o with own bit 0 satisfies `2·prefix(o) < o+3`, where `prefix(o)` =
popcount of the lane bit over rows 0..o — as a biconditional over BV64
lane words, quantified over all lane words and all lengths n ∈ [0,64]
(the 8 lanes are independent, so the buffer statement is the conjunction
of its 8 lane statements; the monolithic 8-lane encoding ZKO5 is
solver-limited, the per-lane theorem is what carries it).
Ground instances: wave-1's own BUF survives (all 8 lanes, ZKO3); the
`[1]·63+[0]` buffer is refuted at row 63 (ZKO4).

The fp32 boundary, measured (R4):

* **Non-tie rows can never flip**: the computed blend value differs from
  the exact rational by ≤ 7.9e−8, while any non-tie row is ≥ 1/(2·67) ≈
  7.5e−3 away from the 0.5 threshold — five orders of margin.
* **Exact ties** (`2·prefix == o+3`, real value exactly 0.5): fp32
  evaluates `k·fl(1/(2k))`, which lands at, just above, or just below 0.5
  depending on o (measured over o = 3..63 odd: min 0.49999976, max
  0.50000018; 24/31 tie rows decode wrong, 7 decode right). Where it
  rounds < 0.5 the tie row decodes CORRECTLY while the integer predictor
  says fail — i.e. **the predictor is conservative at ties and never
  anti-conservative** (a row it passes is fp-robustly correct). This
  sharpens the battery's 291/291: those buffers contained no adversarial
  ties (and the constructed tie FAMILY still agrees buffer-level 31/31 —
  the tie buffers fail at earlier rows regardless).

## PART Z — Z3 (validity by unsat; AXIOM P1 named where used)

See `proof_wave1.json` `z3.lemmas` for the full tally (name / status /
seconds). Result: **13/25 PROVEN by unsat + 9/9 ground decisions OK; 3
solver-limited** (ZW3b, ZW7, ZKO5 — each cross-covered below). silu
saturation is AXIOM P1 (proved in `interp_proof.py` L1), and ZW2's ramp
semantics are P1 applied to integer pre-activations (the `proof_2mlp.py`
pattern).

| lemma | theory | statement |
|---|---|---|
| ZW1 | FP64, BV16 | `fl(fl(v·1e6)·fl(1e−6)) == v` EXACTLY for ALL v ∈ [0,511] (every add-column raw sum) |
| ZW1b | FP64, BV8 | the up-arg assembly `fl(fl(fl(u·S)+v·S)+c·S) == fp(S·(u+v+c))` EXACTLY for all byte triples |
| ZW2 | FP64 + Int | the carry arg construction exact (BV16); with P1 ramp semantics the mid write is `(d)_+·1e4`, so `[write>0.5] == [d≥1]`; the d==0 edge writes exactly 0 |
| ZW3 | FP64, BV32, Int | `fl(u·1e6)` exact ∀ halves (PROVEN); the recombine sum < 2^53, every add exact (PROVEN); the mod-2^32 congruence `al·bl + 2^16(al·bh+ah·bl) == a·b` — **solver-limited** (32×32 BV blast, the A1-table precedent; cross-covered by the Lean `mul_decompose` theorem in INTERP_PROOF.md + ZW3c + W3's exhaustion) |
| ZW4 | Int | \|d\| ≥ 1 ⇒ every zd arg magnitude ≥ 9990 ≥ 37 (P1 region) ⇒ the triple is exactly linear/dead |
| ZW5 | FP64 | the bit-product round-trip exact at both bit values |
| ZW6 | FP64, BV5 | the shift round-trip exact ∀ n ∈ [0,31] |
| ZW7 | FP64, BV32 | `fl(fl(p·1e6)·fl(1e−6)) == p` for ALL p ∈ [0,2^32) — **solver-limited** (300 s unknown; cross-covered by W3's FULL 2^32 outer-product exhaustion, dust 0.0 on the reachable product domain, the A1-table precedent); with ZW3a + the IEEE exact-product argument it would make every half-product contribution exact ∀ pairs |
| ZR1 | Real (nlsat) | the alpha sizing: `alpha_for(2n, 60/√(2n+8))² · n · (2n+8)^(−1/2) == 60` exactly in real arithmetic, ∀ n_freqs ∈ [1,32] (the post-scale rotary self-score is exactly ROPE_SCALE; the fp32 self-score is measured 60 ± 3e−5 in R3) |
| ZKO1 | BV64 + Int | per-row biconditional: `decode(row o) == own ⇔ (own==1 ∨ 2·prefix < o+3)` for every lane word, every n ≤ 64, every row |
| ZKO2 | BV64 + Int | **the global iff**: all rows decode ⇔ every 0-bit row satisfies `2·prefix < o+3`, ∀ lane words L, ∀ n ∈ [0,64] |
| ZKO3 | ground | wave-1's own BUF (bytes 0..63): all 8 lanes decode-to-own — decided |
| ZKO4 | ground | `[1]·63+[0]`: the survival claim is refuted (row 63: pop 63, 126 ≥ 66) — decided |
| ZKO5 | 8×BV64 + Int | the buffer biconditional composes: buffer survives ⇔ all 8 lanes survive — **solver-limited as a monolithic check** (300 s unknown; logically immediate from ZKO2 by conjunction over the 8 independent lanes, which is what the 8 ZKO3 ground instances exercise) |

## Gaps (stated, per the honesty rule)

1. **The transcendental boundary** (as everywhere in the arc): silu
   saturation is AXIOM P1 (`interp_proof.py` L1); the zd d=0 constant is
   the measured torch `silu(10)+silu(−10)` (4 ulps from real 10·tanh(5)).
2. **READ buffers longer than 4096** are covered by the R3 ladder only up
   to N=4096 (empirically byte-exact to 20,000 in
   `docs/FP32_ROPE_HEAD_REPORT.md`; the margin shrinks with N as the
   cross-gap does — 7.51 logits at N=4096 — and no ∀-bound past 4096 is
   claimed here).
3. **The fp32 tie rows** of the closed form (R4): predictor-conservative,
   measured over constructed ties o=3..63; no SMT proof of the fp32
   rounding direction at ties (it is a property of `k·fl(1/(2k))` per o,
   enumerable but implementation-defined — the exact-arithmetic iff is
   what ZKO proves).
4. **The matrix FFN is not the deployed cell**: the two down-reassembly
   divergences + the spare1 collision (Part W, honest scope) are facts
   about the wave-1 instrumentation substrate; the deployed cells keep
   their own (battery-verified) semantics.
5. **Three solver-limited Z3 entries** (unknown ≠ refuted; the coverage
   table's documented shape): ZW3b (32×32 BV congruence — same hard-SAT
   class as A1's MUL entry; Lean's `mul_decompose` + ZW3c + W3 cover it),
   ZW7 (the 2^32-domain fp64 round-trip — W3's full outer-product
   exhaustion measured dust 0.0), ZKO5 (the 8-lane monolith — immediate
   from ZKO2 per lane).
6. **CAM/dispatch components** of the registry are outside this wave (A4
   scoped to build_alu_ffn + build_read_head); their battery rows stand.
