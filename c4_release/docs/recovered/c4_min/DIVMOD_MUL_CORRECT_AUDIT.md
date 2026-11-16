# Two width-for-depth levers on single-step divmod's MULTIPLY + CORRECTION

`divmod_mul_correct_audit.py` MEASURES how much two width-for-depth levers shrink
the two heaviest serial stages of single-step full-32-bit divmod — the `q·b`
verify-MULTIPLY and the CORRECTION — while staying BYTE-EXACT. Companion to the
radix/attention-CAM decode work (`div_radix256_*`, `div_kb_lookahead`,
`mul_lookahead`); this file focuses ONLY on the multiply + correction stages.

MEASURE-ONLY, memory-safe: the gadgets are modelled at the INTEGER level (the
exact value the proven byte-exact SwiGLU emitters compute) plus explicit fp32
relu-argument headroom accounting (`RELU_S·max_arg < 2²⁴`, `RELU_S=200`) — the
same discipline `mul_bakeoff` / `mul_byte_carrysave` / `div_kb_lookahead` use.
NO full-model densify (the `div_radix256` *table*-variant forward OOMs at 85 GB;
this stays at **15 MB peak RSS**). Run: `python -m c4_min.divmod_mul_correct_audit`.

## LEVER A — carry-save / wider multiply + REDUNDANT-form compare

Build `q·b` as 64 nibble partial products (`a_i·b_j ≤ 225`), split low/high
nibble into 18 weighted carry-save columns (the `mul_lookahead` `cols<256` form,
worst column 119). The verify only needs the SIGN of `q·b ≤ a < (q+1)·b`, so we
compare in redundant form.

**Byte-exact: 112,388 / 112,388** candidate comparisons (whole battery ×
{q, q±1, q+2, q/2, 2q, q+100, 3q+7}, INCLUDING candidates whose product overflows
2³²), for BOTH compare variants:

| compare variant | depth (blocks) | byte-exact | note |
|---|---:|---|---|
| baseline (chunked-11bit mul + normalized compare) | ~12 | — | reference |
| V1 canonicalize `q·b` (KS resolve) + binary-borrow compare | **15** | 112388/112388 | *worse* — full canonicalize is not free |
| **V2 SIGNED carry-save compare (BEST)** | **8** | 112388/112388 | signed diff, 1 signed round-1, log-depth sign prefix |

**Multiply+compare depth: 8 (V2) vs ~12 baseline.** WIDTH: 18 columns × ~a few
hundred units — trivially within every stock Qwen inter (0.5B 4864 … 32B 27648).
fp32: widest staircase arg `RELU_S·240 = 48000` = **0.286 % of 2²⁴**, fully
fp32-exact (prefix lanes are 0/1). **0 fp64.**

### The load-bearing subtle claim — verdict

"The carry-save comparison is byte-exact WITHOUT a final carry-propagate" is
**TRUE but NOT free**, and V1 vs V2 shows exactly why:

- **V1 (canonicalize first):** to make the inter-column carry BINARY (the only
  form a clean Kogge-Stone binary prefix accepts) you must round-1 + G/P + KS +
  apply the whole `q·b` to canonical digits, THEN a second borrow prefix. That is
  15 blocks — *deeper* than baseline. A naïve ripple canonicalize is even worse:
  measured up to **8 serial round-1 passes** for a real product like
  `0xFFFFFFFF·3` (a long chain of 15-columns ripples one column per pass). So the
  "just don't normalize" hope, done this way, LOSES.
- **V2 (signed carry-save, the real win):** form the SIGNED difference
  `D[c] = a_nib[c] − colX[c]` directly (no normalize of `q·b`), do **ONE signed
  round-1** (residue `r∈[0,15]`, borrow `q∈[−16,0]`), then read the sign as the
  most-significant nonzero canonical digit via a **log-depth sign prefix**
  (`⌈log₂18⌉ = 5` stages). Byte-exact 112388/112388, incl. an adversarial
  3M-pair search for a top-sign≠value-sign counterexample (0 found). This DOES
  avoid a full binary carry-propagate of `q·b` — but it STILL costs 1 signed
  round-1 + a 5-stage sign prefix. **Not zero extra depth.** Net: 8 blocks, −4 vs
  baseline. The claim holds only in this precise, still-log-depth form.

## LEVER B — rough estimate (±k) + wide exact (k+1)-way correction

A one-sided reciprocal estimate `q_est = a // b_hi` (`b_hi` = b rounded up to
`est_bits` significant bits, so `q_est ≤ q_true`), then a `(k+1)`-way EXACT
select reading the residual `a − j·b` for `j∈[q_est, q_est+k]` (CLAMPED to
`j < 2³²` — a real correctness guard: a lane ≥2³² wraps), picking the largest
non-negative. **Byte-exact 22,993 / 22,993 at every estimate width.**

| est_bits | k (error) | lanes (k+1) | fits 0.5B(4864) | 14B(13824) | 32B(27648) |
|---:|---:|---:|:--:|:--:|:--:|
| 32 | 0 | 1 | ✓ | ✓ | ✓ |
| 16 | **1** | **2** | ✓ | ✓ | ✓ |
| 14 | 15 | 16 | ✓ | ✓ | ✓ |
| 12 | 207 | 208 | ✓ | ✓ | ✓ |
| 10 | 3 577 | 3 578 | ✓ | ✓ | ✓ |
| **8** | **64 775** | **64 776** | ✗ | ✗ | ✗ |
| 6 | 527 519 | 527 520 | ✗ | ✗ | ✗ |
| 4 | 1 798 855 | 1 798 856 | ✗ | ✗ | ✗ |

### The depth-saved vs width-blown tradeoff — verdict

The correction is genuinely **1–2 wide blocks** regardless of k (it forms all
k+1 residual signs in parallel — width, not depth, grows with k). But k is set by
the estimate quality, and the width→depth trade is STARK and monotone:

- A **precise** estimate (16-bit reciprocal, k=1) → 2-lane correction fits every
  stock Qwen — but the estimate itself costs the reciprocal-multiply depth.
- A **rough** estimate (8-bit reciprocal, k≈65k) → the `(2k+1)`-way correction
  bank **exceeds every stock Qwen inter** (65k > 27648). Exactly the "width blown"
  failure the honesty gate warned about. So Lever B does NOT let you make the
  estimate arbitrarily rough: the sweet spot is a ~16-bit reciprocal (k=1), a
  2-lane correction — the correction replaces an iterative refine loop, not the
  estimate.

The brief's "fp32 ±43 / fp64 ±1" reciprocal: a FULL 32-bit reciprocal
`floor(2³²/b)` already gives k∈[0,1] even at fp32 mantissa; the large ±k only
appears when you deliberately keep fewer reciprocal bits to save estimate depth.

## Combined A+B + single-step divmod floor

| stage | today | Lever A+B best | byte-exact |
|---|---:|---:|:--:|
| `q·b` verify MULTIPLY (chunked 11-bit) | ~6 | — | — |
| correction / iterative refine | ~7 | — | — |
| **multiply+correction critical path** | **~13** | **10** | ✓ |

- Lever A (signed carry-save verify+compare) = **8 blocks** (was mul ~6 +
  compare ~6 = ~12).
- Lever B (k=1 reciprocal → 2-lane wide correction) = **2 blocks**, fits every
  stock Qwen inter.
- **Combined multiply+correction critical path = 10 blocks (vs ~13), ≈3 saved.**

Single-step divmod baseline ≈41 tied layers; these two stages are ≈13 of it, so
cutting them to ≈10 lowers the floor by ≈3 → **single-step divmod floor ≈38 tied
layers** from the multiply+correction contribution alone (radix/CAM decode is the
sibling agent's lever and stacks on top).

## Honest caveats

- The ≈3-block multiply+correction saving is **modest**, not the ~5× the brief
  feared/hoped — because the redundant-form compare, done byte-exact, still needs
  a log-depth sign prefix; it is not free.
- WIDTH is never the binding constraint for Lever A or the k≤~3.5k Lever B
  correction (all ≪ stock inter); DEPTH is. A rough (≤10-bit) Lever B estimate is
  the ONE place width blows the budget — reported, not hidden.
- All depths are conservative constructed critical paths (each materialised
  intermediate = a block boundary, per `MUL_LOOKAHEAD.md`); all byte-exact counts
  are on the executed construction (the algorithm runs, it does not peek at the
  reference).
- Golden `174ece66` untouched — this file is pure measurement, off the build path.
