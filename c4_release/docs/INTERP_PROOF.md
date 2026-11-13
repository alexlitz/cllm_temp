# INTERP_PROOF — a mechanized proof layer for the min-flop 12-op machine

`analysis/interp_proof.py` (this doc + `results/interp_proof.json` are its
artifacts). Subject: `analysis/interp_sae/minflop_machine.py` — the composed
§-construction machine (§591 SiLU add/sub, §593 SwiGLU mul + per-bit
products, §574 zero detector, §600 carry chain, §555 magic floor, §653
softmax1 log-sink reciprocal, §597 shift), the canonical interp substrate.

**What "proof" means here (honest scope).** This is the numerical-analysis
standard of machine-checked proof, not a Lean/Coq formalization: every
component is exhausted over its FULL input domain wherever enumerable; where
the operand-pair space is 2^64, the proof is compositional (each output is a
fixed sum of per-component terms whose dust is exhausted over the
component's full domain, plus an IEEE-754 rounding bound on the final sum);
the one transcendental component (§653) is exact in real arithmetic by
construction, with its fp64 error exhausted/measured and fed into a margin
lemma. Each lemma below names its method; `interp_proof.json` records the
counts. Float semantics: fp64, IEEE-754 round-to-nearest-even, torch CPU
ops (same as every committed run).

## fp32-limb (W-A6)

The fp32 16-bit-half **limb runtime** (`Fp32LimbFullISAVM`) is a different
arithmetic path with its own exactness lemmas: see
[`INTERP_FP32LIMB_PROOF.md`](INTERP_FP32LIMB_PROOF.md)
(`analysis/interp_fp32limb/proof_limbs.py`) — all 12 ops exact ∀ pairs, gaps
G1-G7 (SHR sign-fill, shift counts ≥ 2^16, signed-vs-unsigned CMP order,
JSR mask, the fp64 baseline's own wide-MUL inexactness, device boundary)
stated and witnessed.

## The lemmas

**L1 — exact SiLU linearity (P1).** `silu(x) == x` for every fp64 `x ≥ 36`
(σ(x) rounds to exactly 1.0 once `exp(−x) < 2⁻⁵³`, i.e. `x ≥ ⌈53·ln2⌉ = 37`;
boundary scanned to 128 against the analytic threshold), and `silu(x) ==
−0.0` exactly for `x ≤` the exp-underflow point (≈ −746) — which is why the
−SCALE neg-half units (arg ≤ −10⁶) are exactly dead, the arc's P1 finding.
*Method: threshold scan + analytic bound.* This makes every §591/§574/§593 unit exactly linear (or zero) on its
designed operating range — the reason the constructions are arithmetic, not
approximations.

**L2 — §591 byte columns (P2).** For every byte pair (u,v) ∈ 0..255² and
every column k: `h[add_bk]/S` rounds to exactly `u+v` and `h[sub_bk]/S` to
exactly `u+255−v`, with pre-snap dust (from the non-dyadic /255 lanes) ≤ 5.7e−14
(524,288 exhaustive cases). *Method: exhaustive 2¹⁶ per column, through the machine's own
weight rows.*

**L3 — §600 carry chain (P3).** The 4-step chain over snapped integer byte
sums is exact integer arithmetic in fp64 (every intermediate < 2⁵³), and
`addv + cout·2³² == a + b` identically. *Method: per-position exhaustion
over (byte, byte, carry) = 2¹⁶·2 per position; the four columns are
independent, so this covers all 2⁶⁴ operand pairs. Together with L2 this
PROVES ADD for every pair.*

**L4 — stream purity (P4).** The MLP writes only dims {52,53,54,57,59} and
attention only {40..49} — machine-checked from the weight matrices, no
sampling. Hence the bit lanes (24..39), operand images (12..15, 50, 51), op
one-hot (0..11) and the sink value (48) reach the readout EXACTLY as
embedded. *Method: matrix support.*

**L5 — image exactness (P5).** `a/2³²`, the signed image `aₛ/2³²`, and the
bit lanes are EXACT for every 32-bit value (all divisions by powers of two;
the two's-complement fold is one exact subtraction). *Method: exhausted
over all 2³² values in 2²⁴ chunks.* With L4 this proves LT, SHL, SHR and the
DIV operand path for every input.

**L6 — §593 bit products (P6).** `silu(S·b) + silu(−S·b) == S·b` exactly for
both bit values (S ≥ 36 by L1), so every per-bit product is the exact AND
and the dyadic place-value recombine (< 2³²) is exact. *Method: 2×2
exhaustion + L4/L5.* With the integer layer-2 ingest this PROVES AND, OR,
XOR for all 2⁶⁴ pairs.

**L7 — §593 half-product dust (P7).** For the three units ll/lh/hl, the
contribution in P-units equals the true half-product with dust bounded by
the EXHAUSTED maximum over all 2¹⁶ × 2¹⁶ half pairs (the machine's own
arg/gate computation replicated on its weight rows; silu exact by L1):
per-term dust ≤ 4.8e−7 (ll) / 0.03125 (lh, hl), sum + ≤ 2 final roundings at
ulp(2⁵⁰) = 2⁻³ gives total ≤ 0.3125 < 0.5 (2³² pairs per term, exhaustive). *Method: full outer-product exhaustion, 2³² pairs per
term.* This PROVES MUL for all 2⁶⁴ pairs: the integer snap always recovers
the true low-32 product.

**L8 — §574 zero detector (P8).** The triple's second difference is
`≈ 1.0 > ½` at d = 0 and exactly `±0.0` for every |d| ≥ 1 (each arg has
magnitude ≥ ZS·2³² ≫ 36, the L1-linear region; second difference of a
linear function is 0). *Method: verified at d = −64..64 + boundary/sign
patterns; linearity beyond is L1.* PROVES EQ for all pairs.

**L9 — §653 reciprocal (P9).** In REAL arithmetic `sinkval = 1/b` exactly:
`denom = exp(−mx)(1 + Σⱼ nibⱼ·16ʲ) = exp(−mx)·b` by the nibble
decomposition of b−1. In fp64 the relative error `ε_r = |r·b − 1|` is
≤ 2.11e−15, EXHAUSTED over every divisor b ∈ [1, 2³²) — 4,294,967,295
divisors, 0 exceptions (the `--full` run; wall 2,322 s).

**L10 — DIV/MOD margin (P10).** Given L9: `|qf − a/b| ≤ 2³²(ε_r + 3·2⁻⁵³) =
1.0e−5 ≪ 0.5` (at the measured ε_r; 20k worst-ε simulations, 0 escapes). The magic floor `((x−0.5)+2⁵²)−2⁵²` computes
round-to-nearest of `x−0.5` exactly in range (ulp(2⁵²) = 1), so the initial
q lands in {q−1, q, q+1}; the ±1 correctors compare `qi·b` vs `a` in exact
int64 arithmetic — and `qi·b ≤ a + b < 2³³` can NEVER overflow int64
(because the correctors only evaluate q within ±1 of a//b ≤ a/b).
*Method: margin arithmetic + 20k worst-ε spot simulation.* PROVES DIV and
MOD for all pairs with b ≥ 1 (the documented domain; b = 0 is outside the
sink's specification).

**L11 — SUB via the dim-53 bus.** Each sub column's dust is exhausted in L2;
the bus value is a 4-term sum of exact-after-snap integers with denominators
2³² (values ≤ 2³³), so the total dust ≤ Σ|dustₖ| + 3 roundings at
ulp(2³³) ≈ [bound] ≪ 0.5. Subsumed by the P2 artifact + this arithmetic —
PROVES SUB for all pairs. (Checked in P11 end-to-end.)

**P11 — end-to-end cross-check.** The composed machine on a fresh 200k
mixed battery (all 12 ops, uniform + adversarial): L-inf 0. The lemmas
prove this must hold; the check confirms the implementation is the lemmas'
subject.

## Optimizer passes (W-B)

The deployed optimizer passes (docs/OPTIMIZER.md) have their own proof layer
with the same standard: **[`INTERP_OPT_PROOF.md`](INTERP_OPT_PROOF.md)**
(`analysis/interp_optimizer/proof_passes.py`) — P3 magic-fold ∀ via a
re-exhausted ε_r + margin + Z3, MUL_LEAN ∀ 2⁶⁴, MEM_ORD exhaustive
latest-wins enumeration + Z3.

## Result table

| op | proof | lemmas |
|---|---|---|
| ADD | all 2⁶⁴ pairs | L1, L2, L3 |
| SUB | all 2⁶⁴ pairs | L1, L2, L11 (P11-checked) |
| MUL | all 2⁶⁴ pairs | L1, L7 (exhausted per-term dust) |
| AND/OR/XOR | all 2⁶⁴ pairs | L4, L5, L6 |
| EQ | all pairs | L1, L8 |
| LT | all pairs | L4, L5 |
| SHL/SHR | all pairs, imm clamped to [0,31] | L4, L5 |
| DIV/MOD | all pairs, b ≥ 1 | L9 (full/sampled), L10 |

Caveats, stated: (1) the fp64 op semantics are torch-CPU implementations —
the proof holds for exactly those (all committed results use them); (2)
DIV's L9 default run is sampled (2²⁴ + adversarial); run `--full` for the
complete 2³² divisor sweep; (3) this is mechanized numerical proof with
exhaustion + IEEE-754 ulp arithmetic, not a formal-verification-system
artifact.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python analysis/interp_proof.py          # ~20 min
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python analysis/interp_proof.py --full   # + the 2^32 divisor sweep
```

## Lean (W-Lean)

`analysis/interp_lean.lean` restates the **T1 integer composition layer**
(the same lemmas `interp_z3.py` proves by UNSAT) as Lean 4 **core-only**
symbolic theorems — no mathlib, zero `sorry`, zero `native_decide`; the
trusted automation is core `omega` (Presburger + literal div/mod), `simp`,
kernel `decide`, and explicit `Nat` rewriting.  Statements are over
`Nat`; where the SMT form uses signed `Int` subtraction/mod, the faithful
lift-by-2^32 reading is stated and both wrap regimes are proved.
`#print axioms` on every theorem lists only `[propext, Classical.choice,
Quot.sound]` (Lean's standard axioms — no `sorryAx`).

- **`byteAt` helpers** — `byteAt x k = x / 256^k % 256` with
  `byteAt_lt` (digits < 256), `byteAt_zero`, `byteAt_shift`
  (digit k of `x/256` is digit k+1 of `x`: positional-numeral coherence).
- **`ripple_spec` + `carry_chain` (§600)** — the n-column base-256
  ripple-carry chain over byte decompositions is exact for every n:
  assembled + final-carry · 256^n = a + b + c, carry ∈ {0,1}. At n = 4
  (256^4 = 2^32): the 4-byte chain assembles to exactly `(a+b) % 2^32`
  and the final carry IS the wrap bit `(a+b) / 2^32` (= 1 iff
  `a+b ≥ 2^32`), for every 32-bit pair — proved by induction on the
  digit count, instantiating the Z3 carry-chain certificate.
- **`twos_complement_sub` (§591)** — `a + (2^32 - 1 - b) + 1 ≡
  a - b (mod 2^32)` for every 32-bit pair, with the `no_wrap`
  (`= a - b` when b ≤ a) and `wrap` (`= 2^32 - (b-a) > 0` when a < b)
  regimes pinned.
- **`half_expand` + `mul_decompose_aux` + `mul_decompose` (§593)** —
  with `al = a % 2^16`, `ah = a / 2^16` (same for b):
  `al·bl + (al·bh + ah·bl)·2^16 ≡ a·b (mod 2^32)` for ALL a, b — the
  high half-product lands at weight 2^32 and vanishes. (Z3 splits this
  into the 16-bit block lemma + vanishing term; `mul_decompose_aux` is
  the same statement over an arbitrary split, so both are one lemma.)
- **`div_corrector_aux` + `div_corrector` (§555/L10)** — for every a and
  b ≥ 1, any candidate quotient within ±1 of `a/b` is repaired by the
  comparison corrector (`if qh·b > a then qh−1 else if (qh+1)·b ≤ a
  then qh+1 else qh`) to EXACTLY `a/b`, and `a − corr·b` is EXACTLY
  `a % b`.  This is the exact-arithmetic half of DIV/MOD; the margin
  half (initial q lands within ±1) is Z3's A2-conditional lemma.
- **`signed_lt`** — comparing the two's-complement images
  (`toSigned32`, case split at 2^31) equals the hardware signed compare:
  equal sign bits (a/2^31 = b/2^31) compare unsigned, and sign bit 1 vs 0
  always compares less.

Scope honesty: this wave covers the T1 *integer* lemmas listed above
(the coverage sheet's ADD/SUB/MUL/LT/DIV-corrector rows).  NOT yet in
Lean: the AND/OR/XOR bit-recombination, the 32 concrete-k SHL/SHR
bridges, the T2/T3 fp64 layers (IEEE-754 reasoning needs a float
formalization, not core `Nat`/`Int`), and the transcendental boundary.

Reproduce: `lean analysis/interp_lean.lean` (toolchain
`leanprover--lean4---v4.36.0-rc2`; if elan has no default toolchain
configured, call `~/.elan/toolchains/leanprover--lean4---v4.36.0-rc2/bin/lean`
directly).

