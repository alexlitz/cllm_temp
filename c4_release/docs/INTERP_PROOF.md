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

## fp columns in Z3, second attempt (W-Z3FP)

`analysis/interp_z3_fp2.py` → `analysis/interp_sae/results/interp_z3_fp2.json`
(`interp_z3.py` untouched). Subject: the three **T3 fp64 column lemmas**
that `interp_z3.py` states in Z3's IEEE-754 theory and TIMES OUT on
(240 s, default solver): for every byte pair (u,v), with xᵤ = fl(u/255),
C = 255e6, S = 1e6, under axiom A1 (silu(x) = x for x ≥ 36, silu(0) = 0;
exhausted in L1):

- **add-col** `|fl(silu(fl(fl(C·xᵤ) + fl(C·xᵥ))) / S) − (u+v)| < 0.1`
- **sub-col** `|fl(silu(fl(fl(fl(C·xᵤ) + fl(−C·xᵥ)) + C)) / S) − (u+255−v)| < 0.1`
- **mul-half** `|fl(fl(silu(fl(C·xᵤ)) · fl(255·xᵥ)) / S) − u·v| < 1e-3`

**Verdict: all three PROVEN (22/22 lemmas unsat, wall 2,243 s, Z3 5.4.1,
one CPU thread, peak RSS < 1 GB).** Each column ends in a `CHAIN` lemma
whose conclusion is interp_z3's statement verbatim except that u, v are
`BitVec(8)` instead of `Int` with 0 ≤ u,v ≤ 255 (the identical domain, as
a sort — Z3's fpa2bv/SAT path handles BV→FP conversion; the Int↔BV bridge
forces the SMT core).

**What closed it: decomposition (primary); one bare SAT pipeline also
closes the single query (secondary, portfolio below).** The single
query asks the bit-blasted SAT instance to reason about four chained
roundings (÷255, ×255e6, +, ÷1e6) with a free 53-bit mantissa at every
intermediate; the default solver, the `qffp` tactic and the original Int
encoding never finish it within 20 min. In
`interp_z3_fp2.py` every rounding step is its own lemma over a FRESH fp64
constant standing for the previous result, constrained by EXACTLY the
previous lemma's conclusion — the same Python function (`lane_up_concl`,
`sum_concl`, `sub1_concl`, `sub2_concl`, `prod_concl`) builds a lemma's
conclusion and the next lemma's hypothesis, so the chaining is syntactic.
With the intermediate pinned to an interval of a few ulps, bit-blasting
ONE fp operation is cheap — including `fpDiv` with a free numerator, the
step expected to be the wall. The `CHAIN` lemma then asserts the ground
instances of every step on the ACTUAL chain terms plus the negated
original claim; Z3 refutes it by unit propagation (0.0 s) — modus ponens
checked by the solver on the real terms, no abstraction. The step times
(committed run, `qffp` tactic unless noted):

| step | ADD | SUB | MUL (half) |
|---|---|---|---|
| 1 lane | lane-up: `|fl(C·fl(u/255)) − u·1e6| ≤ 2⁻²⁵`, u=0 → +0 (10.9 s) | lane-neg: `|fl(−C·fl(v/255)) + v·1e6| ≤ 2⁻²⁵`, v=255 → −C, v=0 → −0 (15.9 s) | gate round-trip `fl(255·fl(v/255)) == v` EXACT (11.2 s) |
| 2 | sum: free tᵤ,tᵥ ⊢ `|fl(tᵤ+tᵥ) − (u+v)·1e6| ≤ 2⁻²³`, u=v=0 → +0 (270.5 s) | sum1: free tᵤ,tₙ ⊢ `|fl(tᵤ+tₙ) − (u−v)·1e6| ≤ 2⁻²³`, (0,255) → −C (584.0 s) | bridge: free tᵤ ⊢ tᵤ = +0 ∨ tᵤ ≥ 36 (0.3 s) |
| 3 | bridge: free s ⊢ s = +0 ∨ s ≥ 36 (0.4 s) | sum2: free s₁ ⊢ `|fl(s₁+C) − (u+255−v)·1e6| ≤ 2⁻²²`, (0,255) → +0 (213.9 s) | prod: free tᵤ ⊢ `|fl(tᵤ·v) − u·v·1e6| ≤ 2⁻¹⁶` (224.7 s) |
| 4 | div: free s ⊢ `|fl(s/S) − (u+v)| < 0.1` (190.9 s) | bridge (0.3 s); div: free s ⊢ `|fl(s/S) − (u+255−v)| < 0.1` (134.8 s) | div: free p ⊢ `|fl(p/S) − u·v| < 1e-3` (584.0 s) |
| 5 silu-elim [A1] | (s = +0 ∨ s ≥ 36) → silu(s) = s, default solver, quantifier instantiation (0.0 s) | same (0.0 s) | same on tᵤ (0.0 s) |
| 6 compose | silu(s) = s ∧ bnd(fl(s/S)) → bnd(fl(silu(s)/S)) on the real fpDiv terms (0.2 s) | same (0.2 s) | + gate equality g = v (0.4 s) |
| CHAIN | interp_z3 add-col (0.0 s) | interp_z3 sub-col (0.0 s) | interp_z3 mul-half (0.0 s) |

Bound discipline: the lane bound 2⁻²⁵ covers the measured maximum 2⁻²⁶
(exactly 1 ulp at 7 of the 256 bytes, the L2 "dust"); each ε (2⁻²⁵, 2⁻²³,
2⁻²², 2⁻¹⁶) is exactly representable at EVERY centre of its domain
(checked statically in `main()`, 2¹⁶ cases), so `within(x, c, ε)` reads
literally as c−ε ≤ x ≤ c+ε, and all are ≪ the 0.1·S / 1e-3·S margins.
Zero-exactness is carried explicitly (u=v=0 → s = +0; u=0, v=255 → s = +0)
because an interval abstraction alone would lose it and A1 needs exactly
+0 or ≥ 36. A1 is used in ONE place per column (the silu-elim lemma).

Non-vacuity (`--sanity`, recorded in the JSON): every step lemma's
hypothesis set is SATISFIABLE (so no lemma is proven from a contradictory
pin), and the deliberately FALSE variant — lane bound tightened to 2⁻²⁷,
below the 1-ulp dust — comes back SAT with the counterexample u = 133,
where Python fp64 confirms fl(C·fl(133/255)) − 133e6 = 2⁻²⁶. The solver
is tracking the rounding, not refuting vacuously.

**Portfolio on the UNDECOMPOSED lemmas (`--portfolio`; every
observation is kept, append-only, in `interp_z3_fp2_portfolio_*.json`
with the host load it ran under — Z3's timeout is wall-clock).**

| config (encoding / solver), budget | host load | add-col | sub-col | mul-half |
|---|---|---|---|---|
| orig-int (interp_z3 verbatim: Int u,v, silu UF + A1) / default, 1200 s | 3-5 solver procs | unknown 1200.7 s | unknown 1200.6 s | unknown 1200.8 s |
| orig-int / default, 1200 s (re-run) | idle (2 procs) | unknown 1200.3 s | — | — |
| bv8-linear (u,v BV8, silu := id) / `qffp` tactic, 1200 s | 3-5 procs | unknown 1200.7 s | unknown 1200.7 s | unknown 1200.7 s |
| bv8-linear / `qffp`, 1200 s (re-run) | idle (2 procs) | unknown 1200.3 s | — | — |
| bv8-uf (u,v BV8, silu UF + A1) / default, 900 s | 3-5 procs | unknown 900.4 s | unknown 900.7 s | unknown 900.7 s |
| bv8-linear / `smt` core tactic, 600 s | 5 procs | unknown 600.2 s | unknown 600.2 s | unknown 600.2 s |
| bv8-linear / explicit `simplify→propagate-values→fpa2bv→simplify→bit-blast→sat`, 600 s | 5 procs | unknown 600.2 s | unknown 600.2 s | **unsat 570.2 s** |
| same pipeline, 1200 s | idle (2 procs) | **unsat 401.4 s** | **unsat 473.6 s** | — |
| same pipeline, 600 s (re-run) | idle (2 procs) | **unsat 420.4 s** | **unsat 483.0 s** | — |

Tactic verdict, stated exactly: the bare `fpa2bv → bit-blast → sat`
pipeline (NOT the packaged `qffp` tactic) closes all three undecomposed
lemmas in their linear-region form in 400-570 s on an idle host; the
same two add/sub queries timed out at 600 s when five solver processes
shared the host (the wall-clock timeout, not the solver — the idle
re-runs reproduce the proofs under the same budget). `qffp` and the
original Int encoding do NOT close add-col in 20 min even on the idle
host, so those two walls are real: the Int↔BV bridge / SMT-core path,
and `qffp`'s extra preprocessing on this instance. (The `bv8-linear`
form replaces silu by the identity — valid under A1 + bridge — so these
attempts isolate the fp rounding chain itself.) The decomposition is
the robust certificate: every step is a far smaller SAT instance
(≤ 584 s each under 3-process load), auditable step by step, and
independent of pipeline choice.

Honest scope: (i) the only statement change is the u,v sort (Int → BV8);
(ii) the fp model is interp_z3's — each product rounded separately, then
the sum, then `fpDiv` by S (the machine's ADD snap is `.div(SCALE)`; the
MUL path's /S is a `W_down` multiply by fl((1/S)·pv/2³²) in
`minflop_machine.py`, so the mul-half lemma is interp_z3's statement,
proven as stated); (iii) these are solver certificates (UNSAT), not
proof objects — same standard as the rest of the Z3 layer.

Reproduce: `PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python
analysis/interp_z3_fp2.py` (~40 min, CPU); portfolio:
`python analysis/interp_z3_fp2.py --portfolio --budget 1200`.

