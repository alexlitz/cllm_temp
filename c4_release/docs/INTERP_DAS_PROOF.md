# INTERP_DAS_PROOF — the DAS residual-replica machines, proven (wave W-A3)

`analysis/interp_das/proof_das.py` (this doc + `analysis/interp_das/results/
proof_das.json` are its artifacts). Subject: `analysis/interp_das/machines.py` —
the 11 DAS residual-replica machines (ADD_ripple, ADD_whole, MUL_half_orig/lean,
MUL_school_orig/lean, DIV_magic/fold, XOR_orig/lean, CMP_EQ) that
`das.py`/`run_das.py` run DAS on. This closes W-A3 of
`INTERP_PROOF_COVERAGE.md` — the flagged biggest gap: the machines were
battery-validated only (18/18 L-inf 0 vs deployed cells, ~8.3k cases); they are
now proven against their documented semantics.

**What "proof" means here (same honest scope as INTERP_PROOF.md).**
Machine-checked numerical proof, not Lean: every component is exhausted over
its FULL input domain wherever enumerable; where the operand-pair space is
2^64, the proof is compositional (per-component exhaustion + exact-integer /
dyadic IEEE-754 arithmetic for the sums — on these machines every intermediate
on the full domain is an integer < 2^53, so the compositions never round); the
transcendental part (the §653 sink) is covered by CITING the already-exhausted
axioms L1/L9 from `analysis/interp_sae/results/interp_proof.json` — those
sweeps are NOT re-run here. Each lemma names its method; the JSON records the
counts. Float semantics: fp64, IEEE-754 round-to-nearest-even, torch CPU ops
(same as every committed run). Oracles are independent pure-int schematics of
the documented semantics — `(a+b) mod 2^32`, `(a*b) mod 2^32` (16-bit split,
checked against Python bigints), `a//b`, `a XOR b`, `[a==b]` — never the
machine's own math.

**Two structural facts make these machines *exactly* provable** (unlike the
min-flop machine, whose byte columns carry 5.7e-14 dust from the /255 lanes):

1. The replica slots carry NATURAL integer values (bytes 0..255, halves
   0..65535, bits 0/1), so every SwiGLU unit's argument is either 0
   (`silu(0)=0` exactly) or ±SCALE·z with z ≥ 1, i.e. |arg| ≥ 1e6 — deep in
   the exactly-linear / exactly-−0.0 regions of cited L1 (`σ(x)` rounds to
   1.0 once `exp(−x) < 2⁻⁵³`). The products `1e6·z` and the divisions by
   1e6 are exact (1e6·z = 2⁶·15625·z with 15625·z < 2³⁰, and the dividend is
   a multiple of 1e6 with a representable quotient). Hence **pos ≡ x·y and
   neg ≡ −0.0 BITWISE** — zero dust, verifiable by `==` rather than margins.
2. Every downstream sum (carries, place-value recombinations, the DIV `hi`
   path) is over integers < 2^53 with dyadic scalings, so no rounding ever
   occurs; the comparisons in the ±1 correctors are exact int64.

## Headline table

Per machine: lemma | method (exhausted N=… / composition / conditional-on-axiom)
| result. All rows PASS in the recorded run; counts are in
`results/proof_das.json`.

| machine | lemma | method | result |
|---|---|---|---|
| ADD_ripple | L1 per-byte-column: `raw ≡ u+v+c`, `cout`, `res` bitwise | exhausted N=524,288 (4×(256²×2) through the machine's own A1.k fns) | ✅ 0 violations |
| ADD_ripple | L2 A2 recombination `out ≡ Σ res_k·256^k` | exhausted N=2^32 (all byte patterns) | ✅ 0 violations |
| ADD_ripple | L3 composition → `out = (a+b) mod 2^32` | composition (L1×4 + L2 + integer induction) | ✅ all 2^64 pairs |
| ADD_whole | L1 W1/W2 exact | exhausted 2×2^32 wrap-boundary lanes + IEEE-dyadic argument | ✅ all 2^64 pairs |
| MUL_half_orig/lean | L1 L0 halves | exhausted N=2^32 (both operand columns via b=a) | ✅ 0 violations |
| MUL_half_orig/lean | L2 hidden units pos ≡ x·y, neg ≡ −0.0 | exhausted: FULL 2^16×2^16 outer product per unit (8/4 units) | ✅ 0 violations per unit |
| MUL_half_orig/lean | L2b broadcast replication ≡ direct hfn | exhausted spot-identity N=2^16 rows × all units | ✅ bitwise |
| MUL_half_orig/lean | L3 ker(W_down) = span{e_pos − e_neg} | matrix fact (SVD + action) | ✅ rank 4 (8 units) / ker={0} (lean) |
| MUL_half_orig/lean | L4 composition → `out = (a*b) mod 2^32` | composition (integer sums < 2^50, dyadic) | ✅ all 2^64 pairs |
| MUL_school_orig/lean | L1 S0 bytes | exhausted N=2^32 | ✅ 0 violations |
| MUL_school_orig/lean | L2 hidden pp_ij ≡ byte products, neg ≡ −0.0, no cross-unit contamination | exhausted N=2^16 per unit (all 16 units, direct hfn) | ✅ 0 violations |
| MUL_school_orig/lean | L3 ker(W_down) | matrix fact | ✅ rank 16 (32 units) / ker={0} (lean) |
| MUL_school_orig/lean | L4 S2 column sums | composition (integers ≤ 260,100) | ✅ |
| MUL_school_orig/lean | L5 S3 carry chain | exhausted: full per-position (col × carry) grids, N≈2.1×10^8 | ✅ 0 violations |
| MUL_school_orig/lean | L6 S4 recombination | exhausted N=2^32 | ✅ 0 violations |
| MUL_school_orig/lean | L7 schoolbook induction → `(a*b) mod 2^32` | composition (P_{k+1} = P_k + col_k·256^k) | ✅ all 2^64 pairs |
| XOR_orig/lean | L1 B0 bit decompose | exhausted N=2^32 (both operand columns via b=a) | ✅ 0 violations |
| XOR_orig/lean | L2 hidden bit_i ≡ A_i·B_i (AND), neg ≡ −0.0 | exhausted N = the entire 2×2×32 domain (direct hfn) | ✅ 0 violations |
| XOR_orig/lean | L3 ker(W_down) | matrix fact | ✅ rank 32 (64 units) / ker={0} (lean) |
| XOR_orig/lean | L4 B2 algebra + B3 recombination → `a XOR b` | exhausted N=4 (B2, all bit pairs) + N=2^32 (B3) + composition | ✅ all 2^64 pairs |
| CMP_EQ | L1 `eqz > 0.5 ⟺ delta = 0` over the ENTIRE delta domain | exhausted N = 2^33−1 = 8,589,934,591 (every signed delta −(2^32−1)…2^32−1, through the machine's own C2 hfn @ W_down) | ✅ 0 violations; eqz(0)=0.99999999999999978, max\|eqz\| for d≠0 = 4.883e-04 (margin 0.4995) |
| CMP_EQ | L2 hidden zd1..zd3 match the designed series | exhausted (same sweep, per-unit bitwise: ≡args for d≥1, ≡−0.0 for d≤−1) | ✅ 0 violations |
| CMP_EQ | L3 C0 fold / C1 delta / composition → `[a==b]` | exhausted N=81 sign-edge lanes + composition (integers < 2^33) | ✅ all 2^64 pairs |
| DIV_magic/fold | L1 D1 nibbles of (b−1)&M32 | exhausted N=2^32 | ✅ 0 violations |
| DIV_magic/fold | L2 the sink ≡ the L9-exhausted implementation | conditional-on-cited-axiom: L9 (N=2^32−1 divisors) + op-identity + bitwise sample N=4,198,505 | ✅ bitwise on sample; ε_r = 2.1094237467877974e-15 cited |
| DIV_magic/fold | L3 qf margin `\|qf − a/b\| ≤ 2^32(ε_r+2⁻⁵³)` | conditional-on-cited-axiom (margin arithmetic) | ✅ 1.0014e-5 ≪ 0.5 |
| DIV_magic/fold | L4 D4 quantizer ≡ round-half-even(qf−0.5) / (qf) | exhausted N=99,870 boundary patterns + ulp argument (§555 axiom cited) | ✅ 0 violations |
| DIV_magic/fold | L5 exact int64 correctors → `q = a//b` | composition (integer case analysis; hi < 2^33 exact, monotone compares) | ✅ all (a, b≥1) |
| DIV_magic/fold | L6 end-to-end vs oracle `a//b` | battery N=600,128 lanes (near-multiples, small/pow2 divisors, b=0 lanes) | ✅ L-inf 0; magic: dec 0.0% / inc 4.5%; fold: dec 43.8% / inc 0.01% (both corrector paths exercised) |

Cross-checks recorded alongside: fresh mixed battery, all 11 machines vs
pure-int oracles (uniform + adversarial lanes, 100k–400k lanes each) — L-inf 0
everywhere; `machines.validate()` vs the DEPLOYED cells (byte-exact, 18
relations, 8,297 cases) — ALL 0. Recorded run: 51/51 lemmas PASS, wall
19,777 s (5.5 h; the two 2^32 B0 bit-decompose sweeps dominate), peak RSS
5,913 MB (< 6 GB), CPU-only, 4 threads.

## The transfer of L9 to this machine's sink (the one conditional step)

`machines.py`'s D2 computes, from the nibble slot: `logv = where(d>0,
log(POW16·d.clamp(1e-300)), −1e30)`, `mx = clamp(max(logv), 0)`,
`denom = exp(−mx) + Σ exp(logv−mx)`, `recip = exp(−mx)/denom`. The
L9-exhausted `minflop_machine.attn_sink` computes the same expression from
int-derived nibbles (the clamp is a no-op on the d>0 branch where d ∈ 1..15;
NEG = −1e30 and POW16 identical). proof_das exhausts the nibble slot over ALL
2^32 divisors (DIV L1: the floor-path nibbles are bitwise the int nibbles),
verifies the two implementations agree BITWISE (w lanes and recip) on a
stratified 4,198,505-divisor sample (uniform + every small/pow2/boundary
divisor),
and then CITES L9: |recip·b − 1| ≤ 2.1094237467877974e-15 for every
b ∈ [1, 2^32), exhausted over all 2^32−1 divisors in the `--full` run of
interp_proof. Given the window |qf − a/b| ≤ 1e-5, the §555 magic floor (exact
round-to-nearest of qf−0.5 on [−0.5, 2^51), ulp(2^52)=1) and the fold's
round-half-even put q0 ∈ {q−1, q} (magic) / {q−1, q, q+1} (fold), and the ±1
correctors close it in exact int64 arithmetic: `hard = q0·b ≤ a+b < 2^33` is
exactly representable (so the STE forward `soft + (hard−soft).detach()` equals
`hard` bitwise, verified), `to_i64(hi)` recovers it exactly, and the
compares `hard > a`, `hard + b ≤ a` are exact (round-to-nearest is monotone
and a, a±1 are representable at < 2^32). The 3-case analysis yields
q = q0 − dec + inc = a//b identically. D8's `where(b==0, 0, q)` makes b=0
return 0 exactly (outside the sink's documented domain; battery-checked).

## Hidden-site machines (the DAS ground truth)

The DAS study's "designed" hidden sites are exactly the MLP layers L1 (MUL_half),
S1 (MUL_school), B1 (XOR), C2 (CMP_EQ). proof_das proves the hidden-unit
activations equal their designed series over the component domains:

* MUL_half L1: `pos_c(x,y) = silu(S·x)·y/S ≡ x·y` and `neg_c ≡ −0.0` bitwise
  over the FULL 2^32 outer product per unit (8 units orig, 4 lean). The
  −SCALE half is *exactly* dormant (IEEE −0.0, sign bit set), and
  ker(W_down) = span{e_pos − e_neg} is exact — the "dormant but causally
  connected" channel of the DAS doc is provably exactly-dead in the forward
  value while remaining in the read matrix's kernel.
* MUL_school S1: all 16 byte partials ≡ u·v bitwise over all 2^16 byte pairs
  (direct hfn), neg ≡ −0.0, no cross-unit contamination.
* XOR B1: `bit_i_pos ≡ A_i·B_i` over the entire 2×2 domain per bit × 32 bits.
* CMP_EQ C2: over the whole delta domain — for d ≥ 1 the three units are
  BITWISE the designed linear series SiLU-identity (S(d+ε), S·d, S(d−ε)); for
  d ≤ −1 all three are BITWISE −0.0 (σ underflow); at d = 0 the second
  difference normalizes (by the W_down (1,−2,1)/K row, through the machine's
  own matmul) to eqz(0) = 0.99999999999999978 > 0.5, while max |eqz| over
  every d ≠ 0 is 4.883e-04 (measured over ALL 2^33−1 deltas; the fp64 dust of
  the h·W_down product at |d| ≈ 2^32, matching the ulp bound ≈ 3·2^33·2^−53 —
  margin to the 0.5 threshold: 0.4995).
* DIV has no MLP hidden site (its sink is a plain layer writing w + recip);
  the analogous series fact is the L2 op-identity transfer above.

## Honest gaps

1. **L1/L9/§555 are cited, not re-derived** (per the wave instructions): every
   DIV lemma is conditional on them. The transfer to `machines.d2` rests on
   op-identity + the 2^32 nibble exhaustion + a ~4.2M bitwise sample — not a
   fresh 2^32-divisor re-exhaustion of this file's own sink.
2. **fp64/torch semantics**: the proof holds for exactly the torch-CPU op
   implementations used in every committed run (the INTERP_PROOF caveat,
   unchanged).
3. **MUL_half L2 replication**: the 2^32-per-unit outer product runs the
   machine's exact elementwise op sequence broadcast (the same ops as hfn,
   element-per-element); the hfn CALL itself is verified bitwise on 2^16
   random full-slot rows per variant (L2b) + the school/XOR/CMP exhaustions
   call hfn directly. Not 2^32 direct hfn calls (memory).
4. **D4's quantizer** is boundary-pattern-exhausted (99,870 patterns around
   every n±0.5 at 1e-12…1e-3 offsets, n log/linear-spaced) + the ulp
   argument + the §555 axiom; qf's continuum domain is not enumerable.
5. **DIV b=0** is outside the documented domain (D8 forces 0; checked on
   lanes). XOR is proven for the built machine (nbits=32).
6. Read-set/slot-structure claims (`col_reads`, site roles) are structural
   by construction and outside this arithmetic layer.
7. The machines.py docstring's side claim "sum_j w_j = 1 − recip exactly" is
   measured at fp64-rounding level, not bitwise: max |Σw + recip − 1| =
   5.551e-16 over the stratified sample (fp64 rounding of the 8-lane sum; the
   w lanes are written and never read, so nothing else depends on it).

## Reproduce

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONHASHSEED=0 \
    python analysis/interp_das/proof_das.py            # full run: 5.5 h recorded
                                                       # (the two 2^32 B0 bit-
                                                       # decompose sweeps
                                                       # dominate; ~2 h each on
                                                       # a contended box),
                                                       # peak RSS 5.9 GB
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONHASHSEED=0 \
    python analysis/interp_das/proof_das.py --quick    # ~2 min smoke (NOT a
                                                       # proof run; sweeps cut)
```

Artifacts: `analysis/interp_das/results/proof_das.json` (per-lemma verdicts,
counts, margins, cited-axiom constants, subject-file sha256s, wall/RSS).
