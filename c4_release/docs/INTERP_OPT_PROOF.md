# INTERP_OPT_PROOF — optimizer-pass equivalence proofs (W-B)

`analysis/interp_optimizer/proof_passes.py` (this doc +
`analysis/interp_optimizer/results/opt_proof_results.json` are its artifacts).
Subject: the deployed optimizer passes of [`OPTIMIZER.md`](OPTIMIZER.md)
(`analysis/optimizer/optdecomp.py`) — section B of
[`INTERP_PROOF_COVERAGE.md`](INTERP_PROOF_COVERAGE.md). Proof standard: the
same mechanized-numerical layer as [`INTERP_PROOF.md`](INTERP_PROOF.md)
(exhaustion over full enumerable domains + IEEE-754 ulp/margin arithmetic +
Z3 UNSAT lemmas; every theorem names its dependence). Analysis-only — no
`examples/` file and no default flag state was modified; every flag toggle is
the in-process env-save/restore pattern (`interp_das/machines.py::_with_env`
== `battery/v5_scale.py`), CPU-only, chunked, RSS < 6 GB,
`PYTHONHASHSEED=0 OMP_NUM_THREADS=4`.

```bash
python analysis/interp_optimizer/proof_passes.py            # ~8 min (2^22 divisors, k<=4096)
python analysis/interp_optimizer/proof_passes.py --full     # ALL 2^32 divisors + full lattices (~2.1 h)
```

## Result table (the one-line-per-pass ledger)

| pass | claim | method | N | result | residual gap |
|---|---|---|---|---|---|
| P1 §593 neg-half prune | (cited) silu(−S·a) ≡ ±0.0 ⇒ 6w motif ≡ 3w | CITED (exhaustive 65,536 + static no-read; `optdecomp.prove_neg_half_exact` / `prove_decor_unread`) | 65,536 + 2 bits | ✅ by-construction (re-run for continuity: PASS) | none (outside this layer's scope) |
| P2 decorative params | (cited) `b_gate`/`carry_thresh` never read | CITED (static source scan) | 2 params | ✅ by-construction (continuity PASS) | none (outside this layer's scope) |
| **P3 C4_OPT_MAGIC_FOLD** | flag-on ≡ flag-off ≡ a//b for **ALL** (a,b), 0 ≤ a < 2³², 1 ≤ b < 2³² (b=0 → (0,a) under both flags) | eps_r exhausted over every divisor on the DEPLOYED sink (MF-1) + margin arithmetic (MF-2) + exact tie-edge characterization (MF-3) + Z3 (MF-4) + tie-edge slice exhaustion (MF-1 lanes, MF-5) + batteries (MF-6) | 2³²−1 divisors; 2.15e10 tie-lane pairs; 5.10e9 lattice pairs; 1.6e7 fresh uniform; 6,479 adversarial | ✅ **∀-upgraded** (was: gates + 6.5k battery) | transcendental boundary (libm log/exp as axioms — the standard caveat) |
| **C4_OPT_MUL_LEAN** | 3-weight ≡ 6-weight §593 product bitwise at 16-bit AND 32-bit | full-domain outer product through the deployed `swiglu_mul` flag-toggled (ML-1) + ±0.0 IEEE lemmas (ML-2) + 32-bit deployed-path checks (ML-3) + composition lemma citing L7 (ML-4) | **all 2³² half pairs**; 2.68e8 32-bit pairs; 2×16,394 cell pairs | ✅ **∀ all 2⁶⁴ 32-bit pairs** (was: byte-identity gates) | none within the nonneg half/bit domains (the flag's stated domain); torch-CPU fp64 semantics |
| **C4_MEM_ORD_CLASSES** | latest-wins ordinal-key CAM ≡ uncompacted reference semantics whenever per-address store count ≤ T+1; ordinal keys strictly increase; comparison exact | exhaustive sequence enumeration with duplicate keys (MO-2) + score model from the bake's own constants (MO-1) + 8 Z3 Int/Real lemmas (MO-3) + the committed in-battery gate re-run (MO-4) | **6,815,096 sequences / 1,703,774 loads** across K∈{1,2,3} addrs, V=3 values, L≤9, T∈{0,1,2,6} | ✅ exactness proven for count ≤ T+1 at every T tested | **class saturation**: > T+1 rewrites to one address inside a window collapse into class T and fall back to the weak recency tiebreak (~1.1-logit margin, envelope-dependent) — the documented residual, hit in 6,561/87,381 loads at T=6 L=9 K=1, all with count > T+1 |

Numbers above are the committed `--full --bake` run (wall 7,662.8 s; the
default-mode sizes are the code's defaults — see the script's `FULL` gates).

---

## P3 — C4_OPT_MAGIC_FOLD (the §555 magic-floor fold) — upgraded to ∀

The fold replaces `q = round(((qf−0.5)+2⁵²)−2⁵²)` (§555 magic floor + the
runtime's round snap) with `q = qf.round()`. Both branches then share the same
±1 remainder corrector (exact int64 compares). Prior evidence: gates + a 6.5k
adversarial battery. This layer upgrades it:

**MF-1 — the reciprocal axiom, on the deployed code path.** interp_proof L9
exhausted ε_r over all 2³² divisors for the min-flop machine's §653 sink; MF-1
re-proves it for the DEPLOYED batched sink
(`clever_fp64_whole_runtime.reciprocal_logsink_batched` — the function the
fold actually lives in): ε_r = |r·b − 1| computed for EVERY b ∈ [1, 2³²)
(**4,294,967,295 divisors**, 1024 chunks), max **2.1094e−15** (argmax
b = 218,134,306 — just under L9's 2.11e−15 bound, 0 divisors over it). The
same sweep folds the per-divisor tie-edge lanes {b−1, b, b+1, b//2 (even b),
2b} (2.15e10 pairs): flag-on == flag-off == a//b on every pair.

**MF-2 — margin.** |qf − a/b| ≤ 2³²·(ε_r + 2⁻⁵³) = **9.54e−6 ≪ 0.5** for ALL
pairs (the two roundings: the sink's ε_r and the multiply; L10's conservative
3·2⁻⁵³ form gives 1.05e−5, also ≪ 0.5).

**MF-3 — the tie-edge set characterized EXACTLY.** As total functions of qf
(the fp64 value), the pre-corrector initial quotients are

- UNFOLDED(qf) = ⌊qf⌋ for every qf ∈ [0, 2⁵¹) — EXCEPT exact ODD integers,
  where the magic's half-even tie rounds DOWN (UNFOLDED = qf − 1);
- FOLDED(qf) = RN-half-even(qf);
- the disagreement set D = {frac(qf) > ½} ∪ {frac = ½, ⌊qf⌋ odd} ∪ {frac = 0,
  ⌊qf⌋ odd}, and EVERY disagreement has |Δ| = 1.

Note what this says honestly: **the fold changes the intermediate quotient on
~half of ALL pairs** (every fractional part > ½) — it is by-redundancy, not a
no-op — and correctness is carried entirely by the ±1 corrector. The
characterization is uniform over the whole operating range by ulp arithmetic
(qf − ½ is exact for qf < 2⁵¹; (qf−½)+2⁵² sits at ulp 1; qf ≤ 2³³·(1+ε)
always since a < 2³² and r ≤ 1+ε), and machine-verified on every cell
boundary n, n+½ for n < 2²⁰ (plus nextafter-neighbors), the sub-unit artifact
region densely, the powers-of-two ulp regimes, and 2²⁰ random qf in [0, 2³³):
9,834,770 probes, 0 mismatches (OPTIMIZER.md's "only divergent cases are the
half-even ties at exact odd integers" is hereby corrected to the full set D
above — the odd-integer ties are the only cases where the UNFOLDED side is
wrong by −1; the f > ½ cases are the folded side being +1).

**MF-4 — Z3 (UNSAT of the negation), the deployed code shape.**
(a) the ±1 corrector — BOTH where-branches keyed on the ORIGINAL qi, one
step, exactly as `divmod_logsink_batched` evaluates them — restores a//b from
every init in {q*−1, q*, q*+1} (integer-exact; qi·b ≤ a+b < 2³³, no int64
overflow); (b) given |qf − a/b| ≤ E < ½, EVERY nearest-rounding of qf lies in
{q*, q*+1} (nearest-rounding over-approximated by "some integer within ½",
which covers round-half-even); (c) every nearest-rounding of qf−½ lies in
{q*−1, q*, q*+1}; (d) composition: both flag states' finals == a//b.
**⇒ C4_OPT_MAGIC_FOLD is byte-exact for ALL 2⁶⁴ pairs** (b ≥ 1); the b = 0
lane returns (0, a) under BOTH flags by the identical post-correction mask
(ISA 4.2) — checked through the deployed function in MF-6.

**MF-5 — tie-edge slices exhausted at the (a,b) level.** The structural slices
where qf's cell is at a boundary: the exact-quotient lattice a = k·b for ALL
b ≤ 2¹⁶ × ALL k ≤ 2¹⁶ where k·b < 2³² (**4,295,032,831 pairs** — every
odd/even k tie), and the half-quotient ties a = k·b + b/2 ± 1 for every even
b ≤ 2¹⁶ (**805,404,672 pairs**). flag-on == flag-off == a//b on every pair;
2.30e9 intermediate disagreements recorded, every one within ±1 of q* and
repaired by the corrector. (The full (a,b) tie-edge set is NOT enumerable —
it is ~half of all pairs; the ∀ coverage comes from MF-1+MF-2+MF-3+MF-4,
with MF-5 as the confirmatory exhaustion of the boundary lattice.)

**MF-6 — continuity.** The committed adversarial battery (6,479 exact-
quotient / small-divisor / byte-boundary pairs) re-run byte-exact, plus a
fresh 16,777,216-pair uniform battery: flag-on == flag-off == a//b; and the
b = 0 lane checked through the deployed function under both flags → (0, a)
(ISA 4.2, identical post-correction mask).

**Residual gap (stated):** the transcendental boundary — σ/log/exp are libm
axioms (see INTERP_PROOF_COVERAGE's boundary section); every theorem above
names its dependence on MF-1's exhausted ε_r. No other gap within the domain.

## C4_OPT_MUL_LEAN — the §593 6-weight → 3-weight collapse

**ML-1 — the named full-domain artifact.** The arc's proof
(`optdecomp.prove_neg_half_exact`) checked silu(−S·a) ≡ 0 over all 65,536
values and the 6w==3w identity elementwise on the 65,536 DIAGONAL pairs
(a_i, b_i) — the pairing is irrelevant given the IEEE argument, but the
artifact said less than it meant. ML-1 re-runs it through the DEPLOYED
`swiglu_mul` with the flag toggled in-process, over the COMPLETE outer
product: **all 2³² (a, b) pairs of the 16-bit half domain, bit-level compare
(`.view(int64)`): 0 mismatches** (4294967296 pairs).

**ML-2 — why it must hold (the IEEE lemmas).** silu(−SCALE·a) is EXACTLY
−0.0 (bit pattern 0x8000000000000000) for every a ∈ [0, 65535] and both bits
{0, 1}; and x + (−0.0) == x BITWISE for every IEEE double x (+0 + −0 → +0 by
round-to-nearest, which equals x; −0 + −0 → −0), verified on all P-domain
values, specials, and 2²⁰ randoms. Hence the 6-weight sum and the 3-weight
term are the same bits for ANY b.

**ML-3 — the 32-bit deployed paths.** `mul_direct_halves` == int64 (a·b)&mask
on 268,435,656 uniform+boundary pairs (fp64-exact by construction: every
half-product < 2³² and the place-value combine < 2⁵⁰, all ≪ 2⁵³);
`MulCell` and `BitExplodeBitwiseCell` (OR/AND/XOR) flag-ON == flag-OFF
(16,394 pairs each, random + boundary); the whole-runtime inline §593 bitwise
motif flag-ON == flag-OFF on the bit domain.

**ML-4 — composition (cite interp_proof L7).** The 32-bit product is a
deterministic place-value combine of the four half-products; ML-1 proves the
half-products bitwise equal for ALL half pairs, so the 32-bit lean product is
bitwise equal to the 6-weight product for ALL 2⁶⁴ 32-bit pairs. L7's
exhausted per-term dust bounds (2³² half pairs per term) transfer verbatim —
the lean chunk IS the 6-weight chunk bitwise, so §593's exactness lemmas are
unchanged by the pass.

**Residual gap (stated):** none within the flag's declared domain (nonneg
16-bit halves, bits {0,1}); torch-CPU fp64 semantics as everywhere.

## C4_MEM_ORD_CLASSES — latest-wins write-ordinal keys

**MO-1 — the score model, grounded in the bake.** From `_bake_memory_cam`'s
own constants (G = 16 per-bit address gain, GT = 13 ordinal gain,
T = `_mem_ord_resolved(8)` = 6 classes, head_dim 64): a store row queried at
address A with winning class t* scores `G²(½ − 2h)` on the address lanes
(h = hamming) plus `GT²(½ − 2|cap(o) − t*|)` on the ordinal lanes. The target
row (h = 0, o = t*) sits **+26.5625 logits over the sink**; beats a
same-address wrong-ordinal row by **42.25 logits** (the decisive class,
position-independent — the ordinal lanes ride near-identity rotary pairs);
beats any wrong-address row by ≥ **64 logits** whatever its ordinal.

**MO-2 — exhaustive sequence enumeration (the ask).** ALL store/load
sequences with duplicate keys at enumerable sizes — ops = {store(addr, val)}
∪ {load(addr)}, addr ∈ K addresses, val ∈ 3 values, loads allowed ANYWHERE in
the sequence, every load checked against the uncompacted reference (append-
only log + reverse scan + ZFOD-0) at every prefix. **6,815,096 sequences /
1,703,774 loads, 0 wrong (value or row), 0 margin-decisive failures with
count ≤ T+1**:

| plan | sequences | loads | wrong (value/row) | decisive | recency-only |
|---|---|---|---|---|---|
| K=3, L=6, T=6 | 3,257,436 | 814,359 | 0/0 | 814,359 | 0 |
| K=2, L=7, T=6 | 2,396,744 | 599,186 | 0/0 | 599,186 | 0 |
| K=1, L=9, T=6 | 349,524 | 87,381 | 0/0 | 80,820 | 6,561 (all count > 7) |
| K=2, L=5, T=2 | 37,448 | 9,362 | 0/0 | 9,200 | 162 |
| K=2, L=5, T=1 | 37,448 | 9,362 | 0/0 | 8,066 | 1,296 |
| K=2, L=5, T=0 (mechanism off) | 37,448 | 9,362 | 0/0 | 5,078 | 4,284 |
| K=1, L=9, T=2 | 349,524 | 87,381 | 0/0 | 4,275 | 83,106 |
| K=1, L=9, T=1 | 349,524 | 87,381 | 0/0 | 873 | 86,508 |

The ordinal-key CAM == the uncompacted latest-wins reference (value AND row
identity) on every load, and the win is margin-decisive EXACTLY when the
per-address store count ≤ T+1 — 0 exceptions (the recency-only column is
nonzero only where count > T+1; at T=0 — the historical mechanism-off state —
every duplicate read is recency-only, the INTERP_FITS05B failure mode).

**MO-3 — Z3 Int/Real lemmas (validity by UNSAT).**
ordinals strictly increase per address (concrete 8-position expansion of
o_k = #{prior same-address rows}); cap(o) = min(o, T) is strictly monotone
below T+1; cap collision ⟺ both ordinals ≥ T ⟺ per-address count ≥ T+2
(sharp boundary); a row whose capped ordinal differs from t* loses by
2·GT²/√hd = 42.25 logits; cross-address gaps preserved (the target holds the
unique max ordinal score +0.5·GT², so no wrong-address row can gain on it);
every non-target store row sits below the sink (no ZFOD leak); the unique
argmax at count ≤ T+1 IS the last store.

**MO-4 — bake fidelity.** The committed in-battery gate
(`c4_min.test_latest_wins_memcam`: the real assembled forward on UNCOMPACTED
store logs, duplicate frames present, incl. "7 writes = 1 past class cap")
re-run: ALL PASS.

**Residual gap (stated): class saturation.** More than T+1 rewrites to one
address inside a window collapse into class T; the last two stores then share
the exact (addr, ordinal) key and the winner falls back to the RoPE recency
lane alone (~1.1-logit margin — NOT decisive, envelope-dependent). This is by
design (the bake's comment; the driver's store-log compaction still shrinks
the window as belts-and-braces). The enumeration characterizes the boundary
exactly: 0 margin-decisive failures for count ≤ T+1, recency-only loads occur
iff count > T+1.

---

## INTERP_PROOF_COVERAGE.md section B — row references (this doc's map)

| coverage row | prior status | this layer |
|---|---|---|
| P1 §593 neg-half prune | ✅ effectively | cited (P1/P2 re-run for continuity); the 6w==3w artifact upgraded to the full 2³² outer product (ML-1) |
| P2 decorative params | ✅ | cited (continuity re-run) |
| P3 magic-floor fold | 🟡 gates + 6.5k adversarial | **✅ ∀ all pairs** (MF-1..MF-6) |
| C4_OPT_MUL_LEAN | 🟡 byte-identity gates | **✅ ∀ all 2⁶⁴ 32-bit pairs** (ML-1..ML-4) |
| C4_MEM_ORD_CLASSES | 🟡 impossibility proof + in-battery 6/6 | **✅ exact ≤ T+1 with sharp saturation boundary** (MO-1..MO-4); residual = class saturation beyond T+1 (documented, by design) |
| envelope-rejected items | ✅ documented rejection | untouched (still not harvestable — unchanged) |
