# PROOF_05B_RADIX16_DIVIDE — the 0.5B model's radix-16 DIV/MOD

*[draft — AI-written, pending review]*

Target: the radix-16 long-division construction wired into `llmvm-qwen2.5-0.5b`
(`c4_min/divide_radix16_feasibility.py` stage1/2/3, `c4_min/divide_radix16_divmod.py`
small stages + byte decoders, wiring `_wire_divmod` in `c4_min/autonomous_qwen05b_divmod.py`,
canonical build `autonomous_qwen05b_divmod_endpark.build()`). The Newton unit
(branch `autonomous/divide-05b`) is a different construction and is not covered.

Branch `proof/05b-radix16-divide`. Scripts: `c4_release/analysis/proof_05b_radix16/`.
Every check reads the unit lists from `units.json` (sha256 `94f75ff7…`), extracted from the
built model by `extract.py`. Queue job `radix16-extract-verify` rebuilds the model and checks
that the file is byte-identical to a fresh extraction.

## 1. Bottom line

* **Exact-arithmetic proof, complete for the arithmetic.** Assume saturated-exact semantics
  (SES: exact rationals; SiLU(g) = g for g ≥ 16, 0 for g ≤ −16 or g = 0, and a gate
  strictly between those is a proof failure). Under SES, every digit-step unit of both paths,
  the limb arithmetic and the radix-16 invariant are proven by Z3 over their full integer
  domains, using the real extracted weights (776 unsat queries). Section 4 chains them into
  q = a div b, r = a mod b for every 32-bit a and every b ≥ 1.
* **The real float32 model is NOT bit-exact. Its results are still correct within a margin.**
  When a step pair is off, its gates sit at −32 and −96. silu(−32) = −4.05e−13, so each off
  pair leaks silu(−32)/64·w. Quotient and remainder bit channels therefore carry about
  6e−15 to 5e−14 instead of exact 0/1. On the big-divisor path the leak also enters UH and
  grows ×16 per digit, reaching 6.6e−9·S. Reproducer: a = 2^31, b = 256. After digit 2,
  UH/S = 1.01e−13 instead of 0, and the run ends at 6.64e−9. This is a counterexample to
  "fp32 limbs are bit-exact", not to the division result.
* **fp32 proofs are for one fixed evaluation order (SEQ32), plus one order-independent lemma.**
  Small divisors 1 ≤ b ≤ 255: every digit step is exhausted in fp32. The L2 setup is
  exhausted. The MOD decoders are exhausted on exact limb inputs. Big divisors b ≥ 256 in
  fp32 rely on the SES proof plus a battery only, because each step's domain is 2^64 and the
  leak drift needs a margin proof that is not written yet.
* **b = 0.** L2 sets BIG = SMALL = MOD_BIG = MOD_SMALL exactly to 0, and every div unit of
  L3–L23 is then provably inert (h = ±0). At the div-unit level DIV and MOD therefore emit the
  untouched result bits, i.e. 0 and 0. This matches the `isa.interpret` convention (0, 0) in
  DIV_RADIX16_LEAN.md. Reference c4 itself is undefined here: x86 `a/0` traps.

## 2. Semantics and assumptions

| id | assumption | status |
|---|---|---|
| SEQ32 | fp32. Each gate/up dot product is summed left to right in ascending channel index; each down accumulation in ascending unit index; no FMA; torch `silu`; the residual add comes last. | fixed model of evaluation. Torch CPU/GPU GEMMs use other orders, so SEQ32 results are statements about this order only. Lemma E (L2) holds in every order. |
| N | RMSNorm is the identity at these layers: anchors (24, 16, 8)·2^20 make the mean square exactly 2^40, and the gain is 2^20. | not proven here. It needs a bound on the payload ‖x‖² over reachable states. `units.json` records that all norm weights equal the gain and that the embedding anchors are exact. |
| G | At the L2 input on the op's AX row: AZB / CMP_STK are exactly ±1.5 bit patterns of b / a, OPB is one-hot and MID[AX] = 1. | not proven (L1 attention gather). The glm stack/frame and cmp workers own this. |
| NI | On DIV/MOD rows, no non-div unit and no attention head writes BL/BH/UL/UH/A/scratch/flag channels. The scratch channels (IMM_ENT = BORROW/NEXT_LOW, IMMB = NEXT_HIGH/VALID) are 0 at the L3 input, and QBIT = ARITH_BITS is 0. | partly structural. The census in `extract.py` lists the other writers: L1 attention → IMM_ENT, L2 attention → IMMB (cleared by L2 div units, proven in P), L2 units 60–69 (suppressed by −4096·OPB), and units in L11–18 writing ARITH_BITS (other opcodes). Their inertness on DIV rows is not proven. |
| ATT2 | MOD byte 2: the L23 attention lane (head 2, dim 33) copies BORROW+3 from the AX row into NEXT_LOW at the byte-2 row, and MOD_BYTE2 = 1 there (L8 predicate on MSEL). | not proven. It needs a softmax margin bound over the context and position range. |
| EMIT | Base emission turns ARITH_BITS / VBIT into AX bytes and tokens. | base VM. The glm workers own it; no job ids existed when this was written. |

## 3. Lemmas (statement · domain · method · artifact · queue job)

| lemma | statement | domain | method | rerun | queue job |
|---|---|---|---|---|---|
| X | `units.json` == fresh extraction from the canonical builder | whole artifact | rebuild + sha | `python3 extract.py --verify` | `radix16-extract-verify` |
| B1 | big stage 1 (L3,6,…,18): BORROW_k = S·β_k, β_k = ⌈max(0, k·bl − ul)/65536⌉ | ul, bl ∈ [0, 65535], k = 1..15, digits 2–7 | Z3 / SES | `python3 ses_z3.py` | `radix16-ses-z3` |
| B2 | big stage 2: VALID_k = F·[uh − k·bh − β_k ≥ 0]; NEXT_LOW, NEXT_HIGH candidates | all 4 limbs ∈ [0, 65535] | Z3 / SES | 〃 | 〃 |
| B3 | big stage 3: VALID-prefix selection writes UL' = 16·low − 65536·c + a, UH' = 16e + c, quotient nibble (DIV) / none (MOD); all scratch cleared to 0 | all limbs, a ∈ 0..15, q ∈ 0..15, arbitrary scratch in ±2^26 | Z3 / SES | 〃 | 〃 |
| BA | valid_k ⟺ u ≥ k·b; u − k·b = 65536·e_k + low_k; next-state limb identity and ranges | all limbs | Z3 | 〃 | 〃 |
| S1, S2 | small stages: VALID_k = [u ≥ k·b]; UL' = S·(16(u − q·b) + a), quotient nibble, VALID cleared | u ∈ 0..4095, b ∈ 0..255, all q, a, ops, digits 0–7 | Z3 / SES | 〃 | 〃 |
| INV | step (P = Q·b + r, 0 ≤ r < b ⇒ the selected digit is in 0..15 and the invariant is preserved), prefix monotonicity, final uniqueness, big-path init (top two quotient digits are 0, u₂ = a ≫ 20 < 16b), limb range | all integers | Z3 (NIA) | 〃 | 〃 |
| E | every gate/up dot product of the 50 L2 div units is exact in fp32 in **any** summation order | the finite value set of each channel | EXH over products + 2^24 bound | `python3 l2_setup.py` | `radix16-l2-setup` |
| F | L2 flags: EN = op·mid; BIG / SMALL / MOD_BIG / MOD_SMALL by divisor class; ideal-1 flags are exactly 1.0, ideal-0 flags are within 1.6e−28; b = 0 ⇒ all four exactly 0 | all 2^32 b (class-reduced via E) × DIV/MOD/other × mid 0/1 | EXH (SEQ32) | 〃 | 〃 |
| P | BL = S·(b mod 2^16), BH = S·(b ≫ 16), A_j = S·nibble_j, UL₀ = S·(a ≫ 28) when b < 256 and S·(a ≫ 20) when b ≥ 256, all exact | all values per pack unit (disjoint bit groups) | EXH (SEQ32) | 〃 | 〃 |
| Z | b = 0 ⇒ every div unit of L3–L23 is inert, by one of 4 weight shapes checked on the stored weights (L8 row predicates and the byte-2 decoder are listed separately) | all a, all residual values | structural + silu facts | 〃 | 〃 |
| SM_d (d = 0..7) | small digit d in fp32 with the real L2 flag values: UL' and every scratch channel bit-exact; quotient bits within 1e−9 | all 1 ≤ b ≤ 255, 0 ≤ u < 16b, a ∈ 0..15, DIV and MOD | EXH (SEQ32) | `python3 fp32_small.py --digit d` | `radix16-fp32-small-d0` … `-d7` |
| DEC | MOD decoders: every bit within 1e−9 (small: all b ≤ 255, r < b; big: all lo, hi < 2^16 by limb factorisation checked on the weights; byte 2: all v < 256). Under DIV they write nothing. | as stated, given exact limb inputs | EXH (SEQ32) | `python3 decoders.py` | `radix16-decoders` |
| CH | whole div-unit chain L2–L23, sampled | 200k pairs | BATTERY | `python3 chain_sample.py --n 200000` | `radix16-chain-sample-200k` (prints INCONCLUSIVE by design) |

Verdicts land in `~/c4_runs/proof_queue/done/<job>.json`. Status at hand-off (2026-11-23 ~18:05):
**PROVEN**: `radix16-ses-z3` (776 unsat, 98 s) and `radix16-l2-setup` (15 s).
**Queued**: `radix16-fp32-small-d0..d7`, `radix16-decoders`, `radix16-extract-verify` and
`radix16-chain-sample-200k` (the last prints INCONCLUSIVE by design). Smoke slices of every
queued job passed.

## 4. Composition (explicit)

**Small path, 1 ≤ b ≤ 255.**

1. Setup. By G and F, SMALL = 1 exactly. BIG is exactly 0, as the L2 run shows for this class.
   MOD_SMALL = [MOD].
2. Start state. By P, UL₀ = S·(a ≫ 28) = S·u₀ with r₋₁ = 0 and u₀ < 16 ≤ 16b. The scratch
   channels are 0 (NI and the IMMB clear in P).
3. Digit step. Digit d runs in layers 3+2d and 4+2d. By SM_d, an exact state
   (UL = S·u with u < 16b, scratch 0) is mapped to the exact state
   UL = S·(16(u − q_d·b) + a_{d+1}), and the quotient nibble q_d = ⌊u/b⌋ is written to within
   1e−9. INV-step gives u − q_d·b < b, so the next u is < 16b. That is SM_{d+1}'s domain, and
   the domains match exactly.
4. Chaining. Induction over d = 0..7 (eight concrete steps) gives
   a = Q·b + r, 0 ≤ r < b, Q = Σ q_d·16^(7−d). INV-final then gives Q = a div b and r = a mod b.
   No digit unit reads QBIT or A[j ≠ d+1], so the 1e−9 bit leaks never enter the chain.
5. Output. For DIV, the quotient bits are within 1e−9 for every bit. For MOD, the remainder
   decoder (DEC, D-small) gives bits within 1e−9 and DIV is left untouched.

The small path is proven end to end in SEQ32, modulo N, G, NI and EMIT.

**Big path, b ≥ 256.**

1. INV-big-init: the first two quotient digits are 0 and u₂ = a ≫ 20 fits a limb.
2. P: UL = S·u₂ exactly in fp32.
3. B1→B2→B3 per digit (layers 3d−3, 3d−2, 3d−1 for d = 2..7), together with BA and INV-step,
   give the exact limb transition under SES. Six concrete steps then give q and r by
   INV-final.
4. DEC (D-big) decodes r's limbs into ARITH_BITS / VBIT, and byte 2 via ATT2.

This chain is proven under SES only. In fp32 it is **BATTERY**: the CH job, plus the vm-div
battery below.

## 5. What stays BATTERY-only, and why

* **Big-divisor fp32 steps.** Each stage takes up to four 16-bit limbs (2^64 inputs), so it
  cannot be exhausted. The fp32 run is not exact (leak drift, §1). The S-grid UL/UH
  accumulations in stage 3 sum terms up to ≈ 15 while the result is < 2^−4. The any-order
  2^24 bound of lemma E fails there, so exactness depends on summation order. What is needed:
  a leak-propagation margin lemma (drift ≤ 16^6·Σ leaks ≪ S/8 = gate margin / 2^27) proven by
  interval analysis over every unit.
* **Attention reads.** The L1 operand gather (G), the L23 byte-2 copy (ATT2) and the
  result-to-AX-byte emission (EMIT) need softmax margin bounds over a stated context and
  position range. Not attempted.
* **End-to-end tokens.** The vm-div battery (worktree `vm-div-battery`,
  `analysis/autonomous_qwen05b/vm_divmod_battery_{uniform,log}.jsonl`, END-park build,
  genuine token loop) stood at 3616/4032 and 3752/3800 programs when read
  (2026-11-23 ~18:00). **All 464 failures are the same non-division defect:** at step 2
  (before DIV/MOD executes), the STK byte at frame offset 21 (6 at offset 22) is emitted as
  token 100000 (byte 0) instead of the low byte of a. Example: DIV a = 0x8577F162,
  b = 0xF17C7848, expected 0x62. This is a stack/frame emission fault, owned by the stack/frame
  target. No failure in the battery is in the division arithmetic.

## 6. Counterexamples and defects

1. **fp32 bit-exactness (refuted; result correctness unaffected on every checked input).**
   Smoke: digit 0, u = 0, b = 1. QBIT bit 0 = −6.33e−15, not 0.
   Chain: a = 2^31, b = 256. UH ends at 6.64e−9·S.
   Cause: `step()` pairs gates at ±32 / ±96 and silu(−32) ≠ 0.
   In torch fp32, silu(g) is exactly −0 for g ≤ −89 (measured: silu(−88) = −5.3e−37,
   silu(−89) = −0, silu(−96) = −0) and exactly g for g ≥ 17. Of the off gates, only −32
   (and −64 in the L2 predicates) leak.
   Proposed fix, not applied because it would change canonical weights: raise the step gate
   scale from 128 to 512 and the down scale from 1/64 to 1/256. The off gates become ≤ −128,
   so silu is exactly −0, and the on difference stays exact. Before adopting it, re-run the
   lemma-E-style 2^24 bound: the gate magnitudes grow 4× (up to about 2^29).
2. **Battery STK byte fault**, §5. It is outside this target and reported for the stack/frame
   owner.

## 7. Coverage table

| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| digit-step units, big (B1–B3, BA) | ❌ 2^64/step (fp32: 🟡 battery CH) | ➖ | ➖ | ✅ SES all limbs (`radix16-ses-z3`) | ❌ |
| digit-step units, small (S1–S2) | 🔄 SEQ32 all (u,b,a) × 8 digits (`radix16-fp32-small-d0..7`) | ➖ | ➖ | ✅ SES | ❌ |
| radix-16 invariant + composition | ➖ | ➖ | ➖ | ✅ INV (NIA) | ❌ |
| L2 setup / flags / b=0 | ✅ class-reduced all b (`radix16-l2-setup`) | ➖ | ➖ | ➖ | ❌ |
| MOD decoders | 🔄 all inputs (`radix16-decoders`) | ➖ | ➖ | ➖ | ❌ |
| attention reads (G, ATT2, EMIT) | ❌ | ❌ | ➖ | ❌ | ❌ |
| end-to-end tokens | 🟡 vm-div battery (all fails = step-2 STK, not div) | | | | |

### Proposed row for INTERP_PROOF_COVERAGE.md (not applied)

```
### A?. 0.5B radix-16 DIV/MOD (`docs/PROOF_05B_RADIX16_DIVIDE.md`, branch proof/05b-radix16-divide)
| item | EXH | HYP | SUP | Z3 | LEAN |
|---|---|---|---|---|---|
| digit steps + invariant (SES) | ➖ | ➖ | ➖ | ✅ 776 unsat, all limb domains | ❌ |
| small divisors b<=255, fp32 SEQ32 | ✅ all (u,b,a) x 8 digits x DIV/MOD | ➖ | ➖ | ✅ | ❌ |
| L2 setup / b=0 inert / MOD decoders | ✅ | ➖ | ➖ | ➖ | ❌ |
| big divisors fp32 | 🟡 battery (not bit-exact: leak drift 6.6e-9 S) | | | ✅ SES | ❌ |
| attention reads + emission | ❌ | | | | |
```

### Proposed FEATURE_MATRIX "Proofs" cell text (not applied)

> 0.5B DIV/MOD (radix-16): arithmetic proven under exact semantics (Z3, all limbs). In fp32,
> small divisors and setup/decoders are proven by exhaustion in a fixed summation order.
> Big divisors in fp32 and the attention reads are battery-only. fp32 is not bit-exact
> (leaks ≤ 5e−14 on bits); the results are correct within margin.

## 8. Rerun

```
cd c4_release/analysis/proof_05b_radix16
python3 extract.py --verify        # artifact identity (builds the model, ~2-4 GB)
python3 ses_z3.py                  # SES lemmas (~20 s)
python3 l2_setup.py                # E/F/P/Z (~10 s)
python3 decoders.py                # decoders (minutes)
for d in 0 1 2 3 4 5 6 7; do python3 fp32_small.py --digit $d; done
python3 chain_sample.py --n 200000 # battery only
```
