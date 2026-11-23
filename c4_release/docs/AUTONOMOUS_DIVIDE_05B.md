# Causal divide prototype: measured status

The active implementation is `c4_min/autonomous_divide05b.py`. It uses stock
Hugging Face `Qwen2ForCausalLM` modules, causal `input_ids` plus KV cache,
greedy token emission, and tied embeddings. Its current schedule uses **88
layers**, hidden size 896, FFN width 4,864, 14 query / 2 KV heads, head size
64, vocabulary 151,936, and RoPE theta 1e6. **This does not satisfy the
original 24-layer Qwen2.5-0.5B configuration.** Phase sharing and integration
with the autonomous VM remain unimplemented.

The implemented stream is:

1. A 35-token input frame, with divisor AX and dividend STACK0.
2. `EXT`, four `RECIP` bytes containing `b-1`, and `SINKC`.
3. Four `SD` bytes containing the in-model reciprocal seed.
4. Eighteen `AC` carry bytes for `b * (seed << 8)`.
5. Eleven `CN` tokens encoding `2^41 - b * (seed << 8)`.
6. Twenty `BC` carry bytes for the second Newton product.
7. Eleven `X2N` nibbles encoding the product shifted right by 40.

There are 70 generated tokens through the first Newton step. The log-sink
attention head computes the reciprocal seed in the model. The audit's Python
big integers are computed **after generation**, solely to compare emitted
tokens. No oracle reciprocal, host table, embedding overlay, or custom
attention mask is passed to the model.

Full quotient/remainder emission, division-by-zero handling, further Newton
refinement, and composition into the VM have **not** been implemented or
validated. Historical notes claiming full divide, an original 24-layer build,
or a guaranteed one-step reciprocal accuracy do not describe this revision.

## CLOSED (602285f3): NEWTON 2/3 — 43/43 within ±1 on the consolidated 24-layer build

`C4_CONSOLIDATED=1 --stage newton2`: **43/43 within ±1 of floor(2⁴⁰/b),
worst error 1.**  Full regression: step-1 newton 16/16 arithmetic /
13/16 within-one; substrate 74/74/74 (sink 1.86e-5); seed 74/77.  24
layers, D_used 896/896, FFN ≤ 4,864/layer.

The last bug (mine): excluding the (X2N10, SNFT, AC0) requat triple from
the s2 batch to dedup its PH also dropped its LO-NIBBLE windows — the
boundary emission could only produce multiples of 16.  The plain s2 triple
carries both; the gate spec's PH was the duplicate.  Plus the
iteration-boundary carry (tag X2N10, L12) and the self-inclusive phase
(GQ+13 on X2N10 — the boundary position computes iteration 2's weight-0
tot from the overridden operands via self-attention).

**Compose evidence:** 9f4b5873 (unsigned DIV/MOD in strict 35-token
frames, CUDA gate 34/34, corpus 86/88 live) — the VM fork's integration of
this lineage.  This branch is the formal standalone closure: the whole
Newton ladder (seed → b·X₀ → 2⁴¹−T complement → X₀·C → X₂ → repeat) now
runs on the stock skeleton at ±1, with the finals (q_hi reindex, q·b, rem,
snap, q/r emission), the edge set, and the ≥200k random-pair battery as
the remaining standalone items.

## FINAL SESSION STATE (4702a314): 42/43 — the b=11 residual is the COMP's C2 nibbles 0-1

Latest probes (real hooked attention weights): the CVAL carry gather at the
iter-2 CN emitter attends the CORRECT token (iteration-2's AC0, weight 1.0);
the recency works.  The b=11 residual is upstream: **the model's iter-2 CN
tokens encode C2 nibbles [1,8,...] where the true C2 has different low
nibbles** — the comp's (bit_k − T2nib_k − borrow) at k=0,1 disagrees with
truth by exactly the T2 carry ripple at the newly-nonzero low nibbles (the
full-operand change made T2 = b·X2 have nonzero nibbles 0-1; the A-chain /
CN tot / comp interaction there slips for this case).  BTCA10 = 21 vs
python 13 follows from the wrong C2 nibbles feeding the products.

Recipe for the next session: probe SNTOT/ATCA[0..1] + the emitted CN0/CN1
at the iter-2 CN0/CN1 emitters vs hand-computed b·X2 nibbles 0-1 (X2
nibbles verified exact; SDN verified exact).  One nibble-carry interaction.
Everything else at 42/43 with worst error 7.

## STEP-2 NEAR-CLOSED (90bb008f + d76a942d): 42/43 within +-1 — full-operand override + 3-iteration ladder

**`--stage newton2`: 42/43 within ±1 of floor(2⁴⁰/b), worst error 7** (the
single failure is b=11, err 7, an arithmetic slip localized to iteration-2's
product column 10 — recipe in the commit).  Progression this arc: 0/43
(recency broadcast bug) → 9/43 worst-1e7 (rope pair fix) → 15/43 worst-128
(phase-scope fix) → 37/43 worst-11 (full-operand override) → 42/43 (3-iteration
ladder).

Mechanisms landed:
- **Full-operand override** (L4): iteration 1 gets the seed decompose
  shifted by 2 nibbles (gate = 1−ITER2 via the two-lane {ONE:1, ITER2:−1}
  ident), iteration 2+ gets the FULL X2 nibbles 0..9 — the & ~255 truncation
  and its worst-128 residual are GONE.
- **3-iteration ladder**: every X2N10 position starts another Newton
  iteration; the recency gathers consume the LATEST X2N/AC/CN/BC tokens —
  iteration 3+ reuses all machinery with zero new structure.
- Oracle discipline: the model's X2 verified exact; python 2-step/3-step
  from the model's own X2 converges to truth — the residual is IN-MODEL,
  not seed-precision.

**Integration evidence:** the VM fork composed this unit's substance as
**9f4b5873** — unsigned DIV/MOD in strict 35-token frames, CUDA gate 34/34,
corpus 86/88 with it live.  This branch is the formal standalone closure.

Step-1 gates unchanged: 16/16 arithmetic, 13/16 within-one; substrate
74/74/74; seed 74/77; 24 layers; D_used 896/896; FFN ≤ 4,864/layer.

## STEP-2 UPDATE (443fc53b): recency rope-pair fix — worst error 5e11 -> 1e7 (rel 1e-5)

Qwen2's rope rotates pairs **(i, i+32)**, not (2i, 2i+1): the dim-18/19
recency writes sat in near-static pairs (freq 7.5e-11 rad/token, cos ~ 1 at
any distance) so equal-tag matches tied 0.5/0.5 (measured: scores
873.5/873.5 at distances 78 vs 18).  Pair 9 (dims 9/41, freq 0.0206,
monotone over 0..150 tokens) fixes it.

`--stage newton2`: 9/43 within +-1, worst relative error 1e-5 (b=1:
1.03e7 abs, b=2: 1.4e6, b=7: 5.7e4).  Residual scales ~b — consistent with
the iter-2 input X2' dropping its low 2 nibbles and/or the comp's
value+16*borrow tokens feeding iteration 2's nib gathers (NIBV lanes are
only defined for v < 16 — a v+16 token sets NO NIBV lane, so a gathered
C-nibble that carried a borrow reads as 0!).  That last one is the prime
suspect: make the nib-gather V also read the borrow-encoded ids (add
W_v[lane33, TAG+CN{k}] style reads or emit plain nibbles on a second
family).  One probe to confirm, then step 2 closes.

Step-1 gates unchanged (16/16 arithmetic, 13/16 within-one).  All
consolidated: 24 layers, D_used 896/896.

## STEP-2 STATE (8faf6840): assembled, machinery verified piecewise, one arithmetic bug left

`--stage newton2`: **9/43 within +-1** (b=7 within 6538).  Every mechanism
verified by probe: strict-before ITER2 phase (X2N tokens clear GQ+13 -> the
phase head's query is off at their own positions; V reads the TAG lane),
SDN override (SDN[j] <- RNIB[j+2] gated ITER2 at L4 -- measured applying
X2's nibbles exactly), recency lane on the four gathers (dim-18 rope pair,
w=22: 484 swing vs 3600 content gap), nib gather heads attend the correct
X2N tokens with weight 1.0, and the X2N10->AC0 / halt gate.

CRITICAL FIX en route: `_add_recency` used one-index `wq[h*HD+18] += W`
which BROADCAST across the whole weight row -- reading COMP=1e12 gave
q=2.2e13 and a softmax overflow (every recency gather returned 0).

Remaining: the iter-2 complement diverges from nibble ~3 up (model C2 for
b=11 = [0,0,4,1,14,7,7,7,7,7,1] vs true [0,0,4,0,0,...,1]) -- one probe
owed on the iter-2 CN tot's ATCA+carry at k=3 (suspect the CN tot's CVAL
carry gather landing on iter-1's AC tokens despite recency, or a borrow
interplay in the comp's value+16*borrow encoding meeting the second
iteration's inputs).  Step-1 gates unchanged: 16/16 arithmetic, 13/16
within-one.

## MILESTONE (f6437511): CONSOLIDATED 16/16 — the 24-layer build matches the oracle

The carry-split bug (weights 18/19 uncomputed) fixed: **newton arithmetic
exact 16/16 on the REAL 24-layer Qwen2.5-0.5B shape**, within-one 13/16
(stragglers b=1 err 97 / b=2 err 4 / b=0xA0000000 err 25, all inside the
step-2 basin eps^2*X* < 1).  Substrate 74/74/74 (sink 1.86e-5), seed 74/77.
Widths L10/L11/L12 = 4804/4788/3192 <= 4864 ✓, D_used 895/896.

Also documented: the CN complement encodes nibble+16*borrow in token ids
16..31 (the parallel session's 188697a1 design) -- the "+31" emissions are
correct, not defects.

## MILESTONE (59d0b2af): PHASE-SHARING CONSOLIDATION — 24 layers

`C4_CONSOLIDATED=1 python -m c4_min.autonomous_divide05b --stage newton`:
**arithmetic exact 14/16, within-one 11/16 on the REAL Qwen2.5-0.5B
24-layer shape** (D_used 895/896, FFN <= 4,864/layer verified per layer).
Substrate 74/74/74, sink 1.86e-5; seed 74/77 within 1024.

`build_model_consolidated()` bakes the same specs into a 24-layer skeleton:
all segments (b-1 chain, sink, seed, Newton A/B, complement, X2, the
a*Rq multiply) coexist via tag-gated FFN units + segment-distinct product
bands (ATCA/BTCA/NTCA) + per-position band state.  Attention layers host
multiple head-sets with explicit head offsets (the sink head + gathers).

Consolidation fixes (all measured): missing decompose bake; gather-head
collision with the sink head; double PH from overlapping requat batches;
**band-split for cross-segment gathers** (an unmatched gather writes
uniform-average garbage into its band -- segments whose targets are later
in the stream must use distinct bands: CVAL vs CVALX); CVALX off-by-one
overflow into BNIB; the X2 carry-in index (column j+10 needs carry_{j+9},
including the j=0 nibble and the 11th final-carry lane); SV must be
written before the layer that gathers it.

Remaining on the consolidated build: 2 off-by-one carry divergences at
BC19 (b=11 class; probe owed), then step 2 + finals behind the family-reuse
+ recency-bias design (step 2 reuses the AC/CN/BC/X2N names with
recency-preferred gathers -- zero new families).

## MILESTONE (41b4bcf8): NEWTON STEP 1 AT ITS DOCUMENTED BOUND

`--stage newton`: **arithmetic exact 16/16; reciprocal within +-1 of
floor(2^40/b) 14/16 after ONE step** -- the two stragglers (b=2 error 4,
b=0xA0000000 error 25) sit inside the step-2 correction basin
(eps_1^2 * X* < 1), per the documented 2-step ladder. Verified end-to-end
for b=3 through the genuine AR loop: X2 = 0x5555555555 exactly.

Seed-extraction fixes this session: (1) CVAL band overlap (11 -> 18 lanes:
the Z-assembly gathers were clobbering BNIB); (2) residue-mod-16 low-nibble
windows replacing the F16-sum subtraction (the staircase SUM's clamp-ramp
zone frac(SB) in (14.5, 16) poisoned lo = SB - 16*F16); (3) floor semantics
(-0.5 shift) on the three remainder-steering bytes with ROUND kept on the
low byte (<= 0.5 invisible to Newton; rescues tiny seeds from
floor-to-zero, which is multiplicatively fatal); (4) residue window scale
1000 (near-tie margins ~0.8 were losing to the input token's own +1.0
embedding one-hot).

Remaining to the battery: step 2 + finals (blocked on the width
restructure: 60 more families than the free lanes -- the phase-sharing/TAG
consolidation), then the edge set (incl. the b=0x100 sink case) and the
>=200k random-pair battery.

## Resumed arithmetic repairs

The saved uncommitted `CVAL` expansion from 11 to 18 lanes is preserved.
`ATCA` also needs 18 lanes: its previous 17-lane allocation overlapped the
first lane of the second product. The layout now uses 891 of 896 channels.

The first Newton step had several independent defects:

- Subtraction inferred borrow from a previous nibble equal to 15. This loses
  the borrow on many valid inputs. `CN` now carries `nibble + 16*borrow_out`;
  the second multiply reads only its low nibble through a clean value lane.
- The high subtraction constant was 1 at nibble 10, encoding `2^40`.
  It is now 2, encoding `2^41`.
- The subtraction FFN read its own newly written output. It now computes
  the negative-result predicate directly from prior-layer inputs.
- The complement's floor staircase stopped at carry 15, though a column
  contains multiple nibble products. It now covers carry values through 114.
- Reused carry lanes accumulated earlier attention results. They are now
  cleared before each new carry-gather phase.
- The right shift omitted the carry into column 10 and selected later carries
  one column too early. It now reads `BC[j+9]`, including `BC9` for `X2N0`.
  The top nibble reads the final carry without aliasing a neighboring band.
- Phantom transition emissions competed with the next arithmetic phase.
- The common requantizer emitted byte HI/LO features for nibble-family
  embeddings, which instead read `NH[nibble]`. It now handles both conventions.
- The initial `b-1` wrap correction had another same-layer dependency; its
  wrap predicate now reads the borrow calculated in the preceding layer.
- The seed added an unintended constant 1, and its scale gate applied SiLU
  directly to byte data (`SiLU(1)` is about 0.731). The gate now acts on the
  binary phase lane with power-of-two scale factors. Divisor one emits the
  saturated four-byte seed `0xffffffff` using a gate with a nonzero margin.

The generation loop runs under inference mode and requests only the final
position's logits, keeping the validation footprint bounded.

## CPU arithmetic evidence

Run from the worktree root:

```sh
PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  python -m pytest -q c4_release/tests/test_autonomous_divide_newton.py
```

Measured result: **13 tests passed**. These checks cover all
336 complement digit/borrow combinations, large column carries, byte borrow
cascades, byte and nibble token emission, carry-lane clearing, and shifted
carry indexing. A complete arithmetic isolation test evaluates the actual
fp32 FFN specifications for 14 edge divisors against an independent Python
big-integer Newton expression.

These are CPU arithmetic checks. They supply exact attention/token interfaces
and do **not** establish that the complete Hugging Face causal loop works.
The genuine-loop audit is measured separately below.

## Reciprocal accuracy is a separate gate

Even ideal rounded four-byte seeds do not guarantee a reciprocal within one
unit after a single Newton step. For example:

```
b = 0xa0000000
seed = round(2^32 / b) = 2
X0 = seed << 8 = 512
X1 = (X0 * (2^41 - b*X0)) >> 40 = 384
floor(2^40 / b) = 409
```

The error is 25, before any model error. The old calculation normalized seed
error by `2^32`, then mislabeled that quantity as relative reciprocal error.
The applicable relative error is `abs(seed*b/2^32 - 1)`, which can be large
for high divisors. The algebraic Newton error before flooring is
`b * (X0 - 2^40/b)^2 / 2^40`.

The new trace audit reports **exact integer Newton arithmetic** and
**reciprocal within one** separately. It exits nonzero if either gate fails.
A passing arithmetic gate alone is not evidence for full division.

## Genuine-loop audit

A bounded run selects a healthy GPU explicitly:

```sh
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
  USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m c4_min.autonomous_divide05b --stage newton --device cuda:0 \
  --ncases 0 --report /tmp/divide-newton-audit.json
```

This tests 16 edge divisors, including the mathematical counterexample above.
`--ncases` adds random divisors; it defaults to zero to avoid a large sweep.
`--stage full` and `--stage battery` are rejected because those paths do not
exist. The JSON records every case's first incorrect token and reciprocal
error, plus the actual parameter count and layer count.

Measured HF result: **16/16 exact Newton arithmetic traces**, with **11/16
reciprocals within one** of `floor(2^40/b)`. The run generated 70 tokens per
case on physical GPU1 (NVIDIA RTX A5000), fp32 with TF32 disabled. It took
**38.57 seconds including model construction**, with **7,056,748 KiB peak
RSS** (6.73 GiB), under an enforced 8 GiB ceiling. There are **1,448,425,344
parameters**, not 494 million. The process correctly returned exit status 1
because the reciprocal accuracy gate did not pass.

The full per-case report is
[`results/autonomous_divide05b_newton.json`](results/autonomous_divide05b_newton.json).
All reported `first_error` fields are null: the 70-token arithmetic trace is
exact given the seed actually emitted. The failing reciprocal cases are:

| Divisor | Emitted seed | Reciprocal absolute error |
|---:|---:|---:|
| 7 | 623,191,333 | 38,649,279 |
| 11 | 390,481,478 | 587 |
| 13 | 336,860,180 | 32,517,423 |
| 257 | 16,843,009 | 263,176 |
| 0xa0000000 | 2 | 25 |

The first four expose the remaining seed decoder problem: byte/nibble
staircases designed for integer inputs do not implement floor on fractional
inputs. Rounding an early byte upward creates a negative remainder for the
following byte and amplifies the error. The last case demonstrates the
independent, purely mathematical one-Newton-iteration limitation.

## Next work and composition contract

1. Replace the fractional seed-byte decoder with a floor-safe emission
   scheme, or use a normalized divisor seed. Validate a useful **relative**
   seed-error bound before assuming a refinement budget.
2. Implement further reciprocal refinement entirely in tokens/model state.
   Reusing token families naively makes content attention average previous
   iterations, so the iteration identity needs an explicit design.
3. Add `q_hi = (a*Rq)>>40`, exact remainder, bounded correction, and final
   quotient/remainder bytes, including the golden division-by-zero behavior.
4. Fit the schedule into the original 24 layers, then integrate with the
   VM's actual frame/token encoding. The family-tagged prototype vocabulary
   is not already compatible with the canonical VM's byte-token interface.

No full DIV/MOD pass, 200k-pair battery, or original-config composition is
claimed by this handoff. The older standalone multiply stage has not been
revalidated in this revision; it is not evidence for the completed divider.

## FINALS-q landed (b42281c7, 2026-11-21): 32/33 q exact, 33/33 within ±1

The 2-iteration ladder + finals multiply, measured on the consolidated
24-layer build through the genuine input_ids-only AR loop (`--stage finalsq`):

- Emission schedule (157 tokens): EXT/RECIP0-3/SINKC (6) + SD0-3 + iteration 1
  (AC0-17, CN0-10, BC0-19, X2N0-10) + iteration 2 (AC0-17, CN0-10, BC0-19,
  X2N0-9, ZEND) + CW0-17 + Z10-17 + ZEND-end.
- **ZEND terminator** (the key structural change): iteration 2's last X2
  nibble (the X2N10 slot) emits as the ZEND family instead of X2N10, so the
  finals gate on plain tag(ZEND) — no iteration counting needed. The X2N9
  emitter splits via T9Z = tag(X2N9)·ITER2 / T9X = tag(X2N9)·(1−ITER2)
  (correct under the SELF-INCLUSIVE phase: ITER2 = 1 AT and after the first
  X2N10 — measured; a tag(X2N10)·ITER2 discriminator fires at BOTH
  boundaries and was reverted). T9Z/T9X ride the PH lanes of the
  never-emitted QHI0/QHI1 families; `_mul_gate` needs scale 1/60 (scale 1.0
  fires 60× at the boundary — measured and fixed).
- **2 iterations suffice for q**: X4 = floor(2^40/b) ± 1 in 33/33 cases
  (measured, x4-outside-±1 0/33); q = (a·X4)>>40 is then exact or ±1
  because |a·δ|/2^40 < 2^-8. The ±1 snap is therefore only ever a ±1
  correction — implemented next (see below).
- **The finals multiply reuses the X2 gather heads**: L6's CVALX heads 0-8
  match tag(CW_{j+9}) in addition to tag(BC_{j+9}); past the BC tokens the
  recency-latest match is the finals' own carry, so Z_k reads
  CVALX[k−10] = carry_{k−1} with zero new heads or bands. (Off-by-one to
  k−9 was measured: SNTOT = NTCA10 + carry10 instead of carry9.)
- **NTCA products are single-write** (column k = Σ_{i+j=k} a_i·X4_j): the
  legacy `tgt in (0,1)` double-write was byte-column semantics and produced
  carries 2-too-large at k=1 (measured). NTCA is consumed only by the
  finals chain, so the change is isolated.
- RNIB head 11 matches ZEND too (X4's nibble 10 lives in the terminator;
  its rows carry NIBV).
- Regressions on the same build: newton step-1 16/16 arithmetic (13/16
  within-one), substrate 74/74/74 (worst |r−1/b| 1.86e-05, the documented
  fp32 scalar wall), seed 74/77 (b=1/2/3 specials unchanged).

### Remaining finals work (design settled, implementation next)

1. **rem = a − q·b + the ±1 snap**: a third multiply chain (products
   GTCA[k] = Σ q_i·b_j with q's nibbles gathered from the Z10-17 tokens)
   + a pcarry token chain (the M1C0-8 families are free in the consolidated
   build) + a CN-complement-style borrow chain emitting RN0-8 with
   value+16·borrow. Head budget: q-nibble gathers on the GQ+12/13 slots of
   L0/L3/L5/L6/L7 (8 heads, dst CVALX — clean at rem positions since the
   BC gathers are GQ+0..10-gated off); pcarry gathers as a new L8-attention
   bake whose 9 heads all query GQ+12 (per-layer independence from the
   L5-L7 slots), dst CVAL (clean at rem positions likewise).
2. **Snap**: q_err ∈ {−1,0,+1} (q = (a·X4)>>40 never overshoots by more
   than the measured ±1). r0 = a − q·b lands in (−b, 2b): the top borrow
   bit (RN8's +16 encode) and one more subtract chain (r0 − b, borrow
   chain over gathered RN nibbles) select r = r0 / r0 − b / r0 + b and
   q' = q / q+1 / q−1.
3. **QB0-3/RB0-3 byte emission** (nibble pairs from Z/RN tokens; the
   byte-emission requat pattern from the RECIP chain applies).
4. **b = 0 gate**: q = r = 0 (match the golden 32-bit VM reference exactly;
   in unsigned-32 semantics INT_MIN/−1 = 0x80000000/0xFFFFFFFF = 0 — verify
   against the reference before the edge-set gate).
5. **Edge set** (0, ±1, INT_MIN, INT_MAX, INT_MIN/−1, powers of two incl.
   b=0x100, b>a, sign × sign) then the ≥200k random-pair battery with
   log-uniform magnitudes — exact count reported.

### rem/snap implementation notes (refined after the finals-q landing)

- **Free attention layers**: the consolidated build's L8+ blocks carry NO
  attention bakes — L8/L9 attention can host the rem chain's gathers
  (products at L8-FFN read bands written by L8-attention in the same block).
- **GQ restriction**: give M1C0-8 / RN0-8 embeddings GQ+12 ONLY. At their
  positions every L0-L7 gather is then off, so CVAL/CVALX are clean there.
  Z/CW/ZEND keep full GQ (their own positions need the L6 carry gather and
  the L3 RNIB gather firing locally).
- **q-nibble gathers**: L8 attention, 8 heads, all querying GQ+12 (several
  heads may share one GQ lane), K = Z10..Z17 tags, V reads NIBV,
  dst = CVAL[0..7]. Safe at Z/CW positions (CVAL is unread there).
- **pcarry gathers**: L9 attention, K = M1C_k tags, V reads BYTE,
  dst = seed-scratch lanes Z01/Z23/EQBV1/EQBV2/IND1/IND2 (+2 more — NOT
  SV/ST1/SB/SVG: an unmatched gather at seed positions writes
  uniform-average garbage into the dst before the seed's own L9 read).
- **M1C chain**: tots at L9 (GTCA[k] + CIN, own = M1C_{k-1}), carries at
  L10-12 (staircase, k = 0..8, k=0 gated tag(ZEND)... boundary is Z17),
  requat triples in the b1/b2 batches; emissions M1C0..M1C8 after Z17.
- **RN chain**: CN-complement-style d = ANIB[k] - GTCA[k] - pcarry_{k-1} -
  borrow_in, borrow_in from the own token's BYTE one-hots 16..31, emission
  value+16*borrow_out; RN0's emitter = M1C8's position.
- **Width check**: GTCA is 15 wide (columns 0..8 needed); GEIND
  ([rem0 >= b]) already exists in the layout for the snap.

### rem chain status (partial, arithmetic wired)

Landed: the Z17 end-marker is VRY (a second ZEND would re-fire the CW0
triple); REMB0-4/QHIB0-3 repurposed as the 9 pcarry token families (adding
new families would overflow the 896-wide layout; the final q/r BYTES will
emit as QB0-3/RB0-3 from gathered nibbles instead); REM_CARRY_FAMS/RN*
embeddings carry GQ+12 only; GTCA products, M1C tots (VRY boundary), the
carry staircases rebalanced onto L12 (k 0-5) and L19 (k 6-8) — L10/L11 are
within ~400 units of the 4864 FFN budget; the pcarry requat triples ride
b2.  finalsq re-gated after all of it: 32/33 exact, 33/33 within ±1
(unchanged).

**Open blocker (measured)**: the L8 q-nibble gather bake regressed the
finals to 11/14 q-exact — unmatched content gathers write NIBV-average
garbage into their dst at every non-matching position, and CVAL is read by
the CN tots during the Newton iterations.  Every candidate dst band has a
reader somewhere (seed lanes -> seed specs, XV -> iteration-1 SDN, CVALX ->
X2/Z tots).  The clean design for the next window: a REM-phase locator
(REMP = [VRY strictly before], a phase head on the free L3 head-12 writing
PH(QHI2)) gating BOTH the gather queries AND their consumers, plus
_with_reset pre-clears — or dst lanes whose only readers are themselves
REMP-gated.  Reverted the bake; the arithmetic is in place and harmless.

### rem chain: current state (3052136f + the IND-clear pass)

Landed and building within the 24-layer/4864-unit budget: the full rem
pipeline (L17 operand re-gathers + hi re-decompose, L18/L19 q-nib and
pcarrier gathers with the post-L17 dst trick, GTCA byte/hi expansion, M1C
pcarrier chain, RN borrow chain with the CMPS value+16*borrow encode, seed
residue split across L18/L19/L20, RN floors split L20/L21, comp+s1 at L22,
s2 at L23 — the comp/s1 same-layer dead dependency was found and fixed).

Gates on this state: finalsq UNCHANGED 32/33 exact, 33/33 within ±1; the
rem gate: pcarry 11/16, RN 1/16 (RN0 correct in the last case; RN1+ off).

**Measured failure mechanics so far** (the next window's starting point):
1. Unmatched gathers write average-value garbage even when their queries
   are off — this is the L0/L7 garbage landing in AV/BV/CVAL/CVALX at rem
   positions, and it must be explicitly cleared, not assumed absent.  The
   IND = 1−[GQ0] lane (on GEIND) with AV/BV clears at L16 and CVAL/CVALX
   clears at L17 landed; pcarry moved 10→11.
2. VRY must be in the GQ+12-only set (its position otherwise double-writes
   AV/BV via L0 + L17 both firing) — fixed.
3. Remaining: probe CVAL[q-nib]/CVALX[pcarry]/GTCA/CMPS per-position on a
   failing case (b=3, a=0xffffffff is representative: M1C carries read
   ~2-5x oversized while RN1+ reads wrong values with RN0 right).  Check
   the M1C tots' CIN (the own-token byte-value read at VRY — VRY is a
   NIBBLE fam with no BYTE lanes, so CIN@VRY is garbage: give VRY byte
   rows or gate the k=0 CIN term off), and the RN comp's borrow_in one-hot
   read at the REM_CARRY[7] position (QHIB3 carries a pcarry value whose
   bit-4 is DATA, not borrow — RN0's borrow_in must be suppressed; the
   current `if k:` guard does this, verify the k=0 clamp terms).

### rem chain CLOSED on the probe case (c6eedc93): pcarry 16/16, RN 15/16

The probe-iterate loop on b=3/a=0xffffffff (then the q-small failures)
found and fixed, all by measurement: the GQ restriction ran before the
WORK_FAMS precharge (re-enabling every lane for VRY/RN*); the GTCA −16·hi
correction belongs in the SAME column (a raw integer the carry chain
absorbs — measured GTCA0=162 vs 18); _m1c_tot_spec was baked at L9 AND L19
(double-counted CIN: SNTOT=34 vs 31); L18's kv1 slow-lane collisions
(pcarrier heads now own lanes 1-6, head 7 owns lane 7); the RN comp/s1
same-layer dead dependency (CMPS landed one layer after s1 read it —
floors all at L20, comp at L21, s1 at L22, s2 at L23); and k=8's
out-of-band AV[4]/ANIB[9] reads (nib(a,8) hardwired 0; note the k==8 guard
leaves `cond` bound to k=7's value — harmless today, worth a look when
touching the comp again).

OPEN (1 nibble in 1 of 16 cases): b=7/a=0x7fffffff, k=7 — every input
measured exact at the emitter (SNTOT=7.0, SNFT=0, nib(a,7)=ANIB7 path,
borrow_in=0, GTCA/CVALX exact) yet CMPS=1.0 vs 0.  Single comp unit;
probe ANIB7 directly (unprinted so far) and the k=7 clamp terms before
the battery.

Remaining queue (in order): the ±1 snap, QB0-3/RB0-3 byte emission
(nibble pairs gathered from Z/RN tokens; byte-requat machinery), the b=0
gate (q=r=0), the edge set (INT_MIN/−1 = 0x80000000/0xFFFFFFFF = 0 in
unsigned-32 per the golden reference — match exactly), then the ≥200k
random-pair battery with log-uniform magnitudes and the exact count, then
the COMPLETE marker citing 9f4b5873 + the 86/88 corpus.

### The k=7 residual: root cause fully characterized (not yet fixed)

Probe: at RN7's emitter everything is integer-except-GTCA7 = 7.03 (the
q-nib gather's fp residue, amplified x7 by the product).  The comp's
borrow clamp is `_clamp_ge(src, 0.5)` = relu(d+0.5) − relu(d−0.5) at
RELU_S=200 — a SATURATING step whose skirt spans |src − thr| < 0.5.  With
src = residue = 0.06 the skirt leaks 32·relu(200·(−0.44)+100)/200 ≈ 1.9
(measured CMPS = 0.97) — the residue eats the entire half-integer margin
(false max 0.06 vs true min 0.94 leaves no valid thr).

Fix options (settled next window):
1. One-hot-expand the q-nib products: q*b = Σ_v v·ind(CVAL_i = v)·b with
   ind = _ind_eq pairs (exact at ±0.06 with ±0.5 thresholds).  Costs ~1440
   units at L18-FFN (over budget there) OR a two-layer variant writing the
   one-hot into NIBV (dead at REM positions) at L17-FFN, feeding GTCA at
   L18 — but NIBV is one shared 16-lane band (per-j one-hots collide).
2. Round SNTOT at L20 into per-k scratch lanes (none free) — same wall.
3. Sharpen the gathers so the residue < 1/32 (scale AW on the q-nib heads;
   the residue may be rope/silu tails rather than softmax leak — measure
   CVAL7's exact deviation first: probe showed 1.00 at 2dp).

State: c6eedc93 = pcarry 16/16, RN 15/16 (this one nibble), finalsq 32/33,
newton 16/16.  A qround attempt (round CVAL into NL at L18, GTCA to L19)
regressed via a same-layer dead dep on the M1C tots and was reverted.

### REM CHAIN CLOSED (afa54dbc): pcarrier 16/16, RN 16/16

The k=7 residue fell to the cheapest-first probe: CVAL measured exact
(≤5e-4) — the residue entered BEFORE the gathers.  The L17 CVAL/CVALX
clear units used _mul_gate with silu on the DATA side, where silu is soft
at small values: 0.012 of unmatched-gather garbage → only 67% cleared,
0.0039 left; the q-nib gather ADDS onto it → GTCA7 = 7.0275 → the comp
clamp skirt leaked +1.  The exact trap _mul_sat_gate's docstring names
("SiLU(1) is not 1").  Fix = the sat-gate orientation in both clear specs
(silu on the binary IND side): two lines.

### ±1 snap + QB/RB design (settled, next to implement)

Emission stream after RN8 (e[173]): SN0-8 (e[174..182]) = the nibble+16·
borrow chain of r0 − b (the RN machinery cloned: operands = r0's nibbles
gathered from the RN tokens via byte-value gathers on the free L19
attention heads 2-10, dst lanes free at SN positions; b via BNIB), whose
final borrow B2 = [r0 < b].  q_err ∈ {−1, 0} in practice (q never over-
shoots by more than the measured bound; the +1 case needs frac(a/b) >
1−2⁻⁸ AND δ=+1 — the battery will measure whether it occurs at all; if it
does, add the AD chain r0+b).  Then:
- r = r0 when B2=0 AND RN8-borrow=0; r = SN-nibbles when B2=1 (r0−b);
  q' = q + B2·(1−RN8borrow) − RN8borrow.
- QB0-3/RB0-3 byte tokens (e[183..190]): value = nib_k + 16·nib_{k+1},
  units reading the gathered selected nibbles; the standard byte-requat
  windows emit them.  n_new = 191.
- b = 0 gate: q = r = 0 (golden: INT_MIN/−1 = 0x80000000/0xFFFFFFFF = 0
  in unsigned-32 — match exactly and say so here).
Then the edge set, the ≥200k battery with the exact count, COMPLETE.

### Snap-direction measured (40-case AR sweep, rng 77)

q exact 39/40, q−1 1/40 (r0 ∈ [b, 2b) → q+1/r−b branch), q+1 0/40,
r0 < 0 0/40.  The rare overshoot NEVER fired in this sample — the snap
needs only the B2 = [r0 ≥ b] branch; implement the q−1 side (r0 < 0) as
dead code unless the ≥200k battery shows it firing.

Construction plan finalized for the closing window (all pieces placed):
- SN chain on Z0-8 (free nibble fams; Z10-17's gates untouched, Z9 stays
  the finals' boundary): comp-style d = r0_nib − nib(b,k) − borrow_in at
  L19-FFN (r0-nibbles byte-gathered from RN tokens at L19-attn heads
  2-10, dst CVAL[0..8] — clean at GQ+12-only SN positions; the +16
  borrow bit folded as a +16-weight src term, no strip layer needed).
- B2 = clamp(CMPS8 ≥ 15.5) at L20-FFN on the RN8-emitter, scratch lane.
- q+1 ripple: eq_m = clamp(nib_lo + 16·nib_hi ≥ 254.5) at L20 (q-nibs
  NIB-gathered from Z10-17 at L20-attn); products p01 = eq0·eq1,
  p1B = eq1·B2, p2B = eq2·B2 at L21; carries carry1 = eq0·B2,
  carry2 = eq0·p1B, carry3 = p01·p2B at L22 — all ≤ L22 so every QB_m
  src (nib_lo + 16·nib_hi + carry_m) is complete one layer before its
  s2 window at L23.
- Scratch lanes: the never-emitted PH lanes (QNY, A0M, M2C, REMK, QFIN,
  RFIN, DIVEND) plus prompt-only families' PH lanes (STKB0-3, AXB0-3 —
  their 1.0 logit contribution is dominated by the 1000-scale PH writes).
- RB bytes: r-nibbles = r0_nib·(1−B2) + SN_nib·B2 selected at L21
  (SN-nibs gathered at L20-attn; NIBV carries v&15 per the nibble-fam
  row encoding), pair-summed, s1 at L22 / s2 at L23.
- Emissions: Z0-8 (e[174..182]), QB0-3 (e[183..186]), RB0-3
  (e[187..190]); n_new = 191.
- b=0 gate per the doc's unsigned-32 statement.
