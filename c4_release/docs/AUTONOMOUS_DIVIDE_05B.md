# Causal divide prototype: current measured checkpoint

The current standalone reciprocal and DIV/MOD audits use the **actual 24-layer
Qwen2.5-0.5B shape**, with **494,032,768 parameters** and tied embedding
storage. It runs stock `Qwen2ForCausalLM`, hidden size 896, intermediate
width 4,864, 14 query / 2 KV heads, head size 64, vocabulary 151,936, and
RoPE theta 1e6. The full DIV/MOD schedule uses at most **4,526 FFN units** in
one layer (the reciprocal baseline used 4,690) and **896/896 residual
channels**. The older 88-layer debug
builder still exists; its historical reports are not evidence for the new
24-layer result. Reports now inspect the model actually constructed.

The isolated continuation branch starts from `ed2fc477`. That base had a
second iteration which discarded the reciprocal's low byte. Retaining all
ten reciprocal nibbles removed that truncation, but a two-iteration audit
still measured **48/48 exact arithmetic traces and 44/48 reciprocals within
one**, with worst reciprocal error 5. Those failures are retained in
[`results/autonomous_divide05b_newton2_baseline.json`](results/autonomous_divide05b_newton2_baseline.json).
This was measured after the low-byte/first-carry repairs and before the
iteration-ordinal encoding was added.

Three iterations measured **51/51 complete traces exact and 51/51
reciprocals within one** of `floor(2^40/b)`. The set contains 16 original
edge divisors, the three explicit half-integer-seed boundary values
`0xaaaaaaa9`, `0xaaaaaaaa`, `0xaaaaaaab`, and 32 seeded random divisors.
The boundary outputs are 383, 383, and 383, with errors 1, 1, and 0.
The report is
[`results/autonomous_divide05b_newton3.json`](results/autonomous_divide05b_newton3.json).
That reciprocal baseline is unchanged. It used one batch of 51 streams:
**191 physical forward calls**, **191 emitted tokens per sequence**, and
**9,741 emitted sequence tokens** in aggregate.

## Standalone quotient/remainder milestone

The full 24-layer model now measures **61/61 complete 250-token traces exact**
and **61/61 quotient/remainder byte pairs exact**. This includes three
zero-divisor cases (`q=r=0`, as specified by `c4_min/isa.py`), maximal dividends,
quotient byte carry chains, the explicit `0xaaaaaaaa` seed boundary, twelve
exact-multiple neighbors, and sixteen seeded cases split between full-width
and small divisors. The report includes every generated token:
[`results/autonomous_divide05b_divmod.json`](results/autonomous_divide05b_divmod.json).
This is a bounded standalone result, not an exhaustive 32-bit proof or VM
composition.

The 191-token reciprocal prefix is followed by 18 `CW` carry bytes for
`a*Rq`, eight `QHI` nibbles for `floor(a*Rq/2^40)`, eight `GC` carry bytes
for the low columns of `qhi*b`, eight `RN` digits for `a-qhi*b`, eight `Z`
digits for `r0-b`, four `QB` quotient bytes, four `RB` remainder bytes,
and `DIVEND`. `RN` and `Z` encode `nibble + 16*borrow`. The model chooses
one correction from the final subtraction borrow; the quotient increment
propagates through emitted bytes. Division by zero forces both byte words
to zero. Reference arithmetic is evaluated only after token generation.

The correction contract is `qhi <= floor(a/b) <= qhi+1`. The reported
reciprocals satisfy it for every nonzero-divisor case. There are 42 cases
without correction and 19 with correction (including the three zero-divisor
cases, whose final outputs are forced to zero). A reciprocal quality failure
could invalidate this bound; the report keeps arithmetic trace exactness,
reciprocal quality, correction bounds, and final integer correctness separate.

This uses one batch of 61 streams: **250 physical model calls**, a 36-token
prefill per sequence, then 249 one-token calls; **250 emitted tokens per
sequence**, **15,250 emitted sequence tokens** in aggregate. The runtime
input hook rejects overlays and explicit masks. Build plus generation took
**27.77 s**, peak RSS was **3,359,372 KiB (3.20 GiB)**, and peak allocated
CUDA memory was **2,580,338,176 bytes (2.40 GiB)**. A watchdog enforced an
8 GiB RSS ceiling. Computation was fp32 with TF32 disabled on GPU1.

All residual channels are already allocated. The final phases reuse
`GTCA`/`GEIND` for quotient digits and product columns, and earlier scratch
lanes for zero/correction/final-byte values. Phase-selected attention reuses
the existing reciprocal, complement, and carry gather destinations; its
ordinal term has zero score at the matching reciprocal ordinal so it cannot
override the final remainder source. No layers or FFN width were added.

## Token contract and implementation changes

The only prompt is BOS plus a 35-token input frame. Every subsequent model
call receives one previously emitted token and the KV cache. A runtime
forward hook checks that no embedding overlay, explicit mask, or other
model input is supplied. The host computes reference integers only after
generation. Every arithmetic token, iteration ordinal, and final stop token
is compared against that reference.

The reciprocal-only generated stream has **191 tokens**: `EXT`, four `RECIP` bytes and
`SINKC` (6), four seed bytes, three 60-token Newton chains, and `A0M[0]`.
Each chain contains 18 `AC` carry bytes, 11 `CN` complement/borrow bytes,
20 `BC` carry bytes, and 11 `X2N` reciprocal nibbles. An `X2N` token's value
is `nibble + 16*ordinal`, with ordinals 0, 1, 2. Its clean attention-value
lane reads only the low nibble. The final token is emitted by the model.

- Two unused slots in the existing ten-lane `SDN` band now hold reciprocal
  nibbles 0 and 1, preserving the low byte in later Newton steps.
- The first carry of a later iteration is computed at `X2N10` and emitted
  with a real low-nibble requantizer. It was previously always zero.
- A causal attention head reads the last completed iteration's ordinal
  from `X2N10`, using BOS as the initial zero value. The operand gather in
  the next layer matches both family and ordinal. Partially emitted new
  digits therefore cannot overwrite the previous reciprocal operand.
- The stop predicate compares that emitted ordinal with the iteration
  count compiled into the weights. There is no host iteration-state input.
- Recency keys are written once per shared KV head. Adding them once per
  query had multiplied their strength under GQA and could defeat a family
  match. Carry gathers still select the latest matching carry tokens.
- Exact per-column carry bounds replace wasteful uniform thresholds. This
  covers the full ten-nibble product while staying below FFN width 4,864.
- Integer arithmetic predicates use a quarter-unit margin to prevent small
  fp32 rounding errors from being amplified by the borrow correction.

## Reproduction and limits

Run from the worktree root:

```sh
PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  python -m pytest -q c4_release/tests/test_autonomous_divide_newton.py \
  c4_release/tests/test_autonomous_divmod.py

CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
  USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m c4_min.autonomous_divide05b --stage newton3 --device cuda:0 \
  --ncases 32 --report /tmp/divide-newton3.json

CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
  USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m c4_min.autonomous_divide05b --stage divmod --device cuda:0 \
  --ncases 16 --report /tmp/divide-divmod.json
```

The reciprocal checkpoint passed 22 CPU tests, including the actual FFN arithmetic for all
three iterations, GQA score bounds, nonzero iteration-start carries, ordinal
emission, and strict trace auditing. GPU validation uses physical GPU1,
fp32 with TF32 disabled, and an external watchdog enforcing an 8 GiB RSS
ceiling. The guarded final run took **38.86 seconds including model wiring**
and reached **3,342,844 KiB peak RSS (3.19 GiB)**. It verified all 191
forward calls, with one 36-token prefill and subsequent one-token inputs.

The combined CPU suite passed **25 tests in 5.88 seconds**. It also covers
exact quotient/remainder arithmetic, quotient
carry chains, remainder borrows, division by zero, all recorded full traces,
and rejection of corrupted intermediate, final-byte, and stop tokens.
Integration with the VM remains unfinished: its strict 35-token frame cannot
simply contain this 250-token arithmetic extension. The final reciprocal may
be one below the target floor; the emitted final correction handles that
case. The attention construction is checked for this bounded three-iteration
stream; no unbounded-history attention claim is made.

## Strict 35-token VM composition audit

The standalone checkpoint is `08b68083`. A read-only CPU build of canonical
VM commit `80470a8a` measured its current resources; source SHA-256 was
`105e6859d2a2c39592de3da1cca5ee90fffce15955271a8b08bc095264c574ed`
both before and after the build. The complete band and layer inventory is
[`results/autonomous_divide05b_composition_audit.json`](results/autonomous_divide05b_composition_audit.json).
This snapshot includes the current MUL/shift circuits and memory machinery;
subsequent byte-memory changes require a fresh inventory. No canonical file
was changed by this audit.

**This divider cannot be directly composed while retaining the VM's strict
35-token per-instruction frame.** This identifies a blocker in the measured
construction, not an impossibility theorem for a different 24-layer divider.

| Constraint | Standalone divider | Canonical VM snapshot |
|---|---|---|
| Token result schedule, zero-based | `QB0..3` at 241..244, `RB0..3` at 245..248; `DIVEND` at 249 | AX bytes at frame offsets 6..9, END at 34 |
| Persistent arithmetic state | Emitted carry, borrow, seed, and reciprocal tokens | Fixed architectural frame bytes and ordinary layer KV cache |
| Residual allocation | 896/896 channels | 889/896 channels, seven unallocated |
| FFN units at L11 | 4,469 | 1,651; direct sum 6,120 exceeds 4,864 by 1,256 |
| FFN units at L13 | 4,526 | 352; direct sum 4,878 exceeds 4,864 by 14 |
| Early operand attention | Divider rewires L4/L5/L6 gathers | All 14 query heads at L4 and L5 already active; L6 uses six |
| RMSNorm compensation | `NORM_K=1e12` | `NORM_K=3000` |

The causal dependency is specific: reciprocal digits are completed by the
late FFNs (including L22), emitted as `X2N` tokens, then gathered into
`RNIB` at L4 and `SDN` for the next Newton iteration. Likewise, carry and
borrow chains use their own previous emitted token as the next arithmetic
input. Emission reintroduces these computed values at embedding depth on
the next call. Removing the arithmetic tokens removes that path. A standard
KV cache at L4 contains keys and values projected from the input to L4;
it cannot contain a result first computed at L22/L23 of an earlier position.
Additional fixed frame positions therefore do not provide the same late-to-
early feedback. The first required architectural AX byte is also due before
any of the standalone quotient/remainder bytes exist.

There are concrete storage and scheduling collisions as well. The VM already
aliases `IMM1` as `CMP_STK[680:712]`, `OPB2` as `ARITH_BITS[54:86]`,
`CPAXB` as `ARITH_BYTE[560:568]`, and `TB` as MUL columns/carries at
`[728:736]`/`[736:744]`. Its operands arrive in `CMP_STK`/`AZB`; MUL writes
all result bits by L18, L20 gathers the correct result byte at each AX row,
and L23 emits the byte. Those bands and the active memory heads cannot be
treated as free without phase and liveness analysis. Concatenating existing
FFNs exceeds width even before routing, and the different normalization
scales prevent unmodified matrix superposition.

A strict-frame implementation needs a new arithmetic construction that
produces the chosen 32-bit DIV or MOD result in the AX marker's residual
path (or another proven causal schedule), with a gate and output route into
the existing AX-byte emission. That work needs a scaled arithmetic layout,
a bounded seed-error argument, parallel carry/correction circuits whose
layer dependencies fit, and measured per-layer resource/liveness checks.
There is currently no implemented or validated schedule satisfying those
requirements. Emitting the 250 scratch tokens, hiding a host reciprocal,
or changing the frame stride would change the contract and is not counted
as integration.

## Historical notes (superseded by the checkpoint above)

The following sections preserve earlier diagnoses and results. Their
status claims describe those earlier revisions, including the 88-layer
prototype; they should not be read as the current implementation status.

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
  python -m pytest -q c4_release/tests/test_autonomous_divide_newton.py \
  c4_release/tests/test_autonomous_divmod.py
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
