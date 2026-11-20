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
