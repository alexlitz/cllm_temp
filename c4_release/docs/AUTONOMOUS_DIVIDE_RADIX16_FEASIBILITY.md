# Strict-frame radix-16 division: CPU feasibility checkpoint

A later [normalization experiment](AUTONOMOUS_DIVIDE_NORMALIZATION.md) repairs
the component with three exact anchors. The measurements below retain the
original single-anchor failures; they are not overwritten by that follow-up.

The candidate is **not ready for integration or GPU validation**. Its fp32
arithmetic control passes 52/52 cases when RMSNorm is removed, but actual
stock RMSNorm causes scalar-state drift. The best tested local compensation
does not repair the complete circuit. This work is separate from the frozen
250-token standalone divider (`08b68083`, composition audit `f82f5c42`).

The component compiler is
[`divide_radix16_feasibility.py`](../c4_min/divide_radix16_feasibility.py).
It constructs genuine `Qwen2MLP` modules with hidden size 896, intermediate
width 4864, SiLU, fp32 weights, and stock `Qwen2RMSNorm` with epsilon 1e-6.
Exact residual-state inputs are supplied only as initial unit-test fixtures;
no arithmetic values are injected between stages. This is not a causal model
run: it has no attention, embedding lookup, token generation, or VM frame.
Quotient bits and rounded remainder limbs are decoded only for scoring.
There is no compiled MOD byte decoder or small-divisor path.

## Conditional layer schedule

For `b >= 16`, the leading quotient nibble is necessarily zero. The circuit
can initialize from the top dividend byte and perform seven radix-16 steps,
rather than eight. This creates a possible 21-stage arithmetic schedule:

| Layers | Proposed work | Implementation status |
|---|---|---|
| L0 | Existing frame role decoding | Existing VM |
| L1 | Gather all divisor AX bits | Existing VM |
| L2 | Move four STK byte gathers here; pack limbs and dividend nibbles | Proposed; attention not compiled or tested |
| L3–L20 | Six radix-16 steps, three FFNs each | CPU component tested; normalization gate fails |
| L21–L23 | Last radix-16 step | CPU component tested; normalization gate fails |

A read-only CPU build of canonical commit `36bea38e` (source SHA-256
`159bda6410b4aa49dbab526c9c1a1adef8c472f324d5ce61d467b405f46e63cc`,
unchanged during the build) has only four active query heads at L2,
so moving four gathers there does not exceed the query-head count. It still
requires compatible shared KV wiring, role selection, and interference tests.
The canonical STK comparison/MUL gather is currently at L9; leaving it there
would make this schedule impossible without a different start point.

The first AX byte requires the two least-significant quotient nibbles.
The penultimate digit finishes at L20; final validity flags exist at L22.
In principle L23 can write byte zero directly from those flags and the
stored penultimate nibble. Upper quotient bytes finish by L17 and could
use the existing L20 byte-gather path for later AX rows. This is a proposed
route, not implemented VM integration. MOD is harder: its selected 16-bit
scalar limbs first exist at L23 and still need exact byte decoding.

The shortcut excludes `b=0..15`. Those cases need a separate construction,
including the canonical zero-divisor result, and must be included before
claiming a full DIV/MOD instruction.

## Three-stage arithmetic and resources

For remainder `r`, next input digit `a_j`, and radix 16:
`u=16*r+a_j`, `q_j=max{k in 0..15: k*b <= u}`, `r'=u-q_j*b`.
Split at `B=65536` and scale scalar registers by `2^-20`.
For each candidate k, stage one computes the low-limb borrow count
`c_k=-floor((u_low-k*b_low)/B)` using k thresholds. Stage two compares
`u_high-k*b_high-c_k` with zero. It also computes the top nibble of each
candidate low remainder, preparing the next radix shift *before* selection.
Without that additional work, selection would require a fourth dependent
stage before the next digit could start. Stage three selects the candidate,
writes quotient bits, and clears scratch through actual residual writes.

The basic stages use **240 / 526 / 99 FFN units**; the last middle stage
uses 46 because no next-digit shift is needed. The layout occupies **109
channels**, including two constants, divisor/input limbs, eight dividend
nibbles, 16 borrow counts, 16 shift counts, 16 candidate high limbs, 15 valid
flags, and 32 quotient bits. Adding these FFN counts at L3–L23 fits the
measured VM layer capacities: the largest combined layer is L3 at
**3,928/4,864 units**, including the tested compensation variant. The report
contains the full current VM resource inventory and proposed sums. This does
not allocate 109 new free channels:
the VM has only seven unallocated channels, so a phase/liveness plan is
still required. Existing arithmetic aliases and unconditional writes such
as the L9 STK gather must not overwrite divider state.

An early implementation mixed large staircase terms and small residues
inside the same down projection. That lost low bits even with normalization
disabled. The retained construction keeps borrow and shift counts separate
until the final affine selection. This repaired the fp32 arithmetic control;
all 52 control cases now have correct quotient bits, rounded remainders,
and intermediate limbs within half an integer unit.

## Actual normalized results

All probes use the same 52 cases: 28 edges/exact-multiple neighbors and 24
seeded pairs, alternating full-width and small (at least 16) divisors.
The 64 background lanes hold +1.5 as a controlled live-state perturbation;
they are not claimed to reproduce a particular complete VM activation.
Every failed case and its first bad digit is retained in
[`results/autonomous_divide_radix16_feasibility.json`](results/autonomous_divide_radix16_feasibility.json).

| Probe | Decoded quotient exact | Rounded remainder exact | All intermediate limbs within 0.5 |
|---|---:|---:|---:|
| No RMSNorm: arithmetic control | 52/52 | 52/52 | 52/52 |
| RMSNorm K=3000, no background | 41/52 | 8/52 | 8/52 |
| RMSNorm K=3000, 64 background lanes | 25/52 | 3/52 | 3/52 |
| RMSNorm K=1e12, 64 background lanes | 42/52 | 8/52 | 8/52 |
| K=3000, 64 lanes, compensated linear copies | 32/52 | 8/52 | 8/52 |

For example, with K=3000 and 64 background lanes, normalized ONE starts at
`0.9999921321868896`. Saturated staircase differences multiplied by ONE
carry approximately its square. A one-unit borrow therefore has an error
near `1 - n^2`; multiplying that error by 65536 contributes about **1.03
integer units**, exceeding the half-unit guard. Residual replacement and
conditional selection introduce further scale errors, and subsequent
radix shifts amplify them. Larger K alone is insufficient: even the K=1e12
probe starts at `0.9999999403953552` in fp32 and fails the full recurrence.

The linear compensation diagnostic uses
`g(n)=(-1-2/e)*SiLU(n)+(-3-2e)*SiLU(-n)`, satisfying `g(1)=1` and
`g'(1)=-1`. Thus `x_norm*g(n)` cancels first-order scale error for an
unconditional copy or clear. Its actual fp32 primitive test improves those
copies. It adds units (240 / 542 / 168 per normal digit), but conditional
selection and borrowed integer counts still fail; this is not a complete
normalization repair. In that probe, `0xffffffff / 16` first produces low
limb `257.054443359375` where 255 is required at digit 2, and eventually
reports a rounded remainder of 135189 instead of 15.

The candidate therefore needs a stable representation/requantization of
integer carries and remainder state, a compatible result-byte decoder,
small-divisor handling, and a proven VM band/attention schedule. A bit or
byte limb construction with bounded precision may be a better next direction;
it must fit the same dependencies and resource budget. Neither the 52/52
unnormalized control nor the separate 61/61 standalone token audit establishes
a strict-frame solution.

## Reproduction

```sh
PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m c4_min.divide_radix16_feasibility --extra 24 \
  --report /tmp/divide-radix16-feasibility.json

PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m pytest -q c4_release/tests/test_divide_radix16_feasibility.py
```

Five CPU probes took **9.09 seconds**, peak RSS **1,058,208 KiB**. The
separate canonical resource build took 11.27 s and peaked at 3,393,180 KiB. Each
probe used one batch of 52 fixtures and 21 actual MLP calls; no model/token
forward count is implied. Four regression tests passed, covering the fp32
arithmetic control, the normalized failure, the unsupported small-divisor
boundary, and the first-order linear compensation primitive. No GPU run was
attempted because the normalized CPU gate failed.
