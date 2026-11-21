# A byte-sized divisor split leaves room for MOD decoding

This is a CPU arithmetic-component result, **not an integrated token VM**.
It uses actual stock Qwen2MLP and Qwen2RMSNorm modules at hidden 896 / FFN
4,864, with the three normalization anchors. Operands are synthetic residual
inputs. No reference value is inserted after initialization; reference
arithmetic only scores the resulting states and decoded output bits.

## Schedule

Split nonzero divisors at 256:

| Divisor | Arithmetic | Output decoder | Total FFN layers | Placement after operand gather |
|---|---|---|---:|---|
| 1–255 | Eight radix-16 digits, two layers each | One byte decoder | 17 | L3–L19 |
| 256–0xffffffff | Six radix-16 digits, three layers each | Three byte-decoding layers | 21 | L3–L23 |

For small divisors, the trial dividend is at most 4,079. One layer compares
it with the fifteen multiples of the divisor. The next subtracts the selected
multiple, emits quotient bits, and prepares the next trial dividend. The
prefix flags sum to the quotient digit, so this takes only 30 / 35 units per
digit (34 in the final selection layer). The remainder fits in one byte;
510 units decode its bits.

For large divisors, the leading quotient byte must be zero. Starting with
the dividend's top twelve bits therefore needs only six existing three-layer
digits. After the last selection, the remainder remains in two 16-bit limbs.
The decoder first counts each limb's high byte, then subtracts those bytes
and decodes their bits, then decodes the two low bytes. These layers use
1,020 / 1,022 / 1,020 units. Host rounding is not used to produce remainder
bits.

## Measured CPU result

- Small path: **510/510** quotient and remainder bit decodes correct, covering
  every divisor 1–255 with dividend 0xffffffff and a seeded random dividend.
  All intermediate scalar states are exact in this test.
- Large path: **287/287**, including divisor boundaries and seeded cases.
  Maximum intermediate scalar error is **0.000232074**, below half a unit.
- Maximum output-bit error is **6.34e-15** on both paths. Measured normalization
  change is zero for these synthetic states.
- Final run: 5.319 seconds, 1,034.01 MiB peak RSS, two CPU threads.

Evidence: [`divmod_byte_schedule_cpu.json`](../analysis/autonomous_qwen05b/divmod_byte_schedule_cpu.json)
and its [unchanged source snapshot](../analysis/autonomous_qwen05b/probes/frozen/probe_divmod_byte_schedule_20261121.py).
The snapshot records its own hash and the existing radix compiler's hash; it
uses this workstation's absolute repository path and writes its report under
`/tmp`.

An independent reviewer then checked **2,546 small-divisor and 695
large-divisor boundary pairs**, including zero numerators and limb boundaries.
All decoded quotient/remainder bits pass. Maximum individual limb error is
9.54e-7 / 1.87e-6 respectively; maximum combined large-state error is 0.000244.
These separate metrics avoid hiding opposing limb errors in the combined value.
The review took 14.34 seconds and 1,199.15 MiB peak RSS. Its
[report](../analysis/autonomous_qwen05b/divmod_byte_schedule_review.json) and
[source snapshot](../analysis/autonomous_qwen05b/probes/frozen/review_divmod_schedule_cpu.py)
remain component evidence, with the integration limits below unchanged.

## Integration still required

The component excludes divisor zero; the VM needs its explicit zero-result
guard. The layer placement is a schedule, not a measured combined VM budget.
Opcode gates, scratch liveness, all four AX-byte routes and the other opcodes
must still pass genuine generated-token checks. Quotient and remainder result
bands can potentially share storage on their disjoint opcodes, but that alias
is not part of this component measurement. The strict 35-token DIV/MOD VM
claim remains open.
