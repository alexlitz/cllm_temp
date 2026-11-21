# Autonomous Qwen2 MUL and shift checkpoint

*[draft — AI-written, pending review]*

This checkpoint adds low-32-bit `MUL`, `SHL`, and arithmetic `SHR` to the
stock Qwen2 token machine after `6a353cd8`. It retains the 24-layer, 896-wide,
4,864-FFN Qwen2.5-0.5B config, tied embeddings, and 35-token state frames.
Only generated tokens carry state between instructions. Non-store `MNP`
address and value bytes remain zero; multiplication does not use them as
scratch space.

The shift count is the entire unsigned 32-bit AX value. `SHL` returns zero
for counts >=32. `SHR` sign-fills and returns either zero or `0xffffffff`
for counts >=32. These semantics match
[`clever_minflop_fp32_runtime.py`](../examples/clever_minflop_fp32_runtime.py)
and the fp64 `ShiftCell` in
[`clever_fp64_blogspec_alu.py`](../examples/clever_fp64_blogspec_alu.py).
The older `c4_min/ISA_SPEC.md` descriptions of logical SHR and masked counts
conflict with those canonical runtimes; the concrete counterexamples are
recorded in [`INTERP_ORACLE_PROOF.md`](INTERP_ORACLE_PROOF.md).

## Construction and capacity

At the AX marker, L9 collects all 32 previous STK bits; all AX bits are already
available. L10 uses 528 bit-pair AND units for product terms with degree below
32. Eight base-16 columns and their carries are scaled by 1/128. L11–L18
convert one column per layer into four result bits and a carry, using
saturated differences of two SiLU gates. Scaling avoids large residual
coordinates that would disturb RMSNorm.

Shifts use a high-count-zero predicate and direct bit routing at L11. L20
copies the computed result byte from the AX marker (including distance-zero
self attention for the first byte); L23 emits the byte. Those heads permit
marker sources. No external arithmetic result or host state is supplied to
model execution.

The construction adds no residual dimensions: it reuses the dead next-op
`OPB2[0:32]` band for result bits, `TB[8:32]` for flags/columns/carries, and
`CPAXB` on AX rows for the selected result byte. Fetch2's output is disabled,
but its Q/K/V authorship stays intact because the instruction-fetch heads
share K projections. Existing comparison scratch uses `TB[0:8]`.

| Resource | Measured value |
|---|---:|
| Dense parameters | 494,032,768 |
| Nonzero parameters | 478,416 |
| Residual dimensions used | 889 / 896 |
| Maximum FFN units | 3,670 / 4,864, at L3 |
| Arithmetic L11 units | 1,651 |
| Arithmetic L18 units | 992 |

## Gates

The CPU gate compiles the arithmetic through the actual `FFN.unit` weight
compiler and evaluates float32 matrices and RMSNorm on synthetic AX-marker
residuals. Its 2,419 cases include an edge-product cross product, 1,024 seeded
random products, and positive/negative shifts across counts 0–33 and large
counts. All passed; minimum bit distance from the 0.5 decision boundary was
0.484375, and maximum scaled column/carry magnitude was 3.663884. This is an
arithmetic-circuit test with supplied operand bands, not an attention or
end-to-end token test.

The genuine token gate has 23 programs with 69 independent fixed operator
answers. All 23 passed every token: 299 frames, 10,488 emitted sequence tokens,
and 2,736 physical batched forward calls. Each program uses a 141-token
prompt and emits 456 tokens. Batches have size 4, except the final batch of 3;
inputs have shapes `[B,141]` for prefill and `[B,1]` for decoding, with no
padding, masks, embedding overlays, or reference-driven tokens. Fixture-answer consistency is checked before model
construction; no oracle state is passed to generation. The frame-comparison
reference is evaluated after execution. Each trace compares all PC/AX/SP/BP/STK
bytes, memory fields, markers, and the stop token.

The original 27 regression programs also passed at batch size one: 172 frames
and 6,047 emitted tokens/physical forwards. Combined, the main report is
50/50 programs, 471 frames, 16,535 sequence tokens, and 8,783 physical forwards.
Peak process RSS was 3,262.03 MiB (below the 8 GiB budget).

A separate batch-size-one parity run passed `mul_1`, `shl_5`, and `shr_1`:
39 frames and 1,368 emitted tokens/physical forwards. These cases cover the
all-ones product, overflow, large shift counts, and signed right shifts;
[`arithmetic_b1_parity.json`](../analysis/autonomous_qwen05b/arithmetic_b1_parity.json)
records `[1,141]` prefill and `[1,1]` decode inputs.

The complete report is
[`arithmetic_edge_gate.json`](../analysis/autonomous_qwen05b/arithmetic_edge_gate.json).
The report records source hashes, exact input shapes, per-sequence token
counts, physical forward counts, model configuration, and peak RSS.

```sh
python -u c4_release/c4_min/validate_autonomous_arithmetic.py \
  --baseline \
  --output c4_release/analysis/autonomous_qwen05b/arithmetic_edge_gate.json
```

The B1 parity command is:

```sh
python -u c4_release/c4_min/validate_autonomous_arithmetic.py \
  --batch-size 1 --only mul_1 shl_5 shr_1 \
  --output c4_release/analysis/autonomous_qwen05b/arithmetic_b1_parity.json
```

This is a bounded instruction checkpoint, not exhaustive 32-bit numerical
conformance or full-ISA completion. All new token traces end at 597 total
positions. It was measured on the isolated branch before the parent branch's
long-history memory/role fixes and instruction-fetch widening. LC/SC byte
coherence, DIV/MOD composition, longer histories, and the 88-program corpus
remain separate gates. This checkpoint makes no 217/332-parameter minimal
machine equivalence claim.

## Coupled integration smoke

After merging the refreshed sink, role/operand selector repairs and 16-bit
instruction fetch, **12/12 programs** pass: six comparison/bitwise/arithmetic
fixtures plus all six cross-page fetch programs. This covers 101 frames,
3,547 emitted sequence tokens and 1,723 physical forwards. The compiled CPU
circuit gate still passes 2,419 cases. The merged model has 478,500 nonzero
parameters and 889 used dimensions. Source hashes match the completed report
`analysis/autonomous_qwen05b/integrated_arithmetic_fetch_smoke.json`.

This smoke is distinct from the earlier 79-program integrated gate and the
isolated 50-program arithmetic gate. Full coupled coverage, including byte
memory once repaired, remains the next integration gate.
