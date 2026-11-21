# Autonomous comparison, bitwise and LEA checkpoint

*[draft — AI-written, pending review; 2026-11-20]*

This work starts from canonical checkpoint `370a0c5e`, retaining its stock
Qwen2.5-0.5B geometry, seed startup, 32-bit word-memory path and strict 27-program
validator. It adds signed comparison, bitwise and LEA instruction gates. It does
not establish full-ISA/corpus coverage or overlapping byte/word memory behavior.

## Reviewed upstream work and changes

The advanced autonomous branch's `b92fc562` correctly identifies the need for
bipolar bit outputs: a clear bit needs a negative emission signal strong enough
to dominate the previous input token's embedding. This implementation uses all
four operand-bit combinations for OR, AND and XOR. It suppresses the adder on
all four AX bytes and requires both AX role and byte emission, so the row that
emits the SP marker cannot receive a competing bitwise byte pattern.

The comparison implementation in `45c35758` communicates subtraction scratch
through non-store MEM value tokens. Those fields must remain zero in the strict
35-token frame, so that implementation was not imported. Here comparisons
complete inside the AX-byte-zero forward:

1. Existing `AZB` holds all four previous AX bytes. Four attention heads at layer
   9 gather the previous STK bytes before layer 10 cancels marker-row byte echoes.
2. Layer 9 forms per-byte less/greater flags using a **difference of two SiLU
   thresholds**, which saturates to a predicate rather than retaining the raw
   byte-difference magnitude. The most significant byte uses signed weights;
   the other bytes use unsigned weights.
3. Layer 10 compares bytes from most to least significant, producing equality
   and signed-less-than flags. Layer 23 emits a full 32-bit Boolean result.

The inactive `IMM1` and `TB` allocations hold the gathered STK bits and byte
predicates. No residual positions are added or moved; the model still uses
**889 of 896 dimensions**. Root memory work's spare `MSEL[35]` remains available.
All legacy comparison writes to non-store MEM fields are removed.

LEA routes the previous BP and `imm << 2` through the existing full-width byte
adder. This adds no heads or residual bands. The new fixtures cover zero and
negative offsets, wraparound, the sign bit, and BP after ENT allocates locals.

## Reproduction and evidence format

From the isolated worktree root:

```sh
python -u c4_release/c4_min/validate_autonomous_isa.py --baseline --output c4_release/analysis/autonomous_qwen05b/isa_edge_gate.json
```

The instruction battery contains 15 operand pairs for each of six signed
relations, seven pairs for each of three bitwise operations, and five LEA
programs. Comparison orderings and bitwise answers are specified independently
as fixture constants. Every intermediate operation's reference answer is
checked after execution; the generated stream must match every reference token,
including all markers, zero non-store fields and the final halt.

The driver batches up to four equal-length programs. There is no padding,
attention mask, host state injection or teacher forcing. Each batch member
feeds back its own argmax token. A forward guard records prefill/decode shapes
and rejects other forward arguments. Artifacts distinguish physical shared
batch calls from tokens and forwards per sequence. The original 27 programs
run separately at batch size one through the unchanged checkpoint validator.

Each new fixture's prompt plus emitted stream remains below 800 tokens. This
checkpoint does not extend the existing CAM history or fetch-index bounds.
The source hashes in the artifacts identify exactly which model and validators
were measured; timings come from a shared workstation, not dedicated benchmarks.

## Measured instruction results

All **44 instruction programs** pass: **494 complete frames** and **17,334
emitted tokens** across the independent sequences. Batched execution uses
**4,457 physical model forwards**; this is distinct from the sum of per-sequence
token counts. Every checked frame includes the non-store zero-memory fields.

| Instruction family | Operand checks | Programs | Exact |
|---|---:|---:|---:|
| EQ / NE / LT / GT / LE / GE | 15 pairs × 6 relations | 30 | 30 |
| OR / AND / XOR | 7 pairs × 3 operations | 9 | 9 |
| LEA | 5 offset/frame cases | 5 | 5 |

The resulting stock model has **494,032,768 dense parameters**, **423,348 nonzero
parameters**, **889 used residual dimensions**, and a maximum of **3,454 FFN
units** in any layer. The real Qwen2.5-0.5B configuration remains unchanged.

Raw artifact: [instruction and regression gate](../analysis/autonomous_qwen05b/isa_edge_gate.json).

The original **27/27 programs** also pass at batch size one: **172 frames** and
**6,047 forwards**. Combined, the run covers **71 programs / 666 frames / 23,381
sequence tokens**, using **10,504 physical forwards** with the instruction
batches counted once. Peak process RSS was **3,272 MiB**.

Three final-source programs were also rerun at batch size one: wide equality,
signed LT extremes/adjacent values, and wide OR. All **3/3** passed, covering
**39 frames / 1,368 forwards**, with identical expected streams to their batched
counterparts. This is separate from the 71-program count above.

```sh
python -u c4_release/c4_min/validate_autonomous_isa.py --batch-size 1 --only cmp_eq_1 cmp_lt_2 bit_or_1 --output c4_release/analysis/autonomous_qwen05b/isa_b1_parity.json
```

Raw artifact: [single-sequence parity](../analysis/autonomous_qwen05b/isa_b1_parity.json).

This checkpoint does not include the separate refreshed-memory-sink or longer
history selector changes. Those need a coupled regression after integration.

The later combined checkpoint completes that regression: **79/79 programs,
1,020 frames, 35,779 emitted sequence tokens and 18,244 physical forwards**,
including these 44 instruction programs, all 27 original B1 programs, and eight
longer history fixtures. All tokens and stop markers match. Its 423,392 nonzero
parameters and 3,455-unit maximum FFN include the refreshed sink and both
long-trace selector repairs. See `AUTONOMOUS_MEMORY_HISTORY.md` and
[`integrated_isa_history.json`](../analysis/autonomous_qwen05b/integrated_isa_history.json).
