# Autonomous VM memory-history checkpoint

[draft — pending review]

The final combined checkpoint passes **79/79 programs**, including all eight
history fixtures and both previously failing 71-frame cases. It checks **1,020
frames / 35,779 emitted sequence tokens** with **18,244 physical forwards**.
The source-hashed completed report is
[`integrated_isa_history.json`](../analysis/autonomous_qwen05b/integrated_isa_history.json).
Earlier failures below are preserved to distinguish the three separate repairs.

The old BOS-only zero sink returns an unrelated word in a measured longer
program. The new path reuses the emitted zero-valued MNP memory row as a recent
fallback key, without adding residual dimensions or host state.

## Measured before and after

`history_missing_32` stores 0xdeadbeef at 0x10004, executes 32 NOP instructions,
then loads unwritten 0x10014. The unchanged earlier builder (source from
`d55a5f80:c4_release/c4_min/autonomous_qwen05b.py`) returns 0xdeadbeef; the first
wrong token is step 37, offset 6 (AX byte 0). The refreshed builder returns zero,
with **39/39 frames and 1,366 forwards token-exact** (1,715 prompt+output tokens).
The same-age read of the real stored address also passes.

The full seven-case extension is **5 passed, 2 failed**:

| Cases | Frames each | Result |
|---|---:|---|
| present/missing after 16 NOPs |23| both pass, 1,027 total tokens each |
| present/missing after 32 NOPs |39| both pass, 1,715 total tokens each |
| overwrite after 32 NOPs, then load |43| pass, 1,887 total tokens |
| present/missing after 64 NOPs |71 expected| both fail before their final load |

Both 64NOP cases first diverge at step 57, offset 14: SP's high byte becomes 1
instead of 0 while the expected opcode is still NOP. Their final memory load
has not executed at that point. This is a separate upstream state/history
failure; it is not evidence that their final memory queries failed. The first
bad output is at absolute zero-based token position 2614. Each failed run
reached the configured generation budget without halting, and the validator
correctly returned exit 1.

These are specific passing traces, **not a general 1,887-token capacity bound**.
NOP-heavy aging supplies frequent zero sinks. Store-only bursts, other address
phase orientations, multiple aged live words and longer loops remain unverified.

## Mechanism and constraints

`G_MNPE` aliases the previously unused MSEL 35 slot (dimension 321); CARRY begins
at 322, and total band use remains 889/896. It marks non-store memory-end rows.
The L6 value selectors copy the four actual emitted zero bytes into VALB.
Address absorption remains enabled only by G_MEME: MNP rows get no address
content score. The L22 sink/recency keys admit both MNP and initial BOS; LMATCH
still means a real store. No computed memory value is supplied by the host.

The refreshed build has 423,065 nonzero parameters out of
494,032,768 dense parameters. Peak RSS in this run was 3266.54 MiB;
maximum FFN occupancy is 3,333/4,864. Six focused short programs also passed;
CPU oracle/harness checks: 26 passed, 1 optional GPU test skipped.

The source-hashed artifacts are `analysis/autonomous_qwen05b/history_baseline.json`
and `history_refreshed.json`. Both use identical source programs for the baseline
comparison. The validator's nonzero exit represents the observed failures,
not an interrupted run. The report was inspected after the process finished.

```sh
python -u c4_release/c4_min/validate_autonomous_qwen05b.py --device cuda:1 \
  --suite history --max-steps 80 \
  --output c4_release/analysis/autonomous_qwen05b/history_refreshed.json
```

## Further memory work

Byte coherence requires a byte-addressed oracle and per-byte latest-write
selection. One candidate is to key each emitted word-store value byte by
`base+k`, enable only one byte for SC, and query each LI byte independently.
Addresses must wrap modulo 2^32 and LC must sign-extend its selected byte.

This also needs same-step forwarding: STK is emitted before MEM. For example,
`IMM SP_INIT; PSH; IMM 0x12345678; SI` must already emit STK=0x12345678 after SI.
The existing prior-store CAM cannot see that future MEM emission. This is a
pre-existing static design gap, not a measured regression in this patch.

## Distant marker diagnosis and first repair

A diagnostic on the failing prefix found L0 role1 selecting a PC marker 2,043
tokens back. The four-frequency sidelobe at displacement 2,042 is 0.9779505 of
the peak, so the marker-type bonus outweighed the positional difference. This
created simultaneous PC/SP roles and a wrong instruction fetch. Copy/carry
heads still selected their intended keys at that first divergence.

The four L0 role queries now have four times the positional gain; shared keys
and class gates are unchanged. A nominal isolated-head margin check scans all
displacements through 32,768 (the previous import-time scan covered only ±96).
It does not establish whole-model capacity. The fast suite now has 28 passed
and 1 optional GPU test skipped.

The genuine 71-frame retest gets past the original SP divergence, reaches the
correct final AX and halts, but **still fails full-token equality**: its next
first mismatch is step 59, offset 27, a non-store MADDR byte. That failure is
retained in `history_role_fix.json`; it must be diagnosed before calling the
longer gate green. The report has `complete:true` and `passed:0`.

A separate 45-frame neighbor test passes both low-nibble directions and a later
read of the live word (1,973 total tokens), in `history_neighbors.json`, using
the preceding sink-only builder. These reports intentionally pin different
builder hashes. The validator now records selected cases, maximum steps and
completion, so a partially written report cannot masquerade as a final result.

## Marker-to-byte carry repair and combined gate

The next divergence came from L6 head 11 (`wacopy`). At step 59, its previous-row
operand is computed on an MNP marker, but its key gate rewarded byte tokens.
A distant byte at position 653 beat the intended marker at 2695, corrupting the
operand and carry into the second MADDR byte. The repaired query selects the
previous position without that incorrect type bonus. It is enabled only on
BYTEPOS rows, so inactive rows also park on BOS correctly.

The completed combined run passes all **44 instruction programs, eight history
programs and 27 original B1 programs**. Both 64-NOP history fixtures now emit
all 71 frames exactly, including zero non-store fields and the final stop token;
each has 3,091 prompt+output tokens. This is coverage of those concrete traces,
not a universal history bound. Overlapping byte-memory semantics remain a
separate work item.

The combined model has 423,392 nonzero parameters, 889 used dimensions and a
maximum 3,455 FFN units. Peak RSS is 3,271.56 MiB. The report distinguishes
35,779 per-sequence emitted tokens from 18,244 physical forwards: new instruction
and history fixtures use batches of at most four, while the original 27 fixtures
run at batch size one. All three recorded source hashes match the committed
builder and validators.

```sh
python -u c4_release/c4_min/validate_autonomous_isa.py --baseline --history \
  --output c4_release/analysis/autonomous_qwen05b/integrated_isa_history.json
```
