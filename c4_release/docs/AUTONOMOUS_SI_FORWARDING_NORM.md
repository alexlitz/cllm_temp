# Existing-slot SI forwarding and exact normalization

[draft — pending review]

Corpus sources 325/326 compile `x=50; x=x+7` and `x=50; x=x+28`. Their expected
exits 57/78 are correct in the old model, but each emitted trace has one wrong
token: step 13, offset 21, the low byte of STK immediately after SI. The pop moves
SP from 0xfff0 to 0xfff4, equal to the destination. STK still emits 50; the later
MEM address/value and the next frame's STK are correct. Steps are zero-based.

The genuine B1 reproduction and subsequent teacher-forced diagnostic are
preserved separately in `analysis/autonomous_qwen05b/si_forwarding_baseline.json`.
The two original compiled cases and their corpus evidence are preserved in
`si_forwarding_original_cases.json`. The baseline model source is from
`e7269850`, SHA-256 159bda64…; its routes and addresses are correct.

At step 13, row 20 (absolute query position 664), L22 memory attention chooses:

| Key | Position | Address | Score |
|---|---:|---|---:|
| Old SI, step 5, row 30 | 394 | 0xfff4 | 4,917,046 |
| Current SI early AX byte, step 13, row 6 | 650 | 0xfff4 | 4,917,017 |

The 29-point wrong-key advantage follows the per-row RMS/amplitude difference:
old address-phase amplitudes are about 0.999689, current ones about 0.999607–
0.999658. The current value is 57. This is not an address-routing or oracle error.
The recency quadrature remains 0.25; increasing it would further penalize old
live stores against recent zero sinks.

The repair directly compiles the already tested three-anchor normalization
construction into ordinary weights. It uses COMP and two previously unused
channels 889/890, with gain 2^20 and anchors (24, 16, 8) times that gain. Since
24²+16²+8²=896, the float32 RMS multiplier is an exact power of two while the
bounded VM payload does not alter the rounded variance. Three final-layer
SwiGLU units cancel the anchors using gate 32 and scale −1/32 before final tied
logit readout. The earlier wrapper probe measured zero residual anchors and a
maximum normalization deviation of 7.35e-40, confined to subnormal tails
(`si_forwarding_frozen_anchor_B1.json`, preserved from the independent agent's
two-case B1 run).
No forward override, runtime host values, or state overlay is
introduced. Memory routes and the recency slope are unchanged.

The stock config remains hidden 896, 24 layers, FFN 4864, 14 query/2 KV heads,
151,936 vocabulary entries and tied embeddings. Dense parameters remain
494,032,768; used residual channels increase 889→891. Maximum FFN use is 3,688;
the final layer uses 856 units, including the three cancellation units.

`si_forwarding_anchor_weight_parity.json` proves every one of 291 state-dict
tensors equals the frozen `autonomous_qwen05b_normanchor` wrapper exactly:
630,167,424 elements checked, counting tied aliases. This CPU comparison took
16.696 seconds and 5,181.93 MiB peak RSS. It is parameter-equivalence evidence,
not execution throughput. The original comparison script is archived under
`analysis/autonomous_qwen05b/probes/frozen/` with its matching recorded hash.

The targeted validator now has 27 byte-memory cases: the prior 20, both compiled
updates, existing-slot 0↔0xffffffff overwrites, left/right SI overlap, and an
SC update inside an existing word. Literal oracle expectations pass, and
36 fast oracle/harness tests pass. The optional `--history` flag adds all eight
finite-history fixtures. The completed genuine gate passes **35/35 cases**:
27 byte-memory cases and eight history cases, **586 complete frames and
20,545 per-sequence emitted tokens**. The batched run took
426.984 seconds including build, with 3,295.65 MiB peak CPU RSS.
The longest tested prompt plus output is 3,091 tokens. Every source
hash in `si_forwarding_normanchor_gate.json` matches the frozen tested files.
Counts include every byte, memory field, marker and HALT; they are not physical
forward-call counts summed across repeated batch members.

The full coupled fixture coverage now passes **135/135 cases** on frozen
checkpoint `70cbfaab`: 94 instruction/byte-memory cases, eight history cases,
27 baseline programs and six widened-fetch cases. This covers **1,574 complete
frames, 55,225 per-sequence emitted tokens and 24,530 completed physical forward
calls**. The longest prompt plus output is 6,295 tokens; peak recorded CPU RSS
was 3,326.35 MiB. Every recorded source hash matches the tested files, including
model SHA-256 `52a5a66da40cf7bec10d2266bb92835b89a7d890740c3bd3c019c180bf1f9f58`.

This coverage comes from two invocations. The original combined run passed
131 cases before CUDA ran out of memory during the `jump_767` prefill. Its
`integrated_normanchor_gate.json` remains unchanged with `complete=false`, and
the traceback is retained in `integrated_normanchor_gate_interruption.json`.
After GPU memory became available, the unchanged fetch validator passed only
the four remaining cases: `jump_767`, `cross_255`, `call_256`, and
`back_branch_256`. Their results are in
`integrated_normanchor_fetch_remaining.json`. The failed forward attempt is
excluded from completed-call counts; its partial kernel work was not measured.
`integrated_normanchor_coverage.json` records the exact union, report hashes,
source equality and invocation commands. No aggregate wall time or throughput
is inferred across the interruption.

This normalization repair does not remove the CAM's positional horizon. It
also does not establish full-ISA/corpus conformance. Long-context BOS parking
and older live-frame loads beyond these finite fixtures require separate tests.
