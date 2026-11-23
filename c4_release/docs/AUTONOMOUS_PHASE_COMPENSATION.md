# Token-derived positional phase compensation

*[draft — AI-written, pending review; 2026-11-20]*

The isolated phase-compensated carrier passes nine genuine-loop token gates,
including all 296 frames of corpus case 750. The CPU evidence below separately
measures the positional approximation; neither establishes unlimited memory retention.
The experiment retains stock Qwen2 modules, 896 hidden dimensions, 24 layers,
4864 FFN units per layer, tied embeddings and ordinary RoPE.

An unused L0 query head has zero Q weights. Its existing group-0 value lane 18
contains the BOS marker bit, so uniform causal attention ideally produces
`x = 1/(position+1)`. Stock Qwen2Attention tests at 13 positions through 20000
measured maximum relative error `2.98e-8`. These tests use explicitly synthetic
cached token projections; they are not generated VM traces.

A shared right-hinge spline maps x to cosine/sine for RoPE pairs 24–31.
Adaptive integer-position knots cap spacing at 32. The scalar is the only new
persistent channel. Sixteen QAXB lanes can be cleared after their final L8
read, reused for coefficients at L9, and used to pre-rotate ADRB/MQB at L10.
SwiGLU multiplication uses the identity `SiLU(z)-SiLU(-z)=z`.

| Addition | Units | Layer total on anchored baseline |
|---|---:|---:|
| Clear 16 QAXB lanes at L8 | 16 | 2099 |
| 904 hinges plus affine terms at L9 | 906 | 1436 |
| Rotate both address bands at L10 | 160 | 701 |

The CPU stock FFN/RMSNorm sweep tested all 20,001 integer positions. Maximum
final rotation component error was `1.074e-6`, maximum squared-radius error
`7.153e-7`, and measured RMSNorm change zero. Proposed width is 892/896 with
the anchored baseline; peak CPU RSS was 3330 MiB.

Ideal CAM score replay with the measured spline coefficients produced zero
wrong bytes and zero wrong-address winners across 9168 queries from 14 corpus
fixtures. ID 750 changed from 50 wrong ideal bytes to zero at unchanged
`R_REC=800`; its minimum correct-address margin was 38498. Minimum distinct-value
recency margin across the fixtures was 843.70. This replay excludes full-model
selector interactions and the final address-multiplication/QK rounding.

Position coverage and live memory age are different bounds. Even perfect
address-phase compensation leaves the separate recency lane: at age 20000,
R800 loses 412625 against a fresh sink, exceeding the 193600 content margin.
No recency setting changes are part of this checkpoint.

The [archived CPU report](../analysis/phase_compensation_cpu/phase_compensation_cpu.json)
and [score replay](../analysis/phase_compensation_cpu/compensated_memcam_audit.json)
retain their original source/input hashes. Adjacent scripts are byte-identical
archives of the `/tmp` probes; they retain those original workstation paths.
The replay input age inventory remains identified by hash in the report.
The generated phase table is reproducible from the archived CPU component
probe and is not a model input or a committed parameter checkpoint.

## Isolated token-model integration

`autonomous_qwen05b_phasecomp.build()` first constructs the anchored carrier
from `70cbfaab`, then appends ordinary weights with
`autonomous_phase_compensation.compile_phase_compensation()`. The canonical
builder is unchanged. All spline coefficients are compiled before execution;
the runtime receives input token IDs and the ordinary KV cache only.

The integrated construction uses 892 residual dimensions and retains the
original maximum of 3688 active FFN units in any layer. A genuine CPU HALT
gate passed all 36 emitted tokens with peak RSS 3298 MiB; its source-hashed
report is [phasecomp_cpu_halt.json](../analysis/autonomous_qwen05b/phasecomp_cpu_halt.json).
This single test does not establish memory or long-history correctness.

`validate_autonomous_phasecomp.py --staged-long` runs eight short B1 gates
covering zero fill, overwrite, byte overlap, compiled local-variable updates,
and present/missing history. It runs corpus 750 only if every preceding gate
passes. The driver records complete emitted IDs, independent expected hashes,
physical forward calls, shapes, source hashes, and resources. It performs no
teacher-forced diagnostic forwards.

The [GPU report](../analysis/autonomous_qwen05b/phasecomp_token_gate.json) records
9/9 complete-token passes in float32 with TF32 disabled: 406 frames and 14,219
physical B1 generation forwards. All calls use token IDs, the ordinary KV cache,
and `use_cache=True`; decode inputs are `[1, 1]` with no supplied attention mask.
The eight smoke cases account for 110 frames and 3858 tokens. Corpus 750
accounts for 296 frames and 10,361 tokens, including its emitted stop token,
and ends at AX = 105. Its prefill shape is `[1, 285]`, so prompt plus emitted
trace contains 10,646 tokens. This case completed in 832.26 seconds within a
900-second watchdog. The entire run took 1087.26 seconds including construction.
Peak RSS was 3408.10 MiB; peak allocated GPU memory was 2255.07 MiB.

The [post-run CPU audit](../analysis/autonomous_qwen05b/phasecomp_token_gate_audit.json)
reconstructs the fixtures and recompiles case 750, reproduces every full-token comparison,
verifies all 33 recorded source hashes, and freezes the corpus source, sample
hash, and per-program hashes. There were zero teacher-forced diagnostic forwards.
The config's inherited `dtype: bfloat16` metadata is not the execution dtype;
the driver asserted float32 for every parameter and records it explicitly.

This is the first completed genuine-loop result for case 750 in this track.
The earlier uncompensated B4 corpus run timed out after 8447 correct-prefix
tokens, before the ideal-score prediction's first bad step. That timeout did
not demonstrate an actual wrong token. The new result therefore establishes
successful execution with compensation, without an observed failing baseline
for this fixture. The separate centered-parking change and DIV composition are
absent from this isolated checkpoint and require coupled validation.

## Composition with centered parking

A separate worktree based on `a9f13f28` combines the anchored carrier and
centered-parking weights from `7205fce8` with this phase compiler. The
[combined smoke report](../analysis/autonomous_qwen05b/phase_parking_smoke.json)
passes all eight short cases: 110 frames and 3858 physical B1 forwards. Every
emitted trace is identical to its phase-only counterpart. This run took
126.12 seconds and peaked at 3443.54 MiB RSS.

The subsequent [selected corpus report](../analysis/autonomous_qwen05b/phase_parking_corpus_token_gate.json)
passes all three selected sources. The separate
[CPU readiness report](../analysis/autonomous_qwen05b/phase_parking_corpus_readiness.json)
retains the 88-source denominator and validates all reference exits before
model generation.

| Corpus ID | Batch size | Complete frames | Checked emitted tokens | Final AX |
|---|---:|---:|---:|---:|
| 450 | 2 | 451 | 15786 | 171 |
| 451 | 2 | 427 | 14946 | 153 |
| 776 | 1 | 156 | 5461 | 15625 |

The paired run used 15,786 physical calls over 880.67 seconds. Case 451 halted
after 14,946 tokens; its subsequent 840 lane outputs were excluded from its
checked trace while case 450 finished. Case 776 used 5461 physical calls over
167.58 seconds. Together they produced 36,193 checked tokens with 21,247
physical forwards. Maximum prompt-plus-trace length was 16,135 positions.
Prefill shapes were `[2, 349]` and `[1, 325]`; decode shapes were `[2, 1]` and
`[1, 1]`, with no supplied masks or padding. Actual parameters were float32,
TF32 was disabled, and the original 494,032,768 parameters and 892 used
residual dimensions were retained. Peak RSS was 3335.80 MiB; peak allocated
GPU memory was 2985.35 MiB.

The declared limits were 512 steps, 20,000 total positions, 50,000 checked
tokens, and 1800 seconds per case. All streams stopped on emitted HALT before
their budgets. The report lists three passes and 85 not-selected rows; the
CLI returns one because its existing success criterion requires 88 model
passes. This subset result does not certify the unselected programs.

The [post-run audit](../analysis/autonomous_qwen05b/phase_parking_postrun_audit.json)
rechecks the frozen source hashes and full emitted traces against both the
independent word-state reference and the byte-memory oracle. It also verifies
batch accounting and the corrected tokens at the archived baseline's first
divergences: zero-based step 357/STK byte 0 for cases 450 and 451, and step
153/PC byte 0 for case 776. The baseline 776 run had a wrong token before its timeout.
These are results for the combined anchored, phase-compensated, centered
carrier; they do not isolate each change's contribution. DIV/MOD composition
and the complete corpus remain separate gates.
