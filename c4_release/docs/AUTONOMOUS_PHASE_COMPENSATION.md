# Token-derived positional phase compensation

*[draft — AI-written, pending review; 2026-11-20]*

This checkpoint freezes CPU feasibility evidence before token-model integration.
It does not establish a genuine-loop pass or unlimited memory retention.
The experiment retains stock Qwen2 modules, 896 hidden dimensions, 24 layers,
4864 FFN units per layer, tied embeddings and ordinary RoPE.

An unused L0 query head has zero Q weights. Its existing group-0 value lane18
contains the BOS marker bit, so uniform causal attention ideally produces
`x = 1/(position+1)`. Stock Qwen2Attention tests at 13 positions through 20000
measured maximum relative error `2.98e-8`. These tests use explicitly synthetic
cached token projections; they are not generated VM traces.

A shared right-hinge spline maps x to cosine/sine for RoPE pairs24–31.
Adaptive integer-position knots cap spacing at32. The scalar is the only new
persistent channel. Sixteen QAXB lanes can be cleared after their final L8
read, reused for coefficients at L9, and used to pre-rotate ADRB/MQB at L10.
SwiGLU multiplication uses the identity `SiLU(z)-SiLU(-z)=z`.

| Addition | Units | Layer total on anchored baseline |
|---|---:|---:|
| Clear16 QAXB lanes at L8 | 16 | 2099 |
| 904 hinges plus affine terms at L9 | 906 | 1436 |
| Rotate both address bands at L10 | 160 | 701 |

The CPU stock FFN/RMSNorm sweep tested all20001 integer positions. Maximum
final rotation component error was `1.074e-6`, maximum squared-radius error
`7.153e-7`, and measured RMSNorm change zero. Proposed width is892/896 with
the anchored baseline; peak CPU RSS was3330 MiB.

Ideal CAM score replay with the measured spline coefficients produced zero
wrong bytes and zero wrong-address winners across9168 queries from14 corpus
fixtures. ID750 changed from50 wrong ideal bytes to zero at unchanged
`R_REC=800`; its minimum correct-address margin was38498. Minimum distinct-value
recency margin across the fixtures was843.70. This replay excludes full-model
selector interactions and the final address-multiplication/QK rounding.

Position coverage and live memory age are different bounds. Even perfect
address-phase compensation leaves the separate recency lane: at age20000,
R800 loses412625 against a fresh sink, exceeding the193600 content margin.
No recency setting changes are part of this checkpoint.

The [archived CPU report](../analysis/phase_compensation_cpu/phase_compensation_cpu.json)
and [score replay](../analysis/phase_compensation_cpu/compensated_memcam_audit.json)
retain their original source/input hashes. Adjacent scripts are byte-identical
archives of the `/tmp` probes; they retain those original workstation paths.
The replay input age inventory remains identified by hash in the report.
The generated phase table is reproducible from the archived CPU component
probe and is not a model input or a committed parameter checkpoint.
