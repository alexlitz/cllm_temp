# Existing-slot SI forwarding and exact normalization

[draft — pending review]

Corpus sources325/326 compile `x=50; x=x+7` and `x=50; x=x+28`. Their expected
exits57/78 are correct in the old model, but each emitted trace has one wrong
token: step13, offset21, the low byte of STK immediately after SI. The pop moves
SP from0xfff0 to0xfff4, equal to the destination. STK still emits50; the later
MEM address/value and the next frame's STK are correct. Steps are zero-based.

The genuine B1 reproduction and subsequent teacher-forced diagnostic are
preserved separately in `analysis/autonomous_qwen05b/si_forwarding_baseline.json`.
The two original compiled cases and their corpus evidence are preserved in
`si_forwarding_original_cases.json`. The baseline model source is from
`e7269850`, SHA256159bda64…; its routes and addresses are correct.

At step13,row20 (absolute query position664), L22 memory attention chooses:

| Key | Position | Address | Score |
|---|---:|---|---:|
| Old SI, step5,row30 | 394 | 0xfff4 | 4,917,046 |
| Current SI early AX byte, step13,row6 | 650 | 0xfff4 | 4,917,017 |

The29-point wrong-key advantage follows the per-row RMS/amplitude difference:
old address-phase amplitudes are about0.999689, current ones about0.999607–
0.999658. The current value is57. This is not an address-routing or oracle error.
The recency quadrature remains0.25; increasing it would further penalize old
live stores against recent zero sinks.

The repair directly compiles the already tested three-anchor normalization
construction into ordinary weights. It uses COMP and two previously unused
channels889/890, with gain2^20 and anchors(24,16,8) times that gain. Since
24²+16²+8²=896, the float32 RMS multiplier is an exact power of two while the
bounded VM payload does not alter the rounded variance. Three final-layer
SwiGLU units cancel the anchors using gate32 and scale−1/32 before final tied
logit readout. No forward override, runtime host values, or state overlay is
introduced. Memory routes and the recency slope are unchanged.

The stock config remains hidden896,24 layers, FFN4864,14 query/2 KV heads,
151,936 vocabulary entries and tied embeddings. Dense parameters remain
494,032,768; used residual channels increase889→891. Maximum FFN use is3,688;
the final layer uses856 units, including the three cancellation units.

`si_forwarding_anchor_weight_parity.json` proves every one of291 state-dict
tensors equals the frozen `autonomous_qwen05b_normanchor` wrapper exactly:
630,167,424 elements checked, counting tied aliases. This CPU comparison took
16.696seconds and5,181.93MiB peak RSS. It is parameter-equivalence evidence,
not execution throughput. The original comparison script is archived under
`analysis/autonomous_qwen05b/probes/frozen/` with its matching recorded hash.

The targeted validator now has27 byte-memory cases: the prior20, both compiled
updates, existing-slot0↔0xffffffff overwrites, left/right SI overlap, and an
SC update inside an existing word. Literal oracle expectations pass, and
36 fast oracle/harness tests pass. The optional `--history` flag adds all eight
finite-history fixtures. The genuine combined gate is recorded separately in
`si_forwarding_normanchor_gate.json`; do not infer a result from this document
until that report has `complete:true`.

This normalization repair does not remove the CAM's positional horizon. It
also does not establish full-ISA/corpus conformance. The remaining combined
instruction gate and older live-frame loads are separate tests.
