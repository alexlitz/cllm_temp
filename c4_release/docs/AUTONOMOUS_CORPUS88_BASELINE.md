# First complete corpus attempt: preserved baseline

The original unanchored checkpoint (`dd952deb`, model source SHA-256
`159bda6410b4aa49dbab526c9c1a1adef8c472f324d5ce61d467b405f46e63cc`)
completed all 26 planned batches with **71 passes, four token mismatches,
two timeouts and 11 unsupported DIV/MOD programs**, retaining the full
88-program denominator. This is a historical baseline, not the result of
the subsequent normalization, parking, phase-correction or division changes.

The 71 passing programs contain 2,077 complete frames and 72,766 checked
tokens. Across all outcomes, the run made 57,878 physical forwards and
checked 118,619 emitted prefix tokens. Summed batch wall time was
4,174.16 seconds on the shared GPU; peak recorded RSS was 3,318.14 MiB.
The builder explicitly used float32 parameters. Its downloaded config's
dtype field is not an actual parameter-dtype measurement; later validator
versions record those separately.

| IDs | Verdict | First divergence or limit |
|---|---|---|
| 325, 326 | token mismatch | Step 13, STK byte 0: old 50 instead of updated 57/78; each has exactly one wrong token |
| 450, 451 | token mismatch | Step 357, STK byte 0: 244 instead of 105; the full stack word becomes 0xf4f4f4f4 and execution later halts early |
| 750 | wall timeout | All 8,447 produced tokens match; missing continuation begins at step 241, offset 12 |
| 776 | wall timeout with an earlier wrong token | Return PC at step 153, offset 1 is 0 instead of 34; run continues to 9,682 tokens before timing out |

Both timeouts used the declared 900-second watchdog. A timeout does not
establish token correctness or incorrectness by itself: 750 has an exact
observed prefix, while 776 already contains a concrete mismatch. Independent
CPU references agree across all 77 eligible programs / 3,441 expected frames.

Subsequent isolated evidence repairs 325/326 with exact normalization and
passes 135 retained cases. A centered BOS-parking diagnostic repairs the
450/451 failure point; complete reruns remain necessary. Phase correction
passes all 10,361 tokens of 750, but its original run was inconclusive rather
than an observed failure. Combined reruns and DIV/MOD integration are separate
checkpoints and must not overwrite this baseline.

The full raw report, including emitted token IDs, source hashes, programs,
batch accounting and first divergences, is
[`corpus88_baseline_159bda64.json`](../analysis/autonomous_qwen05b/corpus88_baseline_159bda64.json).
The process exited 1 as expected for a partial/unsupported result.
