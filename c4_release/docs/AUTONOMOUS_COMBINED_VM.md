# Combined stock VM: DIV/MOD, memory phase, and centered parking

This isolated builder composes unsigned DIV/MOD, token-derived memory phase
compensation, and the bounded BOS parking repair. The canonical entry point
is unchanged. Results here belong to these combined weights. Earlier component
results and broader 1,096-program reports, including the earlier phase-only
build at main `64eef27c`, remain separate evidence.

The frozen combined checkpoint passes the 169 regression and 88 corpus
programs below. Broader operand coverage remains open, including a seed-memory
sink defect identified in the shared DIV/MOD base on the END-park variant.
That variant's 7,368/7,832 operand-battery result is not a measurement of this
parking wrapper, but this wrapper does not repair the shared seed flag.
The separate `fix/05b-step2-stk-byte` work remains incomplete; its candidate
must not be promoted on the strength of these earlier passing gates.

## Construction and resource audit

`autonomous_qwen05b_combined.build()` performs all wiring on CPU in this order:
DIV/MOD, memory phase compensation, and one parking-query rotation. It then
moves the unchanged stock model class to the requested device.

The actual model is `Qwen2ForCausalLM`: 24 layers, hidden size 896, intermediate
size 4,864, 14 query heads, 2 KV heads, 151,936 vocabulary rows, and 494,032,768
parameters with tied embeddings. Parameters are float32; validation disables
TF32. The inherited config's dtype field is not evidence of actual storage.

Allocation is 894/896 channels and at most 4,102/4,864 FFN units. The phase
compiler uses channel 893 for the causal BOS-average reciprocal position. It
reuses QAXB channels 496–511 after their final original read at layer 8.
DIV/MOD does not use QAXB/QSPB. Layer 8/9/10 totals are 2,238/1,706/1,262 units;
the final layer uses 2,386 units.

After all heads are wired, the wrapper rotates query pair 21 for a parking
center of 10,000. Keys are unchanged. The declared window is positions
0–20,000. This is not an unbounded positional-selector guarantee. The frozen
DIV/MOD base has no prior rotation. A zero-imaginary input check detects an
incompatible or pre-rotated component; a model marker rejects a second
invocation. The CPU construction gate verified that rejection.

State remains in tokens, causal KV, or ordinary model channels. The builder
installs no forward override, host arithmetic state, custom mask, or embedding
overlay. Each instruction still emits a 35-token frame. DIV/MOD use unsigned
32-bit operands and pop-and-zero behavior for division by zero. All 32 data
address bits remain represented.

## Measured token gate

The independent gate passes **169/169 programs**, with no token mismatch:

- 1,747 complete frames and 61,314 emitted sequence tokens.
- 26,219 physical model forward calls, with batch size at most four.
- Peak RSS 3.29 GiB; peak CUDA allocated memory 6.78 GiB.
- Summed process wall time 821.41 seconds on GPU1.

Coverage comprises 135 retained programs—44 comparison/bitwise/LEA, 23
multiplication/shift, 27 byte-memory, 27 baseline, 8 history, and 6 fetch
programs—plus 34 DIV/MOD fixtures. It includes same-step SI updates, a nonzero
MOD byte 2, the divisor 255/256 boundary, chained arithmetic, and the relocated
result gather. Every frame token and the final stop token are checked.

The initial process measured 165 passes and deferred four fetch cases because
unused allocator cache reduced reported free memory below the 9 GiB guard.
Those four passed in fresh sequential processes. The aggregate collector
requires identical model, validator, dependency, shape, and composition
records. It rejects duplicate or missing measured cases. Original reports
retain their deferral status; the aggregate does not rewrite them.

The forward guard permits exactly `input_ids`, `past_key_values`, and
`use_cache`. Decode inputs contain the model's own preceding argmax token.
References execute after model generation. Reports distinguish physical calls
from summed sequence tokens and record all loaded project source hashes.
GPU0 is outside this work's scope.

## Full 88-program corpus

Independent CPU review `4baf4adc` verifies all 88 full reference traces and
expected exits, compiled scratch liveness, single parking rotation, source
closure, and negative provenance/window guards. Official readiness is
**88/88 ready**, with no unsupported opcode, reference mismatch, or capacity
blocker. Readiness makes zero model forward calls.

The references contain 3,718 frames and 130,218 expected checked tokens. The
batch plan has 29 batches and 63,764 physical calls. Its longest reference
uses 451 frames and 16,135 total positions. The separate execution now passes
**88/88 programs**, matching all 3,718
frames and 130,218 checked prefix tokens. It uses 63,764 physical forward
calls over 29 batches, matching the readiness plan. Total lane outputs are
186,918 because finished members continue producing their own outputs while
other members run. Those post-HALT tails are not counted as checked tokens.

Generation wall time was 1,584.69 seconds (26.41 minutes), excluding model
construction and reference/manifest work. Peak RSS was 3,364.84 MiB and peak
CUDA allocated memory was 3,335.47 MiB. Every verdict is `pass`: there were no
mismatches, execution errors, or budget exits. Source equality was verified
between readiness and execution and before/after every batch. The result is
specific to the frozen combined checkpoint `b0e16c9b` and declared bounds.

A separate CPU postrun audit recompiles all 88 inputs, regenerates independent
word-memory and byte-memory traces, checks every saved token ID and its hash,
and reconciles all batches and physical-call counts. All checks pass, with
zero model construction or forward calls. The original `159bda64` baseline
has 71 passes, 11 unsupported DIV/MOD programs, four token mismatches, and two
timeouts. All 71 prior passing token streams remain identical. All 17 prior
nonpasses now pass; the audit retains their original verdicts and does not
relabel timeout causes. Compiler, sample, package references, input programs,
and full reference traces agree across the two checkpoints.

The reproducible audit and per-program hashes are in
`audit_combined_corpus88.py` and `combined_postrun_integrity.json`.
`combined_completion.json` links the final evidence by SHA256.

`validate_combined_corpus88.py` retains the existing compiler, independent
references, and token executor. It eagerly imports both radix compilers and
the DIV/MOD oracle so pre-build provenance includes those otherwise-lazy
modules. It adds its own source hash, requires exact readiness/execution
source equality, and verifies frozen files before and after every batch.

Execution stops on the model's emitted HALT or declared budgets. Reference
lengths are used for planning, not supplied to the model or used to stop a
stream. Early-finished batch members continue feeding their own argmax outputs;
only their prefix through HALT is scored. The limits are 20,000 positions,
512 instructions, batch size at most four, 250,000 checked tokens, and a
2,400-second per-batch watchdog. No pending program is counted as a pass.

## Reproduction

Validators enforce offline loading, `PYTHONHASHSEED=0`, and two CPU threads.

```sh
python -u c4_release/c4_min/validate_autonomous_combined.py --device cuda:1 --output c4_release/analysis/autonomous_qwen05b/combined_169_gate.json
python -u c4_release/c4_min/validate_combined_corpus88.py --phase readiness --max-context-tokens 20000 --max-steps 512 --batch-size 4 --total-token-budget 250000 --max-seconds-per-case 2400 --output c4_release/analysis/autonomous_qwen05b/combined_corpus88_readiness.json
python -u c4_release/c4_min/validate_combined_corpus88.py --phase execute --readiness-report c4_release/analysis/autonomous_qwen05b/combined_corpus88_readiness.json --device cuda:1 --max-context-tokens 20000 --max-steps 512 --batch-size 4 --total-token-budget 250000 --max-seconds-per-case 2400 --output c4_release/analysis/autonomous_qwen05b/combined_corpus88_tokens.json
```

The saved corpus evidence can be rechecked without constructing a model:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python -u c4_release/c4_min/audit_combined_corpus88.py
```

The four fetch continuation commands and their unchanged-source evidence are
recorded in the aggregate report's input manifests. Rerunning a full gate may
require equivalent fresh-process continuation when the memory guard defers
large prefills.
