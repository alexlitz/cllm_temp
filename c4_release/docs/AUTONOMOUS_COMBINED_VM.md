# Combined stock VM: DIV/MOD, memory phase, and centered parking

This isolated builder composes the frozen DIV/MOD implementation, token-derived
memory phase compensation, and the bounded BOS parking repair. The canonical
entry point is unchanged. Measurements below belong to this composition;
previous component gates are not counted as passes for the new weights.

## Construction and resource audit

`autonomous_qwen05b_combined.build()` calls the DIV/MOD builder on CPU, compiles
memory phase compensation, rotates parking queries once, then moves the stock
model to the requested device. The final model remains Qwen2ForCausalLM with
24 layers, hidden size896, intermediate size4864,14 query heads,2 KV heads,
151936 vocabulary rows, and494,032,768 tied-embedding parameters. Actual
parameter dtype is float32 and TF32 is disabled in validation. The inherited
config's dtype field is not used as evidence of actual parameter storage.

The compiled allocation is894/896 channels and at most4102/4864 FFN units.
The phase compiler uses channel893 for the causal BOS-average reciprocal
position and QAXB496..511 for phase coefficients after the last original
QAXB read at layer8. DIV/MOD never uses QAXB/QSPB. Layer8/9/10 totals are
2238/1706/1262 units. The final-layer result decoder uses2386 units.

Parking pair21 is reserved for BOS parking. The frozen DIV/MOD base has no
prior parking rotation. After every head has been wired, the wrapper rotates
both query coordinates by the phase for center10000. Key weights are unchanged.
The declared window is positions0..20000; this is not an unbounded positional
selector guarantee. A zero-imaginary input check detects an incompatible or
already-rotated component, and a per-model marker rejects a second invocation.
The CPU construction gate measured a successful build and verified that the
second invocation is rejected.

All arithmetic and positional state is carried in tokens, causal KV, or normal
model channels. No forward override, host arithmetic state, custom mask, or
embedding overlay is installed by the builder. Normal execution still emits
35-token frames. Unsigned DIV/MOD pop their operand and return zero for a zero
divisor. All32 operand/address bits are preserved.

## Independent token validation

`validate_autonomous_combined.py` selects169 programs:135 retained programs
(44 comparison/bitwise/LEA,23 multiplication/shifts,27 byte memory,27 baseline,
8 history,6 cross-page fetch), plus34 DIV/MOD fixtures. The same-step SI cases,
full-width MOD byte2 path,255/256 divisor boundary, chained arithmetic, and
retained result gathers are included. Every token in every frame and the
emitted stop is compared, rather than only the final AX value.

Batches have equal prompt lengths and at most four members. The runtime guard
permits exactly `input_ids`, `past_key_values`, and `use_cache`; decode inputs
contain the model's own preceding argmax token. Each report distinguishes
physical forward calls from summed sequence tokens. CPU reference states are
computed after model execution. Large fetch prefills require at least9GiB free
GPU memory and otherwise remain explicitly deferred. The report records dtype,
shape, channel and FFN allocation, peak RSS/GPU memory, and source hashes for
all loaded project dependencies. Sources are checked for changes at each save.

The completed gate passes **169/169 programs**, with no token mismatch:
1747 complete frames,61314 sequence tokens, and26219 physical forward calls.
The first process measured165 passes and deferred four fetch cases because
its unused allocator cache reduced reported free memory below the9GiB guard.
Those four passed in fresh sequential processes. The aggregate collector
verifies identical model, validator, dependency, shape, and composition
records and rejects duplicate or missing measured cases. Original reports
retain their deferral status. Peak RSS was3.29GiB and peak CUDA allocated
was6.78GiB; summed process wall time was821.41s.
GPU0 is outside this work's scope.

## Full88 corpus provenance and execution

`validate_combined_corpus88.py` delegates compilation, independent readiness
references, and token execution to the existing corpus validator. It eagerly
imports both radix compilers and the DIV/MOD byte oracle because these are
otherwise loaded only inside build/ref_steps, after pre-build provenance
collection. The driver adds its own hash, requires exact readiness/execution
model-source and dependency equality, and checks the frozen sources before
and after every execution batch.

Readiness remains a CPU-only comparison of the standalone reference, packaged
reference, shipped package oracle, and expected corpus exit. Reference lengths
are used for scheduling and capacity reporting. Actual execution terminates
on the model's emitted HALT or declared context/step/wall/token budgets; it does
not feed reference lengths, arithmetic results, or state into the model. Members
that halt early keep feeding their own argmax outputs while other batch members
continue; only their prefix through HALT is scored.

Independent CPU review `4baf4adc` verifies all88 full reference traces and
expected exits, the compiled alias liveness, parking idempotence guard, and
source-closure checks. The corpus contains3718 reference frames and130218
expected checked tokens; its batch plan has29 batches and63764 physical calls.
The longest reference uses451 frames and16135 total positions. These are
planning/reference facts, not model execution passes.

The official readiness report confirms **88/88 ready**, with no unsupported
opcode, reference mismatch, or capacity blocker. It contains zero model
execution calls and does not count as a model pass. The full88 execution
run is staged after the completed169 gate. The planned context bound is20000,
maximum512 instructions, batch size at most4, and a2400-second per-batch wall
watchdog. The total checked-token budget will exceed the full readiness sum.
Readiness and execution reports remain separate, and no unexecuted program
is reported as a model pass.

## Commands

Use `PYTHONHASHSEED=0`, offline model loading, and two CPU threads, as enforced
by the validators. Only GPU1 is used.

```sh
python -u c4_release/c4_min/validate_autonomous_combined.py --device cuda:1 --output c4_release/analysis/autonomous_qwen05b/combined_169_gate.json
python -u c4_release/c4_min/validate_combined_corpus88.py --phase readiness --max-context-tokens 20000 --max-steps 512 --batch-size 4 --total-token-budget 250000 --max-seconds-per-case 2400 --output c4_release/analysis/autonomous_qwen05b/combined_corpus88_readiness.json
python -u c4_release/c4_min/validate_combined_corpus88.py --phase execute --readiness-report c4_release/analysis/autonomous_qwen05b/combined_corpus88_readiness.json --device cuda:1 --max-context-tokens 20000 --max-steps 512 --batch-size 4 --total-token-budget 250000 --max-seconds-per-case 2400 --output c4_release/analysis/autonomous_qwen05b/combined_corpus88_tokens.json
```
