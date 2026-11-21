# Autonomous 88-program corpus readiness

*[draft — AI-written, pending review]*

This checkpoint prepares the genuine-loop gate. It records **0/88 model
passes**: the committed report is CPU readiness, and no GPU corpus execution
has occurred. All 88 independent host-reference exits match the shipped fixed
answers. Against the `37db5033` model source, 77 programs have implemented
instructions and 11 require DIV or MOD.

## Exact sample and compiler entry point

The sample is the one tested by `release/llmvm-fp32` at
`275eaafe2a4317d58326f49c51a7cef0def1242f`:

- `hf_release/c4-vm-minflop-fp32/tests/corpus_sample.json`
- `hf_release/c4-vm-minflop-fp32/tests/test_corpus.py`

Its sample JSON, `compiler32.py`, and `abi.py` are byte-identical to the
canonical fp64 package copies used by this validator. The report pins the
sample and compiler SHA-256 values and records every source, original ID,
expected exit, compiled instruction, source hash, and program hash. This is
the complete 88-source sample, not the older hand-written Qwen opcode corpus.

The packaged `api.compile_c` wraps the bundled `compiler32.compile_c` with
argc/argv pushes, relocates branches, initializes seven argv memory cells,
and starts SP/BP at `0x400000`. The autonomous prompt instead seeds SP/BP at
`0x10000` and does not expose an opaque `mem_init` overlay. The validator
records those packaged ABI requirements separately.

Every one of these 88 parsed programs has a zero-argument `main` and an empty
compiler data segment. The declared adapter is therefore
`standalone-noargs-empty-data-v1`: call the identical bundled
`compiler32.compile_c(source, link_stdlib=True)`, then `tag_syscalls` to convert
LEA/ENT/ADJ byte offsets into word offsets. Use the autonomous model's ordinary
seed and empty memory. There is no argv prologue in this compiler entry point,
no hidden initial data, and no host-injected memory state. A source needing
main arguments or data is rejected by the adapter.

The standalone reference runs from the autonomous seed. A separate bounded
reference runs the packaged startup and memory; its final exit is also checked
against the shipped package oracle and fixed expected answer. All 88 agree.
The shipped oracle helper omits a reliable halt/step-count field, so this
validator supplies those fields with its own bounded interpreter instead of
trusting the package wrapper's unconditional `halted=True` result.

## Measured CPU inventory

The core reference is independent of the model wiring. It implements full
32-bit words, signed comparisons/arithmetic SHR, full shift counts, unsigned
DIV/MOD, and explicit timeout/unsupported verdicts. It does not claim byte
memory or I/O semantics. This exact sample uses no LC/SC, I/O, bitwise, or
shift instructions. Its static instruction mix is ADD, ADJ, BZ, DIV, ENT, EQ,
GT, HALT, IMM, JMP, JSR, LE, LEA, LEV, LI, LT, MOD, MUL, NE, NOP, PSH, SI, SUB.

| Inventory | Measured value |
|---|---:|
| Sources retained | 88 / 88 |
| Standalone instructions per source | 2–41 |
| Prompt tokens | 53–365 |
| Expected executed frames per source | 2–451 |
| Maximum prompt plus emitted trace | 16,135 positions |
| CPU reference exits matching shipped answers | 88 / 88 |
| Sources without DIV/MOD | 77 |
| Their expected frames | 3,441 |
| Their expected checked sequence tokens | 120,512 |
| CPU process peak RSS | 594.79 MiB |

DIV is required by IDs **150, 151, 1007, 850, 851**. MOD is required by IDs
**875, 876, 900, 901, 200, 201**. These are 11 distinct sources, and the
operations are executed in each source, not merely present in dead code.

Only 58 of all 88 traces fit within 800 positions, and nine of those still
need DIV/MOD. The all-source position counts are 72 within 2,048; 76 within
3,072; 77 within 4,096; 84 within 8,192; and all 88 within 16,384. Longer
histories remain a real model gate, not an automatic consequence of opcode
support. The longest eligible source is `loop_sum_0` (ID 450): 451 frames,
15,786 emitted tokens, and a 349-token prompt.

The complete CPU report is
[`corpus88_readiness.json`](../analysis/autonomous_qwen05b/corpus88_readiness.json).
It snapshots model source SHA-256
`105e6859d2a2c39592de3da1cca5ee90fffce15955271a8b08bc095264c574ed`
from `37db5033`. Model dependencies are hashed too, including
`byte_memory_oracle.py` when present in an integrated model.

## Executor and planned bounds

Execution requires a separate readiness manifest with matching compiler,
sample, validator, and reference-source hashes. During a batch, the only
model arguments are `input_ids`, `past_key_values`, and `use_cache=True`.
Each member feeds its own argmax token. The independent comparison reference
runs after generation. Expected lengths are used for inventory and planning,
not model stopping.

Batching groups equal-length prompts, keeps corpus order within each bucket,
and uses up to four members without padding or attention masks. Each checked
stream ends at its first emitted HALT. Finished members continue feeding their
own outputs until the remaining members terminate; their later tokens are
excluded from the checked prefix and counted separately. A premature HALT
still fails full-token comparison. Every frame byte, zero non-store memory
field, marker, and stop token is checked.

| Planned batch size | Batches | Expected physical forward calls |
|---|---:|---:|
| 1 | 77 | 120,512 |
| 2 | 39 | 70,144 |
| 4 | 26 | 58,091 |

At B4 the expected checked prefixes still total 120,512 tokens; including
post-HALT tails yields 174,482 lane outputs. These counts are planning
estimates, not measured model throughput. The report keeps completed batch physical calls separate from attempted calls,
each sequence's checked prefix, and post-termination calls. If a forward raises,
already produced prefixes and completed-member verdicts remain in the report;
unfinished members receive `execution_error`. Later batches are not started.

The proposed full run declares a **20,000-position per-case context budget**,
**512 executed-step budget** (17,921 output tokens), **900-second per-batch/
active-case wall watchdog**, and **130,000 checked-token total budget**.
The wall watchdog is checked between forwards. One in-flight call may finish
past the deadline; observed batch and prefix overruns are reported separately
from token correctness. No process-killing deadline enforcement is claimed.
Timeout, model error, budget exclusion, unsupported opcode, and token mismatch
remain distinct verdicts. All 88 rows remain in the report. Even if all 77
eligible programs pass, the result is **77/88 passed, 11 unsupported**.

After the integrated model passes its coupled short gates, regenerate CPU
readiness against that exact source and then execute:

```sh
python -u c4_release/c4_min/validate_autonomous_corpus88.py \
  --model-source c4_release/c4_min/autonomous_qwen05b.py \
  --max-context-tokens 20000 --max-steps 512 --batch-size 4 \
  --total-token-budget 130000 --max-seconds-per-case 900 \
  --output /tmp/corpus88-integrated-readiness.json

python -u c4_release/c4_min/validate_autonomous_corpus88.py \
  --phase execute --readiness-report /tmp/corpus88-integrated-readiness.json \
  --model-source c4_release/c4_min/autonomous_qwen05b.py --device cuda:1 \
  --max-context-tokens 20000 --max-steps 512 --batch-size 4 \
  --total-token-budget 130000 --max-seconds-per-case 900 \
  --output c4_release/analysis/autonomous_qwen05b/corpus88_token_gate.json
```

`--only 0 1 1002` selects a small smoke subset while retaining all 88 rows,
explicit selected IDs, and `not_selected` verdicts elsewhere. Execute requires
an explicit context budget; it cannot silently inherit the conservative
800-position readiness default. A partial/unsupported execution returns a
nonzero exit code because the full denominator has not passed.

Eight CPU fake-model tests cover: first-HALT truncation with continued own-token
feedback, isolation of a wrong-token member, non-halting token exhaustion,
global checked-token exhaustion, wall timeout, rejection of unequal prompt
lengths, preserved mid-batch error accounting, and observed deadline overrun. An unsupported-only CLI smoke (`--only 150 --device cpu`) also kept
88 rows: one unsupported, 87 not selected, zero model calls, and exit status 1.

```sh
PYTHONHASHSEED=0 PYTHONPATH=c4_release OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m pytest -q c4_release/c4_min/test_autonomous_corpus88.py
```

## CPU memory-age inventory

The independent inventory covers all **77 eligible programs / 3,441 frames**.
Its word and byte-memory reference traces agree exactly, and its compiled
programs and prompt lengths match the execution manifest. This measures
which old stores the model will need to retrieve; it supplies no model passes.

Five programs exceed the 2,285-token live-read distance exercised by the
71-frame history fixture:

| Corpus ID | Program | Maximum STK key distance | Maximum return-PC key distance |
|---|---|---:|---:|
| 750 | recursive sum(14) | 10,280 | 10,085 |
| 776 | recursive 5^6 | 5,380 | 5,115 |
| 751 | recursive sum(5) | 3,980 | 3,785 |
| 775 | recursive 2^4 | 3,770 | 3,505 |
| 726 | Fibonacci(3) | 3,035 | 2,840 |

The longest LI read distance is 2,250 tokens. Conversely, the long loop
programs 450/451 reach about 16K total positions while their live memory reads
are at most 780 tokens old. Total context and live-read age therefore need
separate checks. These are exposure measurements, not observed failures.

Byte-level store provenance, zero-based query coordinates and source hashes
are retained in
[`corpus88_memory_ages_summary.json`](../analysis/autonomous_qwen05b/corpus88_memory_ages_summary.json).
The unchanged audit script is preserved beside it as
[`audit_corpus_memory_ages_snapshot.py`](../analysis/autonomous_qwen05b/audit_corpus_memory_ages_snapshot.py).
This historical script uses the workstation's absolute repository path and
writes its full inventory to `/tmp/corpus88_memory_ages.json`; it runs only
CPU references and does not build a model.
