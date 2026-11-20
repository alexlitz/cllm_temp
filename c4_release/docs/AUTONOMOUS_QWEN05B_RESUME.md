# Autonomous Qwen2.5-0.5B: resumed word-memory checkpoint

[draft — AI-written, pending review]

The active implementation is `c4_min/autonomous_qwen05b.py`, with a standalone
full-token validator in `c4_min/validate_autonomous_qwen05b.py`. This checkpoint
repairs the address lookup, full-word LI/SI paths, stack zero fill and function
entry/return. It does not establish the full ISA or the 88-program corpus.

## Architecture and validation contract

The model is stock `Qwen2ForCausalLM` with the unchanged Qwen2.5-0.5B configuration:
hidden 896, 24 layers, 14 query / 2 KV heads, head size 64, intermediate 4864,
vocabulary 151936, RoPE theta 1e6, and tied embeddings. Dense parameter count is
494,032,768. Weights are wired on CPU before a single device transfer.

Execution accepts only `input_ids`, `past_key_values` and `use_cache`. The host
constructs the initial program/seed prompt; every subsequent input is the
model's last emitted token. The independent reference runs after generation.
The validator compares all 35 tokens per frame, including section markers,
zero fields on non-stores, memory address/value bytes and the final halt token.
It also verifies one forward per emitted token and one-token inputs after
prefill. Source hashes, full fixture programs, config, timing and peak RSS are
saved in `analysis/autonomous_qwen05b/cam32_word_gate.json`.

## Repaired paths

- Eight nibble phase pairs on RoPE pairs 24–31 encode all 32 address bits;
  four-byte query/absorb heads replace the truncated address paths. A sixteen
  bit match would still alias 4 with 0x10004.
- BOS supplies an explicit negative bit pattern for zero. Its recency baseline
  now matches real stores: the previous two-sided recency bonus let mismatched
  addresses outrank the zero sink, producing stale stack words.
- LI suppresses the adder on every AX byte and emits all four loaded bytes.
  SI emits all four stored value bytes. The reference no longer truncates
  these word operations to one byte; reference SP/address keys wrap modulo 2^32.
- ENT computes `(imm+1)<<2` directly instead of reading values written in the
  same FFN. BP routing avoids a duplicate old-BP contribution; high MADDR bytes
  read SP after its attention copy is available. ENT 0 bypasses its not-yet-
  emitted saved-BP store for the current stack value.
- JSR routes return-address byte zero on its actual row, while LEV constructs
  full-width BP and BP+4 queries. Nested calls and local allocation are tested.
- The seed frame ends with the existing SEED marker, whose final-layer emitter
  unconditionally starts PC. Previously the initial END fetched a previous-frame
  PC from program bytes: immediate 0xdeadbeef selected HALT before execution.
  Generated instruction frames still end in END. No new band, head or host state
  was needed; the prompt-only delimiter has no later attention layer to affect.

The previous headline fixture needs a correction: pushing 1 through 5 and then
adding four times computes 19. The validated sum15 fixture pushes 1 through 4,
loads 5, adds four times and halts: **14 frames, 491 forwards, final AX 15**.
The fixture has an independent expected-answer assertion.

## Current verification

Final genuine-loop result: **27/27 programs, 172 complete frames and
6,047 forwards**, every emitted token exact. The longest prompt plus output
is 640 tokens. Aggregate case execution was 142.52 seconds, separately from
10.02 seconds model construction; these are short-fixture timings,
not full-ISA throughput. Peak RSS was 3273.65 MiB.

The final wiring uses **423,018 nonzero parameters**, 889 of 896
bands, and at most 3,332 of 4,864 FFN units per layer. The JSON source hashes match
this committed implementation and validator. Gates cover 32-bit immediate/carry
values, ADD/SUB, both branch polarities, full-word loads/stores, near-miss zero
fill, latest writes, addresses differing in each high byte, and nested calls.
Fast pytest validation: **19 passed, 1 optional GPU test skipped**; the dedicated
CLI above supplied the complete GPU evidence.

## Scope limits and next steps

1. **Finite history:** all 32 address bits participate, but RoPE still changes
   content and sink scores with position. The old 64-frame/unbounded-memory
   claims do not follow from this implementation. A nominal score scan found
   the BOS sink losing mismatch margin near 1,044 total positions; short passing
   fixtures do not certify even that threshold. The measured trace lengths are
   listed in the JSON. Refreshing the zero sink on emitted MNP rows is a possible
   next design, provided MNP gains only a value absorption path, not an address
   content score. Store age and store-only bursts would still need bounds.
2. **Fetch:** the instruction CAM still matches eight index bits. Long programs
   and loops need their own finite-position tests and a wider fetch design.
3. **Memory semantics:** this is a word-at-address oracle, not byte-coherent
   overlapping memory. LC/SC and byte-write-to-word-read behavior remain pending.
   LC also needs explicit emission of both sign-extension outcomes.
4. **Remaining ISA:** comparison/bitwise tables are not certified; MUL/DIV/MOD,
   shifts, LEA and full I/O need implementation/validation. The divide prototype
   is separate and currently uses 88 layers with incomplete reciprocal accuracy.
5. **Release gates:** 88-program corpus, full-ISA throughput, self-hosting,
   self-emulation and Doom on this autonomous carrier remain unfinished.

Run the final token gate from the repository root:

```sh
python -u c4_release/c4_min/validate_autonomous_qwen05b.py --device cuda:1 \
  --max-steps 20 --output c4_release/analysis/autonomous_qwen05b/cam32_word_gate.json
PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 OMP_NUM_THREADS=4 \
  python -m pytest -q c4_release/tests/test_autonomous_qwen05b.py
```

The fast pytest suite checks independent fixture answers, unsigned reference
addressing, full word serialization and rejection of marker/memory/halt corruption.
Its separate stock-model test is opt-in with `AQ_RUN_GPU=1`; the CLI above is the
full measured GPU battery. Historical handoff details remain in git history.
