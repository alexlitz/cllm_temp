# Autonomous instruction-fetch checkpoint

*[draft — pending review]*

The earlier fetch compares only PC/index byte zero. A program beginning with
`JMP 256`, with `IMM 0x12345678; HALT` at indices 256–257, fails in its first
frame: PC byte one is zero instead of one. The model does not halt within the
bounded gate. The failing report is `fetch8_baseline.json`; its builder source
matches `a295711a:c4_release/c4_min/autonomous_qwen05b.py` exactly.

The repaired fetch compares both existing PC/index bytes. It uses both real
and imaginary coordinates of the eight slow RoPE pairs 24–31, retaining the
shared key construction and adding no residual dimensions or FFN units. The
prompt already carries two index bytes. It now rejects more than 65,536
instructions instead of silently wrapping those encoded indices. This is an
encoding limit, not a claim of that much context capacity.

The final source passes **6/6 programs, 23 frames and 811 forwards** at batch
size one, with every emitted byte, marker, zero non-store field and halt checked.
The fixtures exercise jumps to indices 256, 511 and 767, sequential execution
across index 255, a call/return across index 256 and a backward conditional branch.
The longest prompt plus output is 6,295 tokens, but executes only three frames;
this does not certify 6,295 tokens of generated-state history.

The unchanged model has 494,032,768 dense parameters, 423,432 nonzero parameters,
889 used residual dimensions and maximum 3,455 FFN units. Seven CPU
fixture/encoding guards pass. Source hashes and actual configuration are in
`analysis/autonomous_qwen05b/fetch16_gate.json`. The previous combined 79-program
gate predates this fetch change; a coupled regression remains necessary after
merging the parallel arithmetic and byte-memory work.

```sh
python -u c4_release/c4_min/validate_autonomous_fetch.py \
  --output c4_release/analysis/autonomous_qwen05b/fetch16_gate.json
```

Remaining limits include finite attention-selection margins, byte-coherent
memory, full DIV/MOD composition and program/data initialization for the corpus.
The register/operand arithmetic remains 32-bit; instruction indices currently
carry only 16 encoded bits.
