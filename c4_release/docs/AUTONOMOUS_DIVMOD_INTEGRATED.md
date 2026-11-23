# Isolated strict-frame unsigned DIV/MOD variant

This variant preserves the frozen strict-frame DIV checkpoint and its
128-program regression. It replaces the small-divisor transition tables with
a two-FFN radix16 construction and starts the large-divisor calculation one
digit later. The freed layers decode the full unsigned remainder. The model
remains stock24 layers, hidden896, intermediate4864, tied494,032,768 parameters,
and893 allocated channels. Canonical sources are unchanged.

## Evidence and scope

The full compiled-VM CPU FFN/RMSNorm gate passes260/260 opcode/operand cases:
130 pairs evaluated as both DIV and MOD. Every selected result bit and the
low output byte match. This gate initializes synthetic operands and copies
the circuit's own result bits to mimic the AX marker self-gather beforeL23;
it is explicitly a component test, not token execution. Maximum normalization
change was7.35e-40 (subnormal tails); maximum FFN allocation is4102/4864 atL3,
and final-layer allocation is2386/4864.

The first genuine CPU token test passes all176 tokens/five frames for
`0x12345678 % 0x01000000 = 0x00345678`, including the nonzero byte2. The broader CPU token gate passes12/12 programs, including DIV/MOD zero and
small divisors, full-width remainders, MUL, SHR, and signed comparison. It
checks60 complete frames/2112 sequence tokens in528 physical model forwards
(three batches of four), taking214.17s with peak RSS3.26GiB. The CUDA gate passes**34/34 programs**,173 complete35-token frames and6089
emitted sequence tokens, using1865 physical forward calls in batches up to4.
It took67.26s with peak RSS3.26GiB and CUDA allocated2.04GiB. This includes
DIV/MOD at255/256, full-width remainders, a nonzero byte2, zero divisors,
retained MUL/SHR/comparison cases, and a DIV→MOD chain. No first failure was
observed in either completed token gate. No GPU
result is claimed from the interrupted launch during shared-memory pressure.

The independent root/reviewer component probes cover additional small- and
large-divisor boundary cases. Those are evidence for the arithmetic schedule,
not a substitute for this variant's complete token tests.

## Schedule and output timing

| Divisor | Arithmetic schedule | Result availability |
|---|---|---|
|0|Both paths disabled|Zero DIV and MOD results; normal stack pop|
|1..255|Eight digits, two FFNs each,L3..18|DIV bits byL18; MOD low-byte decode atL19, other remainder bytes zero|
|256..2^32-1|Six digits, three FFNs each,L3..20|DIV bits byL20; MOD split/byte decode atL21..23|

For large divisors the top quotient byte is zero, so the initial running
value is the dividend's high12 bits. For small divisors the initial running
value is its high nibble; each digit compares15 constant multiples and then
performs a selected subtract/radix shift. All operands and intermediate state
remain in model channels. Weights are constructed independently of runtime
inputs.

For MOD, quotient-bit writes are opcode-disabled. The remainder decoder
reuses the same32 result channels. This alias is safe because subsequent
remainder arithmetic never reads accumulated quotient bits. The final
large-divisor arithmetic step clears the borrow scratch before the decoder
reuses four of those channels for high-byte counts and low-byte residues.

The common result gather moves fromL20 to **L23 attention**. DIV/MUL/shift
results are already complete. For MOD, high bytes1 and3 were decoded atL22.
Low byte0 is decoded directly from its L22 scalar into VBIT in the final FFN.
Low byte2 cannot read the marker's final-layer output: the later AX-byte2
forward instead gathers the marker's L22 low-high-limb scalar using spare
V lane33, and decodes that scalar directly into VBIT atL23. The regular
arithmetic emitter supplies the common-4 bit baseline. No same-layer output
is read by a dependent calculation.

The same independent oracle defines unsigned DIV and MOD, including pop-and-
zero for a zero divisor. The genuine token guard permits only `input_ids`,
`past_key_values`, and `use_cache`. Frames remain35 tokens, without arithmetic
extension tokens or host state injection.

## Additional liveness

The original DIV scratch map and earlyL2 STK gather remain. Extra flags use
legacy channels whose reads and writes are absent in this frozen base:
BSIGN747=small path, ZB748=large MOD, ZR749=small MOD, ZR750=MOD byte2 row.
The two originally unused flag channels891/892 remain general enable/large
path. QAXB/QSPB, MUL_EN, and SHIFT_SMALL are untouched. A future independent
phase-compensation wrapper can add one scalar and still use894/896 channels.
The measured phase compiler's L8/L9/L10 additions also fit this FFN allocation.

The builder exposes `build`, `isa`, `build_prompt`, `ref_steps`, and the usual
VM helpers. A composition wrapper must finish all weight construction before
execution and apply any parking-query rotation once after all heads are wired.
No combined phase/parking/corpus result is claimed here. The128-program
retained-ISA regression belongs to the previous DIV-only implementation; it
is not relabeled as a regression of this changed DIV/MOD result-gather path.

## Commands

Use the same offline environment and two CPU threads as the frozen DIV gate:

```sh
PYTHONPATH=c4_release python -u c4_release/c4_min/validate_divmod_integrated_cpu.py --report c4_release/docs/results/divmod_integrated_cpu.json
PYTHONPATH=c4_release python -u c4_release/c4_min/validate_divmod_integrated.py --device cpu --only div_zero mod_zero div_small3 mod_small3 div_high mod_high div_below mod_below mod_remainder_byte2 mul_wrap shr_sign cmp_signed --report c4_release/docs/results/divmod_integrated_cpu_tokens.json
PYTHONPATH=c4_release python -u c4_release/c4_min/validate_divmod_integrated.py --device cuda:1 --report c4_release/docs/results/divmod_integrated_tokens.json
```

CUDA validation must be coordinated with other workstation jobs; GPU0 is out
of scope. The current variant does not remove existing finite fetch, position,
or memory-history limitations.
