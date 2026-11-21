# Isolated strict-frame unsigned DIV checkpoint

Unsigned DIV now executes in the actual stock Qwen2ForCausalLM token loop,
using the normal 35-token VM frame. The bounded token gate passes 16/16
programs, including divisor zero, every tested quotient byte, divisors below
16, high unsigned operands, and two consecutive DIV instructions. MOD remains
unsupported in this checkpoint. Canonical VM sources and the frozen
normalization checkpoint `4f416438` are unchanged.

## Measured result

`docs/results/divide_integrated_tokens.json` records 83 complete frames,
2,921 emitted sequence tokens, and **985 physical model forward calls**.
Batches contain at most four equal-length prompts; there is no padding or
attention mask. Fifteen programs emit 176 tokens each; the chained program
emits 281. Every PC, AX, SP, BP, STK, memory-row, marker, and halt token is
compared with an independent byte-memory oracle after execution. The runtime
forward guard permits exactly `input_ids`, `past_key_values`, and `use_cache`.
There are no extension tokens, arithmetic host updates, custom forward
classes, or embedding overlays.

The actual shape is 24 layers, hidden896, intermediate4864, 494,032,768 total
parameters with tied embeddings. Allocation is 893/896 residual channels;
maximum FFN allocation is 4,000/4,864 at layer3. The 16-program gate took
63.82s with peak RSS3.22GiB and CUDA allocated2.04GiB on GPU1. This is bounded
functional evidence, not a full-corpus or arbitrary-history claim.

A separate synthetic-residual CPU gate uses the actual stock fp32 FFNs and
RMSNorm. It passes 130/130 quotient and low-output-byte checks, including all
small divisors0..15; measured normalization drift is zero. That component
gate does not establish token behavior by itself.

The first genuine token attempt failed at DIV's PC byte0:13 instead4. DIV
had accidentally been included twice in the PC-default routing list. Removing
the duplicate route fixes the four-case smoke and full16-case gate. The
original failure is retained in `divide_integrated_initial_failure.json`.

## Causality and scratch map

Operand gathering uses the existing layer1 AX heads and relocates the four
STK heads from layer9 to free layer2 query heads2,4,5,6. The old layer9 copies
are removed. Fetch heads0,3,7 remain; the shared fetch CAM coordinate gains
retain their original authorship. New byte heads share the existing positional
selector/type/BOS key lanes, so their shared key gains increase together.
MUL and comparisons use the same earlier STK gather.

| Physical channels | DIV use | Previous use and separation |
|---|---|---|
|126..157|16 borrow counts +16 candidate carry counts; small-path divisor/remainder one-hot|IMM_ENT, already consumed by the immutable program-entry fetch KV at layer2|
|94..124|16 candidate high residues +15 validity predicates|IMMB, explicitly canceled at DIV AX marker after fetch|
|616..627|divisor limbs, running limbs, eight dividend nibbles|IMM2, old affine immediate expansion disabled for DIV before reuse|
|54..85|32 quotient bits|OPB2/ARITH_BITS, written by opcode-disjoint MUL/shift units|
|680..711|raw STK bits|existing CMP_STK, gathered once at layer2|
|891..892|DIV enable and large-divisor flag|previously unused|
|1,889,890|three exact-normalization anchors|unchanged from the frozen normalization experiment|

MUL_EN and SHIFT_SMALL are not reused. QAXB/QSPB and layer0 heads4..6 are
not used by DIV. Large-path writes are disabled outside DIV/large rows:
threshold units use a zero up operand, affine units gate on BIG, and selected
residue units use a strong enable offset. The small table has its own DIV
condition. All clearing is compiled into residual writes.

For divisors>=16, the highest quotient nibble is zero. Seven radix16 digits
occupy layers3..23, three FFNs each: borrow counts, candidate comparisons and
residues, then selection and scratch clearing. For divisors1..15, eight
1920-row finite transition tables occupy layers13..20. The weights enumerate
only `(divisor, prior remainder, next input nibble)` finite-state transitions;
no operand-specific table is constructed at runtime. Divisor zero activates
neither path, leaving all quotient bits zero, matching the canonical unsigned
ISA's pop-and-zero behavior.

All upper quotient bytes are ready before layer20's existing marker-KV result
gather. On the AX marker, the last low nibble is selected in the final FFN:
its previous-layer validity predicates write both quotient bits and VBIT in
the same down projection. No final-layer output is read within that FFN.
The small path's entire quotient is ready at layer20. DIV upper-byte rows
activate the existing layer20 gather/layer23 emitter; the low-byte row uses
only the new direct emitter.

## Reproduction

Run from the isolated worktree with `PYTHONPATH=c4_release`,
`PYTHONHASHSEED=0`, `USE_TF=0`, `USE_FLAX=0`, `HF_HUB_OFFLINE=1`, and CPU
thread counts limited to2:

```sh
python -u c4_release/c4_min/validate_divide_integrated_cpu.py --report c4_release/docs/results/divide_integrated_cpu.json
python -u c4_release/c4_min/validate_divide_integrated.py --device cuda:1 --report c4_release/docs/results/divide_integrated_tokens.json
python -u c4_release/c4_min/validate_divide_integrated_regression.py --device cuda:1 --report c4_release/docs/results/divide_integrated_regression.json
```

The frozen128-program regression fixture includes44 comparison/bitwise/LEA,
23 MUL/shift,20 byte-memory,27 baseline,8 history, and6 fetch programs. It is
complete: **128/128 programs passed**, with no token mismatch. The report
records 23302 physical forward calls and 52453 emitted sequence tokens.
Peak RSS was 3.22GiB; CUDA peak allocated was 6.78GiB, including
the large cross-page fetch prefill. Wall time was 1340.78s on the shared GPU. Its fixture JSON pins concrete instructions and source
hashes without importing a mutable canonical builder.

The three-anchor normalization has its own documented finite background
bounds. Arbitrarily long positional selectors and memory CAM histories remain
separate limitations. Root is investigating a smaller two-layer small-divisor
construction and a six-digit large-divisor schedule that may leave room for
MOD decoding; those are not part of this measured implementation.
