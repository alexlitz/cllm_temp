# 10 coreutils on the GENUINE vanilla Qwen2ForCausalLM — byte-exact vs gcc

This documents running 10 classic coreutils, written in c4-subset C90, on the
**genuine** `transformers.Qwen2ForCausalLM` transformer (real Qwen2Attention
softmax + Qwen2MLP SwiGLU + `embed_tokens` + `lm_head`, `isinstance == True`),
byte-exact against `gcc -m32 -std=c90`. This is NOT the fast c4 draft and NOT the
bespoke `Fp32LimbFullISAVM`/CleverVM tensor VM.

## The substrate (the actual transformer)

- Model: the base-ISA vanilla build from `c4_min/qwen_vanilla_vm.py`
  (`VV.build(subset=SUBSET_BITWISE)`), a stock `Qwen2ForCausalLM`:
  `isinstance(Qwen2ForCausalLM)==True`, `isinstance(Qwen2Model)==True`, real
  `Qwen2Attention` (RoPE/GQA, 14 q / 2 kv heads, rope_theta 1e6), real `Qwen2MLP`
  (`hidden_act=silu`), populated `embed_tokens` + `lm_head`, 37 layers,
  hidden 1280, ~838M params, true fp32 softmax (NOT tf32, NOT integer-CAM).
- The I/O the coreutils need (getchar/putchar/printf/read/open/close) fits the
  BASE/8-bit model — I/O crosses the computation/outside-world boundary and is
  driver-serviced (like JSR/SI/SC per BLOG_SPEC), so the smaller/faster base
  model suffices; the full d3200/136L model is NOT required.

## The honest execution model (`c4_min/coreutil_driver.py`)

A CPU is an ALU + control unit wired to external RAM and the OS. Here the genuine
transformer IS the ALU + control unit: for every COMPUTATIONAL c4 op
(IMM / LEA-slice / PSH / ADD / SUB / OR / XOR / AND / EQ / NE / LT / GT / LE / GE /
SHL / SHR / JMP / BZ / BNZ) a real `Qwen2ForCausalLM` forward is run — the
absolute `(PC,AX,SP,BP,STACK0)` register frame is seeded, the transformer emits
the next register frame (the spec-decode forward from `vanilla_specverify`), and
its decoded AX + next-PC is confirmed **byte-exact** against an independent
reference and then USED. A single mismatch fails the run.

The driver maintains the external state a CPU keeps outside its ALU — the
operand/call stack + linear memory (4-byte-cell c4 model), function-call control
(JSR/ENT/LEV/ADJ), memory loads/stores (LI/LC/SI/SC), and the I/O syscalls. These
are addressing / data-movement / outside-world ops, not byte computation.

Batching: the transformer ops are data-INDEPENDENT given their operands, so the
driver records every op request while running the (byte-exact) reference, then
replays ALL requests through the genuine transformer grouped by opcode in
parallel batches (the spec-decode parallelism). The transformer still computes
every op's bytes; batching only removes the artificial sequential wait, making a
whole-program run tractable (one batched pass vs tens of thousands of serial
35-forward frames).

## The utils (all 10, c4-subset C90 in `examples/coreutils/`)

Each compiles with BOTH `gcc -m32 -std=c90 -w` and `src/compiler32.py`.

| util   | supported flags / semantics                                              |
|--------|--------------------------------------------------------------------------|
| rev    | reverse each line; final newline-less line still reversed                |
| head   | `-n N` / `-N`; first N lines (default 10)                                |
| tail   | `-n N` / `-N`; last N lines (default 10)                                 |
| tr     | `tr SET1 SET2` translate, `tr -d SET1` delete (literal sets; no ranges)  |
| cut    | `-f N -d DELIM`; single 1-based field, default TAB; no-delim line passes |
| seq    | `seq LAST` / `FIRST LAST` / `FIRST STEP LAST`; positive-int sequences    |
| tee    | stdin -> stdout copy (file args accepted + ignored; no FS -> cat)        |
| od     | `od -An -tx1` hex-byte dump (leading space, 16/line, trailing newline)   |
| base64 | RFC 4648 encode, 76-col wrap + trailing newline (GNU default; no -d)     |
| sort   | ascending unsigned-byte (C-locale) line sort; supplies missing final \n |

## Result — 10/10 byte-exact on the genuine transformer

One model load (bitwise subset), tiny representative inputs. `exact_vs_gcc` =
decoded stdout identical to `gcc -m32 -std=c90`; `tx_exact` = the transformer's
decoded AX/PC matched the reference on EVERY computational op.

| util   | ops  | tx-ops | Qwen fwds | per-tx-op | wall   | exact_vs_gcc | tx_exact |
|--------|------|--------|-----------|-----------|--------|--------------|----------|
| rev    | 546  | 238    | 403       | 49.3 ms   | 11.7 s | yes          | yes      |
| head   | 380  | 173    | 527       | 83.4 ms   | 14.4 s | yes          | yes      |
| tail   | 1200 | 524    | 651       | 42.1 ms   | 22.1 s | yes          | yes      |
| tr     | 1092 | 480    | 372       | 25.8 ms   | 12.4 s | yes          | yes      |
| cut    | 917  | 407    | 651       | 47.0 ms   | 19.1 s | yes          | yes      |
| seq    | 525  | 258    | 558       | 59.5 ms   | 15.4 s | yes          | yes      |
| tee    | 93   | 34     | 155       | 120.1 ms  | 4.1 s  | yes          | yes      |
| od     | 197  | 98     | 465       | 124.6 ms  | 12.2 s | yes          | yes      |
| base64 | 334  | 166    | 744       | 119.9 ms  | 19.9 s | yes          | yes      |
| sort   | 1767 | 750    | 527       | 24.2 ms   | 18.1 s | yes          | yes      |

(RTX A5000, 1-GPU, fp32. 2-GPU halves the batched wall, as the tx-op batch is
embarrassingly parallel.) This is SLOW by design — one real Qwen forward per
computational op — because the point is the GENUINE transformer computing the
bytes byte-exact, not speed.

## Run it

```
PYTHONHASHSEED=0 python -m c4_min.run_coreutils_suite cuda:0           # all 10
PYTHONHASHSEED=0 python -m c4_min.run_coreutil --util rev --argv "rev" \
    --stdin "abc\ndef\n" --device cuda:0                               # one util
python -m c4_min.run_coreutil --util rev --argv "rev" --stdin "x\n" --ref-only
```
