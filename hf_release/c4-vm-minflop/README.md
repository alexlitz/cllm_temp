---
language: en
license: mit
tags:
- neural-vm
- c4
- min-flop
- byte-exact
- interpreter
---

# llmvm-fp64 — a min-param c4 VM (fp64) that compiles and runs C

**Family: min-param** (the hand-built "clever" c4 VM; also called min-flop). **32-bit.**

The **min-param** c4 virtual machine: every weight is placed by hand (no
training), and the machine executes the full c4 instruction set (arithmetic incl.
MUL/DIV/MOD, bitwise, compares, memory, calls, I/O) byte-exact. Each 32-bit value is
one float64; division uses the softmax1 log-sink reciprocal with a ±1 correction.
The whole machine is 567 nonzero weights by the strict count (every weight in every
layer, nothing reused).

The **system prompt is a C compiler**. `system_prompt.c` is a C-to-c4 compiler
written in C; its bytecode is the system message. Given your program as the user
message, the machine first runs the compiler (your source is its input), then runs
the program the compiler printed. No compiler runs on the host.

## Quick start

```python
from c4vm_minflop.prompt import chat
print(chat('int main(){ printf("%d\\n", 6*7); return 0; }'))
# <think>...compiled program words...</think>42
# <|exit|>0<|end|>
```

Or the direct API (host-compiled, faster to start):

```python
from c4vm_minflop import run_c
r = run_c('int f(int n){ if(n<2) return n; return f(n-1)+f(n-2); } '
          'int main(){ printf("%d\\n", f(10)); return 0; }')
r.stdout, r.exit_code, r.steps        # (b'55\n', 0, 3195)
```

## How it executes (honest)

The machine is defined by designed weight cells. This runtime evaluates them as written only for
the divide (softmax1 reciprocal sink) and bitwise ops (SiLU units); fetch, add/sub/mul,
compares, shifts and memory reads use exact arithmetic shortcuts that compute the same
functions, with a one-hot dispatch. A vanilla implementation (a stock Qwen2 decoder) is in
progress.

## Prompt format

```
<|system|>{compiler bytecode}<|end|>
<|user|>{C source}[<|stdin|>{input}]<|end|>
<|assistant|><think>{compiled program}</think>{stdout}<|exit|>{code}<|end|>
```

`tokenizer_config.json` carries this as an HF `chat_template`. The tokenizer is
byte-level (256 bytes + 8 special tokens). The system prompt is ~31.8K tokens.

## Supported C

The on-machine compiler covers: `int` / `char` and pointers, globals, functions with
parameters and locals, `if`/`else`, `while`, `return`, the full expression ladder
(assignment, `|| && | ^ & == != < > <= >= << >> + - * / %`, unary `- ! ~ + * &`),
casts, array indexing, string literals, `printf`, `read`, `open`, `close`, and
`malloc`/`free`/`memset`/`memcmp` (the bundled stdlib is appended as source and
compiled on the machine). Output is byte-identical to the reference compiler
(`compiler32`, c4.c's codegen at 32-bit words). Not supported: `for`, `++`/`--`,
compound assignment (`+=` …), `sizeof`, `struct`, `switch`, floats. Write loops with
`while` and `i = i + 1`.

## Verification

* `tests/test_corpus.py`: 88 programs (2 from every cluster of the 1,096-program
  corpus): **88/88** match the expected value and a plain Python c4 interpreter.
* On-machine compiler vs `compiler32`: code and data byte-identical on the test
  programs (strings, globals and pointers, `malloc` arrays, recursion, bit ops).
* The construction proofs (exhaustive reciprocal error over all 2³²−1 divisors,
  Z3/Lean lemmas for the arithmetic units) are in the project write-up.

## Speed, honestly

This package runs the machine step by step on CPU in float64: about **1.9 ms per
step**. Compiling a short program takes ~33K steps (about a minute); the compiler
costs roughly 500–850 steps per source byte. A GPU-fused build of the same machine
runs at ~0.14 µs per step; it is not included here.

## Layout

* `c4vm_minflop/`: the machine (generated from the research code by
  `tools/vendor.py`, imports rewritten only), `api.py`, `prompt.py`,
  `system_prompt.c` + its bytecode `system_prompt.json`, `stdlib/`.
* `tests/`: the corpus gate.
