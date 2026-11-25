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

## Version 2 (SP/BP wrap)

*[draft — AI-written, pending review]* Version 2 adds one designed cell: every stack- and
frame-pointer (SP/BP) candidate is folded mod 2^32 with the same floor fold the value
channels use, so SP and BP are 32-bit words exactly as in the reference c4. Version 1 kept
them as unbounded float64 integers, which made it exact only for the first 524,285 steps
of an arbitrary program (an adversarial `ADJ -1; JMP 0` loop diverged at step 4,194,305).
Version 2 has no step bound. On every program whose stack stays inside the 32-bit address
space, which includes every gate below, it behaves identically to version 1. Proofs and
gates: `docs/FIX_FP64_HORIZON.md` in the research repository.

Memory: latest-write-wins and zero-on-miss come from the memory cell's code (an exact
address match and a hard select of the newest matching row, 0 if none), not from a softmax
over the stored weights.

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

Every item is from a run; the document or log it comes from is named. Paths under
`docs/` and `analysis/` are in the research repository.

* **Corpus sample.** `tests/test_corpus.py`: 88 programs (2 from every cluster of the
  1,096-program corpus): **88/88** match the expected value and a plain Python c4
  interpreter.
* **Full corpus.** All **1,096 / 1,096** programs match the reference on exit code and
  stdout (175 s CPU; `tests/corpus_full_1096_run.log`). Separately, as a per-step state
  trace: **84,908 / 84,908** steps exact on PC, AX, SP and BP for all 1,096 programs,
  with memory compared at every 64-step checkpoint and at program end (48,223 cells, 0
  mismatches); the shipped `step()` run from boot matches on every step
  (`docs/SPECDECODE_E2E_THROUGHPUT.md`, 2026-11-23).
* **On-machine compiler** vs `compiler32`: code and data byte-identical on the test
  programs (strings, globals and pointers, `malloc` arrays, recursion, bit ops).
* **Self-emulation, instruction level** (`tests/test_selfemu.py`): the machine runs a C
  interpreter of its own compiled bytecode. Depth 2 (interpreter running a loop
  program): exit 15 in 14,716 machine steps, and five arithmetic programs, all equal to
  the reference engine and to direct execution. Depth 3 (the interpreter interpreting
  itself interpreting the loop): exit 15 in 1,437,850 machine steps, equal to the
  reference engine (`tests/selfemu_depth3_machine_2026_11_23.log`). Depth 3 on the
  arithmetic programs was run on the reference engine only. The interpreter handles 27
  opcodes and has no shifts or bitwise operators.
* **Self-emulation of the step function** (`docs/OWNFORWARD_SELFEMU.md`): a C program
  running on the machine computes the machine's own step (instruction fetch, the memory
  cell's score-and-select decision, one-hot decode, the mul-add commit). Its per-step
  trace and ordered write log equal the real machine's on five programs (straightline,
  branch, compare mix, array, call chain) and on a divide-bearing program (59/59 rows).
  It costs about 5,000 to 24,000 machine steps per emulated step. A long loop program
  was not run. The bitwise cells are emulated as their integer result, which is what the
  cell computes at this machine's resolution.
* **Doom** (`docs/DOOM_ON_MINPARAM_SHIPPED.md`). Two results, with their qualifications:
  * One continuous process: **1,000,000** translated steps with PC, AX, SP and BP equal
    to the reference at every step (init only, no frame).
  * The whole program to its title frame and halt: all **97,552,051** translated steps
    (67,768,103 Doom steps) verified, final stdout equal to the native reference and the
    title line hashing to `2e883404`. This was run as **47 separate segments**, each
    started from a reference checkpoint and linked to the next by a digest of registers,
    memory, stdout and the file table. It is **not one continuous execution** (the
    longest continuous run from step 0 is 3,584,000 steps) and took 66.8 CPU-hours, so
    no frame rate follows from it.
  * Both rely on **driver-side** pieces that are not part of the machine's weights: a
    translation between calling conventions, four I/O services, and (for the whole-program
    run) a byte-coherent memory shim, because this machine's memory holds one value per
    address and Doom writes bytes that it later reads as words.
* The construction proofs (exhaustive reciprocal error over all 2³²−1 divisors,
  Z3/Lean lemmas for the arithmetic units) are in the project write-up.

## Speed, honestly

This package runs the machine step by step on CPU in float64: about **800 steps per
second** single-threaded on small programs (793–810 measured; lower on a busy machine).
Compiling a one-line program on the machine takes 19,815 steps (45 s measured).

Running many copies in lock-step does not help on CPU (496 steps/s at one lane falls to
81 at 256 lanes). What does scale is draft-and-verify: a fast ordinary interpreter drafts
the run, and many lanes of this machine each verify one segment of it, accepting only
steps whose state matches exactly. Measured, with zero divergences
(`docs/SPECDECODE_E2E_THROUGHPUT.md`; shared hardware, so lower bounds):

| setup | accepted steps per second |
|---|---|
| CPU, 256 lanes | 13,777 |
| GPU, verify only, eager | 224,000–501,000 |
| GPU, verify only, CUDA-graph replay | up to 1,440,000 |
| GPU, end to end (limited by the Python draft) | 140,000–346,000 |

That harness lives in the research repository (`analysis/specdecode/`), not in this
package. It verifies a draft; it is a throughput figure, not the machine running alone.

## Layout

* `c4vm_minflop/`: the machine (generated from the research code by
  `tools/vendor.py`, imports rewritten only), `api.py`, `prompt.py`,
  `system_prompt.c` + its bytecode `system_prompt.json`, `stdlib/`.
* `tests/`: the corpus gate, the self-emulation gate, and run logs.
