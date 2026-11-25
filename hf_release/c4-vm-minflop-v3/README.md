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

> **Version note (v3, prepared 2026-11-25, not uploaded)** *[draft — AI-written, pending review]*: DIV and MOD are now c4.c's **signed** truncating division (previous versions divided the 32-bit words as unsigned). See `CHANGELOG.md`; results in the research repository `docs/SIGNED_DIVMOD.md`. Figures below that were measured on the previous version are not re-stated here; SHA256SUMS is not regenerated for this version.

**Family: min-param** (the hand-built "clever" c4 VM; also called min-flop). **32-bit.**

The **min-param** c4 virtual machine: every weight is placed by hand (no
training), and the machine executes the full c4 instruction set (arithmetic incl.
MUL/DIV/MOD, bitwise, compares, memory, calls, I/O) byte-exact. Each 32-bit value is
one float64; division uses the softmax1 log-sink reciprocal with a ±1 correction.
Weight census (research census script, 2026-11-23): **217 stored / 444 unrolled non-zero
weights, 21 distinct values**; 182,784 parameters if laid out densely as a d64 decoder.
(Version 1's card said "567 nonzero weights by the strict count"; that figure does not
match the current census and is withdrawn here.) The version-2 wrap cell adds no stored
constant: it reuses the value channels' fold base.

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
channels use, so SP and BP are 32-bit words exactly as in the reference c4.

* **Why.** Version 1 kept SP and BP as unbounded float64 integers. That made it exact only
  for the first 524,285 steps of an arbitrary program (proven bound); an adversarial
  `ADJ -1; JMP 0` loop diverged at step 4,194,305.
* **Result.** Version 2 removes that bound. The per-step theorem holds under the wrapped
  invariant for all 36 opcodes, and the composition check proves trace == reference for
  every number of steps from boot. As for version 1, instruction fetch and the memory
  CAM are covered by bounded-exhaustive lemmas.
* **Where it changes nothing.** While SP and BP stay in [0, 2^32) the fold is the
  identity, so programs whose stack stays inside the 32-bit address space run exactly as
  on version 1. The gates below were re-run on version 2 to measure this, not assumed.

Proofs and gates: `docs/FIX_FP64_HORIZON.md` in the research repository; changes are listed
in `CHANGELOG.md`.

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

Every item comes from a run, and the document, log or proof-queue job it comes from is
named. Paths under `docs/` and `analysis/` are in the research repository. Queue verdicts
for version 2 are listed in `tests/v2_regate_2026_11_24.txt`. The two other logs in
`tests/` were recorded on **version 1**.

| published result (version 1 card) | version 1 | version 2 (this package) |
|---|---|---|
| corpus sample, `tests/test_corpus.py` (88 programs, 2 per cluster of the 1,096 corpus) | 88/88 | **88/88** from a clean copy of this directory (queue `rp-fp64v2-tests`) |
| full 1,096 corpus, exit code + stdout | 1,096/1,096 (`tests/corpus_full_1096_run.log`) | **1,096/1,096** (queue `fp64h-corpus-perstep-s0..s3`) |
| per-step state trace over the 1,096 corpus | 84,908/84,908 steps on (PC, AX, SP, BP); memory at every 64-step checkpoint (`docs/SPECDECODE_E2E_THROUGHPUT.md`) | **84,908/84,908** steps, raw (PC, AX, SP, BP) equal to the reference loop at every step, step counts and all reference memory cells equal (same 4 jobs) |
| on-machine compiler == host `compiler32` | test programs | **3/3**: one-liner (19,815 steps), if/else (67,092), loop (76,478); compiled programs exit 42 / 10 / 45 (queue `fp64h-selfhost-*`) |
| self-emulation depth 2 (`tests/test_selfemu.py --machine`): loop program + 5 arithmetic programs | pass, 14,716 machine steps | **pass**, 14,716 machine steps, all 5 arithmetic programs equal (queue `fp64h-selfemu-d2`, `rp-fp64v2-tests`) |
| self-emulation depth 3 on the machine (loop program) | exit 15 in 1,437,850 steps (`tests/selfemu_depth3_machine_2026_11_23.log`) | queued, not yet run (queue `fp64h-selfemu-d3`) |
| own-forward self-emulation (a C program on the machine computes the machine's own step) | 5 programs + divide (`docs/OWNFORWARD_SELFEMU.md`) | straightline, branch, cmpmix, callchain and divide: **5/5 pass**, trace and ordered write log equal to the real machine (divide: 59/59 rows, 19/19 writes) (queue `rp-fp64v2-ownforward-*`); array: queued, not yet run |
| Doom to its title frame and halt | 97,552,051 translated steps verified as 47 digest-linked segments (`docs/DOOM_ON_MINPARAM_SHIPPED.md`) | **97,552,051** steps, all accepted, halt verified, title line `2e883404`, in one continuous speculate-and-verify run from boot (4 verify workers; queue `fp64h-doom-boot-halt`) |
| Doom, 1,000,000 steps with the plain `step()` loop | equal at every step | not re-run as a plain loop; the run above checks those same steps under verification |
| per-step theorem | Z3 per opcode, exact for the first 524,285 steps | **36/36** opcodes under the wrapped invariant, unit lemmas and composition **PROVEN** with no step bound; fetch and CAM bounded-exhaustive (queue `fp64h-op-fp64-*`, `fp64h-units-fp64`, `fp64h-compose-v2`) |
| adversarial `ADJ -1; JMP 0` from boot | diverges at step 4,194,305 (queue `minparam-x4-long`) | queued, not yet run (queue `fp64h-x4-long-v2`: 4.4M steps, exact equality required at every step) |

Details that apply to both versions:

* **Doom qualifications.** Both Doom results rely on **driver-side** pieces that are not
  part of the machine's weights:
  * a translation between calling conventions;
  * four I/O services;
  * a byte-coherent memory shim, needed because this machine's memory holds one value
    per address and Doom writes bytes that it later reads as words.

  No frame rate follows from either run.
* **Self-emulation, instruction level.** The interpreter handles 27 opcodes and has no
  shifts or bitwise operators. Depth 3 on the arithmetic programs was run on the
  reference engine only.
* **Own-forward self-emulation.** It costs about 5,000 to 24,000 machine steps per
  emulated step. The bitwise cells are emulated as their integer result, which is what
  the cell computes at this machine's resolution.
* **Construction proofs.** The exhaustive reciprocal-error check over all 2³²−1 divisors
  and the Z3/Lean lemmas for the arithmetic units are in the project write-up. The
  version-2 composition check confirms that every unit function it cites has an
  identical source hash in both versions.

## Speed, honestly

This package runs the machine step by step on CPU in float64.
* **Version 1:** about **800 steps per second** single-threaded on small programs
  (793–810 measured; lower on a busy machine). Compiling a one-line program on the
  machine took 19,815 steps (45 s).
* **Version 2 against version 1:** back to back on the same loaded host, `run_c` on
  fib(12) (8,379 steps) ran at 238 and 238 steps/s (`docs/FIX_FP64_HORIZON.md` §2).

Running many copies in lock-step does not help on CPU: version 1 fell from 496 steps/s at
one lane to 81 at 256 lanes. What does scale is draft-and-verify:
* a fast ordinary interpreter drafts the run;
* many lanes of this machine each verify one segment of it;
* only steps whose state matches exactly are accepted.

Measured on **version 1** with the sound acceptance rule: every step's registers, memory
reads and seams are checked, none taken from the draft (`docs/SPECULATION_ALL_MODELS.md`,
2026-11-24; shared, contended hardware, so lower bounds; rates varied up to 2× between
runs):

| workload | plain `step()`, CPU | sound speculate-and-verify |
|---|---|---|
| loop300k (7.2M steps) | 428 steps/s | GPU CUDA graph, C draft: median 381K accepted steps/s |
| mulmod (4.35M steps) | 375 | GPU CUDA graph, C draft: median 511K |
| 1,096 corpus (84,908 steps) | 457 | GPU: 46.2K end to end / 488K verify-only; 1096/1096 |
| Doom 41.5M → HALT (56.05M steps) | 427 | CPU, 3 verifiers + 1 draft: 92,174/s (608 s) |

The version-1 card quoted higher figures (up to 1.44M verify-only). Those were measured
under an earlier acceptance rule that took memory reads and segment-seam registers from
the draft. That rule was found unsound on 2026-11-23 and replaced, so those figures are
not repeated here.

The version-2 Doom run above (97.55M steps, 1,525 s wall on the queue, CPU) used the same
kind of harness. That harness lives in the research repository (`analysis/specdecode/`,
`analysis/speculation_all/`), not in this package. It verifies a draft, so these are
throughput figures, not the machine running alone.

## Layout

* `c4vm_minflop/`: the machine (generated from the research code by
  `tools/vendor.py`, imports rewritten only), `api.py`, `prompt.py`,
  `system_prompt.c` + its bytecode `system_prompt.json`, `stdlib/`.
* `tests/`: the corpus gate, the self-emulation gate, run logs (version 1) and the
  version-2 re-gate list.
* `CHANGELOG.md`: what changed between versions.

## License

MIT.
