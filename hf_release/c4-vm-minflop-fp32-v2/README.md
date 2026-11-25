---
language: en
license: mit
tags:
- neural-vm
- c4
- min-flop
- min-param
- fp32
- byte-exact
- interpreter
---

# llmvm-fp32 — a min-param c4 VM on a pure-fp32 datapath that compiles and runs C

> **Version note (v2, prepared 2026-11-25, not uploaded)** *[draft — AI-written, pending review]*: DIV and MOD are now c4.c's **signed** truncating division (previous versions divided the 32-bit words as unsigned). See `CHANGELOG.md`; results in the research repository `docs/SIGNED_DIVMOD.md`. Figures below that were measured on the previous version are not re-stated here; SHA256SUMS is not regenerated for this version.

**Family: min-param** (the hand-built "clever" c4 VM; also called min-flop). **32-bit.
fp32 sibling of [`llmvm-fp64`](../c4-vm-minflop).**

The same min-param c4 virtual machine as the fp64 repo — every weight placed by hand
(no training), executing the full c4 instruction set (arithmetic incl. MUL/DIV/MOD,
bitwise, compares, memory, calls, I/O) byte-exact — but every 32-bit value is carried
as **two fp32 half-limbs** and no value on the datapath ever exceeds 2¹⁷, so the whole
machine is **exact in fp32** (no fp64 tensor is ever created; the research suite
enforces this with a dtype tripwire). Division is bit-serial restoring long division
(no reciprocal at all); MUL splits to base-256 limbs so no product exceeds 2¹²·255².

Measured from this package (`tools/census.py`): **2,418 unrolled / 332 stored
non-zero weights** in the 31-op machine (26 distinct values), **2,498 unrolled / 412
stored** with the I/O head (the fp32-RoPE stdin read head, 80 nonzeros). (The
research census also reports the machine fits as a vanilla Qwen2 decoder of
hidden 64 / 32 layers — see `analysis/host_fit` in the source repo.)

The **system prompt is a C compiler** — the same one as the fp64 repo
(`system_prompt.c`, identical bytecode): a C-to-c4 compiler written in C whose
bytecode is the system message. Given your program as the user message, the machine
first runs the compiler (your source is its input), then runs the program the
compiler printed. No compiler runs on the host.

## Quick start

```python
from c4vm_minflop_fp32.prompt import chat
print(chat('int main(){ printf("%d\\n", 6*7); return 0; }'))
# <think>...compiled program words...</think>42
# <|exit|>0<|end|>
```

Or the direct API (host-compiled, faster to start):

```python
from c4vm_minflop_fp32 import run_c
r = run_c('int f(int n){ if(n<2) return n; return f(n-1)+f(n-2); } '
          'int main(){ printf("%d\\n", f(10)); return 0; }')
r.stdout, r.exit_code, r.steps
```

## How it executes (honest)

The machine is defined by designed weight cells. Like the fp64 sibling, this runtime
evaluates them as written only for some units (the bit-serial bitwise cell, the
limb-MUL SwiGLU product, the CAM memory and stdin-read head); fetch, add/sub/compare,
shift and half-limb division use exact arithmetic shortcuts that compute the same
functions, with a one-hot dispatch. This is a designed-machine runtime, not yet a
dense stock-transformer forward. A vanilla (stock Qwen2 decoder) implementation is in
progress.

## Prompt format

```
<|system|>{compiler bytecode}<|end|>
<|user|>{C source}[<|stdin|>{input}]<|end|>
<|assistant|><think>{compiled program}</think>{stdout}<|exit|>{code}<|end|>
```

`tokenizer_config.json` carries this as an HF `chat_template`. The tokenizer is
byte-level (256 bytes + 8 special tokens).

## Supported C

Identical to the fp64 repo (same compiler bytecode): `int` / `char` and pointers,
globals, functions, `if`/`else`, `while`, `return`, the full expression ladder,
casts, arrays, string literals, `printf`, `read`, `open`, `close`,
`malloc`/`free`/`memset`/`memcmp` (bundled stdlib compiled on the machine).
Not supported: `for`, `++`/`--`, compound assignment, `sizeof`, `struct`, `switch`,
floats.

## Memory semantics

The machine's memory is one designed CAM cell. Latest-write-wins and zero-on-miss come
from that cell's code, not from a softmax over its weights:
* an exact address match;
* then a hard select of the newest matching row;
* 0 if no row matches.

A literal softmax would average duplicate writes and would return another row's value on
a miss (`c4vm_minflop_fp32/cells.py`, `MemoryCAMCell`).

## Verification

*[draft — AI-written, pending review]* Every item comes from a run, and the document, log
or proof-queue job it comes from is named. Paths under `docs/` and `analysis/` are in the
research repository. All runs were on a shared, contended CPU unless stated.

* **Corpus sample.** `tests/test_corpus.py` runs the same 88-program sample as the fp64
  repo (2 from every cluster of the 1,096-program corpus). Result: **88/88** match the
  expected value and a plain Python c4 interpreter.
* **Full corpus.**
  * Exit code and stdout: all **1,096 / 1,096** programs match the reference (2,307 s
    CPU; `tests/corpus_full_1096_run.log`; queue re-run `fp32-corpus1096`, 2026-11-23).
  * Per-step state trace: the shipped `step()`, run from boot over all 1,096 programs,
    gives **84,908 / 84,908** steps equal on PC, AX, SP and BP
    (`docs/SPECDECODE_E2E_THROUGHPUT.md`, row `fp32_stock`, 2026-11-23).
* **Limb datapath.** The exactness lemmas for all 12 limb operations are in
  `docs/INTERP_FP32LIMB_PROOF.md`.
* **On-machine compiler** (self-hosting).
  * `tests/test_selfhost.py` compiles `int main(){ return 6*7; }` on the machine in 19,815
    steps; the bytecode is identical to the host `compiler32` and the compiled program
    exits 42. Re-run from a clean copy on 2026-11-25: pass, 1,217 s.
  * if/else program (queue `fp32-selfhost-ifelse`, 2026-11-23): 67,092 machine steps,
    the 34 words equal the host compiler's once both are read as 32-bit values, and the
    program exits 10.
* **Self-emulation, instruction level** (`tests/test_selfemu.py`). The machine runs a C
  interpreter of its own compiled bytecode (depth 2) on a loop program and five
  arithmetic programs; all results equal the reference engine and direct execution
  (queue `fp32-selfemu-depth2`, 2026-11-23). This package carries the earlier
  interpreter, not the 27-opcode one in the fp64 package.
  * Depth 3 has passed on this machine only inside the research speculate-and-verify
    harness (exit 15; `docs/SPECULATION_ALL_MODELS.md`). It has not been run with this
    package's plain loop.
* **Self-emulation of the step function** (`docs/OWNFORWARD_SELFEMU.md`). A C program
  running on the machine computes the machine's own step, and its trace and ordered
  write log equal the real machine's on 7 programs:
  * straightline, branch, compare mix, call chain;
  * array: 199/199 rows and 63/63 writes over 4,857,002 machine steps;
  * divide: 59/59 rows (`analysis/ownforward/ownforward_fp32_divide.log`);
  * loop sum: 143/143 rows (`analysis/ownforward/ownforward_fp32_loopsum.log`).
* **Doom** (`docs/DOOM_ON_MINPARAM_FP32.md`; queue `test-fp32-doom-100k`). **100,000**
  translated steps of real Doom (63,358 Doom steps) ran with PC, AX, SP and BP equal to
  the reference at every step, in one continuous process at 28.6 verified steps/s.
  * This is the start of initialisation only: no frame and no full-memory audit.
  * It relies on a driver-side translation between calling conventions and driver-side
    I/O services.
  * The whole-program run reported for the fp64 machine has not been done on this one.
* **This package from a clean copy** (2026-11-25, isolated environment, no research-repo
  imports; queue `rp-fp32-tests`): 5/5 steps pass.
  * `tests/test_corpus.py`: 88/88 (311 s).
  * `tests/test_selfemu.py`: stages A and C (18 s).
  * `tests/test_selfhost.py` (1,217 s).
  * `example.py`.
  * `tools/census.py`: 2,418 unrolled / 332 stored, 26 distinct; 39-op 2,498 / 412.

## Speed, honestly

This package runs the machine step by step on CPU in float32 half-limbs:
* **43.1–44.5 steps per second** single-threaded on the research bench;
* 12.8–16.8 steps/s on a contended CPU (`docs/CANONICAL_FASTPATHS.md`, 2026-11-23).

That is roughly 18 times slower than the fp64 sibling (*derived* from the two benches),
because every 32-bit operation is split into limb operations. Compiling a one-line
program on the machine takes 19,815 steps (463 s measured).

Running many copies in lock-step does not help on CPU (43 steps/s at one lane falls to
20 at 256 lanes). Draft-and-verify does scale, with the sound acceptance rule that takes
nothing from the draft (`docs/SPECULATION_ALL_MODELS.md`, 2026-11-24, contended GPU):
* up to 406K accepted steps/s (shiftmix, CUDA graph, C draft);
* the 1,096 corpus at 21.2K end to end (1096/1096 programs, 84,908/84,908 steps).

That harness lives in the research repository (`analysis/speculation_all/`), not in this
package. It verifies a draft, so these are throughput figures, not the machine running
alone.

## Layout

* `c4vm_minflop_fp32/`: the machine (generated from the research code by
  `tools/vendor.py`, imports rewritten only), `api.py`, `prompt.py`,
  `system_prompt.c` + its bytecode `system_prompt.json`, `stdlib/`.
* `tools/census.py`: re-measures the nonzero-weight census from this package.
* `tests/`: the corpus gate, the self-host and self-emulation gates, and the full-corpus
  run log.

## License

MIT.
