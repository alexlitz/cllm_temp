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

## Verification

* `tests/test_corpus.py`: the same 88-program sample as the fp64 repo (2 from every
  cluster of the 1,096-program corpus): **88/88** match the expected value and a
  plain Python c4 interpreter (measured on this package, CPU, ~137 s total).
* The fp32-limb datapath's exactness lemmas (all 12 limb ops proven exact over their
  full domains; every carry/borrow/wrap path machine-checked) are in the research
  write-up `docs/INTERP_FP32LIMB_PROOF.md` of the source repo.
* The on-machine compiler produces bytecode identical to the reference `compiler32`
  on the shipped system prompt (same bytecode as the fp64 package, byte-compared).

## Speed, honestly

This package runs the machine step by step on CPU in fp32: about **30–60 steps per
second** depending on the op mix (measured here; the research bench measures
43.1–44.5 steps/s on its harness). Compiling a short program on the machine
(~33K steps) therefore takes on the order of **15–20 minutes** — use `run_c` (the
host-compiled path) for iteration and `chat`/`compile_on_machine` to see the machine
compile. The fp64 sibling is ~12× faster per step; a GPU-fused fp32 build is not
included here.

## Layout

* `c4vm_minflop_fp32/`: the machine (generated from the research code by
  `tools/vendor.py`, imports rewritten only), `api.py`, `prompt.py`,
  `system_prompt.c` + its bytecode `system_prompt.json`, `stdlib/`.
* `tools/census.py`: re-measures the nonzero-weight census from this package.
* `tests/`: the corpus gate.

## License

MIT. Cite the llmvm blog draft.
