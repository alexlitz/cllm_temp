---
language: en
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- neural-vm
- c4
- qwen2
- byte-exact
- interpreter
---

# llmvm-qwen2.5-0.5b — a C virtual machine in the weights of a stock-config Qwen2.5-0.5B

**Status: prepared locally, not uploaded. Research artifact; read "Limits" before quoting anything.**

A `Qwen2ForCausalLM` built from the **unmodified Qwen2.5-0.5B config** (hidden 896,
24 layers, 14 query / 2 key-value heads, FFN 4,864, vocabulary 151,936, RoPE θ = 1e6,
tied embeddings; 494,032,768 parameters) whose weights are placed by hand, not trained.
Almost all of them are zero. Given a compiled program as prompt tokens, the model
executes it with the ordinary greedy token-by-token loop: it reads `input_ids` only,
uses the default causal mask, and all machine state (registers, stack, memory) lives in
tokens the model itself emitted. These are not Qwen's pretrained weights and the model
does nothing else.

## What happens in a run

* **Prompt** = `BOS`, then one 8-token entry per instruction (marker, 2 index bytes,
  opcode token, 4 immediate bytes), then a seed register frame. The host builds this
  once and computes nothing afterwards.
* **One VM step = one 35-token frame**: PC, AX, SP, BP and the stack-top word (marker
  + 4 byte tokens each), a memory row (marker + 4 address bytes + 4 value bytes), and an
  end token. The model fetches the instruction at PC by attention over the prompt, and
  reads memory by attention over memory rows it emitted earlier (latest write wins;
  unwritten bytes read as zero).
* The run ends when the model emits the halt token.

## Quick start

```bash
pip install -r requirements.txt
PYTHONHASHSEED=0 python example.py        # builds from the sparse file, runs `return 6*7;`
```

```python
from llmvm_qwen05b import api
model = api.load_sparse("weights/llmvm_qwen05b.sparse.npz")     # or api.build().model
code = api.compile_c("int main() { return 6 * 7; }")
with api.forward_guard():                                        # fails on inputs_embeds / custom masks
    r = api.check(model, code)                                   # run, then compare with the reference
r["exit_code"], r["exact"]                                       # (42, True)
```

## Weights

The dense model is ~2 GB of mostly zeros and is **not shipped**. Two equivalent ways to
get it, both offline:

* `weights/llmvm_qwen05b.sparse.npz` (1.5 MB): flat indices + float32 values of the
  non-zero entries per tensor. `api.load_sparse` rebuilds the stock model and asserts the
  state-dict hash.
* `python tools/build_weights.py`: constructs the weights from the vendored builder code
  (about a minute on CPU, peak RSS ≈ 3.8 GB) and rewrites the sparse file.

| | |
|---|---|
| state-dict sha256 (see `llmvm_qwen05b/sparse_io.py` for the exact recipe) | `5bccf8bbd5c289d1997e29ba2dd32b4f610f769592d631384fa43e776c32ee09` |
| parameters | 494,032,768 |
| non-zero | 881,546 (0.18%). 455,808 of these are three normalisation-anchor columns written on every row of the embedding table |
| residual channels used | 894 of 896 |
| built with | torch 2.10.0, transformers 4.57.6, float32 |

A build of the research source (`c4_min/autonomous_qwen05b_divmod_endpark.py`, sha256
`1f0cc70d…ccce`, the file the corpus report below names) produced the same hash as the
vendored package (checked 2026-11-23).

## Measured results

Every number is from a run; the source report is named. "Exact" means every emitted
token of every frame equals the reference trace (PC, AX, SP, BP, stack top, memory row),
plus the halt.

| what | result | source |
|---|---|---|
| 88-program C sample, this build | **88 / 88** exact; 63,764 forwards, 130,218 checked tokens, 2,955 s on a shared GPU | `analysis/autonomous_qwen05b/corpus88_divmod_endpark.json`, 2026-11-23 |
| DIV/MOD program gate, this build | 34 / 34 exact | `docs/AUTONOMOUS_ENDPARK_A1_A3.md` |
| Full 1,096-program corpus, **previous** build (before the END-park fix) | 1,070 / 1,096 programs, but only 51,056 / 80,524 steps (63.4%) exact before first divergence: all 26 failures were long programs that broke near 12,500 tokens | `docs/AUTONOMOUS_ENDPARK_A1_A3.md` |
| Full 1,096-program corpus, this build | **TODO: rerun in progress when this card was written; fill in the final count** | — |
| This package, CPU, 2026-11-23 | `tests/test_smoke.py` and `example.py` (see below) | this directory |

Run when this package was prepared (CPU only): `example.py` (`return 6*7;` → 5 steps,
176 forwards, exit 42, every frame equal to the reference) and `tests/test_smoke.py`
(5 passed in 212 s: stock shape and state-dict hash, `IMM 42; HALT` under the forward
guard, the compiled `return 6*7;`, the guard rejecting `inputs_embeds`, and refusal of an
unsupported program).
`tests/test_slow.py` (the build's program battery and the 88-program sample through
this package's own API) was **not** run here; the table above cites the research
validators' reports instead.

## Limits

* **Slow.** One forward per token, 35 tokens per step: about 1–2 steps/s on a shared
  GPU in the corpus runs, 0.04 steps/s on a busy CPU here. No draft-and-verify or other
  acceleration is included.
* **Context.** Runs are limited to the config's 32,768 positions (prompt + 35 tokens
  per step). The longest corpus program uses 16,135. Longer programs are not runnable
  yet.
* **Program form.** `main()` takes no arguments; no data segment; no I/O, `malloc`,
  or other library calls. Instruction fetch has been exercised on programs of up to 256
  instructions.
* **Divide.** `DIV` and `MOD` are **unsigned** (`x / 0` and `x % 0` give 0). They have
  been exercised on a limited set of operand pairs (the 34-program gate and the corpus);
  a larger operand battery was in progress when this card was written. Comparisons are
  signed; `SHR` is arithmetic.
* **Memory** is byte-addressed little-endian; the reference the model is checked against
  is `llmvm_qwen05b/byte_memory_oracle_divmod.py`.

## Not claimed

Self-hosting (running the C compiler on the model), self-emulation, Doom, any speed
record, or robustness to training. The model has not run any program longer than its
context window.

## Files

* `llmvm_qwen05b/` — vendored builder (exact research source; `tools/vendor.py` rewrites
  only imports, module names and the config lookup; hashes in `vendor_manifest.json`),
  the C compiler, the stock config, and the small API (`api.py`, `sparse_io.py`).
* `tools/build_weights.py`, `build_manifest.json` — build, hash, sparse export.
* `example.py`, `tests/` — runner and tests.
* `push.sh` — staged upload commands; not executed.

License: MIT for this code. `qwen2.5-0.5b.config.json` is the configuration file of
Qwen/Qwen2.5-0.5B (Apache-2.0); no Qwen weights are included.
