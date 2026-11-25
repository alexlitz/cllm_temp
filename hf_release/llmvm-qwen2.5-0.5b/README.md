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
| version | **v2** (`api.build()`; `api.build(version=1)` rebuilds v1) |
| state-dict sha256 (see `llmvm_qwen05b/sparse_io.py` for the exact recipe) | `8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4` |
| parameters | 494,032,768 |
| non-zero | 915,996 (0.19%). 455,808 of these are three normalisation-anchor columns written on every row of the embedding table |
| residual channels used | 895 of 896 |
| built with | torch 2.10.0, transformers 4.57.6, float32 |

**v1 is kept recoverable**: git tag `llmvm-qwen05b-v1`, `build_manifest.v1.json` and
`weights/v1/llmvm_qwen05b.v1.sparse.npz` (sha256 `5bccf8bb…ee09`, 881,546 non-zeros, 894
channels); `api.build(version=1)` reproduces it byte for byte.

**What v2 changes** (research branch `rebuild/05b-v2`, `c4_release/docs/REBUILD_05B_V2.md`;
every change derived from the construction, frame format and config unchanged):

1. memory-row flags come from the emitted MEM marker (fixes a step-2 stack-read fault that
   hit ~10% of random `IMM a; PSH; …` programs);
2. memory phase compensation is compiled over all 32,768 positions (was 20,000);
3. every frame's END token is a zero-value memory sink, so unwritten bytes read as zero
   anywhere in the window;
4. the divide is exact in floating point: exact-zero OFF gates, and an operand setup
   that is exact under any summation order including fused multiply-add (v1 gave wrong
   DIV/MOD results on GPU at 12–16-sequence batches and under COO summation);
5. instruction fetch is RoPE-compensated and generated rows can no longer pose as
   instruction entries, so fetch is proven exact at every distance up to 32,767 (v1
   mis-fetched past ~24k tokens).

The vendored package and the research builder produce the same hash (checked 2026-11-24).

## Measured results

Every number is from a run; the source report is named. "Exact" means every emitted
token of every frame equals the reference trace (PC, AX, SP, BP, stack top, memory row),
plus the halt.

| what | result | source |
|---|---|---|
| 88-program C sample (v2) | **88 / 88** exact, 130,218 tokens, on CPU and on GPU | `docs/REBUILD_05B_V2.md` |
| DIV/MOD operand battery (v2): the 464 programs v1 failed + 5,200 fresh random pairs | **464 / 464** and **5,200 / 5,200**, on CPU and on GPU (all batch shapes) | `docs/REBUILD_05B_V2.md` |
| Long runs without compaction (v2) | `loop_sum` n=37/38 and `loop_mix` n=19, up to position 32,094: exact on CPU and GPU | `docs/REBUILD_05B_V2.md` |
| Full 1,096-program corpus (v2, fast lean runner) | **1,082 / 1,088** of the programs that fit the window exact without compaction; the other 6 (deep recursion, see Limits) and the 8 beyond the window exact **with** compaction: every program's token stream reproduced | `docs/REBUILD_05B_V2.md` |
| 1,096 sample through this package's literal loop (v2) | 234 programs, all exact | `docs/REBUILD_05B_V2.md` |
| This package (v2), 2026-11-24 | `tests/test_smoke.py` + `tests/test_slow.py`: 7 passed on GPU; smoke + battery 6 passed on CPU | this directory |

The v2 package tests were run on 2026-11-24 on the exact weights in this directory:
* GPU: `tests/test_smoke.py` + `tests/test_slow.py`, 7 passed. That covers stock shape
  and hash, the forward guard, `return 6*7;`, the refusal of an unsupported program, the
  program battery, and the 88-program sample through this package's own API.
* CPU: the same tests without the corpus sample, 6 passed.

## Limits

* **Slow.** One forward per token, 35 tokens per step: about 1–2 steps/s on a shared
  GPU in the corpus runs, 0.04 steps/s on a busy CPU here. No draft-and-verify or other
  acceleration is included.
* **Context.** A plain run is limited to the config's 32,768 positions (prompt + 35
  tokens per step). Longer programs need the context-compaction loop of the research
  tree, which is not part of this package.
* **Old values.** A memory value read more than ~12,000 tokens after it was written can
  lose to the zero sink and read as 0 (a proven limit of the recency term; it hits 6
  deep-recursion programs of the 1,096 corpus near token 16,000). Those programs need
  compaction.
* **Program form.** `main()` takes no arguments; no data segment; no I/O, `malloc`,
  or other library calls. Instruction fetch has been exercised on programs of up to 256
  instructions.
* **Divide.** `DIV` and `MOD` are **unsigned** (`x / 0` and `x % 0` give 0), checked on
  5,664 operand programs plus the corpora. Comparisons are signed; `SHR` is arithmetic.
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
