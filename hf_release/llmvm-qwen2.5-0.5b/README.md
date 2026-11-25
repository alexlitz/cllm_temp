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

**Status: v2, prepared locally, not uploaded. This is a research artifact. Read "Limits"
before quoting anything.** *[draft — AI-written, pending review]*

This is a `Qwen2ForCausalLM` built from the **unmodified Qwen2.5-0.5B config**:
* hidden size 896, 24 layers, 14 query / 2 key-value heads, FFN 4,864;
* vocabulary 151,936, RoPE θ = 1e6, tied embeddings;
* 494,032,768 parameters.

The weights were placed by hand, not trained, and almost all of them are zero. Give it a
compiled program as prompt tokens and it executes the program with the ordinary greedy
token-by-token loop:
* it reads `input_ids` only and uses the default causal mask;
* all machine state (registers, stack, memory) lives in tokens the model emitted itself.

These are not Qwen's pretrained weights, and the model does nothing else.

## What happens in a run

* **Prompt.** `BOS`, then one 8-token entry per instruction (marker, 2 index bytes,
  opcode token, 4 immediate bytes), then a seed register frame. The host builds the
  prompt once and computes nothing after that.
* **One VM step = one 35-token frame.** The frame holds:
  * PC, AX, SP, BP and the stack-top word, each as a marker plus 4 byte tokens;
  * a memory row: a marker, 4 address bytes and 4 value bytes;
  * an end token.

  The model fetches the instruction at PC by attention over the prompt. It reads memory
  by attention over memory rows it emitted earlier: the latest write wins, and unwritten
  bytes read as zero.
* The run ends when the model emits the halt token.

## Quick start (the stock transformers loop)

```bash
pip install -r requirements.txt
PYTHONHASHSEED=0 python example.py        # loads the sparse file, runs `return 6*7;` on CPU
```

```python
from llmvm_qwen05b import api
model = api.load_sparse("weights/llmvm_qwen05b.sparse.npz")     # or api.build().model
code = api.compile_c("int main() { return 6 * 7; }")
with api.forward_guard():                                        # fails on inputs_embeds / custom masks
    r = api.check(model, code)                                   # run, then compare with the reference
r["exit_code"], r["exact"]                                       # (42, True)
```

`api.run` is the plain `generate()` inner loop written out (`run_ar` in
`llmvm_qwen05b/autonomous_qwen05b_divmod_base.py`):
1. one prefill of the prompt;
2. then one `model(input_ids=[[last token]], past_key_values=cache)` per token;
3. argmax each time.

The reference VM (`llmvm_qwen05b/byte_memory_oracle_divmod.py`) runs only after
generation, inside `api.check`.

### Faster ways to run (research repository, not in this package)

Two opt-in runners evaluate the same stored weights. Both live in the research
repository, not here. Both differ from the stock forward in float summation order, and
this model is exact only at float32-ulp resolution, so each configuration is trusted only
as far as its gate.

* **Lean runner** — `c4_min/fast_qwen05b.py`.
  * Applies the linear maps through their non-zero entries, never builds the dense
    model (RSS under 1 GB), and offers lanes and CUDA graphs.
  * Point it at these weights with `LLMVM_05B_NPZ=weights/llmvm_qwen05b.sparse.npz`.
  * It is the runner the v2 corpus gates below used.
* **Speculation** — `c4_min/spec_qwen05b.py`, greedy chunked draft→verify.
  * The reference trace drafts; one causal chunk forward verifies; the longest
    argmax-matching prefix plus the model's own next token is emitted.
  * On GPU it needs `--rowblock S`; without it, B·S GEMM shapes flip DIV/MOD bytes.
  * **All speculation numbers so far are for v1** (`docs/SPECULATION_ALL_MODELS.md`).
    The v2 rowblock/S configuration has not been re-gated.

## Weights and the deterministic build

The dense model (~2 GB, mostly zeros) is **not shipped**. There are two equivalent ways
to get it, both offline:

* `weights/llmvm_qwen05b.sparse.npz` (1.67 MB) holds flat indices + float32 values of the
  non-zero entries per tensor. `api.load_sparse` rebuilds the stock model and asserts the
  state-dict hash.
* `PYTHONHASHSEED=0 python tools/build_weights.py` constructs the weights from the vendored
  builder code (seconds to a minute on CPU, peak RSS about 4 GB), rewrites the sparse file
  and `build_manifest.json`.

| | |
|---|---|
| version | **v2** (`api.build()`; `api.build(version=1)` rebuilds v1) |
| state-dict sha256 (recipe in `llmvm_qwen05b/sparse_io.py`) | `8306321db10eae869dd5949cd1482ee8e5a7c337b8c014b584edd81c8bcec6e4` |
| parameters | 494,032,768 |
| non-zero | 915,996 (0.19%). 455,808 of them are three normalisation-anchor columns written on every row of the embedding table |
| residual channels used | 895 of 896 |
| built with | torch 2.10.0, transformers 4.57.6, float32 |

The build is checked from a clean copy of this directory, with no other code importable:
`tools/build_weights.py` reproduces the v2 hash, `--version 1` reproduces the v1 hash, and
every rebuilt sparse array equals the shipped one (see "This package's tests").

**v1 is kept recoverable** through:
* the git tag `llmvm-qwen05b-v1` in the research repository;
* `build_manifest.v1.json`;
* `weights/v1/llmvm_qwen05b.v1.sparse.npz` (sha256 `5bccf8bb…ee09`, 881,546 non-zeros,
  894 channels).

`api.build(version=1)` reproduces v1 byte for byte.

### What v2 changes

Source: research branch `rebuild/05b-v2`, `docs/REBUILD_05B_V2.md`. Every change is
derived from the construction; the frame format and the config are unchanged.

1. **Memory-row flags** now come from the emitted MEM marker. This fixes a step-2
   stack-read fault that hit ~10% of random `IMM a; PSH; …` programs (464 of 7,832 in the
   v1 battery).
2. **Memory phase compensation** is compiled over all 32,768 positions (it was 20,000).
3. **Zero sinks.** Every frame's END token is a zero-value memory sink, so an unwritten
   byte reads as zero anywhere in the window.
4. **Divide operand setup.**
   * OFF gates are exactly zero.
   * The layer-2 setup is proven exact under any summation order, including fused
     multiply-add. v1 gave wrong DIV/MOD results on GPU at 12–16-sequence batches and
     under COO summation.
   * The later divide stages are *not* order-invariant; see Limits.
5. **Instruction fetch** is RoPE-compensated, and generated rows can no longer pose as
   instruction entries. Fetch is proven exact for every PC at every distance and position
   up to 32,767 (v1 mis-fetched past ~24k tokens).

## Evaluation (v2 weights, `8306321d…`)

"Exact" means every emitted token of every frame equals the reference trace (PC, AX,
SP, BP, stack top, memory row), plus the halt. Paths under `docs/` and `analysis/` are in
the research repository. Runs were on a shared, contended machine, so times are upper
bounds.

| what | result | runner | source |
|---|---|---|---|
| 88-program C sample (2 per cluster of the 1,096 corpus) | **88 / 88** exact, 130,218 tokens, CPU and GPU | lean | `docs/REBUILD_05B_V2.md` §3 |
| same 88, this package's literal loop | **88 / 88** (`tests/test_slow.py`, GPU, 2026-11-24) | package | `docs/REBUILD_05B_V2.md` §3 |
| DIV/MOD programs v1 got wrong | **464 / 464**, CPU and GPU (incl. the 16-lane batch shape) | battery driver | `docs/REBUILD_05B_V2.md` §3 |
| fresh DIV/MOD battery (seed 20261125: 2,000 uniform + 600 log-uniform pairs × DIV, MOD) | **5,200 / 5,200**, CPU and GPU | battery driver | `docs/REBUILD_05B_V2.md` §3 |
| full 1,096-program corpus, no compaction, programs that fit the 32,768 window | **1,082 / 1,088** | lean | `docs/REBUILD_05B_V2.md` §3 |
| the 6 that fail above (deep recursion, see Limits) | **6 / 6** with compaction (1–3 compactions each) | lean + compaction | `analysis/release_prep/evidence_05b_v2/` |
| the 8 corpus programs longer than the window (42K–293K tokens) | **8 / 8** with compaction (5–46 compactions, context ≤ 8,985) | lean + compaction | `analysis/release_prep/evidence_05b_v2/` |
| **whole 1,096 corpus** | **1,096 / 1,096** token streams reproduced (1,082 plain + 14 with compaction) | lean | the three rows above |
| long runs without compaction | `loop_sum` n=37, 38 and `loop_mix` n=19, up to position 32,094: exact | lean (CPU), package loop (GPU) | `docs/REBUILD_05B_V2.md` §3 |
| corpus sample through this package's literal loop | 338 runs of 176 distinct programs, all exact (sample stopped early on instruction) | package | `docs/REBUILD_05B_V2.md` §3 |
| float summation order | CSR 0, COO 0, reversed COO 0 wrong positions of 6,089 (34-program DIV/MOD gate; v1: COO 37) | teacher-forced | `docs/REBUILD_05B_V2.md` §3 |
| adversarial summation orders (all positive products first / all negative first) | **REFUTED**: `mod_below` emits 0 instead of 254 at position 111 | proof queue `ca-cif-ordercex-divgate-{posfirst,negfirst}` | `docs/COVERAGE_CHECKLIST.md` |

Proofs on the v2 weights (REBUILD_05B_V2 §4: 150 jobs, 145 PROVEN, 0 refuted, 5
INCONCLUSIVE by design because they are batteries):
* Instruction fetch is exact for all 65,536 PCs at every distance and position ≤ 32,767.
* The decode argmax holds over the full vocabulary under any fp32 summation order.
* Per-byte unit lemmas cover ADD/SUB, AND/OR/XOR and the six compares, plus the register
  and memory-record units. These lemmas are conditional on a row-context hypothesis that
  is battery-checked.
* The memory CAM:
  * zero reads are exact at every position;
  * phase compensation is exact over all 32,768 positions;
  * live reads are guaranteed below age 11,956 tokens.
* The divide: the digit steps, the decoders and the layer-2 setup (incl. FMA).

MUL, SHL and SHR have no unit proof; they are battery-checked only
(`docs/PROOF_05B_STEP_OPCODES.md`, on v1). No package test and no corpus program uses
shifts or bitwise operators.

Results for **v1 only**, not re-run on v2:
* the full 1,096 corpus through the package's literal loop (1,096/1,096, 2026-11-24,
  `analysis/corpus1096_05b/`);
* every speculation number (`docs/SPECULATION_ALL_MODELS.md`);
* the plain-loop speed figures (`docs/CANONICAL_FASTPATHS.md`).

### This package's tests

Run on 2026-11-25 from a clean copy of this directory, in an isolated environment where
no research-repository module is importable (every imported file is audited). All runs
were proof-queue TEST jobs on a shared, contended machine.

| test | device | result | queue job |
|---|---|---|---|
| `tests/test_smoke.py` (stock shape, hash, forward guard, `IMM 42; HALT`, `return 6*7;`, refusal of an unsupported program) | CPU | **5 passed** (416 s) | `rp-05b-smoke-cpu` |
| `example.py` | CPU | exit 42, every frame equal to the reference (241 s) | `rp-05b-smoke-cpu` |
| `tools/build_weights.py` (v2) and `--version 1` | CPU | both hashes reproduced (`8306321d…`, `5bccf8bb…`); every rebuilt sparse array equal to the shipped file; peak RSS 3.96 GB | `rp-05b-build-determinism-r2` |
| `tests/test_slow.py -k battery` | CPU | **1 passed**: all 11 programs exact (2,137 s) | `rp-05b-battery-cpu` |
| `tests/test_slow.py` (battery + 88-program sample) | GPU | **2 passed** (7,422 s on a shared GPU): no failure; pytest's `-q` hid the skip count, and the same test on these weights on 2026-11-24 reported 88 passed, 0 skipped | `rp-05b-slow-gpu` |

On 2026-11-24 the same tests passed on these weights in the research tree: 7 passed on
GPU, and smoke + battery 6 passed on CPU.

## Limits

* **Slow.** One forward per token, 35 tokens per step.
  * Plain loop (v1 measurements, contended): 25 tok/s (0.7 steps/s) on GPU at batch 1,
    3 tok/s on one CPU thread.
  * Lean runner (v2, compaction runs, one contended CPU thread): about 25 tok/s.
* **Context.** A plain run stops at the config's 32,768 positions (prompt + 35 tokens per
  step). Longer programs need the research repository's context-compaction loop. That
  loop has the host re-select already-emitted frames verbatim: it creates no token and
  computes no value. It is not part of this package.
* **Old values.** A memory value read more than about 12,000 tokens after it was written
  can lose to the newest zero sink and read as 0. This hits 6 deep-recursion programs of
  the 1,096 corpus at tokens 15,596–16,086.
  * The age frontier is bracketed by proofs to [11,956, 12,070] tokens: hits are
    guaranteed below 11,956, and every store key older than 12,070 has softmax weight
    exactly 0 (`docs/PROOF_05B_MEMORY_READ_PATH.md`, `docs/KV_EVICTION_05B.md`).
  * Those programs need compaction.
* **Divide and float order.**
  * `DIV` and `MOD` are unsigned (`x / 0` and `x % 0` give 0). Comparisons are signed;
    `SHR` is arithmetic.
  * The divide is not invariant to summation order. Under a legal but adversarial fp32
    order (all positive products first, or all negative first), the layer-21 decode
    bank's partial sums leave the exact float grid and a MOD result is wrong.
  * The CSR, COO, reversed-COO and GPU orders tried all pass. A different BLAS or kernel
    could, in principle, fail.
  * More generally, this model is exact only at float32-ulp resolution: about ten
    one-ulp weight changes break it (`docs/A5_CANONICAL_05B_BASIN.md`, measured on v1).
    Do not quantise it, cast it to bf16/fp16, or fine-tune it.
* **Program form.**
  * `main()` takes no arguments; there is no data segment.
  * There is no I/O (no `printf`, `read`, `open`), and no `malloc` or other library
    calls. An opt-in I/O wrapper exists on a research branch (`feat/05b-io`), is not
    merged and is not part of this package.
  * `api.compile_c` refuses programs longer than 256 instructions.
* **Memory** is byte-addressed little-endian. The reference the model is checked against
  is `llmvm_qwen05b/byte_memory_oracle_divmod.py`.

## Not claimed

Self-hosting (running the C compiler on the model), self-emulation, Doom, any speed
record, robustness to training or to arbitrary float kernels, and any run past the
32,768-token window without the research compaction loop.

## Files

* `llmvm_qwen05b/` — the vendored builder, the C compiler, the stock config, and the
  small API (`api.py`, `sparse_io.py`).
  * The builder is exact research source; `tools/vendor.py` rewrites only imports, module
    names and the config lookup. Hashes are in `vendor_manifest.json`.
* `handwritten/` — the hand-written API files, identical to the copies in `llmvm_qwen05b/`.
* `tools/build_weights.py`, `build_manifest.json`, `build_manifest.v1.json` — build, hash,
  sparse export.
* `weights/` — the v2 sparse file; `weights/v1/` — the v1 sparse file.
* `example.py`, `tests/` — the runner and the tests.
* `SHA256SUMS` — the sha256 of every other file in this directory.

## License

MIT for this code and these weights. `llmvm_qwen05b/qwen2.5-0.5b.config.json` is the
configuration file of Qwen/Qwen2.5-0.5B (Apache-2.0). No Qwen weights are included.
