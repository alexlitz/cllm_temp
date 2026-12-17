# Checklist: ONNX runtime in C4 C, bundler, quine

*[draft — AI-written, pending review]*

Branch `feat/checklist-onnx-bundler-quine` (worktree `~/c4_wt/checklist-obq`, off `minflop-canonical`
35d78334). It re-establishes three items of `TESTING_CHECKLIST.md` on the current canonical models:

1. "Running through the onnx runtime in c4 c works and passes the 1000+ tests."
2. "The bundler bundles programs, the model weights and the program bytecode into a single file…
   A version of the bundler written in C4 C should also exist."
3. "The quine … written in c4 c, run via the model, include the runtime, the model weights and
   program bytecode."

The target is the 35-byte-token frame networks (`c4_min/minparam_frames`), fp32 first. No stored
weight and no package file was changed.

## 0. Status

| item | old models (pre-canonical) | frame fp64 | frame fp32 | Qwen2.5-0.5B |
|---|---|---|---|---|
| (1) C4-C ONNX runtime runs the model | fixed-point runtimes over a custom binary format, not ONNX-faithful (§1) | — (needs the soft binary64 path, §6) | **in progress**: native gcc build, every-40th sample running (§3) | — (§6) |
| (2) bundler, Python + C4 C | CHK4 container with a torch driver (§1) | — | — | — |
| (3) quine | CHK5 bytecode quine (prints its 54-byte bytecode; no runtime or weights inside) | — | — | — |

## 1. Audit (2026-12-17): what existed, against which model

| artefact | where | model | state today |
|---|---|---|---|
| C4-C ONNX runtimes | `vm/onnx_runtime_c4.c`, `old/onnx_runtime_c4.c`, `old/sparse_onnx_c4.c`, `c4_min/selfhost/onnx_runtime_c4subset.c`, `c4_min/onnx_runtime_nibble*.c` (the "self-emulation in 16 s" runtime) | old nibble / 8-bit VMs | Fixed-point or a custom ("ONNX"-magic) binary format. None parses a `.onnx` file, and none runs a canonical model. `vm/onnx_runtime_c4.c` and `bundler/*.c` still compile under gcc (this box needs `-static-libgcc`). `onnx_runtime_c4subset.c` fails gcc (implicit `malloc`); its own header says it "demonstrates the c4-grammar port, not the 64-bit precision". |
| bundlers | `bundler/*.c` (neural_bundler.c, onnx_bundler.c, c4_bundler_small.c, …), `tools/bundle_*.py`, `c4_min/bundle_small.py` (CHK4) | old models | CHK4's own doc: "ONNX runtime = interim torch/KV-cached driver". The C4-C bundler there only concatenates parts. `c4_min/test_bundle_small.py`: 1 of the first 2 tests fails today. |
| quine | `c4_min/quine_prtf.py` (CHK5), `old/neural_quine*.c`, `cllm/quine_cllm.c`, `tools/bundle_autoregressive_quine.py` | old models | CHK5's reference self-check still passes. It prints its own 54-byte bytecode, not C source. The neural run (492 s) and the 3.06 MB `.pt` bundle used the old nibble pure-forward model. |
| ONNX export of the canonical frame nets | `c4_min/minparam_frames/onnx_export.py` (dense graph, teacher-forced gate) | fp64 / fp32 frame nets | Queue `fonnx-*`: 228/228 per shard pass in onnxruntime; streams over 3,000 tokens skipped. The streaming KV export (`kv=True`, `StreamCaches`) is from `proof/close-open-2026-12` 3643c16b, cherry-picked here. |

The blog draft's "Bundling Programs" / "Making a Quine" / ONNX self-hosting text describes these old
artefacts. Its self-hosting section already says the three ONNX relationships were not re-established
on the current models.

## 2. Design decisions

**Canonical step graph.** One graph serves both onnxruntime and the C4-C runtime:
`onnx_export.export(net, path, kv=True)` from the proofs branch. It has a per-head streaming KV
interface:

- inputs `pp<i>` int64 `[P_i]`, `pk<i>` `[P_i, dk]`, `pv<i>` `[P_i, dv]`;
- outputs `ko<i>`, `vo<i>`: the chunk's own keys and values.

The host chooses which earlier rows stay cached and computes nothing. The proofs agent's
`StreamCaches` keeps the support rows minus the proven-exact evictions (bounded KV). The C4-C
runtime currently keeps every row, which is the dense evaluator's semantics.

My own first export (`onnx_step_export.py`) had a single `past_pos` and full `present_*` outputs.
It is superseded and kept only as the source of the sparse encoding. The file the runtime reads is
the canonical graph re-encoded by `onnx_c4/build.py:sparsify`. Every rank-2 float initializer with
density below 1/2 becomes a standard ONNX `sparse_initializer` (values + linear int64 indices). The
nodes are unchanged. fp32 Doom build `8b5d4fe1`: **≈ 0.28 MB** instead of a dense tens-of-MB file.
onnxruntime loads it and densifies at load.

**Soft-float.** C4 has no float type. All binary32 arithmetic is the shared library from
`feat/selfsim-l5b` (2e293389, cherry-picked): `c4_min/selfsim_l5b/softfloat.c` + `exp64.c`.

- add / sub / mul / div / int→float are correctly rounded.
- `exp32(x) = (float) exp64((double) x)`, with exp64 = fdlibm e_exp (= Java StrictMath).
- Sigmoid is `1 / (1 + exp32(-x))`.

`c4onnx.c` keeps only an ordering key (`f_key`) for Max / ReduceMax / ArgMax / GreaterOrEqual.

**What is claimed against onnxruntime.** onnxruntime's CPU Exp and Sigmoid are vectorised
approximations (Eigen / MLAS), not fdlibm. MatMul summation order also differs. So the claim is
**tokens equal**: every emitted token equals the reference VM stream and onnxruntime's greedy
tokens. Bit-equal logits / residuals to onnxruntime are **not** claimed.

## 3. The C4-C ONNX runtime (`c4_min/onnx_c4/c4onnx.c`)

- **Protobuf reader** for ModelProto → GraphProto → NodeProto / AttributeProto / TensorProto /
  SparseTensorProto. int64 is held in 32 bits, saturated when it does not fit; the fp64 build's
  dcap 2^33 becomes 2^31−1, which leaves `Min(dist, dcap)` unchanged.
- **Kernels** for the 23 operator types the graph uses, at rank ≤ 2 with numpy broadcasting:
  Add Sub Mul Div Max Min Mod Neg Exp Sigmoid Relu MatMul Transpose Gather Concat Unsqueeze Cast
  Where GreaterOrEqual ReduceMax ReduceSum ArgMax Identity.
- **MatMul with a sparse constant B** iterates over B's non-zeros in row-major order. Every dynamic
  MatMul skips zero left-operand entries. Both are exact: adding a 0·b term never changes an IEEE
  sum of finite values.
- **Driver**: builds the prompt itself from the bytecode (BOS, program entries, input section, SEED,
  seed frame; codec.py's layout), then decodes greedily, one graph run per token. Each run appends
  `ko/vo` to the per-head caches.
- **Builds**:
  - c4 program = `softfloat.c + exp64.c + c4onnx.c`, compiled by `src/compiler32.py` (20,624 code
    words).
  - Native = the same text, `gcc -m32 -O2 -fwrapv` (int = pointer = 32 bits, as in c4).
  - Reference VM = the package's Python c4 interpreter (`ref_trace_compiler_abi`) over
    `api.compile_c`.

### 3.1 Gates

(filled in below as results land)
