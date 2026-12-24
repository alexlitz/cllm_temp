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
| (1) C4-C ONNX runtime runs the model | fixed-point runtimes over a custom binary format, not ONNX-faithful (§1) | **1,096/1,096** (native gcc build; §8) | **1,096/1,096** (native gcc build); reference c4 VM: program 100000 (§3.1) | *(wave 8, §9)* **1,096/1,096** (native gcc build, `7621d7b1`); reference c4 VM: program 100000 176/176 (§9.3) |
| (2) bundler, Python + C4 C | CHK4 container with a torch driver (§1) | **110/110** (every 10th program; §8) | **110/110**; bundle on the reference VM: program 100000, local, with the `__heap_ptr` preset (§8) | *(wave 8, §9)* whole suite **1,096/1,096** (§9.3) |
| (3) quine | CHK5 bytecode quine (prints its 54-byte bytecode; no runtime or weights inside) | native, reference VM and frame network on GPU: output == source (§8) | same (§5) | *(wave 8, §9)* full size **not run**: does not fit the 0.5B's 1,024-row input section, and would take ~3.3·10^10 tokens (*derived*). The printer bytecode on the 0.5B, reduced data: exact (§9.3) |

*Status updated 2026-12-18 from the queue records; the original 12-17 text is below. §8 has the final table.*

*2026-12-19 (wave 8, §10):* **frame mixed** (llmvm-mixed under its dtype plan): (1) C4-C runtime **1,096/1,096** native (the runtime now mixes binary32 and binary64 tensors in one graph) and program 100000 on the reference c4 VM; (2) bundlers **1,096/1,096** (whole test_suite_1000); (3) quine: native, reference VM and frame network on GPU, output == source.

*2026-12-23 (wave 14, §11):* ONNX export in onnxruntime: **one** streaming-KV graph for all 1,096 programs on the
fp64, fp32 and mixed (plan) Doom-variant frame networks, and the top-1 MoE routing inside the graph on all three
MoE builds; 1,096/1,096 programs and 2,819,436 tokens on each of the six (`w14-onnx-single-*`, `w14-onnx-moe-*`).
*2026-12-23/24 (wave 14, §12):* **frame fp64** and **frame fp32** (2) bundlers over the whole corpus **1,096/1,096** each
(supersedes the 110/110 above); (1) the C4-C runtime on the reference c4 VM beyond program 100000 on a stated sample — fp64
5/5 (its first runs outside a bundle), fp32 4/4, mixed 4/4; **frame mixed** (2) a bundle itself on the reference VM: program
100000 PROVEN.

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

### 3.1 Gates (fp32 Doom frame network `8b5d4fe1`)

| gate | what runs | result | file |
|---|---|---|---|
| corpus 1096, every 40th program, **all rows kept** (= the graph's dense semantics) | native gcc build, greedy, one graph run per token | **28/28 programs, 31,738 emitted tokens == reference** (incl. HALT); longest 5,216 tokens in 209 s | `analysis/checklist_obq/c4onnx_fp32_every40.json` |
| same with row selection (support rows minus (D)) | native | spot checks 3/3; 5,216 tokens in 9.9 s | — |
| onnxruntime on the same graph, greedy, all rows kept | onnxruntime 1.23.2, optimisations off | program 100000: tokens == reference; 4/4 on my first (superseded) step graph incl. 5,216 tokens | — |
| full corpus 1096 with row selection | native, queue `obq-c4onnx-fp32-sel-c1096-{0..3}of4` | **1,090/1,090 PROVEN** (272 + 272 + 273 + 273; 1,899,840 tokens; the 6 streams over 100,000 tokens skipped here) + `obq-c4onnx-fp32-sel-c1096-long6` **6/6 PROVEN** (919,596 tokens) = **1,096/1,096**, 2,819,436 tokens | `analysis/checklist_obq/c1096_fp32_sel_*of4.json` |
| on the **reference c4 VM** | the runtime's compiler32 bytecode on the package's Python interpreter (`ref_trace_compiler_abi`), program 100000, whole stream | **PROVEN** `obq-c4onnx-refvm-fp32-100000`: 176/176 emitted tokens == reference, stdout == native gcc build, 10,265 s (smoke: 1e9 VM steps = parse + 14 graph runs in 601 s, 1.66M steps/s) | `analysis/checklist_obq/refvm_fp32_100000.json` |

Row selection is the host's only power over the cache. The per-head flag lane and (D) gap are
carried in the `.onnx` (`metadata_props["c4onnx.head_select"]`). Dropped rows have softmax1
weight exactly 0, by the fast evaluator's support argument and the proven (D) rule (evict.py,
proofs/check_unbounded.py). The CAM heads' (Z) rule is not applied here.

## 4. Bundlers (`c4_min/onnx_c4/bundler.py`, `c4bundler.c`)

**What a bundle is.** `bundle.c` is ONE C file:

- the runtime text (`softfloat.c + exp64.c + c4onnx.c`);
- `main()`, which passes a single string literal to the runtime: the payload = the `.onnx` + the
  target program's bytecode, compiled at bundle time.

It compiles with gcc `-m32` (a 356 KB static-libgcc executable) and with compiler32 (22,190 code
words + 297,108 data bytes). When run, it executes the bytecode by running the bundled model in the
bundled runtime. It reads no file, prints the exit code and returns it.

**The two bundlers.**

- **Python** (`bundler.py`): compiles the C source with compiler32. The words go through the listing
  loader: signed 24-bit imm, then `abi.tag_syscalls`, as in `run_corpus1096.compile_case`.
- **C4 C** (`c4bundler.c`): reads a container (runtime text, `.onnx`, and the listing printed by the
  c4 compiler `system_prompt.c`). It does the same load + tag in C and writes `bundle.c`. The host
  only concatenates the three files.

**Gate** (`bundle_gate.py`), per corpus program (C source from test_suite_1000):

1. `system_prompt.c` (gcc) listing == compiler32.
2. C4-C bundler output == Python bundler output, byte for byte.
3. Bundle executable's tokens == reference, and its exit status == reference exit mod 256.

| gate | result | file |
|---|---|---|
| programs 100000, 100500, 101000 | **3/3** (8,716-token loop_mul in 18 s) | — |
| C4-C bundler run **on the reference c4 VM** (program 100000) | output == Python bundler byte for byte (888,016 B), 41 s | `analysis/checklist_obq/bundle_refvm_100000.json` |
| every 10th corpus program (110), queue `obq-bundlers-fp32-every10` | **110/110 PROVEN** `obq-bundlers-fp32-every10` (770 s): C4-C bundler == Python bundler byte for byte, bundle tokens and exit == reference. fp64: `obq-bundlers-fp64-every10` 110/110 PROVEN | `analysis/checklist_obq/bundle_every10.json` |

Not done: the C4-C bundler does not compile C itself. It takes the listing that the c4 compiler
(also C4 C) prints, so the whole pipeline is C4-C programs, but they are two programs rather than one
with an embedded compiler.

## 5. The quine (`c4_min/onnx_c4/quine.py`, `qprint.c`)

**What it is.** `quine.c` is a C4-C program of 962,428 bytes (sha256 `7a506796…`). It contains:

- the ONNX runtime;
- the fp32 **neural-I/O unbounded** frame network `cdd71098` as a 292,590-byte step graph;
- the 322-instruction printer bytecode (`qprint.c`, compiler32, no libc).

Classic string-quine construction: the text T has two holes, filled with the C-literal escapes of T
and of the payload P.

**Two ways to run it.**

- `./quine n`: the C code prints T with the holes filled. This is the native fallback, an ordinary
  quine.
- `./quine`: the runtime runs the **network** on the printer bytecode. The input section is the
  359,670 data rows (nT, nP, T, P). The program's output is the bytes the network emits as
  `</think> BYTE <think>`.

**What "via the model" means in each gate**:

| gate | executor of the printer | output produced by | result |
|---|---|---|---|
| native (`./quine n`, gcc -m32) | none (C code) | C | **output == source** (962,428 B) |
| reference c4 VM (`quine n`, compiler32 bytecode) | none (C4 bytecode on the Python c4 VM) | C4 bytecode | **output == source** (962,428 B; 37 s; argv relocated above the data segment, §5.2) |
| C4-C runtime executing the ONNX graph (`./quine`'s path) | the C4-C runtime running the `.onnx` graph, natively | the network's emitted tokens, decoded by the runtime | reduced data section (T′, P′; same graph, same bytecode): **not recorded** (no result file or queue record exists for this gate). Full size not run (§5.1). |
| frame network on the GPU (`quine_gpu.py`) | `gpu_frames2.GpuFrameRunner2` evaluating the same weights (PyTorch, CUDA) | the network's emitted tokens | **PASS: output == quine.c byte for byte (sha256 `7a506796…`), 826,677,006 emitted tokens == reference (23,619,343 VM steps), HALT reached; 3,322 s on one RTX A5000 (shared), 248,853 tok/s; peak 2.05 GiB.** Stream hash `d5d3e182…`. `analysis/checklist_obq/quine_gpu_full.json` |

### 5.1 Cost of the full quine through the model

Measured on the GPU run: 23,619,343 VM steps = 826,677,006 emitted tokens for 962,428 output bytes
(≈ 859 tokens per byte), after a 362,283-token prompt. My earlier projection of 1.8e9 tokens came from
the first 2M steps, which are dominated by T; it was wrong by 2×.

The C4-C runtime keeps every support row and attends over all of them. On the memory heads that is
the 360K data rows on every token, so its per-token cost is O(360K) on those heads. At the measured
small-cache rate of ~500 tok/s the full run would take more than 19 days (*derived*, and optimistic).
The GPU frame evaluator, which uses content-addressed lookup, is the measured path.

## 6. Not done, and what the rest would take

**fp64 frame network.** The runtime's kernels are written over binary32 ints. For fp64:

- tensors would hold two words per element, and every kernel would call `f64_*` (already in the
  shared library, gated);
- the int64 → double Cast and the binary64 exp64 are there too.

The work is mechanical, about a day. The fp64 graph is smaller (D = 659, 22 layers vs 1,261 / 111).
*Update 2026-12-18:* done; the binary64 path ran the fp64 corpus 1,096/1,096 (§8).

**Qwen2.5-0.5B.** A sparse-initializer ONNX export exists on `feat/frames-selfhost-gpu`
(`docs/ONNX_05B.md`): 10.5 MB, 2,133 nodes, opset 18, 55/55 exact in onnxruntime on v5c. A C4-C
runtime for it needs:

1. **More ops.** Sqrt, ReduceMean, Reshape, Slice, Cos/Sin, Softmax, Trilu, Shape,
   ConstantOfShape, Squeeze, Gemm, all on rank 3–4 tensors.
2. **Cost.** About 0.94M non-zero weight MACs per token, plus GQA attention over the bounded v5 cache
   (24 layers × 14 heads × 64 dims per cached row). At soft-float's ~30 ns per op natively, that is
   seconds per token (*derived*). So the 1,096 corpus would take weeks on one core, and the reference
   c4 VM is out of reach.
3. **Exactness is order-dependent.** The 0.5B is exact only at fp32-ulp resolution, with a basin of
   about 10 one-ulp weight changes (`project_05b_float_fragility`). A runtime with its own summation
   order and exp must be re-gated token by token. onnxruntime's agreement does not carry over.
   Matching torch's order, or proving margins, would be part of the job.

*Update 2026-12-18 (wave 8, §9).* Built. A rank-2 export of the same function replaced the need for rank-3/4
kernels; only Sqrt, Cos and Sin were added. The cost estimate above was too high: the native runtime runs
70–110 tok/s, and the full corpus took 8 single-thread shards of ≤ 81 min. The token-by-token re-gate passed
1,096/1,096 (the summation order is the runtime's own; the claim stays "tokens equal").

**Bounded KV in the C runtime.** The runtime applies support selection and (D), not (Z) and not the
capped-content rule. Programs past 2^24 positions on fp32 were not run through it.

## 7. Proposed FEATURE_MATRIX rows

| | **llmvm-qwen2.5-0.5b** | **llmvm-fp64** (frames) | **llmvm-fp32** (frames) |
|---|---|---|---|
| ONNX runtime in C4 C (checklist 7) | *(wave 8)* **1,096/1,096** native (§9) | *(2026-12-18)* binary64 path, corpus 1,096/1,096 (§8) | `c4onnx.c` reads the real `.onnx` (sparse initializers), 23 ops, soft binary32 (selfsim-l5b lib). Tokens == reference: every-40th 28/28 (dense rows); full 1096 **1,096/1,096** (§3.1); reference c4 VM program 100000 176/176 (§3.1) |
| bundler, Python + C4 C (checklist 8) | *(wave 8)* **1,096/1,096** (§9) | *(2026-12-18)* 110/110 (§8) | one C file = runtime + `.onnx` + bytecode. C4-C bundler == Python bundler byte for byte (also on the reference VM). Bundles: tokens and exit == reference, **110/110** (every 10th program; fp64 110/110 too) |
| quine (checklist 9) | *(wave 8)* printer on the 0.5B, reduced data, exact; full size infeasible (§9.4) | *(2026-12-18)* native, reference VM and GPU frame network: output == source (§8) | `quine.c` (962 KB; runtime + weights + bytecode). Native and reference-VM output == source. Printed by the frame network itself on GPU: PASS, 826,677,006 tokens == reference, output == source, 3,322 s on one A5000. Through the C4-C runtime: reduced-data gate result not recorded; full size not run (§5) |

### 5.2 Reference-VM layout note

The package loader (`c4vm_minflop.api.compile_c`) puts argv at the fixed address 0x18000 and the
heap at 0x30000. Both lie inside any data segment larger than 32 KB / 128 KB. The quine's literal
segment is about 1 MB. The first reference-VM attempt (queue `obq-quine-refvm-native-mode`) printed
`quine` over the 31,776th byte. `refvm_run.compile_relocated_argv` places argv at 0x300000 instead;
the code and loader are otherwise identical.

The bundles' `main` mallocs, so a **bundle** run on the reference VM would collide with the heap at
0x30000. That was not run: only the bundler ran on the reference VM. The runtime-on-reference-VM job
feeds the model on stdin, so its data segment is small.

*Update 2026-12-18:* a bundle was later run on the reference VM with `layout="above_data"` (§8). It still
failed (KILLED_MEMORY), for a third overlap: the stdlib's own `__heap_ptr` starts at 0x20000, inside the
bundle's data segment. With that pointer preset it passes locally (CLOSEOUT_2026_12_18 §2.1).

## 8. Status update (2026-12-18)

*[draft — AI-written, pending review]*

| item | fp32 frame net | fp64 frame net |
|---|---|---|
| C4-C runtime, corpus 1096 | queue shards 0–3 **1,090/1,090 PROVEN** (1,899,840 tokens) + `obq-c4onnx-fp32-sel-c1096-long6` **6/6 PROVEN** (919,596 tokens) = **1,096/1,096** | binary64 path in `c4onnx.c` (fe_* layer, W words per element). **1,096/1,096**: `obq-c4onnx-fp64-sel-c1096-{0,1,3}of4` 274 × 3 PROVEN; shard 2 re-run as `close-c4onnx-fp64-sel-c1096-2of4-short` 273/273 PROVEN + `close-c4onnx-fp64-sel-c1096-100734` 1/1 PROVEN (292,916 emitted tokens, 2026-12-18 08:31). `obq-c4onnx-fp64-sel-c1096-2of4` itself is NO_RESULT_LINE (per-program timeout on 100734; record kept) |
| C4-C runtime after the soft-float update (minflop-canonical 3af65844) | every-40th 28/28 (31,738 tokens); 5,216-token stream PASS (13.3 s) | — |
| runtime on the reference c4 VM | `obq-c4onnx-refvm-fp32-100000` **PROVEN** (176/176, stdout == native) | not run |
| bundlers (110 programs) | **110/110 PROVEN** | **110/110 PROVEN** (`obq-bundlers-fp64-every10`) |
| bundle on the reference VM | `obq-bundle-refvm-fp32-100000` **KILLED_MEMORY** (record kept): the stdlib's `__heap_ptr` (0x20000) lies inside the bundle's data segment. With `__heap_ptr` preset to the above_data heap base: **local PASS**, 176/176 tokens, stdout == native (CLOSEOUT_2026_12_18 §2.1) | not run |
| quine, native + reference VM | PASS; queue rerun `obq-quine-refvm-native-mode-r2` **PROVEN** | PASS (766,844 B, sha256 `396b78e4…`) |
| quine printed by the network on GPU | **PASS**, 826,677,006 tokens, 3,322 s | **PASS**: 691,136,706 tokens == reference, output == quine.c, 2,714 s, 254,657 tok/s, net `94663906` |

**Loader option** (`c4vm_minflop`):

- `abi.layout_above_data(n_data)` puts argv just above the data segment, and the bump cell and heap
  at 0x1000000, above the stack top.
- It is reachable through `api.compile_c(argv_base=…)`, `abi.ref_trace_compiler_abi(heap=…)` and
  `api.reference_run_c(layout="above_data")`.
- The default is unchanged, and the machine (`vm_fullisa`) keeps its fixed heap.
- SHA256SUMS was updated for `abi.py` and `api.py`. `handwritten/api.py` is a separate copy and is
  unchanged.

## 9. llmvm-qwen2.5-0.5b: C4-C runtime, bundlers, quine (wave 8, 2026-12-18)

*[draft — AI-written, pending review]*

Branch `wave8-05b-onnx-bundler-quine` (off `minflop-canonical` f0b41094b). Weights: the recommended canonical
build v5i+mul+cmp `7621d7b1` (`~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz`). No stored weight changed. Records:
queue ids `w8-*`; result files `~/c4_runs/w8_05b_obq/gates/`.

### 9.1 The graph the C4-C runtime reads (`c4_min/onnx_c4/export_qwen05b.py`)

`c4onnx.c` handles rank ≤ 2 tensors. The stock 0.5B ONNX graph (`onnx_qwen05b.py`) is rank 3–4. So the
same weights are exported a second time as a **rank-2 step graph** that computes the same function. Its
interface is the frame networks' streaming one (`tokens`, `positions`, `next`, and per (layer, kv group)
`pp<i>`/`pk<i>`/`pv<i>` in, `ko<i>`/`vo<i>` out, i = 2L + g). The rewrites are exact, listed in the module
docstring:
* one MatMul per live attention head;
* heads and FFN units that cannot reach the residual are dropped;
* the cached K/V keep only their non-zero dims;
* rotate-half is a Gather plus a ±1 multiply;
* the zero q/k/v biases are omitted;
* the tied head is evaluated on the 858 distinct embedding rows (151,079 rows are bit-identical copies of
  one row), then ArgMax with first-index ties and a Gather of the vocabulary id.

The attention mask is causal by position. File: 10,642,269 bytes, 2,437 nodes, 265 sparse initializers
(859,790 non-zeros), opset 17, 20 operator types. The v5 policy's parameters are in `metadata_props`
(`c4onnx.qwen05b` = readout group, VBASE, anchor base, 32 anchors, W_TAIL 70).

The same file in onnxruntime (BoundedVM loop, v5 eviction, speculation with the reference as untrusted draft):
smoke 12/12 (8,867 tokens, ~300 tok/s); full corpus: §9.5.

### 9.2 Runtime changes (`c4onnx.c`)

* **New kernels.** `Sqrt`, `Cos` and `Sin`, binary32 only.
  * `f32_sqrt` is correctly rounded (an integer root of the scaled significand, with the remainder as the
    sticky bit). It matches hardware `sqrtf` on 3,000,000 random inputs.
  * `f32_trig` computes in binary64 with fdlibm 5.3's medium-range reduction and its `k_sin`/`k_cos`
    kernels, then rounds to binary32. It equals `(float)` numpy-float64 cos/sin on all 12,432,749
    distinct RoPE angles of positions < 400,000 (torch's fp32 cos/sin differs from that on 4.1% / 4.1%
    of them). |x| ≥ 2^19·π/2 stops the runtime, so positions past ~823,000 are not supported.
* **Graph inputs are registered by name.** Before this change, a kv group with no live head had inputs
  that no node read, so the KV interface ended early.
* **Row gather on a row-sorted sparse constant uses bisection.** It reads the same entries.
* **0.5B driver** (selected by the `c4onnx.qwen05b` metadata).
  * It builds the v5 prompt itself: BOS, 32 anchors, 8 tokens per instruction, then the seed. Token ids
    are VBASE + the frame networks' local ids.
  * After every frame END, and at the SI/SC early-key rows, it applies the v5 eviction policy of
    `unbounded_qwen05b.BoundedVM`, including the latest-writer map kept from the emitted store frames.
    The policy only selects rows.
  * Not in this driver: the I/O input section, code paging (more than 65,536 instructions) and rebasing.
* **Frame networks unchanged.** After the changes the frame runtime still passes: fp32 Doom `8b5d4fe1`
  every-100th 11/11 and fp64 Doom `cc937c27` 11/11, 17,196 tokens each
  (`gates/frames_regress_fp{32,64}_every100.json`).

### 9.3 Results

| item | what runs | result |
|---|---|---|
| C4-C runtime, native, sample | `gate05b.py`: the native gcc `-m32` build reads the `.onnx`, builds the prompt, decodes greedily one graph run per token, evicts itself | every 100th corpus program **11/11** + base:func, base:si_li 2/2; 17,196 + 387 tokens == reference; 70–110 tok/s; max cached rows 3,458–3,530 (= the Python BoundedVM's) |
| C4-C runtime, native, full corpus | queue `w8-c4onnx05b-native-c1096-{0..7}of8` | **1,096/1,096 PROVEN** (8 × 137 programs, 2,819,436 emitted tokens == reference incl. HALT, nothing skipped; 2,431–4,849 s per shard on 1 thread; max cached rows 3,711). `gates/c4onnx_native_c1096_{0..7}of8.json` |
| C4-C runtime as bytecode on the reference c4 VM | `refvm05b.py`: compiler32 bytecode of the runtime on the package's Python c4 VM, loader `above_data` (the 10.6 MB payload and the 16 MB stdin buffer need the heap above the stack) | measured prefix: 3·10^9 VM steps = parse + setup + 9 graph runs, 1,480 s (2.03 M steps/s); so about 2.6·10^8 steps (~128 s) per graph run. Program 100000 (corpus 0) needs 284 graph runs, about 10 h (*derived*). Full run: **REFUTED** `w8-c4onnx05b-refvm-c0` (record kept; 52,355 s): the run finished but emitted 176 × token 0, no HALT. Cause: the reference c4 VM divides a negative operand as unsigned 32-bit ((-7)/2 = 2147483644 vs C's -3), and `f32_sqrt` computed its exponent as (E − 28)/2 with E < 0, so every Sqrt was 0 on the VM, RMSNorm went inf/NaN and argmax was index 0. Fix 1c502e372: non-negative dividend (E + 224)/2 (same value natively). Short repro after the fix (`probe_refvm.py`, debug flag 512): all 2,437 node-output hashes of the first graph run and the next token equal the native build (325 s on the VM); `kernel_probe.c`: Sqrt/Cos/Sin/Exp bit-equal on both. Re-run **PROVEN** `w8-c4onnx05b-refvm-c0-r2` (TEST, finished 2026-12-19 19:32, 50,452 s on 1 thread): the runtime's compiler32 bytecode on the package reference c4 VM (loader `above_data`), 0.5B `7621d7b1`, program 100000: **176/176 emitted tokens == reference incl. HALT**, stdout == the native gcc build, exit 768 (654 + 114); 284 graph runs (~178 s each). `gates/refvm_c0_full_r2.json`. Also found: `exit()` does not stop a program on the reference VM (only the runtime's error paths use it). |
| bundlers, every 10th program | `bundle_gate.py --q05b-model`: listing == compiler32; C4-C bundler == Python bundler byte for byte; bundle (gcc `-m32`, 37.8 MB C file, 10.7 MB executable) tokens and exit == reference | **110/110 PROVEN** (`w8-bundlers05b-every10-{0,1}of2`, 55 + 55; 185,050 tokens) |
| bundlers, whole test_suite_1000 | queue `w8-bundlers05b-all-{0..5}of6` | **1,096/1,096 PROVEN** (`w8-bundlers05b-all-{0..5}of6`; every test_suite_1000 program: listing == compiler32 1,096/1,096, C4-C bundler == Python bundler byte for byte, bundle tokens (2,819,436 in total) and exit == reference; 4,084–6,930 s per shard) |
| C4-C bundler on the reference c4 VM | queue `w8-c4bundler05b-refvm-100000` | wave 8: **not done**: `w8-c4bundler05b-refvm-100000` KILLED_MEMORY at the 5 GB cap after 581 s. The Python reference VM keeps one dict entry per byte, and the 10.8 MB container + 10.8 MB payload copy exceed the per-process memory limit of this wave (the frame-network bundler run, 888 KB, fit). Not retried. *(wave 14, 2026-12-23: **done**, §9.6: `w14-c4bundler05b-refvm-100000` PROVEN, peak RSS 1,334.7 MB, after `c4bundler.c` stopped copying the payload and buffered its output)* |
| quine printer on the 0.5B, reduced data | `analysis/w8_05b_obq/quine05b_reduced.py`: `qprint.c` (the printer every `quine.c` carries, 322 instructions) on the neural-I/O build, plain AR loop (`BoundedVM.run`, CPU), data rows (nT, nP, T′ 32 B, P′ = first 24 B of the 0.5B quine payload) | **PROVEN** `w8-quine05b-printer-reduced-plain`: 547,996 emitted tokens (15,657 VM steps) == the I/O reference; the 164 printed bytes == T′ with both holes filled *(2026-12-19 consistency pass: was "158"; the record and `gates/quine05b_reduced_plain.json` both give 164)*; 4,553 s, 120 tok/s plain loop, max 2,360 cached rows. A reduced-size gate of the printer: not the full quine |

### 9.4 The full 0.5B quine: not run, infeasible at measured rates

A `quine.c` holding the 0.5B graph has exact sizes from `quine05b_size.py` (the file was not written):
* T: 88,763 B;
* P: 10,644,881 B;
* source: 37,909,582 B;
* the printer's data section: 10,733,652 rows.

**Two independent blockers:**
1. **Structural.** The 0.5B input section resolves at most N_MAX = 1,024 rows (IO_05B). The data would have
   to arrive as about 10,500 mid-run deliveries, read by a different, READ-request printer. That printer,
   and the I/O input section in the C4-C 0.5B driver, are not built.
2. **Rate.** On the frame quine, the same printer took 24.5 VM steps per output byte (23,619,343 steps for
   962,428 B). At that ratio the 0.5B quine is about 9.3·10^8 steps, or 3.3·10^10 tokens (*derived*). The
   measured plain-loop rates are:
   * 0.5B lean CPU loop on the printer: 105 tok/s (reduced-data run, 547,996 tokens exact at 120 tok/s);
   * C4-C native runtime: 70–110 tok/s.

   At those rates the run would take about 10 years (*derived*). GPU was not free, and the GPU plain loop
   was measured earlier at 31 tok/s (FEATURE_MATRIX). Stopped here.

### 9.5 ONNX of the I/O builds (onnxruntime), and the rank-2 graph on the corpus

See `ONNX_05B.md` §4.

### 9.6 Wave 14 (2026-12-23): the 0.5B driver's I/O input section and code paging; the C4-C bundler on the reference VM

*[draft — AI-written, pending review]*

Branch `wave14-05b-certifier`, off `minflop-canonical` `ce8a9c65c`. Weights unchanged
(`7621d7b1`, `~/c4_runs/v5_mul/v5i_mulcmp.sparse.npz`; the rank-2 graph
`~/c4_runs/w8_05b_obq/c4form/v5imulcmp/model.onnx`, 10,642,269 B). Records: queue ids `w14-c4onnx05b-*`,
`w14-c4onnx-regress-*`, `w14-c4bundler*`; result files `~/c4_runs/w14_cert/driver/gates/`. Jobs:
`analysis/w14_05b_driver/submit.py` (`python analysis/w14_05b_driver/summarize.py` prints the tables).
All records are TEST (pass on this runtime and machine), not proofs for every summation order.

**Driver changes (`c4_min/onnx_c4/c4onnx.c`).** The 0.5B v5 driver now does what `BoundedVM` does for an
I/O program: it places the prompt's input-section rows itself (their store keys in the latest-writer map,
the L0 g0 input-counter keep rule, tail by position), answers a READ request by feeding the next stdin
block of the payload at the input positions (append mode, as the v5i neural gates run it), and pages code
as `BoundedVM._ensure_page` does (page size from the payload block `Q5X1`; the prompt holds the first
page only; a page is fed at its natural slots before a row that fetches from it). The payload's optional
trailing block `Q5X1` carries the page size, the input-section tokens and the deliveries. Non-I/O payloads
take the same path as before (row id == position). **Not in the driver:** delivery-relative input, tool
mode, rebasing past 2^24 (the driver refuses them).

**What a gate compares** (`c4_min/onnx_c4/gate05b_io.py`, native gcc `-m32 -O2 -fwrapv` build, 1 thread):
the runtime's prompt equals `autonomous_qwen05b_io.build_prompt_io` token for token; every emitted token
equals the I/O reference VM's (`io05b_run.reference`, signed DIV/MOD); the bytes between `</think>` and
`<think>` equal the reference's stdout and, for C programs, gcc's; the number of READ requests answered
equals the reference's. Paging cases (`run_v5_gate.pagealias_program`, 65,605 instructions each, page
32): the prompt equals `FX5.build_prompt(code[:32])` and every emitted token equals the reference VM's.

| queue job | programs | result (verbatim record detail) |
|---|---|---|
| `w14-c4onnx05b-io-asm-argv` | asm 5 (data_print, flag_read, stdin_read, psh_prtf, request) + argv 1 (argv_echo, 23,101 tokens) | PROVEN, 1,424 s: "C4-C ONNX runtime 0.5B driver (native gcc -m32) on llmvm-qwen2.5-0.5b 7621d7b1: I/O sets asm argv names all, paging specs -: 6/6 programs: prompt == Python prompt builder, every emitted token == reference, stdout == reference == gcc, READ requests == reference (24331 tokens; requests 1, page loads 0)" |
| `w14-c4onnx05b-io-print-hello` | print: hello (16,836 tokens) | PROVEN, 590 s: "1/1 programs: prompt == Python prompt builder, every emitted token == reference, stdout == reference == gcc, READ requests == reference (16836 tokens; requests 0, page loads 0)" |
| `w14-c4onnx05b-io-print-print_strings` | print_strings (53,481) | PROVEN, 1,308 s: same form, "(53481 tokens; requests 0, page loads 0)" |
| `w14-c4onnx05b-io-print-print_chars` | print_chars (68,251) | PROVEN, 1,139 s: "(68251 tokens; …)" |
| `w14-c4onnx05b-io-print-print_loop_sum` | print_loop_sum (77,071) | PROVEN, 1,216 s: "(77071 tokens; …)" |
| `w14-c4onnx05b-io-print-print_ints` | print_ints (161,841) | PROVEN, 2,107 s: "(161841 tokens; …)" |
| `w14-c4onnx05b-io-print-print_widths` | print_widths (249,096) | PROVEN, 4,132 s: "(249096 tokens; …)" |
| `w14-c4onnx05b-io-stdin-echo` | stdin: echo (39,271) | PROVEN, 410 s: "(39271 tokens; requests 0, page loads 0)" |
| `w14-c4onnx05b-io-stdin-read_buffer` | read_buffer (36,191) | PROVEN, 517 s |
| `w14-c4onnx05b-io-stdin-upper` | upper (73,116) | PROVEN, 712 s |
| `w14-c4onnx05b-io-stdin-count_lines` | count_lines (68,671) | PROVEN, 1,257 s |
| `w14-c4onnx05b-io-stdin-sum_numbers` | sum_numbers (81,166) | PROVEN, 1,447 s |
| `w14-c4onnx05b-io-stdin-interactive` | interactive (88,341 tokens, 6,625 prompt rows, 2 mid-run READ requests) | PROVEN, 1,447 s: "1/1 programs: prompt == Python prompt builder, every emitted token == reference, stdout == reference == gcc, READ requests == reference (88341 tokens; requests 2, page loads 0)" |
| `w14-c4onnx05b-paging` | pagealias:2 (1,331 tokens, 4 page loads), pagealias:6 (4,131; 16), pagealias:3:128 (2,031; 2), pagealias:4:20000 (2,731; 2); page 32 | PROVEN, 174 s: "C4-C ONNX runtime 0.5B driver (native gcc -m32) on llmvm-qwen2.5-0.5b 7621d7b1: I/O sets - names all, paging specs pagealias:2 pagealias:6 pagealias:3:128 pagealias:4:20000 (page 32): 4/4 programs: prompt == Python prompt builder, every emitted token == reference, stdout == reference, READ requests == reference (10224 tokens; requests 0, page loads 24)" |

* I/O: **18/18 programs** (the same 18 the onnxruntime chain `w8-onnx05b-io-chain` ran on this build),
  1,037,663 emitted tokens == the I/O reference (the chain's count for this build), stdout == reference ==
  gcc, READ requests == reference (1 in `asm:request`, 2 in `interactive`); 28.9–103.9 tok/s on one
  thread; max cached rows 3,462–6,365.
* Paging: 4/4, 10,224 tokens, every token == the reference VM's; 24 page loads in total; last positions
  526,710–529,510 (pages are fed at their natural slots, no rebasing).
* **Regression of the non-I/O path** after the driver change: `w14-c4onnx05b-regress-every100` PROVEN
  (base:func, base:si_li 2/2, 387 tokens; a first submission that passed `--specs` together with `--every`),
  `w14-c4onnx05b-regress-every100-r2` PROVEN: "corpus1096 every 100 offset 0 shard 0/1 ids - specs -: 11/11
  programs every emitted token == reference (17196 tokens; 0 skipped > 1000000000)".
* **The frame-network path of `c4onnx.c` is unchanged in behaviour:** `w14-c4onnx-regress-fp32-every100`
  PROVEN ("fp32 doom 8b5d4fe1: corpus 1096 every 100 shard 0/1: 11/11 programs every emitted token ==
  reference (17196 tokens; 0 skipped > 100000)") and `w14-c4onnx-regress-fp64-every100` PROVEN ("fp64 doom
  cc937c27: … 11/11 …").
* **On the reference c4 VM** (`analysis/w14_05b_driver/refvm_probe512.py`): `c4onnx.c` as compiler32
  bytecode, debug flag 512 (prompt + one graph run + a hash of every node output + next token):
  `w14-c4onnx05b-refvm-probe512` PROVEN, 722 s: "c4onnx.c (wave 14) as compiler32 bytecode on the reference c4
  VM, 0.5B graph, debug flag 512 (prompt + one graph run): corpus1096:0: stdout == native True (2437 node
  hashes, 358.1 s); asm:request: stdout == native True (2437 node hashes, 354.4 s)". This re-establishes
  the §9.3 reference-VM result for the changed runtime (one graph run; the whole-program run of
  `w8-c4onnx05b-refvm-c0-r2` was not repeated, 50,452 s). Not done on the reference VM: the I/O path (it
  needs the `Q5X1` payload block and stdin deliveries) and any program beyond 100000.

**Bundler (`c4_min/onnx_c4/c4bundler.c`, sha256 `486340a6…`).** Two changes, same bytes: the payload is
written straight from the container into `main()`'s string literal (no second copy of the 10.6 MB
payload), and the output is collected and written 4,000 bytes at a time as the FORMAT of one `printf`
(a `%` doubled) instead of one `printf("%c")` per byte: about 10,000 calls instead of 37.8 million for a
0.5B bundle. On the Python reference VM every call is logged by the file runner, and the payload copy
doubled the memory cells: that was the wave-8 `KILLED_MEMORY` at 5 GB.

| queue job | what | result (verbatim record detail) |
|---|---|---|
| `w14-c4bundler05b-identity-{0,1,2,3}of4` | native gcc `-m32` `c4bundler.c` vs Python `bundler.py`, 0.5B graph (10,642,269 B), test_suite_1000 in 4 shards | all PROVEN (638–737 s each): "C4-C bundler c4bundler.c 486340a6 (native gcc -m32) output == Python bundler byte for byte, qwen05b v5imulcmp graph (10642269 bytes), test_suite_1000 shard 0/4: 274/274 programs identical (10361144273 bundle bytes compared; 0 skipped)" (shards 1–3: 274/274 each; 41,444,579,304 bundle bytes in total) |
| `w14-c4bundler-identity-fp32`, `-fp64`, `-mixed-plan` | same on the frame-network Doom graphs (295,639 / 217,596 / 266,165 B), whole test_suite_1000 | all PROVEN (103 / 77 / 93 s): "… fp32 doom graph (295639 bytes), test_suite_1000 shard 0/1: 1096/1096 programs identical (1013505368 bundle bytes compared; 0 skipped)" (fp64: 1,096/1,096, 783,347,560 bytes; mixed-plan: 1,096/1,096, 961,006,968 bytes) |
| `w14-c4bundler05b-refvm-100000` | `c4bundler.c` as compiler32 bytecode on the package reference c4 VM (loader `above_data`; VM and file runner unchanged), the whole 0.5B graph + program 100000 | PROVEN, 1,203 s: "C4-C bundler (c4bundler.c 486340a6) as compiler32 bytecode on the reference c4 VM (loader above_data, VM and file runner unchanged), llmvm-qwen2.5-0.5b graph v5imulcmp, program 100000, the whole 10642269-byte graph: output == Python bundler byte for byte: True (37813983 bytes; native gcc build identical: True); None VM steps, 1188.8 s, peak RSS 1334.7 MB, 10745732 memory cells, 9621 runner log entries" |

So the C4-C bundler runs on the reference VM within memory: peak RSS 1.33 GB (wave 8: killed at 5 GB).
The VM-step count is `None` in the record (the runner does not count steps); 1,188.8 s on one thread.
Still not done: the bundle itself (runtime + graph + program) on the reference VM, which is the runtime
run of §9.3 (about 14 h per program at the measured 178 s per graph run; `w8-c4onnx05b-refvm-c0-r2` did
it for program 100000 outside the bundle).

## 10. llmvm-mixed frame network: C4-C runtime, bundlers, quine (wave 8, 2026-12-19)

*[draft — AI-written, pending review]*

Branch `wave8-mixed-obq-moe` (off `minflop-canonical` b592f825b). Network: the mixed frame network evaluated under its
dtype plan (kind `mixed-plan`, `LLMVM_MIXED.md` §5.5): Doom variant `1b63ba67` for items 7–8, the neural-I/O
unbounded signed build `e9fdcdd8` for item 9 (the `08271248` build of `LLMVM_MIXED.md` §5.5 is the same build without
signed DIV/MOD; the quine tools build with `LLMVM_SIGNED_DIVMOD=1`, as for fp32 `cdd71098` and fp64 `94663906`). No
stored weight changed. Queue records `w8mx-*` (cwd: frozen worktree `/home/alexlitz/c4_wt/w8-mixed-obq-q`, commit
42d355210); result files `analysis/w8_mixed_obq/`.

### 10.1 Runtime change: both float widths in one graph (`c4onnx.c`)

The mixed plan graph holds FLOAT tensors (the 864 fp32-designated cells: 69 FLOAT initializers, 16 Casts to FLOAT)
and DOUBLE tensors (everything else: 482 initializers). Before this change the runtime picked one width for the whole
graph (binary64 if any tensor was DOUBLE) and stopped on a Cast to the other width. Now:
* `run_graph` sets the soft-float width per node from the node's first float input (`setfd`). The fe_* layer then
  calls `f32_*` (binary32) or `f64_*` (binary64); the constant 1 used by Sigmoid follows the width.
* Cast converts between the widths: `f64_to_f32` (round to nearest even) and `f32_to_f64` (exact), both already in
  the shared library. A Cast from int64 goes to the target width.
* After each graph run the graph width (binary64 if any tensor is DOUBLE; the KV cache's width) is restored for the
  driver.

Graphs with one width run the same operations as before.

| gate | result |
|---|---|
| regression, fp32 Doom `8b5d4fe1`, every 100th program | **11/11** (17,196 tokens, `w8mx-c4onnx-regress-fp32-every100`) |
| regression, fp64 Doom `cc937c27`, every 100th | **11/11** (17,196 tokens, `w8mx-c4onnx-regress-fp64-every100`) |
| regression, 0.5B `7621d7b1` rank-2 graph (gate05b), every 100th | **11/11** (17,196 tokens, `w8mx-c4onnx-regress-05b-every100`) |
| **binary32 negative control** (`mixed_control.py`) | **PASS** `w8mx-c4onnx-binary32-control`. Unmutated graph: 5/5 wide MUL/DIV/MOD programs == reference and == the Python plan evaluator. Graphs with the seeded PLAN defects of `mixed_plan_check` (weights unchanged): with the MUL wrap cells in fp32 the runtime emits a wrong token on 2/5 programs, with the halves-split cells in fp32 on 1/5, and on every program its tokens equal the Python float32 plan evaluator's. So the FLOAT nodes really run in binary32: a binary64 evaluation of them would have passed the mutants |

### 10.2 Item 7: C4-C ONNX runtime

| gate | result |
|---|---|
| native gcc `-m32`, row selection, corpus 1,096 (streams ≤ 100,000 tokens) | **1,090/1,090** (`w8mx-c4onnx-native-c1096-{0..3}of4`: 272 + 272 + 273 + 273; 1,899,840 tokens == reference incl. HALT; 723–1,305 s per shard) |
| the 6 streams > 100,000 tokens | 100747: **1/1** (180,776 tokens, 2,667 s, `w8mx-c4onnx-native-long-100747`); 100728, 100732, 100737, 100745: **4/4** (4 × 111,476 tokens, 1,051–1,101 s each, `w8mx-c4onnx-native-long-4x111k`); 100734: **1/1** (292,916 tokens, 7,005 s, `w8mx-c4onnx-native-long-100734`). **Total 1,096/1,096, 2,819,436 emitted tokens == reference**, nothing skipped |
| per-node hash debug flag (512), program 100000, first graph run | all **2,217** node-output hashes and the next token equal between the native build and the compiler32 bytecode on the reference c4 VM (42 s on the VM; `analysis/w8_mixed_obq/local/probe512.txt`, local run) |
| reference c4 VM, measured prefix | program 100000, prompt (82 rows) + 3 emitted tokens = 85 graph runs: tokens == reference, stdout == native, **2,197 s** (≈ 26 s per graph run incl. parsing; `local/refvm_prefix3.json`, local run) |
| reference c4 VM, whole stream of program 100000 (258 graph runs) | **PROVEN** `w8mx-c4onnx-refvm-100000`: 176/176 emitted tokens == reference incl. HALT, the VM's stdout == the native build's (exit 768), **7,306 s** on the VM (≈ 28 s per graph run) |

The binary64 path of the soft-float library had not run as bytecode on the reference VM in the runtime before (the
fp64 F row in the matrix is a bundle run, `hp-bundle-refvm-fp64-100000`). It has no division of a possibly negative
operand (checked; §9.3 explains the VM's unsigned `/`).

### 10.3 Item 8: bundlers

`bundle_gate.py --kind mixed-plan`, whole test_suite_1000 in 8 shards (index mod 8). For each program: the
system_prompt.c listing == compiler32; the C4-C bundler's output == the Python bundler's, byte for byte; the bundle
(one C file: runtime + `.onnx` + bytecode, gcc `-m32`) emits tokens == reference and exits with the reference status.
Shard 0 also runs the C4-C bundler as bytecode on the reference c4 VM for program 100000.

| gate | result |
|---|---|
| whole test_suite_1000, 8 shards (`w8mx-bundlers-all-{0..7}of8`, 137 each) | **1,096/1,096 PROVEN**: listing == compiler32 1,096/1,096; C4-C bundler == Python bundler byte for byte 1,096/1,096; bundle tokens == reference 1,096/1,096 (2,819,436 tokens in total) and exit == reference 1,096/1,096; 751–7,748 s per shard (the longest holds 100734) |
| C4-C bundler as bytecode on the reference c4 VM, program 100000 (in shard 0) | output == Python bundler byte for byte (866,454 B), 33 s on the VM |

Bundle size for program 100000: 866,454 B C file, 349,112 B executable. Not run: a bundle itself on the reference VM (fp32 / fp64 did one program each with the `above_data` loader, `hp-bundle-refvm-*`).

### 10.4 Item 9: quine

`quine.c` for mixed: **968,180 B**, sha256 `d9e8e1ab…`. T is 90,567 B; the payload P is 265,579 B (the `e9fdcdd8`
step graph, 262,967 B, plus the 322-instruction printer); 356,154 data rows.

| gate | result |
|---|---|
| native (`./quine n`, gcc `-m32`) | **output == source** (`w8mx-quine-native`) |
| reference c4 VM (`quine n`, compiler32 bytecode, `above_data`) | **output == source** (`w8mx-quine-refvm`, 19 s on the VM) |
| C4-C runtime executing the graph natively, reduced data section (not the full quine) | `w8mx-quine-cmodel-reduced-mini10` **PROVEN** (TEST, 2026-12-19 20:22): mini-10 (T′ 41 B, P′ 5 B), 534,696 emitted tokens == the I/O reference incl. HALT, reference stdout == T′ with both holes filled; 16,573 s, 32.3 tok/s (`analysis/w8_mixed_obq/quine_cmodel_reduced_mini10.json`). Earlier attempt, mini-40 (T′ 40-char template, P′ 20 B; reference 670,671 tokens): `w8mx-quine-cmodel-reduced` **TIMEOUT** at 14,400 s (record kept). Measured prefixes, every token == reference: 10,000 tokens 27 s, 40,000 in 167 s, 80,000 in 502 s (`local/quine_cmodel_reduced_rate{,2}.json`): the cost per token grows with the cache, because the runtime keeps every support row (no (Z) eviction, §6). A quadratic fit gives ~35,000 s for the whole mini-40 stream (*derived*). The mini-10 run above took 16,573 s (the derived estimate was ~22,000 s) |
| frame network on GPU under the plan (`quine_gpu.py --kind mixed-plan`, `GpuFrameRunner2`, cuda:0) | **PASS** `w8mx-quine-gpu-full`: **864,540,426 emitted tokens == reference** (24,701,155 VM steps), HALT reached, output == quine.c byte for byte (`d9e8e1ab…`); 1,696 s, 509,730 tok/s, peak 3.41 GiB, stream hash `ea35956a…` (`analysis/w8_mixed_obq/quine_gpu_full.json`) |

Not run: the full quine through the C4-C runtime. Its cost is that of the fp32 quine (§5.1: the runtime attends over
all ~356K data rows on every memory head), more than 19 days at the measured small-cache rates (*derived*).

## 11. One ONNX graph for the whole corpus; the top-1 MoE routing in the graph (wave 14, 2026-12-23)

*[draft — AI-written, pending review]*

Branch `wave14-onnx-single-moe` (off `minflop-canonical` `ce8a9c65c`), not merged when this was written. It closes
item 3 of `TODO_2026_12_21.md`: (a) the single-graph ONNX result, (b) ONNX with the top-1 MoE routing. Tool:
`c4_min/minparam_frames/onnx_export.py` (commit `a8da5ecae`). No stored weight and no package file changed.
Records: queue ids `w14-onnx-*` (27). Result files `analysis/w14_onnx/gates/` (one per job; per program the
verdict, the first wrong token, the token count, seconds and the peak kept rows). Union and corpus check:
`analysis/w14_onnx/coverage.py`, which writes `coverage.json`. Graph check: `analysis/w14_onnx/verify_graphs.py`
(the graph files against the gate files; the graphs' opset, domains and routing nodes). Submission:
`analysis/w14_onnx/submit.py`.

Before this round the ONNX result of each frame network was the sum of two graphs: 896 programs through the dense
graph and the 200 longer streams through the streaming-KV graph (`PROOF_CLOSE_2026_12.md` §3; mixed under the
plan: `LLMVM_MIXED.md` §5.5). The MoE builds had no ONNX run with their routing (`FRAMES_E1M1_MOE.md` §5).
Now each of the six builds below has **one** graph, the streaming-KV graph of §2, and all 1,096 programs go
through it.

### 11.1 What was exported

**(a) Single graph.** `onnx_export.export(net, path, kv=True)` on the three Doom-variant frame networks, run as
`--stream --chunk 512 --min-tokens 0 --max-tokens 100000000 --every 1 --shard i/4`. With `--stream` the tool runs
every program through the streaming graph, so the dense graph is not built and no program is filtered by length.
For a non-MoE build the graph is the one §2 describes; that it is unchanged by the commit is shown below.

**(b) Top-1 MoE routing in the graph** (`--variant doom-moe`). Each MoE layer (a compiled layer that carries
`route`) is written with its routing as standard operators on the residual `x`:
router `MatMul(x, Wrᵀ)` + `Add(br)`, then `ArgMax` (axis 1), the expert id of each row; a step-row test, `Gather`
of the IS_STEP lane of `x`, `Equal` to 0 and `Where`: rows that are not step rows get the index `len(experts)`, whose
mask row is all-true, because `core.Runner` evaluates every unit on them; `Gather` (axis 0) of the unit-mask
matrix `[routes, H]` by that index; `Where(mask, h, 0)` on the FFN activations before `Wout`. Under the dtype plan
the router reads the DOUBLE residual and the mask is applied once per pack (fp64 cells, fp32 cells).
`--no-moe-routing` exports every cell ungated, which is the non-MoE network. `--route-mutant` is the negative
control of §11.4.

Also in the same commit: a job resumes from `<out>.partial.json` when the graph sha256 and the run arguments are
equal (none of the 24 gate jobs needed it: `resumed_rows` is 0 in every file); the result file and the result line
carry the opset, the IR version, the number of MoE layers in the graph, the number of KV heads, the graph's sha256
and size, and the shard.

Non-MoE exports are byte-identical to those before the commit, as far as files on disk show: two streaming exports
of `1b63ba67` from 2026-12-18 (`/tmp/frame_net_mixed-plan_doom_{3089437,3090543}.onnx`) hash to
`f7c3a7a3e8f5aa31…`, the graph of the `w14-onnx-single-mixedplan-*` gates. No streaming file of fp64 or fp32 from
before the commit was left on disk; for those the comparison is the committer's (sha256, three kinds, dense and
streaming; commit `a8da5ecae`).

### 11.2 The six graphs

Read from the files the jobs wrote (onnx 1.20.0), 2026-12-23. `verify_graphs.py` on all 27 graph files (24 gate,
3 control): sha256 and size equal to the gate files, node and initializer counts equal, opset 17 and IR version 8,
every node in the default domain with a schema at opset 17, router `ArgMax` nodes 16 / 105 / 16 on the MoE graphs;
`VERIFY_RESULT: OK`.

| kind | variant | build | nodes | initializers | bytes | sha256, first 16 | MoE layers | initializers by element type | Cast targets |
|---|---|---|---|---|---|---|---|---|---|
| fp64 | doom | `cc937c27` | 2,048 | 743 | 19,595,304 | `368f92692450de83` | — | DOUBLE 499, INT64 244 | DOUBLE 57 |
| fp32 | doom | `8b5d4fe1` | 2,793 | 1,190 | 28,133,054 | `7537734ef3b2d70c` | — | FLOAT 822, INT64 368 | FLOAT 57 |
| mixed-plan | doom | `1b63ba67` | 2,217 | 821 | 33,880,060 | `f7c3a7a3e8f5aa31` | — | DOUBLE 482, FLOAT 69, INT64 270 | DOUBLE 73, FLOAT 16 |
| fp64 | doom-moe | `68fc2cb9` | 2,176 | 839 | 20,200,133 | `8e9e0cc43faca59c` | 16 | DOUBLE 547, INT64 276, BOOL 16 | DOUBLE 57 |
| fp32 | doom-moe | `3adb06f6` | 3,633 | 1,820 | 31,909,803 | `4d1c30ef32e3660c` | 105 | FLOAT 1,137, INT64 578, BOOL 105 | FLOAT 57 |
| mixed-plan | doom-moe | `d9005919` | 2,365 | 937 | 34,863,289 | `4c5113d93fe1efe0` | 16 | DOUBLE 529, FLOAT 80, INT64 302, BOOL 26 | DOUBLE 73, FLOAT 16 |

- Opset 17 (one opset import, the default domain) and IR version 8. Every node is in the default ONNX domain and
  has a schema at opset 17: standard operators only.
- 23 operator types: Add, ArgMax, Cast, Concat, Div, Exp, Gather, GreaterOrEqual, Identity, MatMul, Max, Min, Mod,
  Mul, Neg, ReduceMax, ReduceSum, Relu, Sigmoid, Sub, Transpose, Unsqueeze, Where. The MoE graphs add `Equal`
  (24). The 23 are the ones `c4onnx.c` has kernels for (§3); `Equal` is not among them (§11.5).
- Interface, the same for all six. Inputs `tokens` int64 `[N]`, `positions` int64 `[N]`, and per head `i` (56 heads)
  `pp{i}` int64 `[P_i]`, `pk{i}` `[P_i, dk]`, `pv{i}` `[P_i, dv]`. Outputs `logits_out` `[N, 268]` (FLOAT on fp32,
  DOUBLE otherwise), `next` int64 `[N]`, and per head `ko{i}`, `vo{i}`.
- The MoE graphs hold as many router `ArgMax` nodes and `Equal` nodes as the build has MoE layers (16, 105, 16),
  and one BOOL mask per gated pack (16, 105, 26).
- What runs in which width: the fp32 build has 6,992,643 FLOAT values; the plan graph has 3,061,439 DOUBLE and
  2,314,687 FLOAT values, with 16 Casts to FLOAT and 73 back to DOUBLE.
- The export is deterministic. The local smoke exports of 2026-12-23 14:08, made in other processes, have the same
  sha256 as the gated graphs, and so have the two files from 2026-12-18.

### 11.3 Gates (queue, 2026-12-23; all TEST)

Command per job: `python3 -m c4_min.minparam_frames.onnx_export --kind K --variant V --every 1 --shard i/4
--max-tokens 100000000 --stream --chunk 512 --model /dev/shm/w14onnx/q_<id>.onnx --out analysis/w14_onnx/gates/<id>.json`.

| gates | records | queue verdict | programs | emitted tokens | queue wall, per shard |
|---|---|---|---|---|---|
| (a) one graph, fp64 `cc937c27` | `w14-onnx-single-fp64-c1096-{0..3}of4` | PROVEN × 4 | 4 × 274 = **1,096/1,096** | 622,539 + 672,134 + 827,779 + 696,984 = **2,819,436** | 648–1,204 s |
| (a) one graph, fp32 `8b5d4fe1` | `w14-onnx-single-fp32-c1096-{0..3}of4` | PROVEN × 4 | **1,096/1,096** | 2,819,436 (the same four shard counts) | 706–883 s |
| (a) one graph, mixed-plan `1b63ba67` | `w14-onnx-single-mixedplan-c1096-{0..3}of4` | PROVEN × 4 | **1,096/1,096** | 2,819,436 | 1,000–1,260 s |
| (b) MoE, fp64 `68fc2cb9` | `w14-onnx-moe-fp64-c1096-{0..3}of4` | PROVEN × 4 | **1,096/1,096** | 2,819,436 | 683–1,144 s |
| (b) MoE, fp32 `3adb06f6` | `w14-onnx-moe-fp32-c1096-{0..3}of4` | PROVEN × 4 | **1,096/1,096** | 2,819,436 | 354–498 s |
| (b) MoE, mixed-plan `d9005919` | `w14-onnx-moe-mixedplan-c1096-{0..3}of4` | PROVEN × 4 | **1,096/1,096** | 2,819,436 | 1,674–2,222 s |

Result lines, verbatim (shard 0/4 of each gate; the other shards differ only in `shard k/4` and the token count):

```
PROOF_RESULT: PROVEN ONNX doom fp64 cc937c27: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; opset 17, 19595304 bytes, graph sha256 368f92692450de83)
PROOF_RESULT: PROVEN ONNX doom fp32 8b5d4fe1: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; opset 17, 28133054 bytes, graph sha256 7537734ef3b2d70c)
PROOF_RESULT: PROVEN ONNX doom mixed-plan 1b63ba67: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; opset 17, 33880060 bytes, graph sha256 f7c3a7a3e8f5aa31)
PROOF_RESULT: PROVEN ONNX doom-moe fp64 68fc2cb9: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; top-1 MoE routing in the graph, 16 MoE layers; opset 17, 20200133 bytes, graph sha256 8e9e0cc43faca59c)
PROOF_RESULT: PROVEN ONNX doom-moe fp32 3adb06f6: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; top-1 MoE routing in the graph, 105 MoE layers; opset 17, 31909803 bytes, graph sha256 4d1c30ef32e3660c)
PROOF_RESULT: PROVEN ONNX doom-moe mixed-plan d9005919: corpus 1096 every 1th shard 0/4: 274/274 programs every emitted token == reference in onnxruntime (622539 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; top-1 MoE routing in the graph, 16 MoE layers; opset 17, 34863289 bytes, graph sha256 4c5113d93fe1efe0)
```

The (b) graphs are the single graph too: the commands differ from (a) only in `--variant`, and their result files
show `stream: true`, `min_tokens: 0`, nothing skipped, and streams of 71 tokens.

What the gates compare, and the conditions:

- **Runtime.** onnxruntime 1.23.2, `CPUExecutionProvider`, graph optimisations `ORT_DISABLE_ALL`, 2 intra-op
  threads and 1 inter-op thread, this machine.
- **Comparison.** For each corpus program the reference token stream (`run.reference_tokens`) is fed teacher-forced.
  The graph's `next` (argmax over the 268 output ids) at every emitted position must equal the next reference
  token. Tokens are compared, not logits. Each emitted prefix equals the reference's own, so greedy decoding would
  produce the same stream.
- **Host.** `StreamCaches` of §2, chunks of 512 rows. The host only selects which earlier rows stay cached: the
  support rows, by the flag lane of the graph's own key, minus the proven-exact (D) and (Z) evictions. Every key and
  value fed back is a graph output. The kept cache is at most 1,270 rows (on the 10,361-token programs), 893 rows on
  the longest stream (292,916 tokens) and 41 on a 71-token one.
- **Coverage.** Streams of 71 to 292,916 emitted tokens, no length cap, nothing skipped. The four shards split the
  corpus by index and do not overlap. `coverage.py` finds for each gate: 1,096 programs, none missing and none
  extra against the corpus (1,096 entries, all runnable, all halting, 2,819,436 reference tokens), one graph, four
  PROVEN records.
- **Builds.** The Doom variants and their MoE variants: opt-in, not approved by the owner (`FEATURE_MATRIX.md`,
  "Builds").
- **Scope.** A corpus run (TEST), not a proof. Exact on this runtime and CPU; not shown for every summation order.
- The queue wall times come from a machine shared with other jobs. They are not a speed measurement.

### 11.4 Negative control: the route mutant

`--route-mutant` changes one thing in the gated graph: on step rows the router's choice is rotated by one expert,
`e ← (e + 1) mod len(experts)`. The corpus gate must then fail.

| record | build | queue verdict, 2026-12-23 | programs (every 100th) | first wrong emitted token |
|---|---|---|---|---|
| `w14-onnx-ctl-routemutant-fp64-c1096-every100` | fp64 `68fc2cb9` | **REFUTED**, as intended; 15.2 s; 23:06:17 | 0/11 pass, 11 `token_mismatch`, 17,196 tokens | 6, 6, 6, 11, 6, 11, 11, 11, 6, 11, 13 |
| `w14-onnx-ctl-routemutant-fp32-c1096-every100` | fp32 `3adb06f6` | **REFUTED**, as intended; 10.2 s; 23:06:02 | 0/11, 17,196 tokens | the same eleven positions |
| `w14-onnx-ctl-routemutant-mixedplan-c1096-every100` | mixed-plan `d9005919` | **REFUTED**, as intended; 15.4 s; 23:06:32 | 0/11, 17,196 tokens | the same eleven positions |

```
PROOF_RESULT: REFUTED ONNX doom-moe mixed-plan d9005919: corpus 1096 every 100th shard 0/1: 0/11 programs every emitted token == reference in onnxruntime (17196 tokens; 0 longer than 100000000 skipped; streaming KV export, chunk 512, host keeps support rows minus proven-exact evictions; top-1 MoE routing in the graph, 16 MoE layers; ROUTE MUTANT (negative control); opset 17, 34865113 bytes, graph sha256 47a73fda2fd131e8)
```

So the corpus gate fails when the routing is wrong, on every program tried: the routing nodes are live in the graph,
and the (b) gates pass because of them. The wrong positions are the same on the three builds; the router's top-1 is
`family(op)` on all of them (`fmoe-fp64-check`, `fmoe-fp32-check-r2`, `w8mx-moe-check-*`). The three mutant graphs
hash `97f6fe847209b2ee`, `b047f1ccb71750fe`, `47a73fda2fd131e8`, the same as the local controls run before the
gates were submitted (`analysis/w14_onnx/local/mut_*.json`: every 300th program, 0/4 on each build).

Other local runs, in `analysis/w14_onnx/local/`, without queue records: the streaming MoE graphs on every 300th
program, 4/4 on each build (6,864 tokens), on the graphs the gates later ran (same sha256); the dense MoE graphs
(`kv_heads` 0; 1,659 / 3,116 / 1,848 nodes; 20,166,364 / 31,876,033 / 34,829,521 bytes) on every 40th program,
24/24 on each build at ≤ 6,000 tokens (9,964 tokens), 4 long programs skipped.

The single graph of (a) got no new control. Its host-side control is the one of `PROOF_CLOSE_2026_12.md` §3 (a host
that keeps no cached rows gives a token mismatch; fp64 and fp32; local, 2026-12-17).

### 11.5 Not done

- **The all-fp64 graph of llmvm-mixed** (kind `mixed`, no plan) as one streaming graph. It has only the dense
  result, 896/896 (`fmixed-onnx-c1096-*of4-r2`); the plan graph is the one in the matrix.
- **The MoE graphs in the C4-C runtime.** Not run: `c4onnx.c` has no `Equal` kernel.
- The MoE graphs on the dense path beyond the 24-program local runs; the base (non-Doom) variants, which have no
  ONNX run at all; other runtimes, providers and machines.

## 12. Open cells on the CPU queue (wave 14, 2026-12-23)

*[draft — AI-written, pending review]*

Branch `wave14-open-cells-cpu` (off `minflop-canonical` `ce8a9c65c`). No stored weight and no package file changed. The
jobs ran in a frozen worktree of `ce8a9c65c` (`~/c4_wt/w14-open-cells-q`) as TEST jobs on the proof queue: ids `w14oc-*`,
author `wave14-open-cells-cpu`, 1 thread and a 4 GB cap each, CPU only. Networks as in §8 and §10: fp64 Doom variant
`cc937c27`, fp32 Doom variant `8b5d4fe1`, mixed-plan Doom variant `1b63ba67` (FLOAT + DOUBLE tensors). Scripts:
`analysis/w14_open_cells/submit.py` (the job definitions) and `collect.py` (reads the records; `--copy` writes the results
files). Results in `analysis/w14_open_cells/`: the gate outputs `bundle_{fp64,fp32}_all_{0..7}of8.json`,
`refvm_{fp64,fp32,mixed}_*.json`, `bundle_refvm_mixed_100000.json`; `queue_records.json` (the done records verbatim);
`results/` with one file per item below (`a_bundlers_whole_corpus.json`, `b_bundle_refvm_mixed.json`,
`c_runtime_refvm_sample.json`: every shard and program with its verdict line verbatim, plus totals).

**Wall times.** The coordinator froze the proof queue from 23:25 to 23:46:30 that night (SIGSTOP / SIGCONT, a quiet machine
for other measurements). The wall times of the jobs running across that window include the 21.5-minute pause.

### 12.1 Bundler gates over the whole corpus (fp64 F, fp32 F)

`c4_min.onnx_c4.bundle_gate --every 1 --shard i/8`: every `test_suite_1000` program, 8 disjoint shards of 137 programs
each (index mod 8). Per program: (1) the `system_prompt.c` listing (gcc `-m32`) == compiler32's words and data; (2) the C4-C
bundler's output == the Python bundler's, byte for byte; (3) the bundle (one C file: runtime + `.onnx` + bytecode, gcc
`-m32`) emits tokens == the reference stream and exits with the reference exit mod 256. The shard's verdict line counts
(2) and (3) as "pass"; (1) is recorded per program. This extends the every-10th gates of §4 and §8 (110 programs, among
the 1,096) to the whole corpus, as the 0.5B (§9.3) and mixed F (§10.3) already had.

| network | shards PROVEN | programs | listing == compiler32 | C4-C bundler == Python bundler | tokens == reference | exit == reference | emitted tokens | result |
|---|---|---|---|---|---|---|---|---|
| fp64 `cc937c27` (`.onnx` 217,596 B) | 8/8 | 1,096 | 1,096 | 1,096 | 1,096 | 1,096 | 2,819,436 | **1,096/1,096** |
| fp32 `8b5d4fe1` (`.onnx` 295,639 B) | 8/8 | 1,096 | 1,096 | 1,096 | 1,096 | 1,096 | 2,819,436 | **1,096/1,096** |

Verdict line of every shard record (`w14oc-bundlers-{fp64,fp32}-all-{0..7}of8`), verbatim:
`PROOF_RESULT: PROVEN bundlers fp64 doom: 137/137 bundled programs: C4-C bundler output == Python bundler byte for byte, bundle tokens == reference, exit == reference`
and the same with `fp32` for the fp32 shards.

| shard | fp64 wall (s), finished | fp32 wall (s), finished |
|---|---|---|
| 0of8 | 1,702.4, 14:36:45 | 1,630.5, 14:35:33 |
| 1of8 | 2,636.3, 20:33:59 | 2,488.6, 14:49:51 |
| 2of8 | 806.2, 20:07:40 | 1,085.7, 14:26:28 |
| 3of8 | 3,285.1, 20:49:14 | 2,846.8, 14:55:49 |
| 4of8 | 1,485.1, 20:20:46 | 1,579.1, 14:34:42 |
| 5of8 | 601.7, 20:11:04 | 859.4, 14:22:42 |
| 6of8 | 8,258.4, 23:51:30 | 5,050.2, 22:52:00 |
| 7of8 | 1,005.3, 20:20:25 | 1,229.9, 14:28:52 |

Shard 6 holds program 100734 (`rec_fib_9: fib(12)`, 292,916 emitted tokens): fp32 4,350.8 s for that program alone,
fp64 7,791.9 s (the 21.5-minute freeze of the queue included). Its timeout was 18,000 s for that reason (the other shards 7,200 s). Bundle sizes for
program 100000: fp64 704,356 B of C, 299,960 B executable; fp32 914,354 B, 377,784 B.

### 12.2 A bundle on the reference c4 VM (mixed F)

`refvm_run.py --bundle --select --kind mixed-plan --pid 100000` (`w14oc-bundle-refvm-mixed-100000`): `bundler.py`'s bundle
(ONE C file: C4-C ONNX runtime + the `1b63ba67` step graph + program 100000's bytecode; payload in a string literal, no
stdin) compiled by compiler32 (`api.compile_c`) and run as bytecode on the package reference c4 VM with the opt-in
`above_data` loader layout (the stdlib `__heap_ptr` set by the loader; no wrapper, no preset). Pass = every emitted token
== the reference stream incl. HALT and the VM's stdout == the native gcc `-m32` build's. This is the run §10.3 listed as
not done; fp32 F and fp64 F have their one-program bundle runs (`hp-bundle-refvm-*-100000`, §8).

| job | verdict | wall | line (verbatim) |
|---|---|---|---|
| `w14oc-bundle-refvm-mixed-100000` | **PROVEN** (TEST) | 8,774.8 s (8,767.1 s on the VM; includes the 21.5-minute freeze), finished 2026-12-24 00:41:41 | `PROOF_RESULT: PROVEN C4-C ONNX runtime BUNDLE on the reference c4 VM: mixed-plan doom program 100000: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 8767.1 s` |

Result file `bundle_refvm_mixed_100000.json`: fingerprint `1b63ba6770c464a7`, step graph 266,165 B, 176/176 emitted tokens == reference incl. HALT (`END prompt=82 emitted=176 halted=1`), exit 768 (654 + 114), the VM's stdout == the native gcc `-m32` build's.

### 12.3 The C4-C runtime on the reference c4 VM: fp64 F / fp32 F / mixed F, a stated sample

`refvm_run.py --kind K --pid P --select` (`w14oc-c4onnx-refvm-K-P`): `softfloat.c + exp64.c + c4onnx.c` compiled by
compiler32 (`api.compile_c`, default loader) and run as bytecode on the package reference c4 VM, stdin = the network's step
graph + the program's bytecode, row selection. Pass = every emitted token == the reference stream incl. HALT and the VM's
stdout == the native gcc build's. The sample is one program per ALU class plus one edge program: 100000 `add_0: 654 + 114`,
100100 `mul_0: 21 * 59`, 100150 `div_0: 1162 / 37`, 100200 `mod_0: 390 % 19` (176 emitted tokens each) and 101026
`edge_if_zero` (141 tokens). The runtime's native build passed the whole corpus 1,096/1,096 on each network (matrix §1 row 7).

| network | programs (this wave) | result | before this wave |
|---|---|---|---|
| fp64 F | 100000, 100100, 100150, 100200, 101026 | **5/5 PROVEN**; 3,714.9 / 3,614.6 / 3,585.5 / 3,534.4 / 3,141.2 s per job (3,707.9 / 3,608.6 / 3,580.7 / 3,526.7 / 3,133.5 s on the VM) | fp64 F had only the bundle run of 100000 (`hp-bundle-refvm-fp64-100000`); this wave is the runtime's own bytecode |
| fp32 F | 100100, 100150, 100200, 101026 | **4/4 PROVEN**; 11,211.3 / 9,989.9 / 9,988.5 / 8,656.2 s per job (11,203.0 / 9,983.7 / 9,980.0 / 8,647.4 s on the VM; 100100 includes the 21.5-minute freeze) | `obq-c4onnx-refvm-fp32-100000` (10,265 s) |
| mixed F | 100100, 100150, 100200, 101026 | **4/4 PROVEN**; 8,452.0 / 8,426.7 / 8,807.2 / 7,813.0 s per job (8,443.4 / 8,418.4 / 8,797.4 / 7,805.1 s on the VM) | `w8mx-c4onnx-refvm-100000` (7,306 s) |

| network | program | emitted tokens | verdict (TEST) | queue wall, finished | line, verbatim |
|---|---|---|---|---|---|
| fp64 F | 100000 `add_0: 654 + 114` | 176 | PROVEN | 3,714.9 s, 12-23 21:35 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp64 doom program 100000: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 3707.9 s` |
| fp64 F | 100100 `mul_0: 21 * 59` | 176 | PROVEN | 3,614.6 s, 12-23 21:49 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp64 doom program 100100: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 3608.6 s` |
| fp64 F | 100150 `div_0: 1162 / 37` | 176 | PROVEN | 3,585.5 s, 12-23 22:13 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp64 doom program 100150: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 3580.7 s` |
| fp64 F | 100200 `mod_0: 390 % 19` | 176 | PROVEN | 3,534.4 s, 12-23 22:15 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp64 doom program 100200: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 3526.7 s` |
| fp64 F | 101026 `edge_if_zero` | 141 | PROVEN | 3,141.2 s, 12-23 22:19 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp64 doom program 101026: 141 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 3133.5 s` |
| fp32 F | 100100 `mul_0: 21 * 59` | 176 | PROVEN | 11,211.3 s, 12-24 01:26 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp32 doom program 100100: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 11203.0 s` |
| fp32 F | 100150 `div_0: 1162 / 37` | 176 | PROVEN | 9,989.9 s, 12-24 02:38 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp32 doom program 100150: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 9983.7 s` |
| fp32 F | 100200 `mod_0: 390 % 19` | 176 | PROVEN | 9,988.5 s, 12-24 02:40 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp32 doom program 100200: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 9980.0 s` |
| fp32 F | 101026 `edge_if_zero` | 141 | PROVEN | 8,656.2 s, 12-24 02:21 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: fp32 doom program 101026: 141 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 8647.4 s` |
| mixed F | 100100 `mul_0: 21 * 59` | 176 | PROVEN | 8,452.0 s, 12-23 23:56 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: mixed-plan doom program 100100: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 8443.4 s` |
| mixed F | 100150 `div_0: 1162 / 37` | 176 | PROVEN | 8,426.7 s, 12-23 23:57 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: mixed-plan doom program 100150: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 8418.4 s` |
| mixed F | 100200 `mod_0: 390 % 19` | 176 | PROVEN | 8,807.2 s, 12-24 00:16 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: mixed-plan doom program 100200: 176 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 8797.4 s` |
| mixed F | 101026 `edge_if_zero` | 141 | PROVEN | 7,813.0 s, 12-24 00:23 | `PROOF_RESULT: PROVEN C4-C ONNX runtime on the reference c4 VM: mixed-plan doom program 101026: 141 emitted tokens == reference: True; stdout == native gcc build: True; None VM steps, 7805.1 s` |

Two notes on the lines. Each reads "None VM steps": the tool asks `ref_trace_compiler_abi` for a step count, which that
function does not return (`abi.py:274`); the wall time is the measure recorded (the earlier `hp-bundle-refvm-*` and
`w8mx-c4onnx-refvm-100000` lines read the same). The jobs print only at the end, so a running job has an empty log.

**Not done.** The rest of the corpus on the reference c4 VM (1,091 programs per network): a sample is all that was run;
one program takes 1–3 h on the VM, so the whole corpus there is not planned. The 0.5B C4-C bundler on the reference VM,
KILLED_MEMORY at 5 GB in wave 8 (§9.3), was done on 2026-12-23 with the buffered bundler and no payload copy:
`w14-c4bundler05b-refvm-100000` PROVEN (TEST), §9.6.
