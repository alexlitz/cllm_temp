# ONNX_05B — llmvm-qwen2.5-0.5b exported to ONNX and run in onnxruntime

*[draft — AI-written, pending review]*

Branch `feat/frames-selfhost-gpu`. TESTING_CHECKLIST items: "export and run via onnx", "vanilla
transformer … exported to onnx and run in onnx runtime". No stored weight was changed; the exports
are made from existing sparse exports.

## 1. The export (`c4_min/onnx_qwen05b.py`)

* **Graph.** The stock `Qwen2ForCausalLM` forward, written with standard ONNX operators only (opset
  18): Gather, MatMul, Gemm, Add, Mul, Div, Sqrt, ReduceMean, Reshape, Transpose, Slice, Concat,
  Neg, Cast, Cos, Sin, Sigmoid, Softmax, Where, Trilu, ConstantOfShape, Shape, Squeeze, Unsqueeze,
  ArgMax. 2,133 nodes. `onnx.checker.check_model(full_check=True)` passes.
  * RMSNorm, then q/k/v projections with bias.
  * RoPE angle = fl32(inv_freq · fl32(position)).
  * Grouped-query attention: 14 query heads over 2 kv heads, scores (q·kᵀ)·⅛, softmax.
  * o_proj, then the SwiGLU MLP.
  * Final norm, tied LM head (Gemm with transB on the embedding), argmax.
* **KV interface** (as HF ONNX decoders with past).
  * Inputs: `input_ids` [S] and `position_ids` [S], plus `past_k_L_g` and `past_v_L_g` [n, 64] for
    each layer and kv group. Each group has its own length.
  * Outputs: `next_ids` [S], plus the new rows' `present_k_L_g` and `present_v_L_g`.
  * The host keeps the returned K/V. On v5 it applies the v5 eviction policy (selection only,
    `unbounded_qwen05b.BoundedVM`) and computes no value.
  * Every cached row is older than the new rows (asserted), and the new rows are causal among
    themselves.
* **Two file forms**, made from the same graph with the same weight values:
  * **Dense, external data**: written one tensor at a time, so the largest dense array in RAM is the
    545 MB embedding. Peak RSS of the export was not measured.
    * 494,032,962 initializer elements (the 494,032,768 parameters plus small constants).
    * 1,976,339,968 bytes of data plus a 162 KB graph.
  * **Sparse initializers** (`--sparse`): every weight is a graph `sparse_initializer`, stored as COO
    values plus linear int64 indices.
    * File size: 10.5 MB (v5c), 11.1 MB (v4).
    * onnxruntime densifies sparse initializers when it loads the model. The runtime RSS is therefore
      the same as the dense file's; only disk and download size shrink.
* **Runtime.** onnxruntime 1.23.2, CPUExecutionProvider, 4 threads, graph optimisations disabled,
  prepacking off.
  * RSS after load: **2.42 GB** for both forms.
  * Peak RSS during the gate: 2.44 GB (2.77 GB on the 2,346-token loop).
  * Load time: 0.9 s (dense), 4.7–6.3 s (sparse initializers).

## 2. Gates (every emitted token vs the reference VM's serialised trace)

Runner: `c4_min/run_onnx05b_gate.py`. Every forward is an onnxruntime call. Speculation uses the
reference trace as an untrusted draft, at ≤ 35 tokens per call. Every kept token is the graph's own
argmax given its own previous tokens.

| weights | ONNX form | sample | result | file |
|---|---|---|---|---|
| **v5c `b64acf40`** (unbounded positions, bounded-KV eviction on) | dense, external data | base:si_li, base:func + corpus1096 every 20th (55 sampled, the 53 with traces ≤ 8,000 tokens) | **55/55 exact, 53,465 tokens**; max program 6,161 tokens; 1,357 s, 31–36 tok/s | `analysis/onnx_05b/v5c_corpus1096_every20.json` |
| v5c `b64acf40` | sparse initializers | base:si_li, base:func, src:loop_sum:3 | **3/3 exact, 2,733 tokens** | `analysis/onnx_05b/v5c_sparse_init_smoke.json` |
| **v4 `3528187f`** (no eviction, positions < 32,768) | sparse initializers | same sample as v5c | **55/55 exact, 53,465 tokens**, peak RSS 2.85 GB, 1,826 s | `analysis/onnx_05b/v4_corpus1096_every20.json` |

The two corpus entries over 8,000 tokens were skipped to bound CPU time, not because they failed.

**Float caveat.** This model is exact only at fp32-ulp resolution (A5_CANONICAL_05B_BASIN). The ONNX
graph has its own summation and rounding order:
* MLAS dense matmuls;
* RMSNorm as x · (1 / sqrt(·)) instead of torch.rsqrt;
* SiLU as g · sigmoid(g).

So the results above are measured on this runtime and this CPU, not proven for every order.

## 3. What is not done

* ~~The full 1,096-program corpus in ONNX.~~ **Done 2026-12-18** (CLOSEOUT_2026_12_18 §5): v5c `b64acf40`, the
  sparse-initializer file, onnxruntime 1.23.2 (CPU, optimisations off): **1,096/1,096 programs exact, 2,819,436
  emitted tokens, nothing skipped**. Queue: `onnx05b-v5c-c1096-{0..11}of12` (1,089 programs, streams ≤ 50,000
  tokens) and `onnx05b-v5c-c1096-{728,732,734,737,743,745,747}` (the 7 longer ones; 734 = 292,916 emitted
  tokens), all PROVEN (TEST). Coverage check `analysis/closeout/onnx05b_coverage.py`: no program missing. The
  float caveat of §2 applies unchanged.
* ~~The ONNX C runtime and the bundler.~~ *Done 2026-12-18 (wave 8): §4.2 and
  `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.*
* ~~I/O builds (v5h/v5i): need a per-row position mask input.~~ *Done 2026-12-18 (wave 8), §4.1.*
* ~~The C4-C runtime's 0.5B driver: I/O input section, mid-run deliveries, code paging; the C4-C bundler on the
  reference VM.~~ *Done 2026-12-23 (wave 14), §5 and `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.6.*

## 4. Wave 8 (2026-12-18): the I/O builds, and a rank-2 form

*[draft — AI-written, pending review]*  Branch `wave8-05b-onnx-bundler-quine`.

### 4.1 I/O builds: position-causal mask

`onnx_qwen05b.py export --sparse --pos-mask` adds an int64 input `past_pos_L_g` per (layer, kv group): the
cached rows' positions. The mask becomes causal by position, as `unbounded_qwen05b.BoundedVM`'s:
* a cached row is visible iff its position ≤ the query's;
* new row j is visible to new row i iff pos_j < pos_i, or pos_j = pos_i and j ≤ i.

So mid-run input rows, appended at positions behind the frames, see only the program and the earlier input.
Without I/O the mask is the plain causal mask. The host feeds positions it already holds and computes nothing.

| build | file | nodes | non-zeros |
|---|---|---|---|
| v5i `b5c793ba` (neural I/O) | `~/c4_runs/w8_05b_obq/onnx/v5i/model.onnx` 10,856,296 B | 2,043 | 891,634 |
| v5i-tool `ea314623` (tool mode) | `…/onnx/v5itool/model.onnx` 10,854,995 B | 2,043 | 891,526 |
| v5i+mul+cmp `7621d7b1` (neural I/O) | `…/onnx/v5imulcmp/model.onnx` 10,862,632 B | 2,043 | 892,162 |

The non-zero counts equal the builds' census.

**Runner.** `run_v5_io_gate.py --onnx`: every forward runs in onnxruntime 1.23.2 (CPU, optimisations off),
with BoundedVM eviction, host-appended mid-run input and speculation.
* The prompt is fed in 256-row pieces with no eviction between them. That is the same computation as one
  prefill forward: a 5,550-row I/O prompt in one call needs over 6 GB, which got the first queue jobs
  `KILLED_MEMORY`.
* Measured peak RSS of one run: 3.23 GB.
* Smoke: v5i asm set 5/5 including the mid-run READ request; print/hello 1/1 (16,836 tokens, 78 tok/s).

**Gates.** Queue `w8-onnx05b-io-chain` runs the builds one at a time: neural builds asm + argv 6, print 6,
stdin 6; tool build asm + tool 5 (relative deliveries). Result: **PROVEN** `w8-onnx05b-io-chain` (TEST, 21,766 s, one session at a time): v5i `b5c793ba` asm+argv **6/6**, print **6/6**, stdin **6/6**; v5i+mul+cmp `7621d7b1` asm+argv **6/6**, print **6/6**, stdin **6/6**; v5i-tool `ea314623` asm+tool **5/5** (relative deliveries, tool-call logs == reference). Every emitted token == the I/O reference and stdout == reference; 2,367,721 tokens in total (1,037,663 per neural build, 292,395 tool). Files `gates/chain_<build>_<set>.json`.

### 4.2 Rank-2 form for the C4-C runtime

`c4_min/onnx_c4/export_qwen05b.py` writes the same function with rank-2 operators only (opset 17; exact
rewrites listed in its docstring and in CHECKLIST §9.1); 10,642,269 B for `7621d7b1`.
* In onnxruntime it decodes at about 300 tok/s (the stock graph: 31–36).
* Full corpus in onnxruntime, queue `w8-onnx05b-c4form-ort-c1096-{0..3}of4`: **1,096/1,096 PROVEN** (`w8-onnx05b-c4form-ort-c1096-{0..3}of4`, 4 × 274, 2,819,436 tokens, nothing skipped; 2,018–2,518 s per shard at 2 threads). This is also the first ONNX corpus run of `7621d7b1` (the earlier 1,096 ran v5c `b64acf40`).
* The C4-C runtime results are in CHECKLIST §9: native corpus 1,096/1,096; as bytecode on the reference c4 VM, program
  100000 176/176 (`w8-c4onnx05b-refvm-c0-r2` PROVEN; the first run `w8-c4onnx05b-refvm-c0` REFUTED, VM unsigned division in
  `f32_sqrt`, fixed 1c502e372).

The float caveat of §2 applies to both forms.

## 5. Wave 14 (2026-12-23): the C4-C runtime's 0.5B driver: I/O input section, mid-run input, code paging

*[draft — AI-written, pending review]*  Branch `wave14-05b-certifier`. Details, verbatim record lines and
the bundler: `CHECKLIST_ONNX_BUNDLER_QUINE.md` §9.6.

`c4onnx.c`'s 0.5B driver now builds the v5 I/O prompt itself (input-section rows placed with their store
keys, the L0 g0 input-counter keep rule, tail by position), answers READ requests by feeding the next
stdin block at the input positions, and pages code as `BoundedVM._ensure_page` does (payload block
`Q5X1`). Non-I/O payloads take the previous path. Not in the driver: delivery-relative input, tool mode,
rebasing past 2^24.

Gate `c4_min/onnx_c4/gate05b_io.py` on the rank-2 graph of `7621d7b1`, native gcc `-m32` build, one
thread; pass = prompt == `build_prompt_io`, every emitted token == the I/O reference VM (signed DIV/MOD),
stdout == reference == gcc, READ requests == reference. Queue records, all PROVEN (TEST):

| set | programs | tokens | record |
|---|---|---|---|
| asm + argv | 6/6 (incl. `asm:request` with its READ request; `argv_echo` 23,101 tokens) | 24,331 | `w14-c4onnx05b-io-asm-argv` |
| print | 6/6 (hello, print_strings, print_chars, print_loop_sum, print_ints, print_widths) | 626,576 | `w14-c4onnx05b-io-print-<name>` |
| stdin | 6/6 (echo, read_buffer, upper, count_lines, sum_numbers, interactive with 2 mid-run requests) | 386,756 | `w14-c4onnx05b-io-stdin-<name>` |
| code paging, page 32 | 4/4 (`pagealias:2`, `:6`, `:3:128`, `:4:20000`; 65,605 instructions each; 24 page loads) | 10,224 | `w14-c4onnx05b-paging` |

That is the same 18 I/O programs and the same 1,037,663 tokens as the onnxruntime chain of §4.1 on this
build, 28.9–103.9 tok/s. Regression of the non-I/O path: every 100th corpus program 11/11
(`w14-c4onnx05b-regress-every100-r2`), base:func / base:si_li 2/2 (`w14-c4onnx05b-regress-every100`);
the frame-network path (fp32 `8b5d4fe1`, fp64 `cc937c27`) every 100th 11/11 each
(`w14-c4onnx-regress-{fp32,fp64}-every100`). On the reference c4 VM the changed runtime reproduces the
native node-output hashes for one graph run (`w14-c4onnx05b-refvm-probe512`: corpus program 0 and
`asm:request`, 2,437 node hashes each); the I/O path on the reference VM and programs beyond 100000 are
not run there.
