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
* **The ONNX C runtime and the bundler** (later checklist items). Neither is touched.
* **I/O builds (v5h/v5i).** Mid-run input appends rows at positions behind the frames. That needs a
  per-row position mask input, which this graph does not have; the graph only builds a causal mask
  over the new rows.
