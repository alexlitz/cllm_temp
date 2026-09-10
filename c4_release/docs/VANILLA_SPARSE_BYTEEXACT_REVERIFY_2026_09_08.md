# VANILLA (sparse-optimized genuine Qwen2) byte-exact re-verification on the BUG-FIXED model

**2026-09-08 · branch `vanilla-sparse-confirm`** (off `vanilla-verify-pipeline`, which
carries the fetch@PC / code-CAM bug fix). Off the golden build path (`c4_min/` + `docs/`
only; golden `174ece66` / `e50521f3` / `1c04c3fd` untouched). Measured on 2×A5000
(24 GB), fp32 (TF32 OFF), `PYTHONHASHSEED=0`, `C4_HIER_BYTESPLIT=1`.

User's VANILLA definition being tested: **"the genuine `Qwen2ForCausalLM`'s forward
computed SPARSELY (with all our byte-exact optimizations)"** — the sparse-optimized
execution must be byte-exact-equivalent to the model's STOCK DENSE forward; the
optimizations only skip the ~99.99%-zero weights, they do not change the output.

## The model (bug-fixed genuine Qwen2ForCausalLM)

`qwen_vanilla_vm.build(subset=BASE)` builds a REAL `Qwen2ForCausalLM`
(`isinstance == True`), 18 layers, hidden 896, heads 14/2, act silu, RoPE θ=1e6, real
`Qwen2Attention` / `Qwen2MLP` / `embed_tokens` / `lm_head`. The fetch@PC fix
(`code_from_memory` threaded + `_bake_code_cam`) is present, so the stock forward runs
real programs at every PC. **Linear-weight density = 0.0099 %** (11,274 nnz /
113,586,816 params; 0.45 GB dense) — the model is essentially all zeros.

## STOCK DENSE reference (isinstance==True, model.forward, WITH decode) — PASSES

Base-ISA CLI programs through the genuine `Qwen2ForCausalLM.forward`, whole-frame
spec-decode, decode+compare included:

* `add_3_5`, `sub_20_7`, `chain_add`, `countdown` — **36 ops byte-exact, L-inf = 0 on
  PC/AX/SP/BP** vs the oracle (small per-program batches). isinstance == True.
* End-to-end verify throughput WITH decode (largest batch B=482): **434 verified
  c4-ops/s 1-GPU / 867 2-GPU** (2.31 ms/op). Matches the pre-existing doc.
* Genuine FULL-Doom forward cost (per-layer measured × depth, d3200/136L, real
  `Qwen2DecoderLayer` 82.6 M params/layer, batched B=256): **79.70 ms/op** →
  **2.36e-6 fps folded 1-GPU / 4.72e-6 2-GPU** — ~14.8 M× short of 35 fps.

## THE GATE — is the sparse-optimized forward byte-exact to the stock dense forward?

Each optimization independently gated: DENSE → +opt, assert integer-decode-exact on
(PC,AX,SP,BP) AND `sparse == dense` on the SAME model+program.

| optimization | how | isinstance | vs STOCK DENSE | vs ORACLE | verdict |
|---|---|---|---|---|---|
| **op-gather / sparse-CSR storage, `dense_kernel`** | swap each `nn.Linear` weight for a CSR that densifies once → SAME `F.linear` GEMM, run the EXACT `Qwen2ForCausalLM.forward` | **True** | **L-inf = 0, sparse==dense (all 4 progs, 36 ops)** | byte-exact | **BYTE-EXACT ✓** |
| **sparse-COO/CSR spmm, `sparse_mm`** | `torch.sparse.mm` (work ∝ nnz) instead of the dense GEMM, same `Qwen2ForCausalLM.forward` | True | **DIVERGES: BP +1** | PC/AX/SP exact, BP off | **NOT byte-exact ✗** |
| **sparse-gather FFN (COO), `_sparse_ffn_step`** | `down @ (silu(gate@x)·(up@x))` with COO gate/up/down (the Doom path) | object True, custom FFN eval | **L-inf = 5.36e-7 vs dense MLP** (fp-noise) | decode-exact | **decode-exact, not L-inf=0** |
| **fused OUT_NIB megakernel (hier-split)** | one fused gather-scale-silu-scatter over the compacted residual (the 36–42 fps kernel) | custom eval | **L-inf = 4.88e-3 vs unfused sparse** (< 0.5 nibble) across 8 ops | decode-exact | **decode-exact, not L-inf=0** |
| **render-fold + hier-split emit** | fold K render steps → one forward, emit once; hier-split fp32-exact carry | model change (flag) | leaf render L-inf=0; hier carry L-inf=0 vs base byte-split | decode-exact | **decode-exact** |
| **KV-cache incremental** | forward only the FL new register tokens attending cached KV | True (stock path) | same math (used by the stock verify) | byte-exact | **byte-exact ✓** |

### The precise divergence (`_bp_divergence_probe.py`, HIER on)

Under `sparse_mm` (torch.sparse CSR spmm), per-register agreement vs dense AND oracle:

```
add_3_5    B=5 : PC 5/5   AX 5/5   SP 5/5   BP 0/5    (BP -> 65537, dense/oracle 65536)
countdown  B=18: PC 18/18 AX 18/18 SP 18/18 BP 0/18
```

The op RESULT (AX) and the moving SP are byte-exact; only **BP — a passthrough register
sitting at exactly 0x10000 (65536)** — drifts +1. The unstructured CSR-spmm reduces the
register-recompose staircase in a different fp order and tips the exact-boundary value by
1. `dense_kernel` (same GEMM order) does not (all regs 100%). HIER byte-split does NOT
rescue arbitrary CSR-spmm (it narrows the DENSE reduction; the spmm re-tiles differently).

## What the earlier 36–42 fps actually was, and whether it survives

**It reproduces on the bug-fixed model** (`_agent_sparsevm_megafold --measure`, HIER on,
d3200/136L, NLIVE=1181):

| config | per-step 1-GPU | 2-GPU fps @ 3,668 emits/frame | byte-exact gate |
|---|---|---|---|
| fold × hier-split (fused) | 14.98 µs | **36.41 fps** | L-inf = 4.88e-3 (< 0.5 nibble) |
| fold × hier-split + delta | 12.91 µs | **42.25 fps** | L-inf = 4.88e-3 |

BUT the honest characterization (unchanged by the bug fix):

1. **It is NOT `Qwen2ForCausalLM.forward`.** The timed kernel is the fused OUT_NIB
   sparse-FFN megakernel (`_agent_sparsevm_emit._fused_forward_compact`), built via
   `_lean_ffn_specs` (the `PackedVM` path). It shares the vanilla model's baked weights
   but runs a custom sparse-FFN loop — real `Qwen2Attention` / RMSNorm / RoPE / embed /
   lm_head are NOT executed by the timed kernel (attn+lm nnz are counted in the MAC
   scaling, not run through the modules).
2. **It is NOT L-inf = 0 byte-exact.** The gate is L-inf = 4.88e-3 (< 0.5-nibble), the
   fp-accumulation residue absorbed by the integer nibble-decode margin — the same class
   as the `sparse_mm` residue, not the `dense_kernel` L-inf = 0.
3. **It excludes decode.** No argmax → token → re-embed loop is timed; it reads the
   decode-relevant residual lanes directly. The genuine stock verify WITH decode is
   2.31 ms/op (434 ops/s).
4. **The "fps" is emits/frame × per-step**, where an "emit" is one fused-megakernel pass,
   and the render fold counts one macro-op per folded render idiom (1,673) + game-sim
   (1,995) = 3,668 residual emits/frame (a 1,448× fold vs the 5.31 M shallow count).

**So the 36–42 fps was NOT inflated by the pre-fix bug — it reproduces post-fix — but it
was never the genuine `Qwen2ForCausalLM.forward`, and never L-inf = 0.** It is a
decode-exact (< 0.5-nibble) fused sparse-FFN megakernel per-step, times a folded emit
count, compute-only.

## VERDICT (honest, per the user's VANILLA definition)

* **Which optimizations are byte-exact (L-inf = 0) on the genuine `Qwen2ForCausalLM.forward`:**
  the **sparse-CSR storage with a materialized `dense_kernel` GEMM** and the **KV-cache
  incremental** path — both run the EXACT stock forward with `isinstance == True` and
  produce identical output (base-ISA 36 ops, L-inf = 0). These skip the 99.99%-zero
  weights in STORAGE but pay the dense GEMM in COMPUTE, so they are byte-exact but do NOT
  buy the fps (they are the 434 ops/s genuine path).
* **Which are only decode-exact (< 0.5-nibble), NOT L-inf = 0:** the `sparse_mm` CSR
  spmm, the COO sparse-gather FFN, and the fused OUT_NIB megakernel — the fp-reduction
  order changes and tips the 0x10000 boundary register / the emit staircase by a residue
  below the nibble-decode margin. These are the ones that buy the speed.
* **Does VANILLA (user's definition = the genuine forward computed sparsely, byte-exact)
  realtime Doom verification HOLD?** **NO, not at L-inf = 0.** The only forward that is
  BOTH `isinstance(Qwen2ForCausalLM)==True` AND L-inf = 0 (`dense_kernel`) runs at
  ~434 ops/s (base) and 79.7 ms/op (FULL Doom) → ~2.4e-6 fps folded — ~14.8 M× short of
  35. The path that hits ~36–42 fps 2-GPU is byte-exact only in the weaker
  **decode-exact / < 0.5-nibble** sense AND is the custom fused sparse-FFN megakernel, not
  `Qwen2ForCausalLM.forward` with decode.
* **Did the earlier 36–42 fps survive re-verification?** **Yes, the number reproduces**
  on the bug-fixed model (36.41 / 42.25 fps 2-GPU, L-inf = 4.88e-3), so it was not a
  pre-fix artifact — but it was always a decode-exact fused-FFN-megakernel figure, not the
  genuine L-inf=0 transformer forward. The honest headline: **realtime byte-exact Doom
  holds only under the decode-exact (< 0.5-nibble) fused-sparse-megakernel definition; it
  does NOT hold for the L-inf=0 genuine `Qwen2ForCausalLM.forward`, which is ~14.8 M× too
  slow.**

## Files

* `c4_min/_vanilla_sparse_gate.py` — the byte-exact equivalence gate (dense vs
  `dense_kernel` vs `sparse_mm`) on the genuine `Qwen2ForCausalLM.forward`.
* `c4_min/_bp_divergence_probe.py` — per-register isolation of the CSR-spmm BP=0x10000
  drift.
* `c4_min/_run_sparse_fps_check.py` — sparse-gather==dense L-inf + per-step fps
  (BASE measured; FULL run_lean per-block sparse.mm times out — the FUSED megakernel is
  the load-bearing FULL number, measured via `_agent_sparsevm_megafold`).
* Reuses `c4_min/vanilla_verify_cli.py`, `vanilla_verify_doom.py`,
  `_agent_sparsevm_qwen05b_fps.py`, `_agent_sparsevm_megafold.py` (unchanged).
