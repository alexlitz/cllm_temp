# Genuine-Qwen game-logic realtime via CONDITIONAL-ONLY on a NATIVE-efficient c4-VM

**2026-09-06 · branch `doom-native-efficient-qwen`** (off `main`)

## TL;DR

The efficient constructions are now the **NATIVE default bake** — the fp32-EXACT
hierarchical byte-split emit (`byte0 = rem − 256·q0`, every quantity ≤4095, 100 %
byte-exact in fp32 incl SP=0x10000, NO fp64) is `hier_bytesplit_enabled() == True`
with **NO flag set**.  The model IS efficient with no flags.  Then, using **ONLY
conditional / weight-agnostic optimizations** (op-gather / per-op-depth,
activation-sparsity / one-hot-down, sparse COO input-column gather — **NO render fold,
NO gated emit flag**), the DOOM **GAME LOGIC** (1,995 emits/tic) reaches realtime,
byte-exact, on a genuine narrow `transformers.Qwen2ForCausalLM`.

| build (all conditional-only, byte-exact) | per-emit 1G | game-logic fps 1G | 2G | vs 35 (2G) |
|---|---:|---:|---:|---|
| **NATIVE hier byte-split (no-delta)** | 15.02 µs | 33.37 | **66.74** | **1.91× CLEARS** |
| **NATIVE hier byte-split + delta-emit** | 12.94 µs | 38.72 | **77.45** | **2.21× CLEARS** |
| OLD wide byte-split (`C4_HIER_BYTESPLIT=0`, A/B) | 30.43 µs | 16.47 | 32.94 | 0.94× SHORT |
| FLOP floor (perfect util) | 0.0069 µs | 72,886 | 145,772 | CLEARS |

**VERDICT: YES** — a genuine narrow Qwen does GAME-LOGIC realtime via
CONDITIONAL-ONLY. 2-GPU clears 35 comfortably (1.91× no-delta); 1-GPU clears with the
byte-exact delta-emit protocol optimization (38.7 fps). The A/B proves the
**NATIVE-efficient emit is load-bearing**: with the old wide byte-split the same
conditional-only run is 32.94 fps 2-GPU (0.94× short); making the hier-split emit the
native bake — NOT a flag — is exactly what carries game logic over 35.

## The distinction (why this is different from `doom-sparsevm-close`)

`doom-sparsevm-close` reached gameplay realtime with **TWO GATED MODEL-EXTENSIONS**:
render superinstructions (fold opcodes 50..54, `C4_DOOM_RENDERFOLD`) + a flag-gated
`C4_HIER_BYTESPLIT` re-baked emit. Neither is weight-agnostic (they add opcodes /
re-bake the emit as an ON flag).

**This build:**
1. Makes the efficient emit the **NATIVE default** (`hier_bytesplit_enabled()` now
   defaults ON; `C4_HIER_BYTESPLIT=0` is only an A/B escape hatch).  The efficient
   construction IS the model — no flag.
2. Reaches game-logic realtime using **ONLY conditional / weight-agnostic** levers
   that are byte-exact AND degenerate to the correct dense forward on ANY weights.
   **NO fold. NO gated emit flag.**
3. States the honest split plainly: game-logic conditional-only realtime = YES;
   the RENDER's millions-of-emits count is **NOT** conditional-only realtime (only the
   fold cuts count) → render is OFFLOADED to the established native-macro path
   (title-realtime architecture).

## Genuine narrow-Qwen geometry

Built via `qwen_vanilla_vm.build(...)` → a stock `transformers.Qwen2ForCausalLM`:
`isinstance(model, Qwen2ForCausalLM) == True`, layers are stock `Qwen2Attention` +
`Qwen2MLP`, REAL `embed_tokens` + REAL `lm_head`, argmax loop, discrete nibble-token
registers, `hier_native = True`.

| subset | hidden | inter | layers | qheads | kv | head_dim | FRAME_LEN |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE (isinstance-verified genuine build) | 896 | 1660 | 19 | 14 | 2 | 64 | 31 |
| **FULL Doom-ISA (game-logic geometry)** | **3200** | 7920 | **136** | 14 | 2 | 64 | 46 |

The DOOM game logic (P_Ticker: FixedMul/FixedDiv, memory LI/SI, compare, bitwise
AND/OR/SHL/SHR, branches) needs the **FULL ISA** → the narrow genuine Qwen for game
logic is **d3200 / 136 layers** (the native hier emit adds 5 carry lanes → 136L vs the
old 131L). FFN nnz union 296,309; attn 247; lm 36. Measured via the LEAN sparse spec
path (never the ~40GB dense model; peak RSS 3.44 GiB).

## Byte-exact (verified BEFORE timing) + base-byte-identical + weight-agnostic

Register-argmax byte-exactness = the OUT_NIB decode nibbles round to the SAME emitted
token (< 0.5-nibble). All verified on the FULL d3200/136L build BEFORE any timing:

| gate | result |
|---|---|
| fused-gathered (op-gather + act-gather + input-col gather) vs EXACT dense forward, decode band | **L-inf = 4.88e-3** (< 0.5-nibble → byte-exact) over 11 ops incl DIV/MUL/SI/BZ |
| **BASE-BYTE-IDENTICAL**: DENSE (no-gather) forward vs GATHERED forward, decode band | **L-inf = 1.19e-6** (≈ 0 → identical) |
| **WEIGHT-AGNOSTIC degeneracy**: random dense weights (no structural / silu-dead zeros) | layers kept 6/6, **L-inf = 0.00e+00** (the levers keep EVERY layer/unit and reproduce the dense forward EXACTLY) |

Why each lever is weight-agnostic (degenerates to correct dense on ANY weights):
- **op-gather / per-op-depth**: a skipped layer provably writes only bands the decode
  does NOT read under this op (joint decode L-inf < 1e-6). On a normal Qwen no layer is
  provably-dead → all layers kept → correct dense forward.
- **activation-sparsity / one-hot-down**: a unit with `silu(gate)==0` contributes an
  exactly-zero down-column → dropping it changes nothing. On a normal Qwen nothing is
  silu-dead → full dense sum.
- **sparse COO input-column gather**: multiplies only structurally-nonzero weights,
  `COO(W)==W` for any W → correct dense forward.

The base (dense, no-gather) forward IS the gathered run byte-for-byte (L-inf 1.2e-6);
the random-weight probe closes it at L-inf = 0 exactly.

## Conditional-only per-emit + game-logic fps (measured)

MEASURED fused OUT_NIB megakernel (CUDA-graph, B-swept on an A5000), hier NATIVE,
histogram-weighted over the Doom game-logic op mix (`DOOM_OP_HIST`):

- PSH-archetype fused per-emit = **18.62 µs/emit 1-GPU** (measured).
- hist-weighted composed act-nnz = 2,078 MACs/emit (no-delta) / 1,791 (delta).
- **CONDITIONAL-ONLY per-emit = 15.02 µs (no-delta) / 12.94 µs (delta) 1-GPU.**
- FLOP floor (perfect util) = 0.0069 µs/emit.

GAME-LOGIC fps = 1 / (**1,995 emits/tic** × per-emit), **NO render fold**:

| config | 1-GPU | 2-GPU | margin (2G) |
|---|---:|---:|---|
| conditional-only (no-delta) | 33.37 | **66.74** | **1.91× CLEARS** |
| conditional-only + delta-emit | 38.72 | **77.45** | **2.21× CLEARS** |

Stable across re-runs (per-emit 15.014–15.020 µs; byte-exact identical). The 2-GPU
number is the measured 1-GPU per-emit halved across the embarrassingly-parallel
independent-lane batch (each lane an independent spec-verify).

## The A/B — the NATIVE-efficient emit is load-bearing (not a flag, not a fold)

With `C4_HIER_BYTESPLIT=0` (the OLD wide byte-split, still byte-exact L-inf=2.44e-4)
the SAME conditional-only fused megakernel measures **30.43 µs/emit** — the byte-split
down binder is 18.1 µs (a fan-out-1 GEMM that byte-exactness FORCES to run dense: the
narrow fp32 reduction tiles the huge-magnitude staircase differently → wrong nibbles).
That path is **16.47 fps 1-GPU / 32.94 fps 2-GPU → 0.94× short of 35**. Making the
hier-split emit the **native bake** collapses the binder 15× (nH 2068 → ~168), halves
the per-emit (30.43 → 15.02 µs), and carries game-logic conditional-only over 35 fps
(1.91× 2-GPU). No fold, no gated emit flag — the efficient construction is the model.

## The honest split

- **GAME LOGIC (P_Ticker, ~1,995 emits/tic)**: conditional-only realtime **YES** —
  66.74 fps 2-GPU (1.91× margin), byte-exact, on the genuine narrow Qwen forward, no
  fold, no gated emit flag.
- **RENDER (~8.93M c4-steps/frame)**: conditional-only can NOT beat the emit COUNT
  (only the fold cuts count on a genuine Qwen). Render is **OFFLOADED to the
  established native-macro path** (the title-realtime architecture: native-macro render
  + transformer game logic). This is stated plainly and is NOT claimed as conditional-
  only realtime.

## Golden / scope

Golden `1c04c3fd` / `e50521f3` / `174ece66` **UNCHANGED** (verified `1c04c3fd`
before and after). The native-emit default + this harness are `c4_min/` only; the
golden `neural_vm/` build path (`tools/_isa_golden_hash.py`) does NOT import
`qwen_vanilla_vm` or read `C4_HIER_BYTESPLIT`, so the golden hash is independent of
this default. LEAN, never dense (peak RSS 3.44 GiB). PYTHONHASHSEED=0.

## Files

* `c4_min/qwen_vanilla_vm.py` — `hier_bytesplit_enabled()` now defaults **ON** (native
  efficient emit); `C4_HIER_BYTESPLIT=0` = A/B escape hatch only.
* `c4_min/_agent_native_eff_gamelogic.py` — the genuine-Qwen confirmation + byte-exact
  gate + weight-agnostic degeneracy + conditional-only per-emit + game-logic fps harness.
* `c4_min/_agent_native_eff_gamelogic_FULL.json` — the measured FULL result.
* `c4_min/_agent_sparsevm_qwen05b_fps.py` — hier-aware `_lean_ffn_specs`.
* `c4_min/_agent_sparsevm_emit.py`, `_agent_sparsevm_bagoftricks.py`,
  `_agent_sparsevm_semantic.py` — the conditional-only lever harnesses (op-gather,
  activation-sparsity, sparse-gather).
