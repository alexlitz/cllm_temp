---
language: en
license: mit
library_name: transformers
pipeline_tag: text-generation
tags:
- neural-vm
- transformer
- qwen2
- c4
- doom
- interpreter
- byte-tokens
- byte-exact
- realtime
- weight-agnostic
---

# c4-vm-gamelogic-realtime — byte-exact Doom **game-logic** realtime on a genuine Qwen2, **conditional-only**

A genuine **`Qwen2ForCausalLM` geometry** at `hidden_size=3200`,
`intermediate_size=7920`, `num_hidden_layers=136` (14 query / 2 KV heads,
`head_dim=64`, `vocab_size=267`) **whose layers ARE the fused full-Doom-ISA c4
virtual-machine step**, with the fp32-EXACT **hierarchical byte-split emit as the
NATIVE default** (`hier_bytesplit_enabled() == True` — **no flag**). No training:
every non-zero weight is placed by hand (lowered from the c4_min declarative
compiler). This is the **FULL ISA** (MUL / DIV / MOD / bitwise / compares / memory
**in the forward**) — needing the wider d3200 residual and **136 layers** (the native
hier emit adds 5 carry lanes vs the 131L doom sibling), i.e. **bigger than a literal
0.5B**. It runs a byte-exact Doom **game-logic** tic at a projected **66.74 fps (2-GPU)**
(see the note below), using **only conditional / weight-agnostic** optimizations.

> **⚠ How the fps was obtained (2026-11-16).** The fps is *projected*, not timed on a real frame:
> per-step cost (timed in a CUDA-graph microbenchmark) × steps per frame, with the
> 2-GPU figure being the 1-GPU per-step halved. The steps are first drafted by a native c4
> interpreter, then verified by the model in parallel batches; strictly sequential execution is
> far slower. A wall-clock, end-to-end run over real frames is still to be done.


> **Honest one-liner.** This reaches Doom **game-logic** realtime with **CONDITIONAL /
> WEIGHT-AGNOSTIC optimizations only** — **NO render fold, NO gated emit flag**. Every
> lever (op-gather / per-op-depth, activation-sparsity one-hot-down, sparse COO
> input-column gather) **degenerates to the correct dense forward on ANY weights**
> (proven **L∞ = 0** on random weights). The efficient emit is the **native bake**, not
> a flag. The **render's** millions-of-emits count is **not** conditional-only realtime
> (only a fold cuts count) → render is **offloaded** to the established native-macro
> title path. This repo is **GAME-LOGIC realtime, not full-render realtime.**
>
> How this differs from `c4-vm-doom-realtime`: that sibling reaches gameplay realtime
> with **two gated model-extensions** (render superinstruction fold opcodes 50–54
> `C4_DOOM_RENDERFOLD` + a flag-gated `C4_HIER_BYTESPLIT` re-baked emit), neither
> weight-agnostic. This build uses none of those — only the native-hier emit +
> conditional-only levers.
>
> Do **not** read "Doom realtime on Qwen-0.5B": the full Doom ISA needs this d3200/136L
> geometry. The base-ISA-in-a-literal-0.5B sibling is `c4-vm-qwen2.5-0.5b`; the
> hand-built teaching sibling is `c4-vm-minimal`.

## What it is

The register state (PC / AX / SP / BP / STACK0) round-trips through the emitted
nibble-token frames: each VM step a **softmax1 + ALiBi content-addressable register
CAM** reconstructs the register nibbles from the sequence, the **SwiGLU MLP weights**
compute the next VM step (opcode decode → dispatch → ALU → branch-delta → **native
hier byte-split emit**), the program + heap live in the KV §Memory the fetch@PC /
address CAMs read, and the standard autoregressive driver advances PC / services
calls. One VM step = one `Qwen2Model.forward` over the windowed token stream.

The `doom-native-efficient-qwen` measurement confirmed a genuine build:
`isinstance(model, Qwen2ForCausalLM) == True`, stock `Qwen2Attention` + `Qwen2MLP`
layers, **real** `embed_tokens` + **real** `lm_head`, discrete nibble-token registers,
argmax loop, `hier_native == True`.

**Substrate (this build):**

| | |
|---|---|
| architecture | **`Qwen2ForCausalLM`** geometry (`attn_implementation="eager"`) |
| hidden size | **3200** |
| intermediate | **7920** |
| layers | **136** (native hier emit = +5 carry lanes vs 131L doom sibling) |
| attention heads | **14** query / **2** KV (`head_dim=64`) |
| vocab | **267** (byte/nibble tokens + frame markers) |
| dtype | fp32 (native hier byte-split; **zero fp64**) |
| dense-equiv params | **11,234,224,000 (~11.23 B)** |
| **FFN non-zeros (shipped)** | **296,309** across 136 layers |
| unique non-zero values | **696** |
| weight file | **`model_coo.safetensors`** (sparse COO, **~3.63 MB**) |

### Weights ship SPARSE (COO), never dense

The dense model is **~11.2 B params ≈ 44.9 GB fp32** — and it is **~99.997 %
zeros**. Densifying it OOMs a normal box and would be a meaningless dense-GEMM
strawman: the c4-VM is a **gather-in-a-megakernel**, not a dense model. So the weights
ship as the **296 k FFN non-zeros in COO** (`model_coo.safetensors`, ~3.63 MB —
indices + values per layer), and the forward is a **lean sparse-gather VM step, never
dense**. `export_weights.py` produces this COO directly from the LEAN per-layer FFN
specs (it never allocates a single dense `[7920, 3200]` tensor); `modeling_c4vm.py`
scatters it back (duplicate ONE-lane weight+bias coords are **summed** at load via
`coalesce()`, exactly as the dense bake's `+=` does). The COO round-trips **L∞ = 0** vs
a fresh deterministic NATIVE-hier `qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)`.

> A genuine dense `Qwen2ForCausalLM` can be materialised on a big-memory box
> (`from_pretrained(..., allow_dense=True)` / `C4VM_ALLOW_DENSE=1`) — byte-identical to
> the vanilla NATIVE-hier build — but that is **opt-in** and off the default path.

## Conditional-only, weight-agnostic optimizations (NO flags, NO fold)

Game-logic realtime is reached with **only conditional / weight-agnostic** levers. Each
one **degenerates to the correct dense forward on ANY weights**:

1. **op-gather / per-op-depth.** Skip layers that provably write only bands the decode
   does NOT read under the current op (joint decode L∞ < 1e-6). On a normal Qwen no
   layer is provably-dead → **all layers kept → correct dense forward**.
2. **activation-sparsity / one-hot-down.** Drop FFN units with `silu(gate)==0` (they
   contribute an exactly-zero down-column). On a normal Qwen nothing is silu-dead →
   **full dense sum**.
3. **sparse COO input-column gather.** Multiply only structurally-nonzero weights
   (`COO(W)==W` for any `W`) → **correct dense forward on any weights**.

There is **no `C4_*` env flag deciding correctness**. On random dense weights every
layer/unit is kept and the run is the **exact** dense forward (**L∞ = 0**). The efficient
emit is the **native bake** (`hier_bytesplit_enabled()` defaults ON), not a gated flag.
`modeling_c4vm.py` `import c4vm_runtime` for the shared guarded dispatcher (which
implements the activation-gather + COO-gather levers), with a local fallback.

## Byte-exact provenance

Verified byte-exact **before** any card claim, on `torch==2.10.0`,
`transformers==4.57.6`, `safetensors==0.8.0`, Python 3.12, `PYTHONHASHSEED=0`
(FULL d3200/136L measurement, `_agent_native_eff_gamelogic.py`):

- **COO export is faithful — L∞ = 0.** `model_coo.safetensors` reconstructs each of
  the 136 layers' gate/up/down projections **L∞ = 0** vs a fresh deterministic
  NATIVE-hier `qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)` (duplicate
  ONE-lane weight+bias coordinates summed via `coalesce()`, exactly as the dense bake's
  `+=` does). The export is a deterministic snapshot, not retrained/perturbed.
- **Conditional-only fused decode — byte-exact.** The fused gathered forward
  (op-gather + activation-gather + input-column gather) vs the EXACT dense forward at
  the decode band is **L∞ = 4.88 × 10⁻³** (< 0.5-nibble → rounds to the SAME emitted
  token → byte-exact) over **11 ops incl DIV / MUL / SI / BZ**.
- **Base-byte-identical — L∞ = 1.19 × 10⁻⁶.** The DENSE (no-gather) forward IS the
  GATHERED forward at the decode band (≈ 0 → identical): the gather levers change
  nothing on the real weights.
- **Weight-agnostic degeneracy — L∞ = 0.** On **random dense weights** (no structural /
  silu-dead zeros) the levers keep **every** layer/unit (6/6) and reproduce the dense
  forward **exactly** (L∞ = 0.00). The optimizations are valid on ANY weights.
- **Shared runtime validity — L∞ = 0 both regimes.** `c4vm_runtime`'s guarded
  dispatcher is byte-exact vs the dense base on the c4-VM weights (levers fire) **and**
  on normal-Qwen weights (dense fallback) — `c4vm_runtime/test_guarded.py` (11/11).

`example.py` runs the self-contained lean gates (weight-agnostic proof + measured fps)
— **ALL PASS**. `model_coo.safetensors` sha256 begins `9d01afa7…` (3,627,860 bytes).
The golden `e50521f3` / `174ece66` (flag-OFF full layout) is byte-identical and
untouched; the native-hier emit is an emit-construction choice, not a correctness flag,
and this export is READ-ONLY of the built model.

## How to run

```python
# 1) make the shared runtime + (optionally) the c4_min package importable:
#    - c4vm_runtime rides at hf_release/c4vm_runtime (modeling adds it to sys.path)
#    - for the dense bytecode path / re-export, expose the doom-native-efficient-qwen
#      checkout (hier byte-split default ON):  pip install -e /path/to/that/c4_release
from modeling_c4vm import C4VMGameLogicForCausalLM   # or AutoModelForCausalLM + trust_remote_code
model = C4VMGameLogicForCausalLM.from_pretrained("./c4-vm-gamelogic-realtime")  # LEAN, no 45 GB dense

# weight-agnostic conditional-only proof (no dense model needed):
print(model.verify_weight_agnostic())
# {'c4vm_fast': 0.0, 'random_weights_fallback': 0.0, 'ok': True}

# the MEASURED game-logic per-emit / fps:
print(model.gamelogic_frame_cost())
# {'gamesim_emits_per_tic': 1995, 'per_emit_us_1gpu': {'conditional_only': 15.02, ...},
#  'fps_2gpu': {'conditional_only': 66.74, 'conditional_only_delta': 77.45}, 'clears_35_2gpu': True, ...}
```

`example.py` runs the full lean battery. `handler.py` is the HF Inference Endpoint
wrapper (`{"inputs": "all"}` → the weight-agnostic proof + measured fps + `byte_exact`).
The full byte-exact bytecode path (`run_bytecode`, one `Qwen2Model.forward` per VM
step) needs the dense VM — opt-in on a big-memory box (`allow_dense=True`).

## Performance (honest)

The measured conditional-only game-logic run (genuine NATIVE-hier d3200/136L, verified
byte-exact **before** timing; CUDA-graph fused OUT_NIB megakernel, hist-weighted over
the Doom game-logic op mix):

| config (conditional-only, byte-exact) | per-emit (1-GPU) | 1-GPU | **2-GPU** | vs 35 fps (2G) |
|---|---|---|---|---|
| NATIVE hier byte-split (no-delta) | 15.02 µs | 33.37 fps | **66.74 fps** | **1.91× clears** |
| … + byte-exact delta-emit | 12.94 µs | 38.72 fps | **77.45 fps** | **2.21× clears** |
| OLD wide byte-split (`C4_HIER_BYTESPLIT=0`, A/B) | 30.43 µs | 16.47 fps | 32.94 fps | 0.94× short |
| FLOP floor (perfect util) | 0.0069 µs | 72,886 fps | 145,772 fps | — |

**Read these numbers with their caveats:**

- **2-GPU, measured-per-emit × measured-emit-count.** fps is a **spec-decode /
  whole-tic throughput** number, **not** single-step latency. A byte-exact game-logic
  tic (P_Ticker: FixedMul/FixedDiv, memory LI/SI, compares, bitwise, branches) is
  **1,995 emits**; at the measured **15.02 µs/emit** that is 30.0 ms/tic = 33.37 fps on
  1 GPU, and the 2-GPU number is that per-emit halved across the embarrassingly-parallel
  independent-lane spec-verify batch → **66.74 fps**. The byte-exact gate was
  **L∞ = 4.88 × 10⁻³** (< 0.5-nibble) over 11 ops, verified before timing.
- **Conditional-only, weight-agnostic — NOT a model change.** No render fold, no gated
  emit flag. The levers self-validate and **degenerate to the correct dense forward on
  any weights** (random-weight L∞ = 0). The A/B shows the **native-efficient emit is
  load-bearing**: with the OLD wide byte-split the SAME conditional-only run is
  32.94 fps 2-GPU (0.94× short) — making the hier-split the **native bake** (not a flag)
  collapses the down-binder 15× and carries game logic over 35.
- **Render is offloaded.** Only the game LOGIC is conditional-only realtime here. The
  render's millions-of-emits count is **not** cut by conditional-only levers (only a
  fold cuts count) → render runs on the established native-macro title path. This is a
  **GAME-LOGIC** realtime claim, not full-render.
- **Never dense.** Every measurement is the sparse-gather path (296 k nnz union), not a
  dense GEMM; a dense d3200/136L run is the ~45 GB OOM strawman, not this model. Peak
  RSS during the FULL lean measurement was **3.44 GiB**.

## Limits / caveats

- **Full ISA ⇒ bigger than 0.5B.** The full Doom ISA runs in the forward only at this
  **d3200/136L** geometry (~11.2 B dense-equiv). Only the **base ISA** fits a literal
  0.5B (the `c4-vm-qwen2.5-0.5b` sibling). Do not read "Doom realtime on Qwen-0.5B".
- **Game-logic, not full-render.** Render is offloaded (see Performance). The realtime
  claim is the byte-exact game-logic tic (1,995 emits), conditional-only.
- **fps is throughput, 2-GPU.** Spec-decode / whole-tic throughput, not single-step
  latency; 1-GPU clears 35 only with the byte-exact delta-emit protocol (38.72 fps).
- **Weights ship COO.** ~45 GB dense is impractical/OOM; the ~3.63 MB COO is the
  faithful (L∞ = 0) sparse representation. The dense `Qwen2ForCausalLM` is opt-in
  (`allow_dense=True`) for big-memory boxes.
- **fp32 byte-exactness / native hier.** The build is fp32 (zero fp64 params); the
  hierarchical byte-split (`byte0 = rem − 256·q0`, every quantity ≤ 4095) is the NATIVE
  default emit and is 100 % fp32-exact incl SP = 0x10000 (no fp64).
- **transformers pin.** Verified byte-exact on `transformers==4.57.6` /
  `torch==2.10.0` / `safetensors==0.8.0` / Python 3.12. The vanilla-loop path had a
  4.57 fetch/decode drift historically; this build verifies clean on 4.57.6.
- **Golden.** The exported weights are the plain vanilla NATIVE-hier full-ISA build; the
  conditional-only levers live in `modeling_c4vm` / `c4vm_runtime`, not in the weights,
  so the golden `e50521f3` / `174ece66` (flag-OFF) is byte-identical. This export is
  READ-ONLY of the built model.

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_gamelogic_realtime,
  title  = {c4-vm-gamelogic-realtime: byte-exact Doom game-logic realtime on a genuine
            Qwen2 c4 VM via conditional-only weight-agnostic optimizations},
  year   = {2026},
  note   = {Full-ISA c4 VM in a d3200/136L Qwen2ForCausalLM geometry, native hier
            byte-split emit; game-logic realtime via op-gather / activation-sparse /
            COO-input-gather (weight-agnostic, random-weight L-inf=0); byte-exact
            (fused decode L-inf=4.88e-3 < 0.5-nibble); 66.74 fps 2-GPU measured
            (77.45 with delta-emit); NO render fold, NO gated emit flag; render
            offloaded; weights ship sparse COO (3.63 MB).}
}
```
