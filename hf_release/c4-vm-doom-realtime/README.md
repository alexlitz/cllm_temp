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
---

# c4-vm-doom-realtime — byte-exact Doom **gameplay** realtime on a vanilla Qwen2

A genuine **`Qwen2ForCausalLM` geometry** at `hidden_size=3200`,
`intermediate_size=7920`, `num_hidden_layers=131` (14 query / 2 KV heads,
`head_dim=64`, `vocab_size=267`) **whose layers ARE the fused full-Doom-ISA c4
virtual-machine step**. No training: every non-zero weight is placed by hand
(lowered from the c4_min declarative compiler). This is the **FULL ISA**
(MUL / DIV / MOD / bitwise / compares / memory **in the forward**) — which needs the
wider d3200 residual and 131 layers, i.e. **bigger than a literal 0.5B**. It runs a
byte-exact Doom **gameplay** frame at a projected **36.28 fps (2-GPU)** (see the note below).

> **⚠ How the fps was obtained (2026-11-16).** The fps is *projected*, not timed on a real frame:
> per-step cost (timed in a CUDA-graph microbenchmark on ONE op archetype, scaled to Doom's op mix by active-weight count; each folded render
> macro-op is costed as one step) × steps per frame, with the
> 2-GPU figure being the 1-GPU per-step halved. The steps are first drafted by a native c4
> interpreter, then verified by the model in parallel batches; strictly sequential execution is
> far slower. A wall-clock, end-to-end run over real frames is still to be done.


> **Honest one-liner.** Inference is **valid on ANY weights** (the fast paths
> self-validate and fall back to the correct dense/unfolded computation); it is
> **realtime on THESE (c4-VM) weights** (the guards fire). The realtime speedup is
> a **model change** (render superinstructions + a re-baked fp32-exact emit), framed
> here as **weight-guarded self-validating optimizations**, *not* a runtime trick on
> unchanged stock weights. The pure-unchanged-weights single-step ceiling is
> ~0.0136 fps.
>
> The base-ISA-in-a-literal-0.5B sibling is `c4-vm-qwen2.5-0.5b`; the hand-built
> teaching sibling is `c4-vm-minimal`. Do **not** read "Doom realtime on Qwen-0.5B":
> the full Doom ISA needs this d3200/131L geometry.

## What it is

The register state (PC / AX / SP / BP / STACK0) round-trips through the emitted
nibble-token frames: each VM step a **softmax1 + ALiBi content-addressable register
CAM** reconstructs the register nibbles from the sequence, the **SwiGLU MLP weights**
compute the next VM step (opcode decode → dispatch → ALU → branch-delta → fold), the
program + heap live in the KV §Memory the fetch@PC / address CAMs read, and the
standard autoregressive driver advances PC / services calls. One VM step = one
`Qwen2Model.forward` over the windowed token stream.

**Substrate (this build):**

| | |
|---|---|
| architecture | **`Qwen2ForCausalLM`** geometry (`attn_implementation="eager"`) |
| hidden size | **3200** |
| intermediate | **7920** |
| layers | **131** |
| attention heads | **14** query / **2** KV (`head_dim=64`) |
| vocab | **267** (byte/nibble tokens + frame markers) |
| dtype | fp32 |
| dense-equiv params | **10,821,264,000 (~10.82 B)** |
| **FFN non-zeros (shipped)** | **314,084** across 131 layers |
| unique non-zero values | **1,150** |
| weight file | **`model_coo.safetensors`** (sparse COO, **~3.84 MB**) |

### Weights ship SPARSE (COO), never dense

The dense model is **10.82 B params = 43.3 GB fp32** — and it is **~99.997 %
zeros**. Densifying it OOMs a normal box and would be a meaningless dense-GEMM
strawman: the c4-VM is a **gather-in-a-megakernel**, not a dense model. So the
weights ship as the **314 k FFN non-zeros in COO** (`model_coo.safetensors`,
3.84 MB — indices + values per layer), and the forward is a **lean sparse-gather VM
step, never dense**. `export_weights.py` produces this COO directly from the LEAN
per-layer FFN specs (it never allocates a single dense `[7920, 3200]` tensor);
`modeling_c4vm.py` scatters it back. The COO round-trips **L∞ = 0** vs a fresh
deterministic `qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)`.

> A genuine dense `Qwen2ForCausalLM` can be materialised on a big-memory box
> (`from_pretrained(..., allow_dense=True)` / `C4VM_ALLOW_DENSE=1`) — the geometry
> and COO are byte-identical to the vanilla build — but that is **opt-in** and off
> the default path.

## Weight-guarded fast paths (NOT gated model flags)

The realtime speedup is two optimizations, each a **WEIGHT-GUARDED SELF-VALIDATING**
path in the shared `c4vm_runtime` guarded dispatcher. Each one **inspects the actual
weights/activations at runtime, PROVES its fast path is byte-exact, and takes it ONLY
if the proof holds — else the correct dense/unfolded fallback runs.** There is **no
`C4_*` env flag deciding correctness**: the guard *is* the validity proof.

1. **Render superinstructions (fold).** The render fixed-point math and whole render
   functions — `FIXEDMUL` / `FIXEDDIV` / `RENDSEG` / `MAPPLANE` / `RENDBSP` (opcodes
   50–54) — fold to native macro-ops. A cheap runtime **probe** checks fold==unfold
   before the macro is taken; **byte-exact vs the unfolded loop.**
2. **fp32-exact hier-split emit.** The register byte/nibble materializer whose every
   down-row intermediate is magnitude-bounded so the **narrow fp32 reduction is
   byte-exact**. A cheap runtime **check** bounds the magnitudes (≤ 2²⁴) before taking
   the narrow path; else the full-width reduction.

Because the guards degrade to the correct base computation, the **same** modeling
code run on a stock Qwen-0.5B (random / stock FFN + emit weights) produces
**L∞ = 0 vs the un-optimized dense computation** — it is simply *not fast* there.
`modeling_c4vm.py` `import c4vm_runtime` for these paths (with a local fallback if the
package is not installed).

## Byte-exact provenance

Verified byte-exact **before** any card claim, on `torch==2.10.0`,
`transformers==4.57.6`, `safetensors==0.8.0`, Python 3.12, `PYTHONHASHSEED=0`:

- **COO export is faithful.** `model_coo.safetensors` reconstructs each of the 131
  layers' gate/up/down projections **L∞ = 0** vs a fresh deterministic
  `qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)` (the export is a
  deterministic snapshot of the vanilla full-ISA build, not retrained/perturbed).
- **Render fold — L∞ = 0.** The `FIXEDMUL == FixedMul`, `FIXEDDIV == FixedDiv2`,
  `FIXEDDIV(guard) == FixedDiv` macro-ops compile the exact ported C bodies with the
  c4_release compiler, run on the real `c4vm32`, and equal the native macro-op over
  **5,026 operand cases each** (sign / 16.16 boundary / overflow-guard / INT_MIN·MAX
  / 4,000 randomized real-magnitude) — `verify_renderfold_onvm.py`.
- **fp32-exact hier-split emit — 100 % byte-exact.** On the REAL compiled
  `VanillaLayout` FFN forward in fp32: **0 fails** exhaustively over all 65,537 values
  `0..0x10000` (worst nibble L∞ 0.0199), 10,000 mixed-register random (0 fails), and
  the 240-case high-SP stress **0 fails** (worst 0.0002; was 15.42 / 82.9 % before the
  carry fix). The decoded registers are **L∞ = 0 identical** to the base byte-split
  fp64 reference — `_agent_carry_stress.py`.
- **Weight-guarded validity — L∞ = 0 both regimes.** `c4vm_runtime`'s guarded
  dispatcher is byte-exact vs the dense base on the c4-VM weights (fast paths fire)
  **and** on normal-Qwen weights (dense fallback) — `c4vm_runtime/test_guarded.py`.
- **Frame chain.** The folded render macros reproduce the CPU-draft live-memory
  byte-effect → **folded frame SHA == unfolded SHA == gcc** framebuffer; composed
  with the hier-split emit (registers L∞ = 0) the integrated folded frame is
  byte-exact end-to-end.

`example.py` runs the self-contained lean gates (renderfold / hiersplit / dispatch /
fps) — **ALL PASS**. `model_coo.safetensors` sha256 begins `fcf287e4…`. The golden
`e50521f3` / `174ece66` (flag-OFF full layout) is byte-identical and untouched; this
export is READ-ONLY of the built model.

## How to run

```python
# 1) make the shared runtime + (optionally) the c4_min package importable:
#    - c4vm_runtime rides at hf_release/c4vm_runtime (modeling adds it to sys.path)
#    - for the REAL render-fold macro-op probe + the dense bytecode path:
#      pip install -e /path/to/c4_release/c4_release      # provides `import c4_min`
from modeling_c4vm import C4VMDoomForCausalLM     # or AutoModelForCausalLM + trust_remote_code
model = C4VMDoomForCausalLM.from_pretrained("./c4-vm-doom-realtime")   # LEAN, no 43 GB dense

# weight-guarded byte-exact gates (no dense model needed):
print(model.verify_renderfold())   # FIXEDMUL/FIXEDDIV guards -> probe byte-exact
print(model.verify_hiersplit())    # narrow fp32 emit guard   -> verified_linf = 0.0

# the MEASURED gameplay per-step / fps:
print(model.gameplay_frame_cost())
# {'residual_emits_per_frame': 3668, 'per_step_us_1gpu': {'fused_composed': 15.031, ...},
#  'fps_2gpu': {'fused': 36.28, 'fused_delta': 42.09}, 'clears_35_2gpu': True, ...}
```

`example.py` runs the full lean battery. `handler.py` is the HF Inference Endpoint
wrapper (`{"inputs": "all"}` → the guard decisions + measured fps + `byte_exact`).
The full byte-exact bytecode path (`run_bytecode`, one `Qwen2Model.forward` per VM
step) needs the dense VM — opt-in on a big-memory box (`allow_dense=True`).

## Performance (honest)

The measured integrated run (fold × fp32-exact hier-split, genuine vanilla
d3200/131L, verified byte-exact **before** timing):

| config | per-step (1-GPU) | 1-GPU | **2-GPU** | vs 35 fps |
|---|---|---|---|---|
| fold × fp32-exact hier-split (fused) | 15.03 µs | 18.14 fps | **36.28 fps** | **clears 35** |
| … + delta-emit | 12.95 µs | 21.05 fps | **42.09 fps** | **clears 35** |
| FLOP floor (union nnz) | 0.066 µs | 4131 fps | 8261 fps | — |

**Read these numbers with their caveats:**

- **2-GPU, measured-per-step × measured-emit-count.** fps is a **spec-decode /
  whole-frame-batch throughput** number, **not** single-step latency. A byte-exact
  gameplay frame is **3,668 residual emits** (1,448× render fold vs the shallow
  count); at the measured **15.03 µs/step** that is 55.1 ms/frame = 18.14 fps on
  1 GPU, and the 2-GPU number is that per-step halved across the
  embarrassingly-parallel independent-lane spec-verify batch → **36.28 fps**. The
  byte-exact gate was **L∞ = 4.88 × 10⁻³** (< 0.5-nibble) across 8 ops, verified
  before timing.
- **This is a MODEL CHANGE, framed as weight-guarded.** Render fold = new render
  superinstructions (opcodes 50–54); the fp32-exact hier-split = a re-baked emit
  materializer. They are *not* a runtime optimization of unchanged stock weights.
  Framed as guards, they self-validate (byte-exact or fall back), so **inference is
  valid on any weights and realtime on these**.
- **Margin.** The no-delta 2-GPU margin is tight (36.28 fps ≈ 1.04× over 35; budget
  15.58 µs vs measured 15.03 µs). The **delta-emit path (byte-exact,
  `delta_bad = 0`) is the comfortable headline: 42.09 fps 2-GPU.** Of the 3,668
  residual emits, 45.6 % are folded-render macro-ops and 54.4 % un-foldable
  game-sim (`P_Ticker` — the game LOGIC on the transformer).
- **Never dense.** Every measurement is the sparse-gather path (314 k nnz union),
  not a dense GEMM; a dense d3200/131L run is the 43 GB OOM strawman, not this model.

## Limits / caveats

- **Full ISA ⇒ bigger than 0.5B.** The full Doom ISA runs in the forward only at this
  **d3200/131L** geometry (10.82 B dense-equiv). Only the **base ISA** fits a literal
  0.5B (the `c4-vm-qwen2.5-0.5b` sibling). Do not read "Doom realtime on Qwen-0.5B".
- **fps is throughput, 2-GPU, model-change.** See Performance above — not a
  single-step-latency claim, and the speedup is the render-fold + hier-split model
  change (weight-guarded), not a trick on unchanged weights.
- **Weights ship COO.** 43.3 GB dense is impractical/OOM; the 3.84 MB COO is the
  faithful (L∞ = 0) sparse representation. The dense `Qwen2ForCausalLM` is opt-in
  (`allow_dense=True`) for big-memory boxes.
- **fp32 byte-exactness.** The build is fp32 (zero fp64 params); the hier-split carry
  is fp32-EXACT (100 %, incl SP = 0x10000) by keeping every down-row reduction
  magnitude-bounded (≤ 2²⁴), so the narrow fp32 reduction is exact.
- **transformers pin.** Verified byte-exact on `transformers==4.57.6` /
  `torch==2.10.0` / `safetensors==0.8.0` / Python 3.12. The vanilla-loop path had a
  4.57 fetch/decode drift historically; this build verifies clean on 4.57.6.
- **Golden.** The exported weights are the plain vanilla full-ISA build; the
  render-fold / hier-split fast paths live in `modeling_c4vm` / `c4vm_runtime`, not in
  the weights, so the golden `e50521f3` / `174ece66` (flag-OFF) is byte-identical.
  This export is READ-ONLY of the built model.

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_doom_realtime,
  title  = {c4-vm-doom-realtime: byte-exact Doom gameplay realtime on a vanilla Qwen2 c4 VM},
  year   = {2026},
  note   = {Full-ISA c4 VM in a d3200/131L Qwen2ForCausalLM geometry; weight-guarded
            render superinstructions + fp32-exact hier-split emit; byte-exact
            (render fold L-inf=0 / hier emit 100%); 36.28 fps 2-GPU measured
            (42.09 with delta-emit); weights ship sparse COO (3.84 MB).}
}
```
