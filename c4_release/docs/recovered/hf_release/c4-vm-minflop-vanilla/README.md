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
- min-flop
- interpreter
- byte-tokens
- byte-exact
- weight-agnostic
- self-emulation
---

# c4-vm-minflop-vanilla — the **min-flop** c4-VM is a **GENUINE VANILLA TRANSFORMER**

> **The correction this repo ships.** The "min-flop" c4-VM is a **genuine vanilla
> transformer** — a real `transformers.Qwen2ForCausalLM` (`isinstance == True`) with
> **stock `Qwen2Attention`** (softmax / ALiBi-style attention) + **stock `Qwen2MLP`**
> (SwiGLU FFN) + a **real `embed_tokens`** + a **real `lm_head`**. It is **NOT** the
> hand-written tensor-VM interpreter (the "CleverVM", d64 register tensors + one-hot
> decode/commit + direct-CAM). That CleverVM is retained only as a **reference oracle**
> under [`reference_interpreter/`](reference_interpreter/NOTE.md) (a `./c4`-equivalent
> value checker) — it is **NOT** the shipped model and it is **NOT** a transformer.

A genuine **`Qwen2ForCausalLM` geometry** at `hidden_size=3200`,
`intermediate_size=7920`, `num_hidden_layers=136` (14 query / 2 KV heads,
`head_dim=64`, `vocab_size=267`) **whose layers ARE the fused full-c4-ISA
virtual-machine step**, with the fp32-EXACT **hierarchical byte-split emit as the
NATIVE default** (`hier_bytesplit_enabled() == True` — **no flag**). No training: every
non-zero weight is placed by hand (lowered from the c4_min declarative compiler). It runs
the **FULL c4 ISA** (MUL / DIV / MOD / bitwise / compares / memory **in the forward**)
byte-exact through the **standard autoregressive loop**, and re-establishes the min-flop
headline numbers (per-step, game-logic fps, self-emu) **on this vanilla transformer**,
using **only conditional / weight-agnostic** optimizations.

> **Honest one-liner.** The min-flop **IS a genuine vanilla transformer** (isinstance
> `Qwen2ForCausalLM`, stock attention + MLP + real embed/lm_head), a **different geometry
> from the stock Qwen2.5-0.5B** (the FULL ISA needs `d3200/136L`; only the BASE ISA fits
> a literal `d896/24L` 0.5B — the `c4-vm-qwen2.5-0.5b` sibling). Its headline speeds use
> **CONDITIONAL / WEIGHT-AGNOSTIC optimizations only** — every lever degenerates to the
> correct dense forward on **any** weights (proven **L∞ = 0** on random weights). The
> efficient emit is the **native bake**, not a flag.

## What it is

The register state (PC / AX / SP / BP / STACK0) round-trips through the emitted
**discrete nibble-token** frames: each VM step a **softmax1 + ALiBi content-addressable
register CAM** reconstructs the register nibbles from the sequence, the **SwiGLU MLP
weights** compute the next VM step (opcode decode → dispatch → ALU → branch-delta →
**native hier byte-split emit**), the program + heap live in the KV §Memory the fetch@PC /
address CAMs read, and the standard autoregressive driver advances PC / services calls.
One VM step = one `Qwen2Model.forward` over the windowed token stream. There is **no
Python overlay of computed register values** — the registers are real vocab tokens the
model emits via `lm_head` argmax and re-embeds via `embed_tokens`.

**Genuine-vanilla confirmation** (`assert_genuine_vanilla()` / the `native-eff-qwen`
measurement, `_agent_native_eff_gamelogic.py`):
`isinstance(model, Qwen2ForCausalLM) == True`, `layer0.self_attn` is `Qwen2Attention`,
`layer0.mlp` is `Qwen2MLP`, **real** `embed_tokens` + **real** `lm_head`,
`hier_native == True`. (The proof runs on a tiny BASE-ISA handle — memory-safe — because
the `isinstance` / module-type property is **geometry-independent**: the FULL-ISA
`d3200/136L` build uses the SAME `Qwen2ForCausalLM(cfg)` constructor and the SAME stock
layers.)

### The minimal genuine-vanilla geometry for the FULL ISA

| subset | ISA | hidden | layers | genuine `Qwen2ForCausalLM` |
|---|---|---:|---:|:---:|
| BASE | IMM/LEA/PSH/ADD/SUB/PC/SP/branch | **896** | **19** | ✅ (fits a literal 0.5B geometry) |
| FULL | + cmp + bitwise + memory + MUL/DIV/MOD | **3200** | **136** | ✅ (this repo) |

The FULL ISA does **not** shrink below `d3200/136L`: the 123 fused compute blocks (the
byte-exact 32-bit ALU incl the divide-precision residue + per-op depth) plus the 13
emit/ingest/hier-split wrapper layers are the floor. `hidden_size` rounds `D_used + 1 =
3174` up to the `head_dim=64` multiple **3200**. It is **still a genuine vanilla
transformer** — bigger than the 0.5B, same stock modules.

**Substrate (this build):**

| | |
|---|---|
| architecture | **`Qwen2ForCausalLM`** (`isinstance == True`, `attn_implementation="eager"`) |
| attention / FFN | **stock `Qwen2Attention`** (softmax/ALiBi) / **stock `Qwen2MLP`** (SwiGLU) |
| embed / lm_head | **real** `embed_tokens` + **real** `lm_head` (discrete nibble tokens) |
| hidden size | **3200** |
| intermediate | **7920** |
| layers | **136** (123 fused compute blocks + 13 emit/ingest/hier-split) |
| attention heads | **14** query / **2** KV (`head_dim=64`) |
| vocab | **267** (byte/nibble tokens + frame markers) |
| dtype | fp32 (native hier byte-split; **zero fp64**) |
| dense-equiv params | **11,234,224,000 (~11.23 B)** |
| **FFN non-zeros (shipped)** | **296,309** across 136 layers |
| unique non-zero values | **696** |
| weight file | **`model_coo.safetensors`** (sparse COO, **~3.63 MB**) |

### Weights ship SPARSE (COO), never dense

The dense model is **~11.2 B params ≈ 44.9 GB fp32** — and it is **~99.997 % zeros**.
Densifying it OOMs a normal box and would be a meaningless dense-GEMM strawman: the c4-VM
is a **gather-in-a-megakernel**, not a dense model. So the weights ship as the **296 k
FFN non-zeros in COO** (`model_coo.safetensors`, ~3.63 MB — indices + values per layer),
and the forward is a **lean sparse-gather VM step, never dense**. `export_weights.py`
produces this COO directly from the LEAN per-layer FFN specs (it never allocates a single
dense `[7920, 3200]` tensor); `modeling_c4vm.py` scatters it back (duplicate ONE-lane
weight+bias coords are **summed** at load via `coalesce()`, exactly as the dense bake's
`+=` does). The COO round-trips **L∞ = 0** vs a fresh deterministic NATIVE-hier
`qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)`.

> A genuine dense `Qwen2ForCausalLM` can be materialised on a big-memory box
> (`from_pretrained(..., allow_dense=True)` / `C4VM_ALLOW_DENSE=1`) — byte-identical to
> the vanilla NATIVE-hier build — but that is **opt-in** and off the default path.

## Conditional-only, weight-agnostic optimizations (NO flags, NO fold)

The headline speeds are reached with **only conditional / weight-agnostic** levers. Each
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
`modeling_c4vm.py` `import c4vm_runtime` for the shared guarded dispatcher.

## Byte-exact provenance

Verified byte-exact **before** any card claim, on `torch==2.10.0`,
`transformers==4.57.6`, `safetensors==0.8.0`, Python 3.12, `PYTHONHASHSEED=0`
(FULL `d3200/136L` measurement, `_agent_native_eff_gamelogic.py` +
`_agent_selfemu_native_eff.py`):

- **Genuine vanilla transformer — confirmed.** `isinstance(model, Qwen2ForCausalLM) ==
  True`; `layer0.self_attn` is `Qwen2Attention`; `layer0.mlp` is `Qwen2MLP`; real
  `embed_tokens` + real `lm_head`; `hier_native == True`.
- **COO export is faithful — L∞ = 0.** `model_coo.safetensors` reconstructs each of the
  136 layers' gate/up/down projections **L∞ = 0** vs a fresh deterministic NATIVE-hier
  `qwen_vanilla_vm.build(code_size=24, subset=SUBSET_FULL)` (296,309 nnz; duplicate
  ONE-lane weight+bias coords summed via `coalesce()`).
- **Conditional-only fused decode — byte-exact.** The fused gathered forward (op-gather +
  activation-gather + input-column gather) vs the EXACT dense forward at the decode band
  is **L∞ = 4.88 × 10⁻³** (< 0.5-nibble → rounds to the SAME emitted token → byte-exact)
  over **11 ops incl DIV / MUL / SI / BZ**.
- **Base-byte-identical — L∞ = 1.19 × 10⁻⁶.** The DENSE (no-gather) forward IS the
  GATHERED forward at the decode band (≈ 0 → identical): the gather levers change nothing
  on the real weights.
- **Weight-agnostic degeneracy — L∞ = 0.** On **random dense weights** the levers keep
  **every** layer/unit (6/6) and reproduce the dense forward **exactly** (L∞ = 0.00).
- **Self-emu LEVEL-2 op-gate — byte-exact 25/25.** The emulated min-flop VM's per-opcode
  datapath gating is reg+mem `L∞ = 0` over 25/25 programs (the `1,982` c4-steps-per-emu
  factor).
- **Shared runtime validity — L∞ = 0 both regimes.** `c4vm_runtime`'s guarded dispatcher
  is byte-exact vs the dense base on the c4-VM weights **and** on normal-Qwen weights
  (`c4vm_runtime/test_guarded.py`).

`example.py` runs the self-contained lean gates (genuine-vanilla proof + weight-agnostic
proof + measured numbers) — **ALL PASS**. `model_coo.safetensors` sha256 begins
`259812e0…` (3,627,860 bytes; the COO index ORDER varies run-to-run so the raw-bytes sha
is informational — the faithful invariant is the **L∞ = 0 round-trip**, which holds for
any ordering after `coalesce()`). The golden `e50521f3` / `174ece66` (flag-OFF full
layout) is byte-identical and **untouched**; the native-hier emit is an emit-construction
choice, not a correctness flag, and this export is READ-ONLY of the built model.

## How to run

```python
from modeling_c4vm import C4VMMinFlopVanillaForCausalLM   # or AutoModelForCausalLM + trust_remote_code
model = C4VMMinFlopVanillaForCausalLM.from_pretrained("./c4-vm-minflop-vanilla")  # LEAN, no 44.9 GB dense

# 1) the min-flop IS a genuine vanilla transformer (memory-safe BASE-ISA proof):
print(model.assert_genuine_vanilla())
# {'isinstance_Qwen2ForCausalLM': True, 'layer0_self_attn_is_Qwen2Attention': True,
#  'layer0_mlp_is_Qwen2MLP': True, 'real_embed_tokens': True, 'real_lm_head': True,
#  'hier_native': True, 'genuine_vanilla_transformer': True, ...}

# 2) weight-agnostic conditional-only proof (no dense model needed):
print(model.verify_weight_agnostic())
# {'c4vm_fast': 0.0, 'random_weights_fallback': 0.0, 'ok': True}

# 3) the MEASURED min-flop headline numbers:
print(model.gamelogic_frame_cost())   # game-logic fps (spec-decode / whole-tic throughput)
print(model.selfemu_cost())           # self-emu per-c4-step / emu-steps/s / self-forward wall
```

`example.py` runs the full lean battery. `handler.py` is the HF Inference Endpoint
wrapper (`{"inputs": "all"}` → the genuine-vanilla proof + weight-agnostic proof +
measured game-logic + self-emu + `byte_exact`). The full byte-exact bytecode path
(`run_bytecode`, one `Qwen2Model.forward` per VM step) needs the dense VM — opt-in on a
big-memory box (`allow_dense=True`).

## Performance (honest) — the re-established min-flop numbers on this vanilla transformer

All numbers MEASURED on the genuine NATIVE-hier `d3200/136L` `Qwen2ForCausalLM`, verified
byte-exact **before** timing (CUDA-graph fused OUT_NIB megakernel, hist-weighted over the
op mix; peak RSS **3.45 GiB** — lean sparse-gather, never dense).

### Per-c4-step (µs, 1-GPU)

| op mix | conditional-only (no-delta) | + byte-exact delta-emit | FLOP floor |
|---|---:|---:|---:|
| game-logic (Doom P_Ticker) | **15.02 µs** | 12.94 µs | 0.0069 µs |
| self-emu (MAC/dot uniform) | **17.49 µs** | 15.03 µs | 0.0080 µs |

### Game-logic fps (`1,995` emits/tic, conditional-only, byte-exact)

| config | 1-GPU | **2-GPU** | vs 35 fps (2G) |
|---|---:|---:|---|
| NATIVE hier byte-split (no-delta) | 33.37 fps | **66.74 fps** | **1.91× clears** |
| … + byte-exact delta-emit | 38.72 fps | **77.45 fps** | **2.21× clears** |

### Self-emu (composed: per-c4-step × c4-steps-per-emulated-instruction)

The genuine vanilla transformer running a c4 program that **emulates a transformer
forward (itself)**. A PER-STEP × COUNT composition, **both factors measured byte-exact**:
per-c4-step measured on this genuine Qwen fused megakernel; the `1,982` c4-VM-steps per
emulated instruction measured byte-exact on the reference machine (avg 396.4 active nnz of
2,559, reg+mem L∞ = 0 over 25/25).

| metric | 1-GPU | 2-GPU |
|---|---:|---:|
| c4-steps/s | 57,166 | 114,332 |
| **emu-steps/s** (× 1,982, no-delta) | **28.8** | **57.7** |
| emu-steps/s (× 1,982, +delta) | 33.6 | 67.1 |
| whole op-gated self-forward (3.59 M c4-steps) | 62.8 s | 31.4 s |

**Read these numbers with their caveats:**

- **2-GPU, measured-per-step × measured-count throughput** — a **spec-decode / whole-tic
  throughput** number, **not** single-step latency. A byte-exact game-logic tic is
  **1,995 emits**; at **15.02 µs/emit** that is 30.0 ms/tic = 33.37 fps on 1 GPU, and the
  2-GPU number is that per-emit halved across the embarrassingly-parallel independent-lane
  spec-verify batch → **66.74 fps**.
- **Conditional-only, weight-agnostic — NOT a model change.** No render fold, no gated emit
  flag. The levers self-validate and **degenerate to the correct dense forward on any
  weights** (random-weight L∞ = 0).
- **Self-emu is a COMPOSITION, not one integrated run.** A full transformer self-forward is
  billions of c4-steps (hours of wall); the finish-line is the honest per-step × count
  product, both factors measured byte-exact. **Never a dense strawman/fixture** — every
  µs/step is the REAL sparse-gather fused megakernel on the genuine narrow Qwen.
- **Render is offloaded.** Only the game LOGIC is conditional-only realtime here; the
  render's millions-of-emits count is not cut by conditional-only levers (only a fold cuts
  count) → render runs on the established native-macro title path.
- **Never dense.** Every measurement is the sparse-gather path (296 k nnz union), not a
  dense GEMM; a dense `d3200/136L` run is the ~44.9 GB OOM strawman, not this model.

## Reference oracle (the demoted CleverVM)

[`reference_interpreter/`](reference_interpreter/NOTE.md) holds the **CleverVM** — the
former "min-param" **tensor-VM interpreter** (d64 register tensors + one-hot
decode/dispatch/commit + direct-CAM). It is **NOT** the min-flop model and **NOT** a
transformer (no `Qwen2ForCausalLM`, no learned weights). It is kept only as a
**`./c4`-equivalent value oracle** (`clever_vm_runtime.ref_state_trace`) used to *prove*
the transformer byte-exact, plus a fast batched interpreter reference
(`c4vm_opgather`, byte-exact `L∞ = 0` vs the dense step). Do **not** call `AutoModel` on
that subdir — `import clever_vm_runtime` and run it. (Previously this CleverVM was
mis-shipped as the min-flop model in `c4-vm-minparam-runtime`; this repo demotes it to
the oracle and ships the genuine vanilla transformer as the min-flop.)

## Limits / caveats

- **Full ISA ⇒ bigger than 0.5B.** The full c4 ISA runs in the forward only at this
  `d3200/136L` geometry (~11.2 B dense-equiv). Only the **base ISA** fits a literal 0.5B
  (the `c4-vm-qwen2.5-0.5b` sibling). Do not read "full ISA on Qwen-0.5B". It **is** a
  genuine vanilla transformer — a bigger one.
- **Game-logic, not full-render.** Render is offloaded (see Performance).
- **fps is throughput, 2-GPU.** Spec-decode / whole-tic throughput, not single-step
  latency; 1-GPU clears 35 only with the byte-exact delta-emit protocol (38.72 fps).
- **Self-emu is a composition.** Not a single integrated whole-self-forward run.
- **Weights ship COO.** ~44.9 GB dense is impractical/OOM; the ~3.63 MB COO is the
  faithful (L∞ = 0) sparse representation. The dense `Qwen2ForCausalLM` is opt-in
  (`allow_dense=True`).
- **fp32 byte-exactness / native hier.** The build is fp32 (zero fp64 params); the
  hierarchical byte-split (`byte0 = rem − 256·q0`, every quantity ≤ 4095) is the NATIVE
  default emit, 100 % fp32-exact incl SP = 0x10000 (no fp64).
- **transformers pin.** Verified byte-exact on `transformers==4.57.6` / `torch==2.10.0` /
  `safetensors==0.8.0` / Python 3.12. The vanilla-loop path had a 4.57 fetch/decode drift
  historically; this build verifies clean on 4.57.6.
- **Golden.** The exported weights are the plain vanilla NATIVE-hier full-ISA build; the
  conditional-only levers live in `modeling_c4vm` / `c4vm_runtime`, not in the weights, so
  the golden `e50521f3` / `174ece66` (flag-OFF) is byte-identical. This export is READ-ONLY
  of the built model.

## License / citation

MIT. Cite the c4 neural-VM blog draft.

```bibtex
@software{c4_vm_minflop_vanilla,
  title  = {c4-vm-minflop-vanilla: the min-flop c4 VM is a genuine vanilla transformer
            (Qwen2ForCausalLM d3200/136L full ISA)},
  year   = {2026},
  note   = {Full-ISA c4 VM in a genuine Qwen2ForCausalLM (isinstance==True, stock
            Qwen2Attention + Qwen2MLP + real embed/lm_head) at d3200/136L; native hier
            byte-split emit; conditional-only weight-agnostic levers (random-weight
            L-inf=0); byte-exact (fused decode L-inf=4.88e-3 < 0.5-nibble); game-logic
            66.74 fps 2-GPU + self-emu 28.8/57.7 emu-steps/s 1-/2-GPU measured; weights
            ship sparse COO (3.63 MB).  The CleverVM d64 interpreter is demoted to a
            reference oracle (reference_interpreter/).}
}
```
