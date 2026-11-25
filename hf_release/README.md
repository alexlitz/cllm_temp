# c4-VM — a byte-exact C virtual machine in a transformer's weights (release index)

Five HuggingFace model repos + a shared runtime package + a live Space, all built from
the same **c4 neural virtual machine**: a real C VM whose datapath (opcode decode →
dispatch → ALU → branch → register emit) is placed **by hand into a transformer's
weights** — no training. Each repo is a self-contained HF model directory (config +
weights + `trust_remote_code` modeling + handler + example + card + staged push).

## Hugging Face names (all PRIVATE, created 2026-11-18)

| local folder | Hugging Face repo | family | state |
|---|---|---|---|
| `c4-vm-minflop` | `alexlitz/llmvm-fp64` | min-param | uploaded (renamed from llmvm-minflop); card refreshed locally 2026-11-23, not re-uploaded |
| `c4-vm-minflop-fp32` (branch `release/llmvm-fp32`) | `alexlitz/llmvm-fp32` | min-param (fp32 half-limbs) | packaged, not uploaded; proposed card update in `llmvm-fp32-card-2026-11-23.patch` |
| `c4-vm-minimal` | `alexlitz/llmvm-minimal` | hand-built teaching VM (8-bit) | uploaded |
| `c4-vm-minparam-runtime` | `alexlitz/llmvm-minparam-runtime` | min-param (8-bit) | uploaded |
| `c4-vm-qwen2.5-0.5b` | (not released: 8-bit; rule = everything 32-bit) | LLM-shaped (Qwen2, 8-bit) | deleted from HF 2026-11-18 |
| `llmvm-qwen2.5-0.5b` | `alexlitz/llmvm-qwen2.5-0.5b` | LLM-shaped (stock Qwen2.5-0.5B config, unmodified) | **v2 prepared locally 2026-11-25 (`release/prep-2026-11-25`), not uploaded** (HF repo is still the placeholder); see `UPLOAD_CHECKLIST.md` |
| `c4-vm-doom-realtime` | (retired 2026-11-18: purpose-built Doom model dropped; min-flop is the Doom path) | LLM-shaped (Qwen2) | HF repo deleted |
| `c4-vm-gamelogic-realtime` | (retired 2026-11-23: removed from the canonical set — its step is wrong on values above one byte through the genuine forward; see `c4_release/docs/D3200_GLOGIC_FPS_2026_11_21.md`) | LLM-shaped (Qwen2) | not released |
| `space` | `alexlitz/llmvm-demo` (Space) | — | placeholder |

The public code repo will be `github.com/alexlitz/llmvm` (one repo; Doom is built from id's
source downloaded at build time).

## The model repos

| repo | substrate | one-line honest descriptor |
|---|---|---|
| [`c4-vm-qwen2.5-0.5b`](./c4-vm-qwen2.5-0.5b) | stock **Qwen2.5-0.5B** (d896 / 24L, genuine `Qwen2ForCausalLM`) | Base ISA in the *exact* released 0.5B **geometry** (8-bit machine, `inputs_embeds` driver — host-driven per step, see caveat above): per-step arithmetic byte-exact in `model.forward`. Golden `069cc32f`. Not released (8-bit). |
| [`c4-vm-doom-realtime`](./c4-vm-doom-realtime) | **d3200 / 131L** full-ISA vanilla Qwen (`Qwen2ForCausalLM` geometry) | **HELD (not pushed) until measured end to end.** Byte-exact Doom **gameplay** (host-driven per step — see caveat above; earlier projection: 36.28 fps 2-GPU, 42.09 with delta-emit) via **weight-guarded** render superinstructions + fp32-exact hier-split emit — a **model change**, self-validating. Weights ship **sparse COO** (~3.84 MB). |
| [`c4-vm-gamelogic-realtime`](./c4-vm-gamelogic-realtime) | **d3200 / 136L** native-efficient vanilla Qwen (`Qwen2ForCausalLM` geometry) | **HELD (not pushed) until measured end to end.** Byte-exact Doom **game-logic** (driver-assisted per step — overlays + host store log; see caveat above; earlier projection: 66.74 fps 2-GPU, 77.45 with delta-emit) via **conditional-only weight-agnostic** optimizations (op-gather / activation-sparse / COO-input-gather) — **no render fold, no gated flag**; render offloaded. Weights ship **sparse COO** (~3.63 MB). |
| [`llmvm-qwen2.5-0.5b`](./llmvm-qwen2.5-0.5b) | stock-config **Qwen2.5-0.5B** `Qwen2ForCausalLM` (896 / 24L / FFN 4,864 / tied, 494,032,768 parameters, 915,996 non-zero in v2) | The canonical model. Program as prompt tokens, one 35-token frame per VM step, plain greedy loop on `input_ids` only; all state in emitted tokens. v2: 88/88 on the C sample through the package loop; 1,096/1,096 corpus token streams on the research lean runner (1,082 plain + 14 with compaction). Slow, context-limited to 32,768 positions without compaction, reads older than ~12K tokens fail, divide not invariant to adversarial float orders, unsigned DIV/MOD, no I/O; no self-hosting or Doom claimed. Weights ship as a 1.67 MB sparse file + deterministic build-from-code. |
| [`c4-vm-minflop`](./c4-vm-minflop) | hand-built **min-flop** machine (fp64-whole) | Self-contained. The **system prompt is a C compiler** that runs on the machine; chat interface + byte tokenizer. Full corpus 1096/1096 with a per-step state trace (84,908 steps); self-emulation to depth 3; Doom verified to its title frame as 47 linked segments with driver-side memory shim and I/O (not one continuous run). CPU, ~800 steps/s. |
| [`c4-vm-minflop-fp32`](./c4-vm-minflop-fp32) | hand-built **min-flop** machine, **fp32 half-limb** datapath (every value < 2¹⁷, no fp64 anywhere) | Same machine/compiler as the fp64 repo on a pure-fp32 datapath. Self-contained; chat + byte tokenizer. 88/88 corpus sample byte-exact. CPU, ~30–60 steps/s. Census (measured): 2,418 unrolled / 332 stored nnz (31-op), 2,498/412 with the I/O head. |
| [`c4-vm-minimal`](./c4-vm-minimal) | hand-built **hidden-256** pure-forward transformer | The pedagogical VM: one VM step = one `model.forward`, ~800 nonzero weights. Runs tiny C programs byte-exact vs the `./c4` golden. |
| [`c4-vm-minparam-runtime`](./c4-vm-minparam-runtime) | **d64** tensor-VM | The min-param CleverVM — a **reference RUNTIME, NOT a `transformers` model** (no `Qwen2ForCausalLM`, no `AutoModel`): registers are fp32 tensors, dispatch is a one-hot commit, memory is a softmax1-CAM. Byte-exact per-step machine state vs `./c4`. |

## Shared

- [`c4vm_runtime/`](./c4vm_runtime) — the importable **weight-guarded self-validating**
  runtime (guarded FFN dispatcher: shared-gate GEMM, activation-gather / narrow-emit /
  COO-gather / render-fold guards) that the four `modeling_c4vm.py` files import. Single
  source of truth; no per-repo kernel copies. `test_guarded.py` proves L∞ = 0 on **both**
  the c4-VM weights (fast) and normal-Qwen weights (dense fallback).
- [`space/`](./space) — a **live HF Space** (Gradio / Docker, GPU-capable): pick a
  version → run a C program byte-exact, render a small c4-VM fixed-point Mandelbrot, or
  show Doom / game-logic fps once measured end to end. Runs the **light** models live (minimal +
  minparam); references the heavy ones.
- [`CONVENTIONS.md`](./CONVENTIONS.md) — the per-repo layout + card spec every repo follows.
- [`push_all.sh`](./push_all.sh) — the master **staged** push script (calls each repo's
  `push.sh` + the Space; review + `export HF_NAMESPACE=…` then run — **not** executed here).

## Honest caveats (read before believing any headline)

These apply across the release (CONVENTIONS §4–5):

- **No shipped Qwen2 build is autonomous (audited 2026-11-18).** In every
  Qwen2-shaped repo here, a Python **driver** owns part of the VM state per step: it
  re-seeds register frames, injects code/IMM/memory/reciprocal values via
  `inputs_embeds` overlays or role-tagged residuals, keeps the store log / call stack,
  and/or applies the state transition itself (often at 8-bit width). The transformer
  computes the per-step ALU/fetch arithmetic byte-exactly; **state carriage across steps
  is host-side**. A genuinely autonomous (causal, token-input, in-model reciprocal,
  32-bit) build is in progress (`autonomous/qwen05b-base`); until it lands, do **not**
  claim any shipped build "runs C by itself".
- **Weight-guarded, not "gated".** The doom / gamelogic fast paths **inspect the actual
  weights/activations, PROVE byte-exactness, and take the fast path only if the proof
  holds** — else the correct dense/unfolded fallback runs. Inference is **valid on ANY
  weights** (correct dense fallback on stock Qwen) and **fast on the c4-VM weights**.
  There is no `C4_*` env flag deciding correctness.
  - `c4-vm-doom-realtime` is nevertheless a **MODEL CHANGE**: render superinstructions
    (opcodes 50–54) + a re-baked fp32-exact emit. Framed as guards, it self-validates,
    but it is **not** a runtime trick on unchanged stock weights (pure-unchanged-weights
    ceiling ≈ **0.0136 fps**).
  - `c4-vm-gamelogic-realtime` is **conditional-only weight-agnostic**: every lever
    degenerates to the correct dense forward on any weights (**random-weight L∞ = 0**),
    and the efficient emit is the **native bake**, not a flag.
- **d3200 ≠ 0.5B.** The **full** Doom ISA (MUL/DIV/MOD/bitwise/compares/memory in the
  forward) runs only at the **d3200 / 131–136L** geometry — **bigger than a literal
  0.5B**. The whole ISA also runs in a Qwen2 with the 0.5B's hidden size and depth but a
  3.6x wider FFN (the full-ISA monolith, not yet packaged), but Doom on that shape runs at ~0.014 fps. Do **not** read "Doom realtime on
  Qwen-0.5B".
- **fps is spec-decode / whole-frame-batch throughput** (measured-per-step ×
  measured-emit-count, 2-GPU = the 1-GPU per-step halved across the independent-lane
  batch), **not** single-step latency.
- **min-param is not a Qwen forward.** `c4-vm-minparam-runtime` is a tensor-VM
  **interpreter** shipped as a reference runtime — no `AutoModel` / `Qwen2ForCausalLM`.
- **Never dense.** The c4-VM is a **~0.003 %-nnz gather-in-a-megakernel**, not a dense
  model. The heavy builds ship **sparse COO** (~3.6–3.8 MB); a dense d3200 build is the
  ~45 GB OOM strawman, and every fps/memory number uses the sparse-gather path.
- **Pins.** All repos verify byte-exact on `transformers==4.57.6` / `torch==2.10.0` /
  `safetensors==0.8.0` / Python 3.12, `PYTHONHASHSEED=0`. The vanilla-loop path had a
  4.57 fetch/decode drift historically; these builds verify clean on 4.57.6.
- **Golden untouched.** All exports are **READ-ONLY** of the built model; the golden
  state-dict fingerprints `e50521f3` / `174ece66` / `1c04c3fd` / `069cc32f` stay
  byte-identical (no build-path file is modified by packaging).

## Push (staged)

```bash
export HF_NAMESPACE=youruser      # your HF user or org
# review each repo's push.sh + space/push_space.sh first, then:
bash push_all.sh                  # calls every repo's push.sh + the Space (staged)
```

## License

MIT. Cite the c4 neural-VM blog draft.
