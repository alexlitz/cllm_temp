# Canonical llmvm models (decided 2026-11-18)

Rules: everything 32-bit; every number measured end to end; each model gets a vanilla
implementation (a stock Qwen2 decoder, mostly zeros). All Hugging Face repos are private for now.

| # | model | Hugging Face | what it is | status |
|---|---|---|---|---|
| 1 | **llmvm-qwen2.5-0.5b** (canonical) | `alexlitz/llmvm-qwen2.5-0.5b` | the fits-0.5B whole-ISA **token pipeline** (#923: full 32-bit, per token d 460 ≤ 896, FFN 1,052 ≤ 4,864, ≤ 24 layers, RoPE + plain softmax + BOS sink), assembled into a stock `Qwen2ForCausalLM` with Qwen2.5-0.5B's exact config, 35-token step frame | assembly in progress. Gaps being fixed: (1) divide 1/b written by the host → wire the in-model reciprocal sink head; (2) custom float64 block runner → real model forward; (3) cross-token hand-off is a Python `kv_gather` → real attention; (4) variable tokens/step → the 35-token frame |
| 2 | llmvm-fp64 | `alexlitz/llmvm-fp64` | min-param, one float64 per value; compiler as system prompt; self-hosts | uploaded; runtime partly arithmetic shortcuts; vanilla fp64 Qwen2 build to add |
| 3 | llmvm-fp32 | `alexlitz/llmvm-fp32` | min-param in float32 half-limbs (runs in WebGPU) | placeholder; vanilla build to add |
| 4 | llmvm-qwen2-doom-gamelogic | `alexlitz/llmvm-qwen2-doom-gamelogic` | stock Qwen2 geometry at hidden 3,200 × 136 layers; Doom game logic without render folding; measured self-emulation | held until its fps is measured end to end |

The d896 single-forward full-ISA build (FFN 17,534; host-built embeddings, host-supplied Rq) is a research artifact, superseded by #1.

Not canonical: llmvm-minimal and llmvm-minparam-runtime (8-bit), the 8-bit 0.5B base-ISA build
(deleted), the purpose-built Qwen2 Doom model (retired), the 1096 compiler-DSL model (retired),
the nibble VM (legacy; carries the measured Doom title result).
