# Canonical llmvm models (decided 2026-11-18)

Rules: everything 32-bit; every number measured end to end; each model gets a vanilla
implementation (a stock Qwen2 decoder, mostly zeros). All Hugging Face repos are private for now.

| # | model | Hugging Face | what it is | status |
|---|---|---|---|---|
| 1 | **llmvm-qwen2.5-0.5b** (canonical) | `alexlitz/llmvm-qwen2.5-0.5b` | the whole c4 ISA, byte-exact, in a stock `Qwen2ForCausalLM` with Qwen2.5-0.5B's exact config (hidden 896, FFN 4,864, 24 layers, 14q/2kv, head 64), mostly zeros | redesign in progress: the two wide divide-multiply stages (17,280 / 15,360 FFN units) move onto the sequence axis (~2,160 units); then repack + byte-exact gate |
| 2 | llmvm-fp64 | `alexlitz/llmvm-fp64` | min-param, one float64 per value; compiler as system prompt; self-hosts | uploaded; runtime partly arithmetic shortcuts; vanilla fp64 Qwen2 build to add |
| 3 | llmvm-fp32 | `alexlitz/llmvm-fp32` | min-param in float32 half-limbs (runs in WebGPU) | placeholder; vanilla build to add |
| 4 | llmvm-qwen2.5-0.5b-tokens | `alexlitz/llmvm-qwen2.5-0.5b-tokens` | the token pipeline: fits stock 0.5B dims per token (d 411, FFN 1,124, ≤24 L) | placeholder; its divide takes 1/b from the host (stated) |
| 5 | llmvm-qwen2-doom-gamelogic | `alexlitz/llmvm-qwen2-doom-gamelogic` | stock Qwen2 geometry at hidden 3,200 × 136 layers; Doom game logic without render folding; measured self-emulation | held until its fps is measured end to end |

Not canonical: llmvm-minimal and llmvm-minparam-runtime (8-bit), the 8-bit 0.5B base-ISA build
(deleted), the purpose-built Qwen2 Doom model (retired), the 1096 compiler-DSL model (retired),
the nibble VM (legacy; carries the measured Doom title result).
