# Canonical llmvm models (three; decided 2026-11-18, d3200 removed 2026-11-23)

Rules: everything 32-bit; every number measured end to end; each model gets a vanilla
implementation (a stock Qwen2 decoder, mostly zeros); every model runs the full c4 ISA,
self-hosts (on-machine compile via its system-prompt compiler), self-emulates, uses the
35-byte-token step frame, and fits inside named standard LLM hosts (novel configs
allowed — listed per model below). All Hugging Face repos are private for now.
*[draft additions 2026-11-19 — AI-written, pending review]*

Zoo fits (model_subsets/host_fit, measured 2026-11-18): **fp64** → ProtGPT3-MSA 21.0M
(1,268 dims needed), Supra2-Medium-Instruct 25.4M, Viveka-34M, baby-llama-58m, TIPO-100M;
**fp32** → APT3-275M-Base 275.7M (4,143 dims), YuE-s2-1B-general, Ouro-2.6B; **0.5B** →
is the Qwen2.5-0.5B config itself at target FFN 4,864 (at today's FFN 17,534 the smallest
known hosts are ~7.07–7.09B: codium-bd-coder-v2-lora, Step-Audio-2-mini, gte-Qwen2-7B);
**d3200 gamelogic** → no host in the top-10k zoo (136 layers deep, 11.23B dense).

| # | model | Hugging Face | what it is | status |
|---|---|---|---|---|
| 1 | **llmvm-qwen2.5-0.5b** (canonical) | `alexlitz/llmvm-qwen2.5-0.5b` | the whole c4 ISA, full 32-bit, byte-exact, in a stock `Qwen2ForCausalLM` with Qwen2.5-0.5B's exact config. **No qualifying base exists yet.** The previously named base (fp32 d896/24L, `fp32_unified24` / `fp32_fullisa_monolith`) is a per-step ALU/fetch oracle: a host shadow interpreter owns PC/AX/SP/BP/stack/memory, re-seeds the frame each step, injects code, IMM, memory values and the divide reciprocal via `inputs_embeds = embed + overlay`, runs with a bidirectional mask, and applies the state transition itself with an 8-bit mask. Its `used_inputs_embeds=False` witness is hard-coded and false. **Step = 35 byte tokens** (5 registers × marker+4 bytes, MEM marker + 4+4 bytes, STEP_END). | to do: (1) FFN 17,534 → ≤ 4,864 (move the divide's two LUT-multiply stages onto the sequence axis); (2) one combined model through the genuine loop for all ops (no host-built embeddings, no host Rq); (3) nibble 46-token frame → 35-token byte frame |
| 2 | llmvm-fp64 | `alexlitz/llmvm-fp64` | min-param, one float64 per value; compiler as system prompt; self-hosts | uploaded; runtime partly arithmetic shortcuts; vanilla fp64 Qwen2 build to add |
| 3 | llmvm-fp32 | `alexlitz/llmvm-fp32` | min-param in float32 half-limbs (runs in WebGPU); census 332 stored / 2,418 unrolled (+I/O head 412/2,498); 956,992 dense as a vanilla d64/32L decoder; smallest zoo host APT3-275M; **self-hosts** (on-machine cc, bytecode identical to host compiler) | packaged + verified 88/88 on branch `release/llmvm-fp32`, not yet uploaded; vanilla build to add |

**Memory on llmvm-fp64 / llmvm-fp32** *[draft — AI-written, pending review; 2026-11-24]*: both store memory in one designed CAM cell (10 stored weights; the byte-addressed variant is the same kind of cell over bytes). Its read semantics — the latest write to an address wins, and a never-written address reads 0 — come from the cell's code (exact address match, then a hard argmax that takes the last matching row, else 0), not from a softmax over those weights: read as a literal softmax, the cell averages duplicate writes (5 then 7 → 6.0) and returns a wrong row's value on a miss (5, not 0). Evidence: `docs/PROOF_OPTIMIZATIONS.md` (O1′), `docs/PROOF_BYTE_MEMORY.md` ("The softmax and the latest-wins margin"); see also the `[^mem]` note in `docs/FEATURE_MATRIX.md`. This does not apply to llmvm-qwen2.5-0.5b, whose memory is attention over emitted MEM rows in its stock weights.

The #923 token pipeline is a measured per-token FIT, not a runnable model: its cross-token hand-off (`kv_gather`) carries float scratch from one token's last layer to the next token's first layer, which a real decoder can only do through emitted tokens. It is not the base.

Not canonical: **llmvm-qwen2-doom-gamelogic (d3200) — removed 2026-11-23 by user decision: fails the 32-bit rule through its genuine forward (37/76 on real Doom operand states), 8-bit memory, host-driven; see `D3200_GLOGIC_FPS_2026_11_21.md`**; llmvm-minimal and llmvm-minparam-runtime (8-bit), the 8-bit 0.5B base-ISA build
(deleted), the purpose-built Qwen2 Doom model (retired), the 1096 compiler-DSL model (retired),
the nibble VM (legacy; carries the measured Doom title result).
