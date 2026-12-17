# Canonical llmvm models (three; decided 2026-11-18, d3200 removed 2026-11-23; refreshed 2026-11-25)

Rules: everything 32-bit; every number measured end to end; each model gets a vanilla
implementation (a stock Qwen2 decoder, mostly zeros); every model runs the full c4 ISA,
self-hosts (on-machine compile via its system-prompt compiler), self-emulates, uses the
35-byte-token step frame, and fits inside named standard LLM hosts (novel configs
allowed — listed per model below). All Hugging Face repos are private for now.
*[draft additions 2026-11-19 — AI-written, pending review]*

Zoo fits (model_subsets/host_fit, measured 2026-11-18): **fp64** → ProtGPT3-MSA 21.0M
(1,268 dims needed), Supra2-Medium-Instruct 25.4M, Viveka-34M, baby-llama-58m, TIPO-100M;
**fp32** → APT3-275M-Base 275.7M (4,143 dims), YuE-s2-1B-general, Ouro-2.6B; **0.5B** →
is the Qwen2.5-0.5B config itself (v2 runs in the stock FFN width of 4,864, e.g. L9 uses 2,105 units, `REBUILD_05B_V2.md` §1; the 11-18 figure of FFN 17,534 belonged to the retired d896 oracle);
**d3200 gamelogic** (retired 2026-11-23) → no host in the top-10k zoo (136 layers deep, 11.23B dense).

| # | model | Hugging Face | what it is | status (2026-11-25) *[draft — AI-written, pending review]* |
|---|---|---|---|---|
| 1 | **llmvm-qwen2.5-0.5b** (canonical) | `alexlitz/llmvm-qwen2.5-0.5b` | The c4 VM in a stock `Qwen2ForCausalLM` with Qwen2.5-0.5B's exact config (494,032,768 dense; **v2: 915,996 non-zero, sha `8306321d`**). Causal; `input_ids` only; literal generate loop. **Step = 35 byte tokens** (5 registers × marker + 4 bytes, MEM marker + 4 + 4 bytes, STEP_END). Memory is attention over the model's own emitted MEM rows. Builder `c4_min/autonomous_qwen05b_divmod_endpark.py` (`build()` = v2). | **Whole ISA except I/O, including in-frame radix-16 DIV/MOD.** Corpus 1,096/1,096 (v1, package loop; v2: 1,082/1,088 uncompacted + compaction). v2 package prepared, **not uploaded**. Open: divide summation-order counterexample; >12K-token live-read limit; I/O, self-host, emulation and Doom are in progress. Details: `REBUILD_05B_V2.md`, `FEATURE_MATRIX.md` |
| 2 | llmvm-fp64 | `alexlitz/llmvm-fp64` | min-param, one float64 per value; compiler as system prompt; self-hosts | uploaded (v1, proven for the first 524,285 steps). **`hf_release/c4-vm-minflop-v2`** (SP/BP wrap, no step bound) built and gated; **swap pending owner** (`FIX_FP64_HORIZON.md`). Doom boot→HALT verified in one process |
| 3 | llmvm-fp32 | `alexlitz/llmvm-fp32` | min-param in float32 half-limbs (runs in WebGPU); census 332 stored / 2,418 unrolled (+I/O head 412 / 2,498); 956,992 dense as a vanilla d64/32L decoder; **self-hosts** | packaged and verified 88/88 on `release/llmvm-fp32` (staged on `release/prep-2026-11-25`), not yet uploaded. Composed step PROVEN for every number of steps |
| (variant) | llmvm-mixed | — (local only, not uploaded) | **variant of llmvm-fp32, not a canonical model**: fp32 half-limbs everywhere except MUL/SHL, SHR and DIV/MOD, which use the llmvm-fp64 machine's own cells; a distinct machine from llmvm-fp64 *[draft — AI-written, pending review]* | package `hf_release/c4-vm-minflop-mixed` (88/88 corpus sample); composed step PROVEN for opcodes 0–33, 38, 39 (`rt2-mixed-step-z3-s{0..3}of4` + `rt2-mixed-units`); frame network in progress (`LLMVM_MIXED.md`) |

Earlier bases named for model 1 do not qualify: the fp32 d896/24L `fp32_unified24` /
`fp32_fullisa_monolith` was a host-shadow oracle (host-owned state, `inputs_embeds` overlays,
bidirectional mask). Its to-do list (FFN ≤ 4,864, a genuine loop, a 35-token frame) is met by
the END-park builder above.

**Memory on llmvm-fp64 / llmvm-fp32** *[draft — AI-written, pending review; 2026-11-24]*: both store memory in one designed CAM cell (10 stored weights; the byte-addressed variant is the same kind of cell over bytes). Its read semantics — the latest write to an address wins, and a never-written address reads 0 — come from the cell's code (exact address match, then a hard argmax that takes the last matching row, else 0), not from a softmax over those weights: read as a literal softmax, the cell averages duplicate writes (5 then 7 → 6.0) and returns a wrong row's value on a miss (5, not 0). Evidence: `docs/PROOF_OPTIMIZATIONS.md` (O1′), `docs/PROOF_BYTE_MEMORY.md` ("The softmax and the latest-wins margin"); see also the `[^mem]` note in `docs/FEATURE_MATRIX.md`. This does not apply to llmvm-qwen2.5-0.5b, whose memory is attention over emitted MEM rows in its stock weights.

The #923 token pipeline is a measured per-token FIT, not a runnable model: its cross-token hand-off (`kv_gather`) carries float scratch from one token's last layer to the next token's first layer, which a real decoder can only do through emitted tokens. It is not the base.

Not canonical: **llmvm-qwen2-doom-gamelogic (d3200) — removed 2026-11-23 by user decision: fails the 32-bit rule through its genuine forward (37/76 on real Doom operand states), 8-bit memory, host-driven; see `D3200_GLOGIC_FPS_2026_11_21.md`**; llmvm-minimal and llmvm-minparam-runtime (8-bit), the 8-bit 0.5B base-ISA build
(deleted), the purpose-built Qwen2 Doom model (retired), the 1096 compiler-DSL model (retired),
the nibble VM (legacy; carries the measured Doom title result).
