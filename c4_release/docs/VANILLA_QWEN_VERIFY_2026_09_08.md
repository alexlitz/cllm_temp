# The draft→verify VERIFIER is now a GENUINE vanilla Qwen2ForCausalLM forward

**2026-09-08 · branch `vanilla-verify-pipeline`** (off `doom-sparsevm-close`).
Files: `c4_min/vanilla_specverify.py`, `c4_min/vanilla_verify_cli.py`,
`c4_min/vanilla_verify_doom.py`, fix in `c4_min/qwen_vanilla_vm.py`.
Off the golden build path (`neural_vm/` + `tools/_isa_golden_hash.py` untouched;
golden `174ece66` / `e50521f3` unchanged; `C4_HIER_BYTESPLIT` stays default-OFF).

## Why this exists

The draft→verify pipeline VERIFIED with a bespoke tensor VM (`Fp32LimbFullISAVM` /
the half-limb `seg_verify` in the C drivers), and the FULL-ISA fps figures (36–42 fps
Doom gameplay) come from the **fused sparse-gather megakernel** (`PackedVM` /
`_agent_sparsevm_qwen05b_fps.run_lean`), which computes only the FFN math
`band' = band + Wdown·(silu(Wup·band)·(Wgate·band))` directly and **drops the real
Qwen2Attention / embed / lm_head modules** — it is `isinstance(Qwen2ForCausalLM) ==
False`. So "a transformer runs Doom" was not literally true of that measured path.

This work makes the VERIFIER a **genuine `Qwen2ForCausalLM`** (isinstance == True,
real `Qwen2Attention` RoPE/GQA, real `Qwen2MLP` SwiGLU/RMSNorm, real `embed_tokens` +
`lm_head`, standard autoregressive emit loop), fed by the source-ABI draft's absolute
c4-VM-state checkpoints (spec-decode, whole-frame batched).

## The bug we had to fix first (genuine forward was NOT byte-exact as shipped)

`qwen_vanilla_vm.build()` built the layout with `code_from_memory=True` (a 1-slot
vestigial `CODE_OP[k]` table) but built the COMPUTE specs with `_block_specs`'s default
`code_from_memory=False` (the `pc-fetch`/`code-select` FFN blocks that read a *full*
`CODE_OP[k]` table) **and never baked the code-fetch CAM**. Net effect: the immediate
was only ever delivered at PC=0 — every `IMM` past PC=0 decoded AX=0, so no real program
ran. Fix (in the non-golden `qwen_vanilla_vm.py`): thread the layout's
`code_from_memory` into `_block_specs`, and bake `_bake_code_cam` onto the `code-cam`
block's `self_attn` (exactly as `qwen_full_vm.build` does). Now `fetch@PC` works at
every PC. The high-value SP/BP register recompose (the 0x10000 boundary) additionally
needs `C4_HIER_BYTESPLIT=1` (the doc'd fp32-exact carry) — with it, SP round-trips
byte-exact for all values incl 0xFFFF/0x10000 on CPU.

## The pipeline (spec-decode, genuine transformer verify)

1. **DRAFT (fast):** `draft_trace(code)` = the CPU c4 single-stepper modelling what
   `c4_source_absabi.py` checkpoints at statement leaders — the ABSOLUTE per-op
   `(PC, AX, SP, BP, STACK0)` input+next states.
2. **VERIFY (heavy, genuine):** for EACH op, seed a fresh window `[BOS] + [code KV
   frames] + [register frame]` with the draft's absolute input, set the fetch@PC query
   to the op's PC, run ONE `Qwen2ForCausalLM.forward`, decode the emitted next register
   frame, and confirm it == the draft/oracle transition (L-inf = 0, integer-decode-exact
   on PC/AX/SP/BP). All of a frame's INDEPENDENT ops verify in ONE batched forward
   (whole-frame spec-decode).

## Byte-exact gate — PASS

* **CLI / base ISA (d896, 18L, genuine `Qwen2ForCausalLM`):** `add_3_5`, `sub_20_7`,
  `chain_add`, `countdown` — **36 ops byte-exact, L-inf = 0 on PC/AX/SP/BP** through the
  genuine forward (GPU, small batch; CPU byte-exact at ALL batch sizes B=8/64/256).
* **FULL Doom ISA (d3200, 135L, 11.23B params, genuine `Qwen2ForCausalLM`, isinstance ==
  True):** the genuine 44.9 GB forward runs the c4 IMM op **byte-exact (PC=1, AX=13)**
  end-to-end through the real code-CAM fetch + 135 real Qwen2 layers + emit (CPU-resident,
  RSS 44.9 GB).

## Measured VANILLA verify throughput (end-to-end, WITH decode/compare)

**CLI / base ISA (d896/18L), GPU (A5000), HIER on, whole-frame batched:**

| batch B | end-to-end per-op (incl decode) | 1-GPU ops/s | 2-GPU ops/s |
|---|---|---|---|
| 8   | 49.1 ms | 20  | 41  |
| 64  | 6.90 ms | 145 | 290 |
| 256 | 2.54 ms | 394 | 788 |
| 482 | 2.32 ms | **431** | **862** |

(2-GPU = the independent-op batch split across two GPUs; 1-GPU per-op wall halved.)

**FULL Doom ISA (d3200/135L, 11.23B, genuine forward):**

| measurement | per-op | Doom folded (5.31M) fps | Doom no-fold (8.93M) fps |
|---|---|---|---|
| GPU per-layer measured × depth, batched B=256 (projection) | 77.7 ms/op | 2.4e-6 (1-GPU) / 4.8e-6 (2-GPU) | 1.4e-6 / 2.9e-6 |
| CPU end-to-end, single-sim (real 11B forward) | 72.2 s/op | 2.6e-9 | — |

The genuine full-ISA transformer forward is **~14 million× short of 35 fps** even
batched — a real 11B-param transformer executed per c4-op, millions of ops per frame.

## Honest tradeoff vs the bespoke half-limb VM

* The bespoke half-limb `seg_verify` VM does ~110 fps native; the fused sparse-gather
  megakernel (PackedVM) hits the doc'd 36–42 fps Doom gameplay — but **neither is a
  transformer**: they compute the register-update arithmetic directly with
  torch.where/+/one-hot (half-limb) or a sparse FFN gather (megakernel), with **no
  Qwen2Attention / SwiGLU-through-the-module / embed / lm_head**.
* The **genuine `Qwen2ForCausalLM` forward** IS byte-exact (base-ISA 36 ops L-inf=0;
  full-ISA IMM byte-exact) but is **MUCH slower**: ~431 ops/s (base-ISA, GPU, batched)
  and ~2.4e-6 Doom-frame fps (full-ISA). At 11.23B params / 44.9 GB it does not even fit
  one 24 GB A5000 — the honest reason the fps path had to be the sparse kernel.
* WebGPU/browser vanilla verify at d3200/135L is **out of scope** (doesn't fit WGSL).

## Hardware note

Root fs was 100% full (HF cache = 2.0 TB); all scratch/caches were routed to
`/media/data` + `/dev/shm`. The genuine 44.9 GB full-ISA model was built CPU-resident in
the 125 GB box (fits; the dense GPU path OOMs).
