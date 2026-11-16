# Full-ISA d896/24L monolith — measured param count + active-nnz per step

Two headline numbers for the **24-layer full-ISA monolith that fits the stock
Qwen2.5-0.5B geometry** (`c4_min/fp32_fullisa_monolith.py`, branch
`fp32-fullisa-monolith-opus48` / measured on `count-fullisa-24l-monolith`):
d896 / 24 physical layers / 14q-2KV / head_dim 64, full c4 ISA incl DIV/MOD via
the **head-node reciprocal-CAM divide**, pure fp32, non-looping, byte-exact.

Everything below is **measured off the actually-built model** (numel +
`count_nonzero` over the real `state_dict`, and per-step active weights via
forward hooks on a real byte-exact run) — NOT cited or estimated. Peak RSS
≈ 7.8 GB (lean-resident, never densified to OOM). Scripts:
`c4_min/_count_fullisa_params.py`, `c4_min/_count_fullisa_active.py`.

## 1. Total params (dense / nnz / %sparse)

Assembled geometry (measured off the ONE `Qwen2ForCausalLM`):
hidden **896**, **24** physical layers (n_stored == n_applied, non-looping),
**14** query / **2** KV heads, head_dim 64, vocab 267, **0 float64** tensors.

**FFN intermediate width = 17,534** (vs stock-0.5B's 4,864 — ~3.6× wider). The
extra width is the divide reciprocal-CAM LUT + long-division datapath folded
onto the same 24 layers; it is what makes the dense count > stock.

| tensor family (per-layer collapsed) | dense numel | nnz | % dense |
|---|---:|---:|---:|
| mlp.gate_proj (silu gate) | 377,051,136 | 246,123 | 0.065% |
| mlp.up_proj               | 377,051,136 |  67,155 | 0.018% |
| mlp.down_proj             | 377,051,136 |  99,251 | 0.026% |
| self_attn.q_proj          |  19,267,584 |     105 | 0.001% |
| self_attn.o_proj          |  19,267,584 |     147 | 0.001% |
| self_attn.k_proj          |   2,752,512 |     105 | 0.004% |
| self_attn.v_proj          |   2,752,512 |     161 | 0.006% |
| embed_tokens              |     239,232 |     533 | 0.223% |
| lm_head                   |     239,232 |      36 | 0.015% |
| input/post layernorm + norm | (dense) | dense | 100% |

**TOTAL: 1,175,743,616 dense params / 457,520 nnz / 99.961% sparse** (0 fp64).

vs a **literal stock Qwen2.5-0.5B** (~494M dense, intermediate 4,864):
  * dense 1,175,743,616  → **2.38× a stock 0.5B** (the wide reciprocal-CAM FFN),
  * nnz 457,520          → **0.0009× a stock 0.5B** (< 0.1% of a 0.5B's weights
    are actually baked — the rest of the fat matrices are structural zeros).

## 2. Average ACTIVE params per position / step (the sparse lever)

Per VM step = **one instruction = one `Qwen2ForCausalLM.forward`** (measured:
`witness.forwards == witness.steps`; the 46-token register frame emitted per
step is 46 POSITIONS inside that SAME single forward, not extra forwards —
**per-step == per-forward**, per-step and per-token do NOT split into separate
passes). "Active" = nonzero weights that actually PARTICIPATE under conditional
execution: op-gather + activation-sparsity (an FFN unit counts only if it FIRES,
`silu(gate)*up != 0`, so OP_IS-gated units stay silent unless the live opcode
matches) + sparse-gather (an attn q/k/v/o weight counts only if its input column
carries a nonzero activation — the CAM reads only matched content).

**Per op-class active-nnz/step** (all 19 probes byte-exact model==ref AX/PC/out):

| op | active nnz/step | | op | active nnz/step |
|---|---:|---|---|---:|
| IMM  | 1,866 | | AND | 8,127 |
| BZ   | 1,991 | | SUB | 9,394 |
| ENT  | 1,985 | | SHL | 9,378 |
| LI   | 2,061 | | DIV | 11,078 |
| JMP  | 2,076 | | MOD | 11,151 |
| ADJ  | 2,579 | | LEA | 5,951 |
| PSH  | 3,302 | | ADD | 6,331 |
| EQ   | 3,487 | | MUL | 7,402 |
| MALC | 3,488 | | BNZ | 4,247 |
| PRTF | 3,633 | | | |

**Range: cheapest IMM = 1,866 … dearest MOD = 11,151** active nnz/step.

Why DIV/MOD is ~2× the plain arithmetic: it is the ONLY op that wakes the wide
reciprocal-CAM LUT. Measured family breakdown, IMM vs DIV instruction step:
gate_proj 1,931 → 5,753, down_proj 936 → 3,499, up_proj 792 → 2,027 — the
+~7,600 nnz is the reciprocal-CAM + long-division datapath firing. Attention
stays ~99 q / ~37 v/o for EVERY op (the CAM sparse-gather is nearly free); the
FFN op-experts carry essentially all the per-step cost.

**Op-weighted average (over REAL dynamic op-histograms, not uniform):**
  * combined nested-call program (IMM×5,PSH×2,MUL,JSR,ENT,LEA,LEV,ADJ,PRTF×2,
    SUB,BNZ,HALT — 18 steps): **3,371 nnz/step**,
  * compute-heavy DIV/MOD/ADD/SUB/SHL/AND/EQ ALU mix (23 steps): **4,298 nnz/step**,
  * union of both (41 steps): **3,891 nnz/step**.

So on a representative program only **~3.4k–4.3k** of the 457,520 nonzero
weights (~0.7–0.9% of nnz; ~0.0003% of the 1.18B dense params) fire per step;
even the worst-case DIV/MOD stays ~11k (2.4% of nnz).

## The clean one-liner

**The 0.5B-geometry full-ISA monolith is ~1.18B params (457,520 nonzero,
99.961% sparse), and only ~3,400 of them fire per step on average
(1,866 for the cheapest IMM … 11,151 for a DIV/MOD via the reciprocal-CAM).**

## Byte-exact context

The counts are of the real baked byte-exact model: all 19 op-class probes ran
model==ref (AX/PC/out) inside the SAME build used for the counts, and the model
is the same one whose per-op-class + combined + CFM + DIV verify PASSes are
recorded in `docs/FULLISA_MONOLITH_2026_09_05.md`
(`python -m c4_min.fp32_fullisa_monolith --verify`): d896 / 24L / 14q-2KV-hd64 /
0-float64 / non-looping, reciprocal self-built (all rows correct), static Rq
table poisoned. Golden `e50521f3` / `174ece66` / `069cc32f` untouched
(off-build-path c4_min measurement modules only).
