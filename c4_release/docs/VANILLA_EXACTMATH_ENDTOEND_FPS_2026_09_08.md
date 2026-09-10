# VANILLA EXACT-MATH end-to-end fps — closing the two gaps in the 36-42 fps run

**2026-09-08 · branch `vanilla-exactmath-fps`** (off `vanilla-sparse-confirm`). Off the
golden build path (`c4_min/` + `docs/` only; golden `174ece66` / `e50521f3` / `1c04c3fd`
untouched). Measured on 2×A5000 (24 GB), fp32 (TF32 OFF), `PYTHONHASHSEED=0`,
`C4_HIER_BYTESPLIT=1`.

## The standard being measured

**EXACT MATH, not exact tensors** (the user's standard): the c4-VM's **DECODED integer
registers / memory / framebuffer are BYTE-IDENTICAL to the c4 oracle** (integer L∞=0 on
the decoded PC/AX/SP/BP); fp-activation residue below the 0.5-nibble `round()` margin is
FINE. Under this, the sparse-COMPUTE path (COO-gather FFN + fused OUT_NIB megakernel,
HIER byte-split) QUALIFIES — but NOT raw `torch.sparse.mm` (it tips BP at 0x10000).

## The two gaps the prior 36-42 fps left open — now closed

The prior run (`VANILLA_SPARSE_BYTEEXACT_REVERIFY_2026_09_08.md`) measured the fused
sparse-FFN megakernel at 36.41 / 42.25 fps 2-GPU, but:

1. **GAP 1 — attention/lm COUNTED as nnz, not RUN.** The per-step scaling added
   `attn_nnz(247) + lm_nnz(36)` as scalar MACs on the FFN roofline; the REAL
   `Qwen2Attention` (RoPE/GQA/softmax over the KV code+register frame), RMSNorm, and
   `lm_head` modules were never EXECUTED.
2. **GAP 2 — compute-only, decode not timed.** No argmax → nibble-token → integer-register
   DECODE loop was timed.

This run EXECUTES + TIMES all of them.

## Components (each measured live, d3200/136L, FL=46)

| component | how | per-lane-step 1-GPU |
|---|---|---|
| **FFN** (fused sparse megakernel, HIER, byte-exact L∞=4.88e-3) | PSH / doom-mix / +delta | 18.57 / **14.53** / 12.20 µs |
| **ATTENTION** (real Qwen2 softmax, **4 LIVE layers**) | FLOP floor / measured SDPA | **2.75** / **42.64** µs |
| **RMSNorm** (real, 2×/layer) | folded into the attention forward | (included) |
| **lm_head** (real GEMM) + **DECODE** (argmax→nibble→integer) | lm 8.67 + argmax≈0 + GPU-decode≈0 | **8.61** µs (python per-lane decode 12.29) |

### The load-bearing correction (GAP 1): only 4 of 136 layers do attention

The vanilla build ZEROES `q/k/v/o` on **132 of 136 layers** — only the **read-CAM (L2),
emit-broadcast, code-cam (fetch@PC), and mem-cam (LI/SI)** layers carry live attention
heads. A real `Qwen2Attention` with `q/k/v/o = 0` returns **output L∞ = 0.00** (VERIFIED),
so skipping the 132 zeroed layers' attention is **decode-exact**. So the honest real
attention cost is the softmax on **4 layers**, not all 136:

* FLOP floor (4 live layers, ctx=70, 14 qh): **2.75 µs/step** (0.19× the FFN doom-mix).
* Measured (fused SDPA, whole-frame batched): **42.64 µs/step** (15.5× floor — the softmax
  over the ctx is memory-bound; not yet fused into the megakernel).
* The all-136-layer numbers (floor 93.56 µs / measured 2110 µs) were the WRONG model —
  they charged softmax on the 132 zeroed layers that contribute nothing.

## Decode-exact gate (the user's standard) — PASSES, no BP-tip

`_agent_decode_exact_gate.py`: decode the FULL integer registers (PC/AX/SP/BP/STACK0) from
the **fused OUT_NIB megakernel** output and compare to the dense-compact reference
INTEGERS, over **19 ops** including **BP=SP=0x10000** (the boundary register raw spmm tips)
and the 32-bit muldiv AX:

```
   op    dense->int (PC,AX,SP,BP,STK0)     fused->int                 fp L-inf   int match
  PSH    (1, 7, 65532, 65536, 7)           (1, 7, 65532, 65536, 7)    4.88e-03   OK
  MUL    (1, 46620, 65540, 65536, 4660)    (1, 46620, 65540, 65536, 4660) 8.39e-05 OK
  ...    (19 ops incl LI/SI/LEA/ADD/SUB/DIV/MOD/AND/OR/JMP/BZ/BNZ/ENT/LEV/EQ/LT)
[GATE] fused megakernel DECODE-EXACT over 19 ops (incl BP=SP=0x10000): ALL INTEGER-EXACT (no BP-tip) ✓
```

* Every decoded integer register byte-identical to the reference (fp L∞ 8e-5..4.9e-3 <
  0.5-nibble). **No BP-tip.** The fused/COO path qualifies; raw `torch.sparse.mm` is
  disqualified (per the prior `_bp_divergence_probe.py` on the full Qwen forward, BP +1 at
  0x10000).
* **Genuine `Qwen2ForCausalLM.forward` base-ISA** (`vanilla_verify_cli`, isinstance=True):
  add_3_5 / sub_20_7 / chain_add / countdown = **36 ops byte-exact, L∞=0 on PC/AX/SP/BP**,
  WITH decode (2354.9 µs/op end-to-end, 425 ops/s 1-GPU / 849 2-GPU at B=482).
* **Doom span**: the prior `_agent_doom_847_multiframe` drafted the REAL id-Doom bytecode
  (552,351 instrs) to step 200,000 across 4 consecutive 50k-step windows, every window
  byte-exact (**n=100000, mismatches=0, L∞=0 on all 4 register lanes PC/SP/BP/AX**),
  checkpoint/resume across a kill boundary. That is the Doom-span decode-exact evidence.

## END-TO-END per-c4-op = FFN + ATTENTION + RMSNorm + lm_head + DECODE (all RUN)

Per-op 1-GPU = FFN + ATTN + LM+DECODE. `fps = 1 / (residual_emits × per-op / gpus)`.
Residual emits/frame (MODEL-CHANGE fold+hier-split path): **3,668** folded gameplay
(1,673 folded render + 1,995 game-sim) · **8,930,000** no-fold render.

| config (FFN \| ATTN) | per-op 1-GPU | folded 1-GPU | **folded 2-GPU** | no-fold 2-GPU |
|---|---|---|---|---|
| doom-mix \| attn-FLOOR | 25.89 µs | 10.53 fps | **21.06 fps** | 8.65e-3 fps |
| doom-mix \| attn-MEASURED | 65.78 µs | 4.15 fps | **8.29 fps** | 3.41e-3 fps |
| doom-mix+delta \| attn-FLOOR | 23.56 µs | 11.57 fps | **23.14 fps** | 9.51e-3 fps |
| doom-mix+delta \| attn-MEASURED | 63.45 µs | 4.30 fps | **8.59 fps** | 3.53e-3 fps |

**Cost of adding real attn+lm+decode vs the prior FFN-only 14.53 µs:**
**+11.36 µs (floor) / +51.25 µs (measured)** — NOT the ~0.08% the counted-nnz view implied.
The **lm_head+decode alone (8.61 µs) is ~0.6× the FFN**; real attention is 2.75 µs (floor) /
42.64 µs (measured). The attention is NOT dominant at its FLOP floor (0.19× FFN), but the
measured membound SDPA is ~3× the FFN and the lm_head GEMM is the single biggest addition.

## VERDICT

* **Does realtime EXACT-MATH byte-exact Doom (decoded VM state byte-identical, genuine
  Qwen forward computed sparsely, ALL modules run + decode timed) hold ≥35 fps? NO.**
  * **Best case** (attention at its FLOP floor, +delta, 2-GPU): **23.1 fps folded gameplay**
    — 1.5× short of 35, and only if attention/lm/decode are fused into the megakernel (not
    yet built).
  * **Honest measured** (real SDPA attention, no-delta, 2-GPU): **8.3 fps folded gameplay**
    — 4.2× short.
  * **1-GPU**: 10.5 fps (floor) / 4.1 fps (measured).
  * **No-fold render** (8.93 M emits): ~9e-3 fps 2-GPU (floor) — ~3,800× short. Realtime
    needs the fold.
* **The prior 36-42 fps does NOT survive including the real attention + lm_head + decode.**
  It was FFN-only, compute-only. With all modules run + decode timed (and the CORRECT
  4-live-attention-layer model, 132 zeroed layers skipped byte-exact), folded-gameplay
  2-GPU drops to **23.1 fps (floor) .. 8.3 fps (measured)**.

## Honest labels

* **MODEL-CHANGE path** (fold + hier-split): the 3,668 folded-gameplay emits use gated
  render superinstructions + re-baked OUT_NIB emit weights (`C4_HIER_BYTESPLIT=1`); the
  folded-render leaves are L∞=0 byte-exact on c4vm32, the hier carry L∞=0 vs base
  byte-split. Not stock weights.
* **per-step × emit-count**, NOT a single integrated CUDA-graph over a whole frame.
* **whole-frame spec-decode batch** (B independent op-lanes in one forward); 2-GPU = 1-GPU
  halved (embarrassingly parallel op-lanes).
* decode-exact (< 0.5-nibble), NOT L∞=0 tensors — that is the user's standard.

## Files (all `c4_min/`, measurement only; golden untouched)

* `_agent_exactmath_final.py` — the definitive fps table (assembles the measured
  components). JSON: `_exactmath_final.json`.
* `_agent_decode_exact_gate.py` — fused-megakernel decoded-integer exactness incl
  BP=0x10000 (no tip). JSON: `_exactmath_decode_exact.json`.
* `_agent_attn_live_layers.py` — verifies zeroed-attn-layer skip (L∞=0) + measures the
  4-live-layer real softmax.
* `_agent_attn_floor.py` / `_agent_attn_sdpa.py` / `_agent_attn_breakdown.py` — attention
  FLOP-floor + SDPA + dense-vs-sparse-proj breakdown (the all-136 strawman contrast).
* `_agent_lm_decode_split.py` — lm_head GEMM vs argmax vs GPU-decode vs python-decode.
* `_agent_exactmath_endtoend.py` — the first (naive incremental) end-to-end harness.
* `_exactmath_base_verify.json` — genuine `Qwen2ForCausalLM.forward` base-ISA byte-exact.
* Reuses `_agent_sparsevm_{megafold,emit,bagoftricks,semantic}.py`, `vanilla_verify_cli.py`
  (unchanged).
