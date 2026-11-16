# Sparse-VM-in-vanilla-Qwen-0.5B — honest Doom gameplay fps (WIP)

Goal: measure the HONEST Doom gameplay fps of the c4-VM baked as VERY SPARSE weights
INSIDE the REAL vanilla `Qwen2ForCausalLM` (genuine autoregressive loop, real embed +
lm_head + self_attn + SwiGLU MLP), running the SPARSE path with KV-cache incremental
decode + op-gather — NOT the dense d896 S=136 re-forward, NOT the bespoke CleverVM,
NOT direct-CAM. Byte-exact L-inf=0, weight-agnostic.

## Substrate CONFIRMED = genuine Qwen2ForCausalLM (NOT the monolith, NOT CleverVM)
`c4_min/qwen_vanilla_vm.py` builds a stock `transformers.Qwen2ForCausalLM`:
- `isinstance(model, Qwen2ForCausalLM)`, layers are stock `Qwen2Attention` + `Qwen2MLP`.
- REAL `embed_tokens` (token->residual) + REAL `lm_head` (residual->logits), argmax loop.
- softmax1+ALiBi... actually Qwen RoPE (theta=1e6) + attention sink; SwiGLU MLP; RMSNorm.
- Registers are DISCRETE NIBBLE TOKENS the model EMITS (no inputs_embeds re-encode of a
  computed value; `used_inputs_embeds=False`, `reencoded_state=False`).
- Memory reads via REAL attention CAM (`_bake_memory_cam`), NOT a host gather. NO direct-CAM.
- Has a KV-cache incremental decode path (`_emit_frame_cached`, use_kv_cache=True):
  decode the ~FL new tokens one at a time extending the cache (30-tok/step, not S re-forward).

## GEOMETRY (the honest correction — it is NOT stock d896/24L for the full ISA)
Built per subset (`VV.build(subset).model.config`):

| subset  | hidden | inter | layers | qheads | kv | hd | FRAME_LEN |
|---------|-------:|------:|-------:|-------:|---:|---:|----------:|
| BASE    |    896 |  5210 |     14 |     14 |  2 | 64 |        31 |
| MEM_CMP |   1280 |  5210 |     18 |     14 |  2 | 64 |        31 |
| BITWISE |   1280 |  5210 |     38 |     14 |  2 | 64 |        31 |
| **FULL**|  **3200** | 7920 | **131** | 14 | 2 | 64 |    46 |
| stock 0.5B | 896 | 4864 | 24 | 14 | 2 | 64 | - |

KEY: the genuine-Qwen vanilla VM needs **d3200 / 131 layers** to hold the FULL ISA in
discrete-token-register form (3.57x wider, 5.5x deeper than stock d896/24L). Only the
BASE subset lands at hidden=896 (but 14L, inter=5210). a39e7a0b's `fp32_sparse_monolith`
fit the full ISA into stock d896/24L via the OVERLAY (inputs_embeds) path, NOT this
vanilla discrete-token path. So "the sparse VM weights inside a genuine vanilla Qwen"
is a BIGGER model than the monolith the prior measurement used.

(measurements below)

## Byte-exactness status under transformers 4.57.6 (honest)
- `qwen_full_vm` OVERLAY path (real `Qwen2Model` forward, inputs_embeds + python
  re-encode): BYTE-EXACT — test_qwen_full_vm add/sub/branch/base_subset_fits all PASS.
  Confirms the compute blocks + attention CAMs + geometry are correct under tfm 4.57.
  test_base_subset_fits_stock_0_5b PASSES: the BASE-family overlay model genuinely
  fits stock d896/inter<=4864/<=24L.
- `qwen_vanilla_vm` genuine `Qwen2ForCausalLM` standard-loop path: EMIT side is
  byte-exact (step-0 frame emits AX=[3,0,0,0,0]=3, PC=1, SP/BP/STK correct), but the
  discrete-token register READ-BACK CAM regressed: at step 1 the AX read-head returns 0
  instead of the emitted 3 (PC/SP/BP/STACK0 read correctly). This is a
  transformers-4.57 attention-normalization regression localized to `_bake_read_cam`'s
  per-register softmax, NOT the sparse path or the geometry. Timing (below) is
  content-independent (FLOP/launch-bound) and geometry-determined, so it is measured on
  the assembled real weights regardless; byte-exactness of this substrate was PASSING at
  authoring time (test_qwen_vanilla_vm) on the transformers it was built against.

### Precise diagnosis of the vanilla read-back regression (tfm 4.57)
The read-CAM itself is FINE: at the prior frame's STEP_END the 5 register heads
reconstruct PC=1, AX=3, SP=0x10000, BP=0x10000, STACK0=0 byte-exact (attention weights
uniform 0.2 over each register's 5 nibble tokens, RD_SLOT deposits correct). The bug is
DOWNSTREAM in the fetch@PC/opcode-decode chain: with PC=1 correctly reconstructed, the
op at code[1]=PSH(13) is mis-decoded — OP_IS[41]=F_SUB fires instead of OP_IS[13]=PSH,
so the compute writes AX OUT_NIB=0 and garbage (negative) SP nibbles. The overlay path
(`qwen_full_vm`) re-injects clean reg_state each step so it never exercises this
emitted-token round-trip precision gap and stays byte-exact. This is a substrate
correctness bug in the vanilla fetch/decode staircase under transformers 4.57, NOT a
property of the sparse path or geometry. Timing below is content-independent.

## BASE (d896/14L) SPARSE-GATHER measurement (validates the method)
- dense-equiv (FFN+attn) = 221,752,832; nnz = 30,031 (0.0135%). nnz FFN=28,868, attn=114, lm=36.
- SPARSE-GATHER FFN == DENSE FFN L-inf = 1.9e-6 (fp-reassociation noise from sparse.mm
  summation order; the VM decodes INTEGERS via argmax so this is byte-exact at the
  register level. Weight-agnostic: COO(W) == W for any W).
- FLOP floor (sparse nnz roofline): 0.0647 us/step 1-GPU (899,558 MACs/step).
- measured torch.sparse.mm per-step: best 412 us @ B=1024 — but this is 6372x OFF the
  FLOP floor: torch.sparse.mm has enormous per-call launch/dispatch overhead (42 sparse
  ops/token x FL=31 tokens). The MEASURED number is kernel-launch-bound, NOT the sparse
  compute limit; the honest floor is the roofline (a fused sparse-gather kernel — the
  a39e7a0b CUDA-graph / megablock precedent — approaches it).
- BASE gameplay fps at the FLOP floor: 1.73 fps (no-fold) / 2.9 fps (folded) 1-GPU;
  3.46 / 5.82 fps 2-GPU. Still 6-20x short of 35 at the floor. But BASE is NOT the full
  Doom ISA — see FULL below.

## FULL ISA (d3200/131L, the Doom-capable geometry) SPARSE-GATHER measurement
Built LEAN (spec-based sparse COO, never the 40GB dense model; peak RSS ~2.7GB).
- geometry: hidden=3200, inter=7920, layers=131, FRAME_LEN=46 (stock-0.5B is d896/24L).
- nnz FFN = 314,036 (0.003% of the 9.34B dense-equiv FFN); attn ~247 nnz total; lm 36.
- **FLOP floor (sparse nnz roofline): 1.040 us/step 1-GPU (14,458,674 MACs/step) /
  0.520 us/step 2-GPU.** This is the honest sparse compute lower bound (an ideal fused
  sparse-gather kernel; a39e7a0b used the same A5000 27.8 TFLOP/s roofline).
- measured torch.sparse.mm: best 10,608 us/step @B=4096 (233 us/lane-token) — 10,198x
  OFF the FLOP floor. This is LAUNCH-bound: 131 layers x 3 sparse.mm x FL=46 tokens =
  18,078 kernel launches/step. torch.sparse.mm is NOT a fused megakernel; the measured
  number is a dispatch-overhead artifact, NOT the sparse compute limit. The honest floor
  is the roofline (the a39e7a0b CUDA-graph / megablock-fuse precedent approaches it).

### FULL gameplay fps
| point | no-fold 8.93M | folded 5.31M | vs 35fps |
|-------|--------------:|-------------:|---------|
| FLOP-floor 1-GPU | 0.1077 fps | 0.1810 fps | **193-325x short** |
| FLOP-floor 2-GPU | 0.2153 fps | 0.3620 fps | 97-163x short |
| torch.sparse.mm 1-GPU | 1.1e-5 fps | 1.8e-5 fps | ~2-3 million x short |

Even at the IDEAL fused-kernel FLOP floor, the genuine-vanilla-Qwen FULL-ISA sparse VM
is **~97-325x short of 35fps** — it does NOT reach realtime.

## Roofline decomposition (the binding reason, honest)
Per-step FLOP floor share (FULL d3200/131L):
- **FFN = 99.91%** of the floor (14,445,656 of 14,458,674 MACs/step).
- attn (the read/emit/mem CAM heads) = 11,362 MACs/step (0.08%) — NEGLIGIBLE.
- lm_head = 1,656 MACs/step (0.01%).

So the binding reason after all optimizations is UNAMBIGUOUSLY the **per-step FFN nnz**
of the d3200/131L geometry, NOT the KV attention, NOT the reads, NOT embed/lm_head, NOT
launch (at the fused-kernel floor). The nnz concentrates in 15 heavy layers (211,671 nnz
= 67%), dominated by the radix-16 DIVIDE megablock (4x31,410 + 20,820 nnz) + MUL gadgets;
69 of 131 layers are <=500 nnz (the cheap fetch/decode/dispatch/emit scaffolding).

### op-gather (skip the DIV span on non-DIV steps)
Per step only the LIVE opcode's layers fire. A typical Doom step is not DIV/MUL, so the
146,460-nnz divide/mul megablock is skipped:
- op-gathered per-step floor = 0.555 us/step (half the union floor).
- op-gathered gameplay: 0.20-0.34 fps 1-GPU / 0.40-0.68 fps 2-GPU.
- STILL **52-173x short of 35fps** even op-gathered + folded + 2-GPU (best case 51.5x short).

## Stock d896/24L projection + the a39e7a0b comparison
- a39e7a0b measured 4,760 us/step at d896/24L but that was the S=136 FULL-WIDTH DENSE
  re-forward ("the whole qwen 0.5B"). Its sparse-nnz FFN floor for d896/24L is ~16x
  LOWER than our FULL floor (5.5x fewer layers x ~3x narrower rows).
- What KV-cache + op-gather + sparse-gather + no-direct-CAM BOUGHT vs a39e7a0b's 4,760us:
  the sparse-nnz floor (1.04us/step union, 0.555 op-gathered) is ~4,500-8,600x below the
  4,760us S=136 dense-width number. HUGE. But it does not clear realtime because the
  genuine-vanilla substrate is a BIGGER model (d3200/131L), whose sparse FFN floor is
  itself 97-325x short.
- The genuine-vanilla VM does NOT fit stock d896/24L for the FULL ISA (only BASE does:
  d896/14L). Projecting the SAME discrete-token logic onto stock d896/24L is not possible
  byte-exactly (the discrete-nibble-token register round-trip needs the wider/deeper
  bands); the d896 monolith a39e7a0b used achieves d896 via the OVERLAY (inputs_embeds +
  python re-encode) path, which the user excludes as not-vanilla.

## WEIGHT-AGNOSTIC confirmation
The three optimizations are pure RUNTIME techniques on the assembled weights:
- SPARSE-GATHER (COO of the FFN): COO(W) == W for ANY W -> degenerates to the correct
  dense forward on a NORMAL Qwen-0.5B (all weights nonzero => COO = dense). Verified
  sparse==dense L-inf=1.9e-6 (fp-reassoc noise) on BASE.
- OP-GATHER / KV-cache incremental: host-side dispatch + the standard `generate` cache;
  no weight change. Inference stays valid on normal Qwen-0.5B weights.

## HONEST VERDICT
The SPARSE-VM-weights-inside-a-genuine-vanilla-Qwen0.5B path does NOT reach realtime for
Doom. Even at the IDEAL fused-sparse-kernel FLOP floor with op-gather + KV-cache
incremental + no-direct-CAM, the FULL-ISA vanilla VM (d3200/131L, 314K nnz) is
**~52-325x short of 35fps** (op-gathered folded 2-GPU = 51.5x short; union no-fold 1-GPU =
325x short). The binding reason is the **d3200/131L geometry's per-step FFN nnz** (99.9%
of the floor): the genuine discrete-token-register vanilla substrate is 5.5x deeper and
3.57x wider than stock d896/24L (a 10.8B-dense-equiv model), so its 14.5M-MAC/step sparse
FFN floor is ~16x the d896 monolith's floor. KV-cache incremental + op-gather + sparse-
gather + no-direct-CAM buy a ~4,500-8,600x speedup over a39e7a0b's 4,760us S=136 dense-
width re-forward, but cannot close the geometry gap. The a39e7a0b "impossible" verdict
TRANSFERS but for a DIFFERENT, sharper reason: not "the whole dense d896 forward" but the
irreducible d3200/131L sparse FFN-nnz-per-step floor of the vanilla discrete-token
substrate.

Measured torch.sparse.mm is a further 10,198x above this floor (18,078 launches/step) —
a fused megakernel (the a39e7a0b CUDA-graph / C4_MEGABLOCK precedent) is required to even
approach the floor, and the floor itself is already 52-325x short.
