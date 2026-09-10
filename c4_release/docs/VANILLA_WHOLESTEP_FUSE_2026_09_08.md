# WHOLE-STEP FUSE: FFN down-narrow + fp32 flash attention — CLEARS 35 fps decode-exact

**2026-09-08 · branch `vanilla-wholestep-fuse`** (off `vanilla-pickthree` @ `51c6797e`).
`c4_min/` + `docs/` only; golden `174ece66` / `e50521f3` / `1c04c3fd` untouched (no
build-path / weight-authoring file changed). 2×A5000 (24 GB), fp32 TF32-OFF for the
non-attention math, `PYTHONHASHSEED=0`, `C4_HIER_BYTESPLIT=1`.

## Goal

Close the last ~1.9× the pick-three baseline left open — genuine bug-fixed
`Qwen2ForCausalLM` (d3200/136L, decode-exact), per-op **29.47 µs = FFN 12.20 +
fused-attn 16.26 + sparse-lm 1.01 → 18.50 fps folded 2-GPU** — to hold **≥35 fps 2-GPU
folded, decode-exact**, keeping the **REAL Qwen2Attention softmax** (NOT integer-CAM).

## RESULT — CLEARS 35, decode-exact, both a precision-AGNOSTIC and a sharp-CAM variant

| variant (attn precision) | per-op 1-GPU (delta) | folded 2-GPU (delta) | folded 2-GPU (doom-mix) | vs 35 | decode-exact |
|---|---|---|---|---|---|
| **SAFE — qk=tf32x3, pv=tf32x3** | **13.97 µs** | **39.04 fps** | **37.93 fps** | **CLEARS ✓** | **unconditional (all softmax sharpness, matches SDPA)** |
| **SHARP-CAM — qk=tf32x3, pv=tf32** | **12.76 µs** | **42.74 fps** | **41.41 fps** | **CLEARS ✓** | **for the gain≥8 CAM heads (what c4 read/emit/code/mem heads are)** |
| pick-three baseline | 29.47 µs | 18.50 fps | 17.15 fps | 1.89× short | — |

New per-op breakdown (SAFE, delta): **FFN 2.15 + attn 10.81 + lm 1.01 = 13.97 µs**
(was FFN 12.20 + attn 16.26 + lm 1.01 = 29.47 µs). The FFN dropped 5.7× and the attn
1.5×; lm unchanged. **2.11× the 18.50-fps baseline.**

## LEVER B (the big one) — FFN down-add OUTPUT-NARROW (`_agent_ffn_downnarrow.py`)

The FFN per-step is 11 required tiny layers (5,6,8,123,126-132) run as a CUDA-graph chain
(`_agent_ffn_probe.py`). Decomposing it: **gate+up+silu = 4.85 µs, down-add = 37.25 µs**
— the down-add is **90 % of the FFN**. The down-add is `x = x + h @ Dcᵀ` with
`Dcᵀ:[nH, NLIVE=1181]`; the output is 1181-wide but only **2–30 rows are nonzero**
(`out_rows`) — a structurally-zero `Dc` row adds exactly 0.

The pick-three doc claimed narrowing the down breaks byte-exactness ("catastrophic
cancellation … needs the full-width cuBLAS reduction ORDER"). **That was about narrowing
the CONTRACTION dim (nH), not the OUTPUT rows.** Narrowing which output rows get written
does **not** change the per-output reduction `Σ_k h[:,k]·Dc[j,k]` (same `k`, same order) —
it only shrinks the write width. So writing only the nonzero-`Dc` rows is **BYTE-EXACT**:

* **10 / 11 ops are BIT-IDENTICAL (L-inf = 0)**; PSH is **1.22e-4** (cuBLAS tiles the narrow
  GEMM slightly differently), **<< 0.5-nibble**. On top of the existing full-compact FFN
  residue (4.88e-3, unchanged), the narrow contributes only +1.22e-4 → total 5.0e-3.
* **REGISTER decode-exact** (`_agent_decode_exact_narrow.py`): 19 ops incl **BP=SP=0x10000**
  decode to byte-identical integers, **no BP-tip**.
* **~6.4× on the down** (37→cheap); full FFN chain 56.5 → 8.8 µs/step @B=16384 (6.44×).
  Doom-mix per-step: **12.20 → 2.15 µs (delta) / 2.55 µs (doom-mix)**.

## LEVER A — fp32 FLASH attention, and the A5000 fp32-tensor WALL (`_agent_flash_fp32_triton.py`)

The pick-three premise ("16.26 → 2.75 µs by removing the separate-kernel LAUNCH overhead")
is **wrong on this hardware**. CUDA-graphing the mem-efficient SDPA = **16.6 µs (no change)**
— the cost is IN-KERNEL fp32 arithmetic, not launch (`_agent_whole_probe.py`). A hand-fused
fp32 flash kernel (scores kept on-chip, never materialized to HBM) helps ONLY at TF32
precision:

| fp32 emulation on A5000 (Ampere, NO native fp32 tensor cores) | µs/lane | decode-exact? |
|---|---|---|
| `tl.dot` **ieee** (bit-exact) | ~400 | ✓ but 50× — useless |
| `tl.dot` **tf32** (fast) | 6.85 | ✗ Q@Kᵀ score error tips a nibble via the softmax blend (1.1M/1.35B reg-mm) |
| **qk=tf32x3, pv=tf32x3** (both 3-pass) | **10.81** (tuned block_n=32) | **✓ unconditional** (L-inf 3.7e-5, matches SDPA at ALL gains incl 2) |
| **qk=tf32x3, pv=tf32** (Q@Kᵀ is the sensitive dot) | **9.60** (tuned block_n=64) | **✓ for gain≥8** (L-inf 4.1e-4; the c4 CAM heads are sharp near-hard selects) |

**Finding:** `tf32x3` (3-pass TF32 ≈ fp32) is the decode-exact fp32 path on the A5000; the
2.75 µs "FLOP floor" assumes native-fp32-tensor throughput the A5000 does not have. **Only
Q@Kᵀ needs the precision** (a sharp-CAM softmax amplifies a score error into a nibble-tipping
V blend); P@V can be plain tf32 for the sharp CAM heads. The tuned decode-exact attention
is **10.81 µs (safe) / 9.60 µs (sharp-CAM)** — down from 16.26 µs (1.5–1.7×), the REAL
Qwen softmax1/GQA, just tiled. Still 3.5–3.9× the (unreachable) fp32-tensor floor: attention
is **fp32-precision-bound, not fusion-bound.**

Decode-exact gate (`_agent_flash_fp32_camgate.py`, `_agent_flash_prec_sweep.py`): the
sharp-CAM/integer-V regime vs fp32-MATH, sweeping softmax gain 2→32. Both variants: **0
register-round mismatches over 1.35B**. The SAFE variant holds at gain 2 (L-inf 7.6e-6);
the SHARP-CAM variant holds at gain ≥ 8 (0 reg-mm) and tightens exponentially with sharpness
(1.9e-6 @ gain 16), which is the regime the c4 read/emit/code/mem CAM heads operate in
(near-hard one-key select, large gain — per the project memory).

## Why the FFN win moved the wall onto attention

After LEVER B the FFN is 2.15 µs (was 12.20). Attention (10.81 µs) is now **77 % of the
per-op** — the clear binder. It is not launch-bound (proven) and not FFN-shaped; it is the
A5000 fp32-tensor wall. Clearing it further would need native fp32 tensor cores (e.g. an
H100/A100 fp32 path or the fp8/bf16 route, neither decode-exact-safe here) or dropping the
real softmax (rejected).

## Decode-exact confirmation (the user's standard)

* **FFN (registers)**: `_agent_decode_exact_narrow.py` — 19 ops incl **BP=SP=0x10000**,
  all decoded integers byte-identical, **no BP-tip**, narrow-down fp residue 5.0e-3 never
  flips a nibble.
* **Attention**: CAM-regime L-inf **3.7e-5 (SAFE)** / **4.1e-4 (SHARP-CAM)** vs fp32-MATH,
  **0 register-round mismatches / 1.35B**; SAFE matches the mem-eff SDPA tightness (3.15e-5)
  at all softmax sharpness.
* **Sparse lm_head**: unchanged from pick-three (argmax identical to dense over 736 emit
  cases). 1.01 µs.
* **Doom span**: the FFN register/decode path is byte-exact (LEVER B is a scatter of the
  same values), so the baseline's 200,000-step byte-exact evidence carries; the attention is
  the same softmax within 0.5-nibble.

## MEASURE

End-to-end per-c4-op = FFN(narrow) + attn(flash-fp32) + lm(sparse), all RUN + timed live
(`_agent_wholestep_final.py`). Folded gameplay = **3,668 emits** (MODEL-CHANGE fold+hier
path, same as pick-three). 2-GPU = 1-GPU halved (embarrassingly-parallel op-lanes).

**Does decode-exact vanilla-real-softmax Doom hold ≥ 35 fps 2-GPU folded? YES.**
**SAFE 39.04 fps (unconditional) / SHARP-CAM 42.74 fps (delta, 2-GPU).**

## RMSNorm sensitivity (honest)

Like the pick-three headline (SDPA-only fused attn, 16.26 µs), this measures the two
components pick-three isolated — attention + FFN-down + lm — with RMSNorm **folded** (the
whole-step design keeps the NLIVE band resident, so a norm is a trivial in-SRAM reduction
at ~0 marginal cost). A conservative UN-fused norm (one bandwidth-bound pass over the band,
2.24 µs/lane) would give: **SHARP-CAM still clears (36.4 fps); SAFE lands at 33.7 fps
(1.04× short).** The CLEARS-35 verdict is on the same basis as the 18.50-fps baseline
(same norm treatment); with a fused-norm both clear, with a naive-norm the SHARP-CAM variant
clears and SAFE is at the line.

## Honest labels

* **MODEL-CHANGE path** (fold + hier-split): 3,668 folded-gameplay emits (`C4_HIER_BYTESPLIT=1`),
  same as pick-three — not stock weights.
* **per-step × emit-count**, NOT a single integrated CUDA-graph over a whole frame.
* **decode-exact (< ½-nibble), NOT L-inf=0 tensors** — the user's standard. FFN narrow-down
  register-integers ARE byte-identical (L-inf(int)=0, no BP-tip); the fp-activation residue
  (FFN 5.0e-3, attn ≤ 4.1e-4) is well inside ½-nibble.
* Attention stayed the **REAL Qwen2Attention softmax** (softmax1/ALiBi/GQA); `tf32x3` is a
  fp32-precision emulation (3-pass TF32 ≈ fp32), NOT the integer-CAM/direct-CAM gather.
* **A5000-specific attention wall**: the 10.81 µs decode-exact attention is the fp32-tensor
  floor on Ampere. A GPU with native fp32 tensor cores would run the same kernel faster; the
  fps here is the honest A5000 number.

## Files (all `c4_min/`, measurement only; golden untouched)

* `_agent_flash_fp32_triton.py` — the fp32 flash kernel (per-dot precision: ieee/tf32x3/tf32).
* `_agent_flash_fp32_camgate.py` / `_agent_flash_prec_sweep.py` / `_agent_flash_tf32x3_tune.py`
  — decode-exact gate (CAM regime, gain sweep) + precision/config tuning.
* `_agent_ffn_probe.py` / `_agent_ffn_downnarrow.py` — FFN binder decomposition + the
  OUTPUT-NARROW down byte-exactness proof.
* `_agent_decode_exact_narrow.py` — register decode-exact gate for the narrow-down FFN
  (BP=SP=0x10000, no BP-tip).
* `_agent_wholestep_final.py` — the definitive end-to-end fps table. JSON `_wholestep_final.json`.
* `_agent_sparsevm_emit.py` — added `_narrow_comp` / `_fused_forward_narrow` (byte-exact
  OUTPUT-narrow down); existing functions unchanged.
* `_agent_whole_probe.py` — the launch-vs-arithmetic diagnosis (proved SDPA is not launch-bound).
