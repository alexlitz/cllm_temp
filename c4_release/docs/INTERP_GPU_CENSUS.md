# INTERP_GPU_CENSUS — W-SE/GPU: the CUDA-vs-CPU divergence census (a reference table)

`analysis/interp_gpu_census/` (this doc + `results/census_gpu_vs_cpu.json` are
its artifacts).  **Placement decision (stated):** the census lives in its OWN
doc rather than a section of `INTERP_FUSED_PROOF.md`, because it is a
cross-wave reference (it covers every GPU path, not just W-F's cells); W-F's
doc stays frozen as the fused-cells wave recorded it.  Future waves cite the
rows here instead of re-deriving per-op CUDA-vs-CPU divergence facts.

**Why this census.**  Two independent GPU-numerics surprises motivated it:
the **G0 confound** (CUDA fp32 silu/sigmoid/exp are last-bit different from CPU
on general arguments — discovered while differentiating the gather kernels,
W-F §5) and the **fp64 `torch.pow(2,k)` defect** (CUDA 1-ulp low at k ∈
{11,21,29,31,39,…} — flipped SHL/SHR/bitwise BYTES on 2.1 % of lanes, W-F F1d;
now FIXED in `examples/coreutils_fp64_gpu_fused.py:182-192` by the `exp2`
rewrite).  Both were found incidentally; this wave makes the systematic
version an artifact.

**Method (the W-F standard).**  One torch build, one seed; per op × dtype an
adversarial+random battery runs on CPU and CUDA; results compared
BIT-INTERPRETED (int-view of the floats).  Per op: bitwise-identical? else
divergence rate + max ulp + worst-case witnesses (input value, CPU hex bits,
GPU hex bits); plus GPU run-to-run determinism (atomics check).  Decode-margin
impact is stated against the deployed decision margins: **0.5** (byte/nibble
decode), the **0.085-logit** proof-frame argmax margin (the fixed-point
runtime's documented load-bearing margin; 0.074 on the frame re-measured by
W-SE SE4), and the fp64 DIV margin **9.06e−6** (W-F F1d).

Stack: torch 2.10.0+cu128, CUDA 12.8, one idle RTX A5000 (`CUDA_VISIBLE_DEVICES=1`),
seed 20261113, batteries 200,144 adversarial+random values per op, wall 14 s.
**Scope:** torch ops only — Triton `tl.sigmoid`/`tl.exp` (libdevice) are the
same libdevice family torch CUDA uses (W-F G1 measured their residue directly);
this census does not re-invoke Triton.

---

## 1. The reference table

Verdict legend: **BITWISE** = CPU == CUDA bit-for-bit on the whole battery ·
**TOL** = not bitwise; divergence is last-bit/ulp-scale and below every
deployed margin (tolerance-stated, never claimed bitwise) · **DEFECT** = a
genuine correctness hazard that was/IS load-bearing.

| op (dtype) | battery | verdict | rate | max ulp | worst / note |
|---|---|---|---|---|---|
| add / sub / mul (fp64+fp32) | 200,144 (±20 random + pow2 boundaries + nextafter + ±0) | **BITWISE** | 0 | 0 | |
| div (fp64) | same | **BITWISE** | 0 | 0 | |
| div (fp32) | same | **BITWISE*** | 2/200,144 | — | *the 2 lanes are `0/0`: both devices NaN, only the NaN PAYLOAD BITS differ — not a numeric divergence |
| fmod (fp64+fp32) | same | **BITWISE*** | 2/200,144 | — | same NaN-payload-only caveat (`fmod(±0,±0)`) |
| div / fmod subnormals (fp64+fp32) | 16 subnormal magnitudes × ± | **BITWISE** | 0 | 0 | no FTZ hazard in torch defaults |
| clamp / floor / round / abs / neg / maximum (fp64+fp32) | 200,144 | **BITWISE** | 0 | 0 | the integer-valued control ops |
| **pow(2.0, k) fp64** | **every integer k ∈ [0, 1023]** | **DEFECT (anchor case)** | **128/1024 k inexact on CUDA** (CPU: 0) | 1 ulp low | k = {11, 21, 29, 31, 39, 44, 54, 59, 69, 74, 77, 92, …} — extends W-F's ≤32-domain set {11,21,29,31}+39; 2^11 = 2047.9999999999998 |
| **exp2(k) fp64** (the deployed FIX) | every integer k ∈ [0, 1023] | **BITWISE + exact** | 0 | 0 | `2^k` exact on BOTH devices for every k — the exp2 rewrite is sound across the whole range |
| pow(2.0, k) / exp2(k) fp32 | every integer k ∈ [0, 255] | **BITWISE + exact** | 0 | 0 | fp32 pow was never defective (W-F F2c re-confirmed, now over the full k range) |
| `16.0 ** arange(8)` (the `_pow16` log-key ladder, fp64+fp32) | j ∈ [0,8) | **BITWISE** | 0 | 0 | |
| matmul fp64 `[32,K]@[K,32]` | K ∈ {1,2,3,8,16,64,256,1024} | **BITWISE** | 0 | 0 | CPU BLAS == cuBLAS on every K tried (this stack) |
| matmul fp32, K ≤ 256 | same | **BITWISE** | 0 | 0 | |
| matmul fp32, K = 1024 | same | **TOL** | 915/1024 elts | 2048 | accumulation order + cancellation (near-zero outputs inflate rel); abs scale ~1e−5 on O(1) sums |
| `F.linear` fp32 [256,64]×[64,64] | — | **TOL** (not bitwise cross-device) | | | shape-dependent; == `x@W.t()` per device on both |
| `F.linear` fp64 | — | **BITWISE** | 0 | 0 | |
| `sum(dim=-1)` fp64, K ∈ {2…4096} | [256,K] | **BITWISE** | 0 | 0 | |
| `sum(dim=-1)` fp32, K ≤ 256 | [256,K] | **BITWISE** | 0 | 0 | |
| `sum(dim=-1)` fp32, K = 4096 | [256,4096] | **TOL** | 221/256 rows | 224 ulp | order-only |
| `amax` / `max` (fp64+fp32, K ∈ {2…4096}) | [256,K] | **BITWISE** | 0 | 0 | order-free selection |
| silu fp64, general ±20 | 200,144 | **TOL** | 0.60 % | 2 | witness x=−7.787339516760166: cpu `0xbf6a75ec50963dd0` gpu `…dd2` |
| **silu fp64/fp32, the limb-saturated domain {0} ∪ \|x\| ≥ 4096** | 70,000 | **BITWISE** | 0 | 0 | silu(±big) == ±x / ±0 EXACTLY on CUDA — W-F F2c's claim, now measured for BOTH dtypes and both saturation directions |
| sigmoid fp64 general / saturated | 200,144 / 70,000 | **TOL** 0.56 %, ulp 2 / **BITWISE** | | | |
| sigmoid fp32 general | 200,144 | **TOL** | 13.0 % | 4 | the G0 confound quantified at 200k scale (549/4257 ≈ 12.9 % on W-F's slice — consistent) |
| silu fp32 general | 200,144 | **TOL** | 13.8 % | 4 | max_abs 9.5e−7 ≪ 0.5 nibble margin |
| exp fp64 / fp32, x ≤ 0 (softmax's domain) | 200,144 | **TOL** | 6.3 % / 30.6 % | 1 / 2 | 1-2 ulp; max_abs on finite outputs 1.1e−16 (fp64) |
| exp general (x > 0 too) | 200,144 | **TOL** | 6.3 % / 30.3 % | 1 / 2 | large finite outputs make abs big (5.4e39 fp64 = exp(92.7)) — ulp is the honest metric |
| log fp64 / fp32, x > 0 | 200,144 | **TOL** | 0.08 % / 3.4 % | 1 / 1 | |
| **log on the DEPLOYED ladder domain `16^j·nib`** (j ∈ [0,8), nib ∈ [1,16) at 1/64 steps) | 8,184 | **TOL — but KEY-STABLE** | 0.024 % / 3.3 % | 1 / 1 | **0 ladder-KEY mismatches both dtypes**: CUDA log never crosses a `floor(log16)` boundary CPU doesn't |
| sqrt / rsqrt (fp64+fp32) | 200,144 | **TOL** | 1.3–34 % | 1–2 | rsqrt the most divergent-rate op measured; all ≤ 2 ulp |
| softmax fp64 [256,512] ±20 | 131,072 | **TOL** | 69.6 % | 7 | max_abs 5.6e−17; **row-argmax equal on every row**; deterministic run-to-run |
| softmax fp32 [256,512] ±20 | 131,072 | **TOL** | 57.6 % | 5 | max_abs 2.2e−8; row-argmax equal; deterministic |
| the §653 log-sink reciprocal formula (composed) fp64 | 8 nib × 8 j | **TOL** | 1/8 | 1 | max_rel 2.08e−16 ≪ the proven ε_r = 2.109e−15 bound (W-F F1d swept all 2³²−1 divisors ON GPU — cross-device rel is a different, smaller quantity) |
| same formula fp32 | 8 × 8 | **TOL** | 5/8 | 1 | max_rel 1.1e−7 ≈ 1–2 ulp fp32 (the fp32 limb cell does not use this formula — recorded for completeness) |
| searchsorted int64 | 200,000 keys/queries | **BITWISE** | 0 | 0 | W-F Z4 re-confirmed |
| GPU run-to-run determinism | every op above, 2× | **DETERMINISTIC** | — | — | no op in the vocabulary showed run-to-run nondeterminism (atomics nondeterminism exists only in CooLinear's index_add — W-F G1's recorded caveat, outside this torch-op census) |

## 2. Decode-margin impact (what a wave citing this table needs)

1. **The only DEFECT ever found in the vocabulary is fp64 `pow(2,k)`** — and it
   is FIXED: `exp2` is exact for every integer k ∈ [0,1023] on both devices.
   The full 128-k defect set (vs W-F's 5-k domain-limited set) is recorded in
   `results/census_gpu_vs_cpu.json` §C1 — cite it if anyone reintroduces a
   pow-based 2^k on CUDA fp64.
2. **The G0 confound is quantified, not anecdotal**: fp32 silu 13.8 %, sigmoid
   13.0 %, exp 30.6 % divergence rate at 1–4 ulp on general arguments.  Any
   cross-device differential of a path computing these MUST be same-device
   (W-F's harness rule), or tolerance-stated at ~1e−7 (fp32) / ~1e−16 (fp64)
   abs scale.
3. **The limb datapath's silu claim holds for both dtypes**: on the saturated
   domain {0} ∪ |x| ≥ 4096 CUDA silu/sigmoid is EXACT — 0/70,000 for fp64 AND
   fp32.  Cross-device bit-exactness of a fused path is reachable exactly when
   its transcendental arguments are saturated or integral.
4. **GEMM/reduction order**: fp64 GEMM is bitwise CPU==CUDA on this stack for
   every shape tried (K ≤ 1024); fp32 diverges only at K = 1024 (and 4096-row
   sums) at ulp scale with cancellation-driven rel — the W-F G1 ~1e−7 gather
   residue is the same class.  Safe under 0.5 decode margins everywhere.
5. **The log-key ladder is KEY-STABLE**: on its deployed domain CUDA-vs-CPU
   log divergence (1 ulp) never flips `floor(log16 x)` — 0/8,184 both dtypes.
6. NaN **payload bits** differ cross-device on 0/0-style inputs (2 lanes per
   200k in div/fmod): both devices produce NaN as a VALUE; no deployed path
   reads NaN payloads.

## 3. Gaps (stated)

1. Torch ops only; Triton libdevice (`tl.sigmoid`/`tl.exp` in
   `c4_min/fused_sparse_ffn.py`) is the same libdevice family but is cited
   from W-F G1, not re-measured here.
2. Batteries are seeded random + structured boundaries, not exhaustive (except
   pow2/exp2: fully exhaustive over integer k ∈ [0,1023], and the ladder
   domain: exhaustive at 1/64 nib resolution).  Rates are battery-scoped.
3. Single GPU model (A500, Ampere) + single stack (2.10.0+cu128); other
   arches/toolkits can differ (the W-F pow defect set was arch-independent
   within libdevice, but that is a prior, not re-proven here).
4. cuBLAS heuristics are shape-dependent: the fp64-bitwise GEMM result is for
   [32,K]@[K,32] K ≤ 1024 and F.linear [256,64]; other shapes may tile
   differently (the census states its shapes, and every row records
   run-to-run determinism).

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=1 CENSUS_DEV=cuda:0 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
  python analysis/interp_gpu_census/census_gpu_vs_cpu.py        # 14 s, <1 GiB VRAM
```
