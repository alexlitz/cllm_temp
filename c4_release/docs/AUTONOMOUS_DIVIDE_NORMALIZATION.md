# Exact normalization anchors: isolated continuation

This experiment repairs the normalization failure of the scalar radix-16
component without changing stock Qwen2 classes, layer count, hidden width,
FFN width, vocabulary, or tied embeddings. It does **not** integrate DIV/MOD
into the VM. The original 52-case failure report from `e5201c1e` is retained
unchanged; that result remains correct for its original normalization.

## Why a larger single anchor was insufficient

With a single compensator `K=2**20`, normalized ONE is exactly one, but
RMSNorm still changes some other fp32 payload values. Its separate reciprocal
square-root and weight multiplications introduce rounding even when their
product maps ONE exactly. Across the original 52 cases, the radix component
measured 49 correct quotients and only 21 rounded remainders, with or without
64/256 live-value lanes.

`K=sqrt(896)*2**15` works on the tested CPU: gamma rounds to 32768 and
reciprocal square-root rounds to `2**-15`. But the same stock CUDA RMSNorm
returns `3.0517574487021193e-05`; normalized ONE becomes
`0.9999998807907104`. Thus that CPU result is not portable evidence.
These controls and failed cases are retained in
[`results/divide_norm_anchor_design.json`](results/divide_norm_anchor_design.json).

## Three anchors and final cancellation

Use `896 = 24**2 + 16**2 + 8**2`. Store three constants
`(24,16,8)*G` in residual channels and set every RMSNorm weight to `G`,
where G is a power of two. The anchor-only variance is exactly `G**2`.
For the tested payload sizes it stays at that rounded value, so normalization
uses the exact factors `1/G` and `G`. Normal-range fp32 payloads are preserved;
very small subnormal gate tails can underflow during the first multiplication.

The VM prototype uses **G = 2^20**, anchors **25,165,824 / 16,777,216 /
8,388,608**, in channels **1, 889, 890**. This allocates **891/896 channels**.
A smaller G = 2^15 passed the component but did not cover prompt-row VM junk:
the CPU HALT probe observed payload squared norm 179,053, anchor residual
0.1875 after cancellation, and still emitted the right tokens. The larger
scale makes cancellation exactly zero on that probe. The smaller-scale
result is retained as a separate control.

The tied embedding head cannot retain those large common anchors: without
cancellation its first output is token 0 with zero top-two margin, rather
than the PC marker. Three ordinary units in the **last FFN** each compute
`-SiLU(32*ONE)*anchor/32` and write it to the corresponding anchor lane.
When normalization is exact this cancels the stored value exactly. The
units run after the final layer's attention keys/values have already been
created, so the cache keeps its normal anchor values. The final RMSNorm and
lm_head see zero anchor lanes and retain positive valid-token margins.
There is no host overlay, custom mask, extra forward, or altered model class.

This prototype fills the two auxiliary embedding columns on every vocabulary
row. That adds 303,872 nonzero embedding entries and nine FFN weights; total
parameter count remains 494,032,768. It is an isolated correctness probe,
not a minimum-nonzero-weight result.

## Measured component and VM gates

- The three-anchor CPU component at G = 2^20 passes **256/256 quotients,
  256/256 rounded remainders**, with every intermediate limb within half an
  integer unit and 256 additional live-value lanes.
- The stock CUDA component at G = 2^15 independently passes the same 256
  cases and interfaces. Its peak allocation is 114,036,736 CUDA bytes and
  peak RSS 1,360,296 KiB. This is a compiled-FFN component test, not tokens.
- Stock CPU/CUDA RMSNorm vector probes preserve all tested normal payloads
  at both three-anchor scales, for 0/64/256/512 background lanes. The
  single-anchor CUDA discrepancy remains in the report.
- The CPU stock-model HALT probe emits **36/36 tokens exact**, with exact
  anchor cancellation. The maximum last-MLP normalization difference is
  approximately 3e-40 (subnormal tails). Marker, zero-byte, and stop margins
  are all strictly positive.

Reports:
[`CPU arithmetic`](results/divide_radix16_three_anchor_cpu256.json),
[`CUDA arithmetic`](results/divide_radix16_three_anchor_cuda256.json),
[`CPU VM`](results/vm_norm_anchor_cpu_halt.json).

The isolated stock GPU VM passes **8/8 programs, 116/116 frames, and
4,068/4,068 generated tokens**: HALT, zero, MUL wraparound, arithmetic SHR,
overlapping byte/word writes, sum15, and present/missing memory after 32 NOPs
(the latter two are each 39-frame runs). See
[`results/vm_norm_anchor_gpu_smoke.json`](results/vm_norm_anchor_gpu_smoke.json).
Each stream has batch size one; there are **4,068 generation forward calls**
and **one separate unstripped diagnostic prefill**, not 4,068 calls per case.
The runtime input guard checks token-only inputs with ordinary KV caching.

Every final anchor is exactly zero. Maximum last-MLP normalization change
is 7.35e-40, confined to subnormal gate tails; observed payload squared norm
reaches 8,235,759.5. Minimum top-two output margins are 7,550,608 for markers,
6,676,848 for zero bytes, and 12,706,202 for stop tokens. All corresponding
margins over unused vocabulary row zero are positive. The model remains
stock Qwen2ForCausalLM, 24 layers, 896 hidden, 4864 intermediate, tied storage,
and 494,032,768 parameters. Three extra FFN units bring last-layer usage to
856; architecture width is unchanged.

The shared-GPU run took 398.55 seconds including construction, allocated at
most 2,211,504,640 CUDA bytes (2.06 GiB), and reached 3,390,272 KiB RSS
(3.23 GiB). It used physical GPU1 with TF32 disabled. Canonical normalization
is unchanged. These eight cases do not replace the full baseline/history
regression required before changing canonical weights.

## Code boundaries and reproduction

`autonomous_qwen05b_anchor_base.py` snapshots the canonical builder whose
original source SHA-256 is
`159bda6410b4aa49dbab526c9c1a1adef8c472f324d5ce61d467b405f46e63cc`.
Only its oracle import is renamed to the adjacent isolated snapshot.
`autonomous_qwen05b_normanchor.py` changes weights before execution and adds
the two auxiliary channels plus three cancellation units.
`validate_normanchor_base.py` snapshots the canonical token validator with
its builder import redirected to this isolated wrapper. No canonical file
is edited. Synthetic tests assuming one `COMP` lane must initialize all
three anchors and the explicit normalization gain to test this builder.

```sh
PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m c4_min.divide_radix16_feasibility --three-anchor \
  --gain-exponent 20 --device cpu --extra 228 --report /tmp/radix-cpu256.json

# The recorded CUDA arithmetic gate used gain exponent 15:
CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
  USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m c4_min.divide_radix16_feasibility --three-anchor \
  --gain-exponent 15 --device cuda:0 --extra 228 --report /tmp/radix-cuda256.json

PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  python -m c4_min.validate_normanchor_math --device cpu \
  --report /tmp/norm-math-cpu.json

CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
  USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m c4_min.validate_normanchor --device cuda:0 \
  --report /tmp/norm-vm-smoke.json

PYTHONHASHSEED=0 PYTHONPATH=c4_release USE_TF=0 USE_FLAX=0 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m pytest -q c4_release/tests/test_divide_radix16_feasibility.py
```

Six CPU tests passed in 11.14 seconds. They retain the original normalization
failure gate and add the repaired actual-RMSNorm arithmetic gate and exact
last-FFN anchor cancellation.

The integer component still excludes divisors below 16 and has no compiled
MOD byte decoder. The VM has not received the division circuit, its live-band
allocation, or its result routing. Full baseline/history regression of any
canonical normalization change remains required; the bounded results here
are not a universal activation-bound proof.
