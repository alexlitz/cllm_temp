# H.264 decode resolution-scaling on the min-LLM — measured native-c4 + transformer projection

Date: 2026-09-06 · Branch: `h264-resolution-scaling` · Work dir: `c4_release/h264_c4/`
Builds on `H264_ON_C4_2026_09_06.md` (branch `h264-on-c4`).

## TL;DR

- **Part A is MEASURED, byte-exact, on native c4** (the same `./c4` VM that runs
  Doom byte-exact). The minimal baseline-intra CAVLC decoder decodes **QCIF
  176×144, CIF 352×288, 480p 640×480, and 720p 1280×720** BYTE-EXACT vs ffmpeg
  (L∞=0) on native c4. **All four stay in the decoder's `nC 0..3` scope — none
  hit the coeff_token Table-C (`4 ≤ nC < 8`) blocker** (achieved with smooth
  black→white gradient content at QP 40, the same low-complexity/high-QP trick
  the original tiny clips used).
- **c4-instr/frame scales linearly in pixels** at **~940–970 instr/pixel**
  (~240K–248K instr/macroblock). The split is **~1–4% serial CAVLC / ~86–89%
  parallel reconstruction / ~9–10% one-time IO/overhead** — the IO overhead
  amortized from **33.5% at 16×16 → ~9.6% at ≥ QCIF** exactly as predicted.
- **Part B is a PROJECTION (clearly labeled)**, NOT a full H.264-on-transformer
  port. Mapping the measured split onto the transformer at the measured per-step
  / batched-verify rates gives **sub-realtime decode fps at every resolution**
  (QCIF ~0.1–1.0 fps, down to 720p ~0.008–0.03 fps). The native-c4 *draft* side
  is faster (QCIF ~12–22 fps → 720p ~0.35–0.64 fps) but the transformer *verify*
  is the wall. Realtime H.264 decode on the transformer is **not** reached by
  this decoder at these resolutions — consistent with the "gameplay realtime is
  hard" per-step × step-count wall.

## Scope limits (unchanged from the baseline decoder)

`nC 0..3` coeff_token regime only (Table C `4 ≤ nC < 8` not transcribed →
dense/textured content blocked), **intra-only**, **no deblock**, no B/P/motion-
comp/CABAC. The resolution clips are chosen (gradient + QP 40) to stay in scope.
This is a **minimal baseline** decoder, not a conformance decoder. NEVER a dense
strawman — this is the real sparse per-pixel/per-MB path.

---

## Part A — resolution scaling on native c4 (MEASURED, byte-exact)

Clips: `ffmpeg -f lavfi -i "gradients=s=WxH:...:nb_colors=2" -c:v libx264
-profile:v baseline -x264-params cabac=0:bframes=0:no-deblock=1:qp=40
-frames:v 1 -pix_fmt yuv420p`, one I-frame each. Native decode:
`c4 h264c4.c clip/res_<r>.264 out.yuv` then `cmp` the leading
`W*H + 2*(W/2)*(H/2)` YUV bytes vs the ffmpeg reference.

Total instr/frame is the native `./c4` `cycle =` count. The split is from
`measure_c4.py` (compiles `h264c4_prof.c` with the c4_release `compile_c` — the
same ISA the neural VM runs — and attributes every c4 instruction to the
function on the JSR stack). Profiler total matches native within startup noise,
and the profiler re-confirms byte-exact vs ffmpeg per clip.

| res  | W×H       | MBs  | native c4 instr/frame | byte-exact | SERIAL % | PARALLEL % | OVERHEAD % | instr/pixel | instr/MB |
|------|-----------|-----:|----------------------:|:----------:|---------:|-----------:|-----------:|------------:|---------:|
| QCIF | 176×144   |   99 |         24,483,124    |   YES      |   2.1    |    88.2    |    9.7     |     966     | 247,304  |
| CIF  | 352×288   |  396 |         98,457,567    |   YES      |   4.4    |    86.3    |    9.4     |     971     | 248,630  |
| 480p | 640×480   | 1200 |        290,118,844    |   YES      |   1.6    |    88.8    |    9.6     |     944     | 241,766  |
| 720p | 1280×720  | 3600 |        865,239,434    |   YES      |   1.0    |    89.4    |    9.6     |     939     | 240,344  |

(For reference, the original 16×16 flat clip: 332,715 instr, split 6.5/60.0/33.5.)

**Which hit the Table-C blocker: NONE.** All four decode byte-exact in the
`nC 0..3` regime. The gradient/high-QP content keeps coefficients sparse enough
that the busiest 4×4 block stays `nC < 4`. (Textured/dense content at these
resolutions WOULD hit `nC ≥ 4` and need Table C — that remains the documented
gap, e.g. the `tex32` clip is dense and is NOT byte-exact under the profiler's
allocator.)

### How the split shifts with resolution (all as predicted)

- **One-time IO / overhead amortizes.** `build_tables` (~11.5K instr) and SPS/PPS
  parse are FIXED per stream; `alloc_planes` memset + `emit_plane` are per-pixel.
  As a fraction, overhead fell **33.5% (16×16) → 9.7% (QCIF) → 9.4% (CIF) →
  9.6% (480p) → 9.6% (720p)** — the fixed part is negligible by QCIF and the
  residual ~9.6% is the per-pixel plane-alloc + YUV-emit floor (itself byte-
  serial, but a one-time write, not per-pixel-recompute).
- **Parallel reconstruction is the bulk (~86–89%)** and is dead-linear in pixels
  (`decode_mb_i16` ~31%, `idct4x4` ~17%, `decode_chroma_intra` ~12%, `posclass`
  ~8%, `pred_i16`/`pred_chroma`/`dqv`/`clip255` — all pixel/block-batchable).
- **Serial CAVLC (~1–4%) scales with coded coefficients, not pixels.** It is
  small here because the gradient content is DC-dominated (x264 logs `i8c dc:
  100%`); on busier (in-scope) content the serial share rises (the original tiny
  gradient clips reached 14–22%, and the 32×32 texture clip 39%). The serial
  share is content-driven, not resolution-driven.
- **Per-pixel cost is flat (~940–970 instr/px)**; the slight decrease at larger
  frames is the fixed overhead amortizing. This confirms decode cost ≈ linear in
  frame area for in-scope content.

---

## Part B — transformer (min-LLM) decode fps per resolution (PROJECTION)

**This is a projection, not a measured transformer H.264 run.** It maps the
MEASURED per-frame c4-instr split onto the transformer at the measured per-step /
batched-verify rates, under the same two-track draft-verify architecture the Doom
work uses (`DOOM_ON_TRANSFORMER_CAPSTONE_2026_08_06.md`,
`CLEVER_DOOM_REALTIME.md`):

- **Parallel reconstruction (~86–89%)** — the Mandelbrot/shader-class batch piece.
  IDCT / Hadamard / dequant / intra-prediction / clip over a fixed 16×16+8×8 grid
  is uniform arithmetic → a megakernel-style batched gather. **Wavefront caveat
  (honest):** intra-prediction has a real dependency — a macroblock reads its
  left/top neighbours' reconstructed pixels — so MBs are NOT all independent.
  Along an anti-diagonal of the MB grid they ARE independent, so the reconstruction
  batches over the intra **wavefront** = `MBW + MBH − 1` batched forwards
  (QCIF 19, CIF 39, 480p 69, 720p 124), each doing up to `min(MBW,MBH)` MBs in
  parallel. Batched → the recon step-count collapses to the wavefront.
- **Serial CAVLC (~1–4%)** — the draft-verify front-end. Bit-serial, data-
  dependent control flow (the Doom-render-class piece). The byte-exact native-c4
  *draft* runs it fast; the transformer *verifies*. This is the serial bound.

Rates (measured, from the Doom/clever perf docs):
- **Per-step (single-lane, game-logic): 15 µs/step 1-GPU, 7.5 µs/step 2-GPU.**
- **Batched-verify throughput floor: ~24.6 Msteps/s** (clever fp32 cell, occupancy-
  bound on an idle A5000). These are self-consistent: 15 µs single-lane × ~369
  effective batch ≈ 24.6 Msteps/s.

### Native-c4 DRAFT fps (whole frame on native c4 — the draft-side reference)

Native c4 measured at **~300M instr/s on this machine** (this `./c4` binary,
compile + decode; marginal decode-only rate 294M/s from the 720p−CIF delta). The
brief's **~550M instr/s** is a faster reference build. fps = rate / instr-per-frame.

| res  | native instr/frame | native-c4-draft fps @300M (measured) | @550M (ref) |
|------|-------------------:|-------------------------------------:|------------:|
| QCIF |       24,483,124   |               **12.25**              |    22.46    |
| CIF  |       98,457,567   |                **3.05**              |     5.59    |
| 480p |      290,118,844   |                **1.03**              |     1.90    |
| 720p |      865,239,434   |                **0.35**              |     0.64    |

### min-LLM (transformer) DECODE fps — PROJECTION

Two coherent honest views (both sub-realtime):

**Projection A — serial-latency bound** (parallel recon batched over the intra
wavefront; serial CAVLC verified at the single-lane per-step latency). steps/frame
= serial-CAVLC c4-instrs + wavefront batched-forwards. This is the pessimistic /
un-batched-verify view.

| res  | serial steps | wavefront batches | steps/frame | fps @15 µs (1-GPU) | fps @7.5 µs (2-GPU) |
|------|-------------:|------------------:|------------:|-------------------:|--------------------:|
| QCIF |     514,281  |         19        |    514,300  |     **0.13**       |      **0.26**       |
| CIF  |   4,333,044  |         39        |  4,333,083  |     **0.015**      |      **0.031**      |
| 480p |   4,642,850  |         69        |  4,642,919  |     **0.014**      |      **0.029**      |
| 720p |   8,654,139  |        124        |  8,654,263  |     **0.008**      |      **0.015**      |

**Projection B — batched-verify throughput** (the actual proposed draft-verify
architecture: the byte-exact native-c4 draft produces the whole frame's step
trace; the transformer verifies EVERY step in batched forwards; fps = throughput
/ steps-per-frame). Occupancy-bound.

| res  | verify steps/frame | transformer decode fps @24.6 Msteps/s |
|------|-------------------:|--------------------------------------:|
| QCIF |       24,483,124   |               **1.00**                |
| CIF  |       98,457,567   |               **0.25**                |
| 480p |      290,118,844   |               **0.085**               |
| 720p |      865,239,434   |               **0.028**               |

### Clean resolution → decode-fps table

| res  | native-c4-draft fps (@300M meas / @550M ref) | transformer-verify fps 1-GPU / 2-GPU (Proj. A) | transformer batched-verify fps (Proj. B) |
|------|:--------------------------------------------:|:----------------------------------------------:|:----------------------------------------:|
| QCIF |               12.25 / 22.46                  |               0.13 / 0.26                      |               1.00                       |
| CIF  |                3.05 / 5.59                   |               0.015 / 0.031                    |               0.25                       |
| 480p |                1.03 / 1.90                   |               0.014 / 0.029                    |               0.085                      |
| 720p |                0.35 / 0.64                   |               0.008 / 0.015                    |               0.028                      |

---

## Honest reading

- **Part A (native c4) is MEASURED and byte-exact** at every resolution; the
  instr/frame + split table is real. Decode cost is linear in pixels
  (~940–970 instr/px), serial CAVLC is small and content-driven (not resolution-
  driven), and IO overhead amortizes to ~9.6%.
- **Part B is a PROJECTION** = (measured per-frame c4-instr split) × (measured
  transformer per-step / batched-verify rate), under the wavefront-batching
  caveat. It is **NOT** a full H.264-on-transformer port — that (weights that
  compute IDCT/pred/CAVLC as a batched megakernel + a bounded-KV entropy front-
  end) is the follow-up.
- **The transformer is far below realtime for H.264 decode** at these resolutions
  under any of the three honest projections. The reconstruction batches cheaply
  (the recon step-count collapses to the ~19–124 wavefront), but (Proj. A) the
  serial-CAVLC verify at single-lane latency and (Proj. B) the total-step batched-
  verify throughput both bottleneck: even QCIF is ~0.1–1 fps, 720p ~0.008–0.03 fps.
  The native-c4 draft is the fast side (QCIF ~12–22 fps); the transformer verify
  is the wall — the same per-step × step-count wall the Doom gameplay work hit.
- **Wavefront caveat repeated:** treating reconstruction as batchable over the
  intra anti-diagonal is the optimistic-but-defensible model; it honestly accounts
  for the left/top intra-prediction dependency by charging `MBW+MBH−1` sequential
  batched forwards. If a more faithful port cannot keep the recon in that
  batched-friendly form, the parallel share would cost more.
- **Never dense.** All counts are the real sparse per-pixel/per-MB gather path
  (native c4 + the sparse-COO transformer per-step rate), not a dense-GEMM
  strawman.

## Reproduce

```
# byte-exact native c4 decode at each resolution:
c4 h264c4.c clip/res_qcif.264 out.yuv > c4.out
head -c 38016  c4.out | cmp - clip/res_qcif_ref.yuv     # QCIF, identical
# (CIF 152064, 480p 460800, 720p 1382400 leading YUV bytes)

# split profile (C4_PROF_MAX_CYCLES for >200M-instr frames):
C4_PROF_MAX_CYCLES=1000000000 python3 measure_c4.py clip/res_720p.264 clip/res_720p_ref.yuv
```

## Files

- `c4_release/h264_c4/clip/res_{qcif,cif,480p,720p}.264` + `*_ref.yuv` — resolution
  clips (gradient, QP 40, baseline-intra CAVLC) + ffmpeg byte-exact refs.
- `c4_release/h264_c4/prof/prof_{qcif,cif,480p,720p}.txt` — captured profiler splits.
- `c4_release/h264_c4/measure_c4.py` — profiler (+ `C4_PROF_MAX_CYCLES` env).
- Decoder/reference/README unchanged from `h264-on-c4`.
