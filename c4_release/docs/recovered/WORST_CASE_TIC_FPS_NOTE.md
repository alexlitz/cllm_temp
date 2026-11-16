# DEMO1 worst-case gameplay-tic fps — cross-reference (analysis lives in c4_doom)

The per-tic transformer-side step-count DISTRIBUTION across DEMO1 gameplay was
measured on the native `c4vm32.py` (byte-exact, memory-light, **NO model load**)
in the c4_doom repo. This note records the verdict on the c4_release side; the
full report + tool + captured data are in
`c4_doom/.wt-worstcase/id_port/WORST_CASE_TIC_FPS.md` (branch
`worst-case-tic-fps-2026-08-09`, commit `234742e`).

## The question

Every prior fps figure (56.5 fps full-neural, 138 fps hybrid) was on ONE STEADY
tic (the STATIONARY DEMO1 intro, frame 54edb39f). Does the floor hold in the
WORST case (heavy combat / many thinkers / open visplane-heavy views)?

## The measured answer (163 gameplay tics, lt 71-128 + 355-411 + 557-604), @18.6 ns/step

| split | steady tic | median tic | p95 tic | WORST (max) tic | worst 1G / 2G |
|---|---:|---:|---:|---:|---|
| full-neural (raw ~8M) | 8,068,960 | 7,088,448 | 7,660,787 | **7,998,054** | **6.7 / 13.4 — fails** |
| txr-side hybrid (blit native, ~950K-1.65M) | 1,654,610 | 1,249,427 | 1,437,759 | **1,628,559** | **32.9 / 66.0 — 1G DIP** |
| game-sim-only hybrid (render native, ~62-86K) | 67,878 | 67,610 | 76,612 | **86,274** | **623 / 1246 — holds** |

## Verdict (blunt)

- **Full-neural does NOT hold 35 fps at ANY tic** (best ~7.6 fps 1G). The prior
  "35 fps" was never the raw full-neural stream — it was the render-blits-native
  HYBRID, and specifically the a6435d120 ~950K reference frame (FixedMul+libc
  also folded), not this measured 1.65M frame.
- **The txr-side HYBRID holds 35 at the median tic (43 fps 1G) but DIPS to
  32.9 fps 1-GPU at the worst-case (1.63M-step) tic** (p95 37.4 is the knife
  edge; 1G<35 boundary = 1,536,098 txr-steps). Holds >=35 on 2 GPUs at every tic
  (worst 66 fps).
- **The game-sim-only HYBRID (the user's "Doom gameplay on the transformer")
  holds 35 by ~18x at EVERY tic — worst-case (peak monsters) 86,274 steps =
  623 fps 1G / 1246 fps 2G.** Even the 30+-monster stress projection (~164K
  steps) is 328 fps 1G. This is the honest, robust floor.
- The worst case is driven by OPEN visplane/drawseg-heavy VIEWS (corr 0.994 /
  0.996 with txr-side steps), NOT monster count (corr 0.109). The game-sim worst
  tic is a separate, thinker-count-driven tic.

Golden `174ece66` UNCHANGED (analysis-only; no build path touched).
