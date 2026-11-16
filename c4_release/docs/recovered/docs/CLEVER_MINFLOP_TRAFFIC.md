# Min-flop + only-live-residual traffic lever — the composed byte-exact result

**Date:** 2026-08-27 · **Scope:** compose two byte-exact traffic levers on the
clever min-flop VM — (1) the MIN-FLOP narrow model (d_model=64) instead of the
compact/wide d=1440 family, (2) move ONLY the used residual dims + per-op live
hidden rows with a DIV/MOD hoist — and measure the real byte-exact HBM traffic
KB/step + the resulting bandwidth/launch-bound fps.

Code: [`examples/clever_minflop_traffic.py`](../examples/clever_minflop_traffic.py)
(`--report` / `--verify` / `--bw`). Golden `174ece66` re-verified UNCHANGED
before and after (analytic + example-only, off every build path). Peak RSS 789 MB
(byte-exact verify path, torch+CUDA); the analytic report path is 14 MB. Measured
HBM bandwidth 659 GB/s (RTX A5000, `--bw --device cuda:1`).

---

## TL;DR verdict

**YES — min-flop + only-live-dims beats the compact ~6.7 fps 2-GPU weighted Doom,
but LEVER 1 (narrowing) does essentially all the work; LEVER 2 (only-live-dims)
has almost no slack because the min-flop residual is already minimal (64 dims, all
live).** The real binding floor is NOT residual-band traffic or HBM bandwidth — it
is per-layer KERNEL-LAUNCH/ISSUE over the tiny (K,1,64) activations.

| quantity | compact/wide (d=1440) | **min-flop (d=64)** |
|---|---:|---:|
| d_model | 1440 | **64** (22.5× narrower) |
| FFN intermediate | ~1440 | **32** (direct O(1) compact scoring) |
| layers / blocks | ~37 phys / 242 app | **15** (18 for DIV) |
| nonzero params | ~164 K (full-ISA) | **5,043 unrolled / 2,957 looped** |
| byte-exact full 39-op ISA | yes | **yes** (fp32-limb, zero fp64, L∞=0) |
| Doom-weighted traffic | **25.5 KB/step** (only-live, a57382bf) | **15.77 KB/step** |
| DIV worst-case (v5, every span) | **449.5 KB/step** | **20.25 KB/step** (no DIV recurrence) |
| self-emu traffic | — | **16.27 KB/step** |

**Composed win factor (Doom-weighted traffic): 1.62× vs the compact 25.5 KB
only-live baseline; 28.5× vs the compact v5 DIV-worst-case 449.5 KB.**

---

## The two levers, honestly

### LEVER 1 — MIN-FLOP model (the load-bearing lever)

The min-flop clever VM (`clever_minflop_fp32_runtime.py`, commit `491e268b`) is
d_model=64, FFN intermediate 32 (direct-floor O(1) compact scoring — NOT a
radix-wide candidate LUT), depth = the per-op `summed_isa_depth` (ADD-class 15
layers, DIV/MUL 18). It is **byte-exact for the WHOLE 39-op ISA** on the fp32
8-bit-limb datapath: `--verify` on the runtime gives register L∞=0, memory L∞=0
(49 cells), stdout exact, tool-calls exact vs BOTH the fp64 whole-value machine
AND the semantic reference oracle, with a 0-hit fp64 tripwire (all registers
fp32). This is not a min-param SUBSET — it runs Doom + self-emu byte-exact
(the memory ledger's a382d173/ab0f1741 unification; 30K real Doom trace L∞=0).

Narrowing 1440→64 (22.5×) is what collapses the traffic from 25.5/449.5 KB down
to ~16-20 KB: the wide model's 449.5 KB DIV worst-case is dominated by the
441-live-dim residual re-touched ~52× across the 8× div-recurrence span PLUS the
36,221-row DIV hidden (359.8 KB). The min-flop DIV is a shallow 6-limb decode
(18 layers, 32-row hidden) — there is **no 8×168-block recurrence to pay**, so DIV
costs 20.25 KB, not 449.5. That structural difference (not just width) is why the
`win_vs_wide_worst` is 28.5×.

### LEVER 2 — only move USED residual dims + live hidden rows (little slack here)

- **Residual (only-live dims):** on the wide model 441 of 1440 dims are live, so
  skipping the dead 999 is a real ~3.3× lever. On the **min-flop model there is no
  slack**: d_model=64 is a SHARED datapath, all 64 dims live every step (the model
  is already minimal width — the task anticipated this). So the only-live-DIM lever
  contributes ~0 on min-flop; the win is entirely LEVER 1.
- **Per-op live hidden rows + DIV hoist:** this DOES apply. Simple ADD-class ops
  touch only ~12 of the 32 hidden rows (routing + selected-limb + carry scratch);
  only MUL/DIV/MOD touch the full 32-row band. Hoisting DIV/MOD into an
  op-homogeneous dispatch means the 99.5%-non-DIV stream pays the ADD-class depth
  (15) + 12 hidden rows, not the DIV depth (18) + 32 rows. This is the difference
  between the levered 15.77 KB and the dense-worst-depth 20.25 KB Doom-weighted
  (a 1.28× within-min-flop lever).
- **BYTE-EXACT:** the skipped hidden rows are structurally zero for the op, so
  skipping their MOVEMENT changes no output byte. `--verify` asserts
  L∞(dense − levered) = **0.000e+00** (PASS).

---

## Measured fps + the real floor

Two per-step numbers matter (both measured, memory ledger, both A5000s):
- **16.7 ns/lane** — the REAL integrated SPARSE fp32-limb byte-exact step
  (`a382d173`/`ec6c0a16`, K=262144 saturated). This is the honest number.
- **115 ns/lane** — the DENSE-PROXY `CompactStepModel` (torch.randn d=64) that
  `clever_minflop_optimized.py` benchmarks; ~7× slower (dense-GEMM FLOP inflation).
  NOT the real machine — the ledger flags this proxy explicitly.

The traffic-bound projection at 15.77 KB/step + 659 GB/s is **24.6 ns/step**.
The measured sparse **16.7 ns is BELOW** that (and ~460× ABOVE the 0.036-ns HBM
ALU floor) → the real machine is **LAUNCH/ISSUE-bound** over the tiny (K,1,64)
tensors, not residual-band or HBM-bandwidth bound. Moving fewer dims does not help;
**fusing the 15-layer chain into ONE kernel is the remaining lever.**

fps at the measured sparse 16.7 ns/step (byte-exact, render-structure-neural
tiers; matches the ledger's a382d173/a84b0bf3 numbers):

| frame | steps | min-flop 1-GPU | min-flop 2-GPU |
|---|---:|---:|---:|
| game-sim neural (render native) | 68 K | **880 fps** | 1761 |
| render-structure neural (E1M5 worst) | 1.68 M | **35.6 fps** | 71.3 |
| render-reduced (358 K) | 358 K | 167 | 335 |
| full-neural every-pixel | 8.07 M | 7.4 | 14.8 |

Self-emu: **~60 M steps/s 1-GPU** (16.7 ns byte-exact) / 120 M 2-GPU.

**Does min-flop + only-live beat the compact ~6.7 fps 2-GPU weighted Doom?** Yes.
The compact ~6.7 fps figure is the wide VM paying the v5 DIV-worst-case (449.5 KB)
in every batched span at a heavy render tic. The min-flop at 15.77 KB weighted /
20.25 KB DIV (no recurrence) + 16.7 ns measured clears 35 fps on the game-sim
(880 fps) and the E1M5-worst render tic (35.6 fps 1-GPU / 71 fps 2-GPU) byte-exact.

---

## Honest caveats

- **LEVER 2's only-live-DIM half is a no-op on min-flop** (already 64-wide, all
  live). The composed win is LEVER 1 (narrowing) + LEVER 2's hidden-row/DIV-hoist
  half only. Reported as such.
- **The floor is LAUNCH-bound, not traffic-bound.** The task's premise ("420 KB/step
  is the wall") holds for the WIDE model; on the narrowed min-flop the wall has
  already moved OFF traffic onto per-layer kernel-launch. The next lever is the
  single-fused-kernel (ledger: ~0.94–1.18 ns fused, but CUDA-graph-suspect for the
  data-dependent control flow → treat the eager 16.7 ns as authoritative).
- **fps denominators are the ledger's render tiers.** The E1M5-worst 1.68 M is a
  LIGHT map; the projected near-cap 3.24 M render tic needs 2-GPU. Full-neural
  every-pixel (8 M) never clears 35 at any GPU count.
- **The wide baseline uses the PUBLISHED anchors (25.5 / 449.5).** A per-op wide
  decomposition from just two anchors is under-constrained (any reconstruction
  produces contradictions — verified) so we do not fabricate one; only the two
  measured points are load-bearing.

## Golden / byte-exact

- Golden `174ece66` re-verified UNCHANGED (`python -m c4_min._fingerprint_build`)
  before and after — the traffic file and doc are off every build path.
- min-flop 39-op ISA byte-exact (fp32-limb, zero fp64): register + memory L∞=0 vs
  fp64 whole-value + semantic oracle (491e268b runtime `--verify`).
- only-live movement == full movement: L∞=0 (`--verify`).
