# Interactive input→frame LATENCY of the min-flop neural Doom-runner (pointer)

Companion to the spec-verify throughput work (`CLEVER_MINFLOP_SPECVERIFY.md`,
`c4_min/pf_speculative.py`). Answers: is the min-flop neural Doom-runner
**PLAYABLE** (low input→displayed-frame latency), or is the 68-fps figure only a
**deterministic-demo throughput** number?

Full analysis + tool live in the LOCAL `c4_doom` repo (byte-exact CPU c4vm, the
actual Doom port):
- `c4_doom/id_port/_interactive_input_latency.py` — latency-breakdown tool
  (CPU-only, no model load; projection from measured step-counts + per-step floors).
- `c4_doom/id_port/INTERACTIVE_INPUT_LATENCY.md` — the full report.

## Headline findings

1. **An input invalidates the WHOLE tic (sim AND render), not just a sim
   re-draft.** Input is consumed early in `P_Ticker`→`P_PlayerThink`→
   `P_MovePlayer` (moves the player mobj); `R_SetupFrame` reads
   `viewx/viewy/viewangle` from it, so the entire render is downstream of the
   input. (`id_port/ported_out/d_main.c` / `g_game.c` / `p_user.c` / `r_main.c`.)

2. **No cross-tic speculation is needed and there is NO mispredict on the current
   tic.** Doom samples input at TIC START (`G_BuildTiccmd`, before sim+render), so
   each tic is drafted-then-verified fresh from the just-sampled cmd. The
   spec-verify lever that fills the K=8192 batch is INTRA-tic (one tic's
   consecutive VM steps across the batch) — input-agnostic. Cross-tic speculation
   only buys throughput; a wrong input guess is REJECTED (never wrong output).

3. **Latency breakdown (one tic).** Draft + native-render = ONE ~18.9 ms Rust
   `c4draft` pass (`--host-present` reads the framebuffer straight from VM memory,
   like real doom; == the Rust `play_doom.py` 53-fps full-tic). The transformer
   VERIFY is the only added stage:
   - **game-sim-only neural, 1-GPU @ 0.107 µs/step (measured floor): 26.7 ms
     (0.93 frame) display-on-verified / 19.4 ms (0.68 frame) display-on-draft →
     PLAYABLE.** Latency is dominated by the ~18.9 ms native render; the game-logic
     verify is only ~7 ms.
   - **full-neural (whole 8M-step tic on the transformer): 883 ms (30.9 frames)
     1-GPU → NOT interactively playable.** This split is the source of the 68-fps
     DEMO-throughput number; it is demo-only.

## Verdict

The **render-native hybrid** (game logic neural, render native — how
Doom-on-transformer is actually run and demoed) is genuinely **PLAYABLE at <1
frame input→frame latency (~20–27 ms)**. The 68-fps *full-neural* fps is a
deterministic-demo throughput number and does NOT translate to interactive
latency (render-on-transformer is verify-bound at ~0.9 s/tic). Golden `174ece66`
unchanged (analysis-only; no build-path file touched).
