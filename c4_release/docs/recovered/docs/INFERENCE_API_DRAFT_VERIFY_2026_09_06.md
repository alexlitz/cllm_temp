# c4-VM inference demo API — draft-powered + honest transformer timing (2026-09-06)

A local, runnable, interactive demo API + web client where **DOOM is playable**,
**Mandelbrot** pans/zooms, and **shaders** animate, powered by the **fast
byte-exact native-c4 draft**, while **honestly displaying the realistic per-frame
transformer timing/cost** the real c4-VM-on-transformer model would take.

Lives in [`hf_release/api/`](../hf_release/api/) (see its README for launch +
endpoints + methodology). Branch `c4vm-inference-api`. No deploy/push. Golden
`1c04c3fd`/`e50521f3`/`174ece66` untouched (work is under `hf_release/api/` +
`c4_min/` draft/verify deps + `docs/`; the golden neural_vm build path is not
touched).

## Architecture (draft-verify)

* **DRAFT = native-c4.** DOOM runs on the native `c4` interpreter (the real
  `doom.c` port, PTY-streamed, input-driven); Mandelbrot/shaders render through
  the byte-exact c4 word oracle (`ref_interpret`, mask `0xFFFFFFFF`), vectorised
  for interactivity and **verified L∞=0** vs the per-pixel c4 interpret on a
  sample per frame. The draft computes the ACTUAL pixels — genuinely interactive.
* **REALISTIC TRANSFORMER TIMING = measured, shown, not faked.** Each frame's
  `timing` block = the real draft wall-clock **plus** `steps/frame × measured
  per-emit` (one full Qwen2 forward per VM step), from the repo's measured docs.
  Never claimed as realtime pixels.
* **`/verify` = the draft IS the model.** Loads the real `Qwen2ForCausalLM`
  min-LLM (LEAN ~5 GB, never densified) and runs it on ONE sampled program;
  returns draft==transformer byte-exact (per-step L∞ < 0.5 nibble, whole-program
  output match) + the real wall.

## Measured figures shown (honest, from repo docs)

| Demo | Draft (measured here, playable) | Transformer-realistic (measured, shown) |
|------|--------------------------------|------------------------------------------|
| DOOM step | ~64 fps (real) | ~18 fps 1-GPU / ~36 fps 2-GPU (3,668 emits/frame × 15 µs) |
| Mandelbrot 128² i30 | ~157 fps (6.4 ms) | ~1.7 / 3.3 fps (depth-bound; 256² anchor = 42.7/21.4 ms) |
| Plasma 128² | ~1070 fps | ~742 fps @2-GPU (512² anchor = 279 fps) |
| Julia 96² | ~420 fps | ~44 fps @2-GPU (512² anchor = 35/70 fps) |
| Raymarch 64² | ~70 fps | ~10 fps @2-GPU (512² anchor = 17.8/35.6 fps) |
| Run C | native-c4 stdout | steps × 15 µs/emit |

Cost anchor `$0.53 / GPU-hour`. Constants: `hf_release/api/timing.py`.

## Verified

* All endpoints tested live with curl (`/health`, `/doom/session`+`/step`,
  `/mandelbrot`, `/shader/{plasma,julia,raymarch}`, `/run`, `/verify`, `/`,
  `/app.js`) — all 200, PNGs valid RGB, error cases 404.
* Byte-exact: Mandelbrot/shaders L∞=0 vs the c4 interpret oracle (default +
  zoomed windows). `/verify` on a mandelbrot pixel: draft 8 == transformer 8,
  per-step L∞ 3.8e-06, `genuine_qwen2=true` (hidden 3008, 123 layers, 296,592
  nonzero), real wall 10.3 s.
* DOOM: input changes the frame (title sha `cbf2c174` → post-input sha
  `a6c45fd2`), game logic live (walls, monster `M`, pistol, HUD).

## Honest scoping

Mandelbrot + shaders fully working/byte-exact. DOOM playable via the ANSI-terminal
native-c4 draft (input→advance→frame); the separate **graphical** framebuffer
(`hexfb`, title SHA `2e883404`) is not wired into this streaming session. The
transformer timing is a measured projection, clearly labelled; `/verify` is the
only model-loading path (on demand, heavy).
