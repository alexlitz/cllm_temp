# Doom STRUCTURAL render super-ops 52 / 53 — LANDED BYTE-EXACT (frame 54edb39f)

Follow-up to the native fixed-point fold (`doom_fixedpoint.py`: FIXEDMUL=42 /
FIXEDDIV=43, `substitute_intrinsics`).  With FixedMul / FixedDiv / __udiv /
R_DrawColumn (DRAWCOL) / R_DrawSpan (DRAWSPANF) all lowered, the per-iteration
RESIDUAL of the STRUCTURAL render loops is now mostly PURE arithmetic and folds
byte-exact.  Implemented + proven in the doom repo (`id_port/_render_superop_fold.py`,
native `c4vm32` `_toolcalls` fold) using THIS module's `doom_fixedpoint.fixed_mul`
as the native FIXEDMUL reference for the folded per-column / per-span math.

Golden `174ece66` UNCHANGED — native-VM `_toolcalls` fold, NO model touched, no
densify (memory-safe LEAN path only).

## Landed (each byte-exact vs the frame gate SHA `54edb39f`, register+mem+framebuffer)

- **opcode 52 — R_RenderSegLoop per-column wall setup** — replicates the per-
  column DDA/clip/light/texture-column math natively, re-enters the VM for
  R_GetColumn + `call_draw0(colfunc)`; FixedMul/__udiv are the native ops.
  **removes 308,972 steps/tic** (measured).
- **opcode 53 — R_MakeSpans + R_MapPlane span assembly** — the four per-x span
  loops + the per-span R_MapPlane setup (cache-check + 3× FixedMul or cache read
  + length/angle/frac + colormap), re-entering only `call_draw0(spanfunc)`.
  **removes 108,953 steps/tic** (measured).
- combined **417,925 steps/tic** (perfectly additive; base 7,401,391 → 6,983,466
  on the RAW-minus-fixed-point scale).

## NOT folded (blunt): opcode 55 — R_GetColumn — cold-cache side-effecting

The gate's steady frame is the FIRST post-transition 3D view → its texture cache
is COLD: 597/606 `W_CacheLumpNum` calls are cold misses (Z_Malloc + W_ReadLump
WAD reads).  A byte-exact R_GetColumn fold re-enters the real body on ~all calls,
saving ~nothing of its 44,962 body steps.  Reserved 55, deferred to a warm-cache
frame gate (2nd+ frame → pure `texturecolumn*[tex]+ofs` lookup).

## Ladder (0.842 µs/step)

| ladder | steps | fps |
|---|---:|---:|
| tier-1 (pixel folds) | 2,236,771 | 0.531 |
| tier-1 + fixed-point | 1,569,202 | 0.757 |
| **+ STRUCTURAL 52+53** | **1,151,277** | **1.032** |

~1.37M → 1,151,277 folded; **0.757 → 1.032 fps** (crosses 1 fps), toward the
~111K irreducible floor (P_Ticker 68K + BSP 30K + setup 14K).

Full mechanism + measurements: c4_doom `id_port/DOOM_RENDER_SUPEROPS_LANDED.md`
(branch `task-render-superops-doom`, commit 721eab1).
