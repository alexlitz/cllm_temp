# Realtime browser Doom E1M1 — honest fps report

## UPDATE (task-renderfold): the 3D-render fold IS byte-exact now — 23 fps

The claim below ("the R_DrawColumn / R_DrawSpan fold is not byte-exact, cannot
ship, 14.5 fps") is **superseded**. The DRAWCOL/DRAWSPANF folds were not a
fold-semantics limit — they had a **matcher bug**, now fixed.

- **Root cause (pinned pixel-exact, frame 0):** `dc_source` / `dc_colormap`
  (R_DrawColumn) and `ds_source` / `ds_colormap` (R_DrawSpan) are GLOBAL `char*`
  variables in the compiled E1M1 Doom, emitted as `IMM <addr>; LI`. The fold's
  matcher assumed they were frame-relative locals (`LEA <off>; LI`) and its
  back-scan grabbed the wrong nearby locals (`frac`/`dest`/`spot`/`__do_once0`),
  so it read texels from garbage addresses → a constant fill. Diff of the
  per-op vs folded 320×200 frame 0: DRAWCOL wrote a constant `254` across the
  wall band (rows 65–110, 9,967 px); DRAWSPANF wrote a constant `0` across the
  floor/ceiling (rows 12–155, 31,429 px). SHA `615cc11b` → `22c446dc` (col) /
  `698bec57` (span).
- **Fix:** the matcher now captures the two `IMM <addr>; LI` global loads
  (colormap OUTER, source INNER) and the macro loads the pointer FROM the global
  slot (== the interpreted `LI`); it also rejects the multi-store siblings
  R_DrawColumnLow / R_DrawSpanLow (2 SC/iter) via an `sc == 1` guard. See
  `analysis/browser_doom/src/fold.rs`.
- **Byte-exact (the gate):** with DRAWCOL+DRAWSPANF ON, all **26/26** E1M1 frames
  are byte-identical to (a) the per-op render, (b) the c4vm32.py reference JSON,
  frame-for-frame incl. the turn/forward/turn/fire sequence (frame 0 `615cc11b`,
  frame 25 `a36e9ad0`). They are now DEFAULT-ON (`fold::M_BYTE_EXACT`).
- **Op-reduction:** steady E1M1 frame ~13.2M → ~6.0M c4 ops (**2.2×**, ~55%
  fewer). (BLIT+COPY+VPCLEAR alone were ~9.5M; the 3D-render fold removes the
  rest of the per-pixel wall/floor loops.)
- **fps:** WASM (V8/node, host-present) **23.0 fps** steady (~43.4 ms/frame at
  ~138M logical steps/s), up from the 14.5 fps byte-exact baseline below.
  Playability holds: 18/18 input-driven frames distinct.
- Still short of 35 fps in a pure V8 wasm interpreter (the remaining wall is the
  ~6M non-render game-sim steps/frame at ~138M steps/s); native c4draft runs the
  same at ~730M steps/s. But the fold is no longer the blocker, and it is
  byte-exact.

The original honest report (pre-fix) follows, superseded above.

---

Goal: make Doom E1M1 run realtime (~35 fps target) in the browser, **byte-exact**,
by bringing the native c4draft render-fold speed to WASM.

**Honest verdict: NOT realtime. The byte-exact WASM build reaches ~14.5 fps
steady on E1M1 3D gameplay (up from the ~12.9 fps baseline).** The render fold
that would close the gap (R_DrawColumn / R_DrawSpan wall/floor fills) is **not
byte-exact against the current compiler's E1M1 codegen** — even in the native
c4draft — so it is a FAIL under the byte-exact gate and cannot ship. The three
fold families that ARE byte-exact (framebuffer BLIT + V_DrawPatch COPY + visplane
VPCLEAR) only remove ~27% of the per-frame cycles on a 3D gameplay frame, because
~95% of an E1M1 frame is BSP/wall/plane/FixedMul game+render logic that does not
fold. This matches the standing measured reality (memory note
`project_gameplay_realtime_reality_measured.md`) and the c4_doom attribution doc
(`DOOM_GAMEPLAY_FRAME_ATTRIBUTION.md`: "Full gameplay-frame byte-exact: NOT YET").

The famous "59 fps native" figure is the **title screen**, where the two pixel
loops (blit + V_DrawPatch) are 95.8% of the frame and fold at huge ratios. E1M1
3D gameplay is a different regime.

## (a) Path chosen: B (port the fold into vm.rs), with a fast W32 dispatch

**Path A (compile c4draft to wasm) was rejected**: c4draft's `main.rs`/`interp.rs`
are heavily `std`-dependent (`std::fs::File`, `std::io`, `std::collections::HashMap`,
`Instant`, `String`, `panic!`), and the wasm32 target here has **no std sysroot**
(only core+alloc). Porting it to `no_std` would mean rewriting all of main.rs +
interp.rs.

**Path B**: the browser VM (`analysis/browser_doom/src/vm.rs`) is *already* the
byte-exact wasm VM (byte-identical to c4vm32.py). I ported the c4draft render
superinstructions into a new `src/fold.rs` (the 5 signature matchers + descriptors)
and a `Vm::run_fold` in `vm.rs` (a W32-specialized tight dispatch loop). The wasm
`no_std` HashMap problem is solved with a dense `slot: Vec<u32>` index array
(`0` = not a macro head; the per-instruction probe is a single 4-byte read).
Wired to fly.html/index.html via new exports `bd_step_fold` / `bd_set_fold_present`
/ `bd_presented_ptr` (host-present: the finished framebuffer is copied straight to
a buffer the JS reads — memory→canvas, no 128000-hex emit + parse).

Both "levers" the brief named were tried:
* **the fold** (main lever): implemented byte-exact for BLIT/COPY/VPCLEAR.
* **tighter WASM dispatch**: `run_fold` is a W32-specialized loop (direct 4-byte
  little-endian loads/stores, `get_unchecked`, compact slot table). It did **not**
  yield the hoped-for 2–4× — V8's optimized-tier wasm runs the interpreter match
  at ~178M steps/s (raw) / ~140M (fold), vs native ~730M/s. The ~4× WASM↔native
  gap is inherent to V8 executing a large interpreter `match`; there is no SIMD /
  threads lever here that preserves byte-exactness cheaply.

## (b) Measured realtime fps (steady, boot excluded, node/V8, headless)

| build | steps/frame | wall/frame | fps |
|---|---|---|---|
| baseline per-op (no fold), hex-emit + JS parse | ~13.0M | ~78 ms | **12.9** |
| **byte-exact fold (BLIT+COPY+VPCLEAR) + host-present** | **~9.5M** | **~69 ms** | **14.5** |
| (reference-only) full fold incl 3D render — NOT byte-exact | ~7.0M | ~59 ms | 17.0 |

**Did it hit ≥35? No — 14.5 fps (byte-exact).** It is far short, not 25–34.

**The exact WASM bottleneck** is the *game-sim + render step floor*: ~9.5M c4
ops/frame that do NOT fold byte-exactly, executed at ~140M steps/s in V8. Even the
theoretical best (all render folded + raw dispatch) is 9.5M / 178M ≈ 53 ms ≈ 19 fps.
To reach 35 fps you need BOTH (1) the 3D-render fold made byte-exact (an open
problem — cuts ~40% of the frame) AND (2) a faster-than-V8-interpreter substrate
(native is 730M/s → 9.5M/730M ≈ 13 ms ≈ 77 fps, so the same code is realtime
*natively* but not in a wasm interpreter). Neither is a small change; both are
called out as the walls in the project memory.

## (c) Byte-exact confirmation (the gate)

`c4verify --fold` on the E1M1 image (`doom_interactive_level32.c4img`, C4IMG32,
32-bit VALUE mode) over the scripted turn/forward/turn/fire input:

* first-frame SHA = `615cc11bdc18194c…` ✓ (the target)
* **26/26 frames byte-exact** vs the c4vm32.py reference
  (`doom_interactive_level32_ref.json`), including the whole turn/fire sequence
  (frame 7 idle `794e7974…`, frame 25 `a36e9ad0…`), identical to the non-fold path.

The BLIT/COPY/VPCLEAR macros are the only ones enabled by default
(`fold::M_BYTE_EXACT`). DRAWCOL/DRAWSPANF were verified NOT byte-exact (they
diverge on the very first frame; `C4_FOLD_MASK=4`/`=8`) and are OFF; the native
c4draft rendersuper is likewise not byte-exact on this image (fold-stdout ≠
raw-stdout), confirming this is a fold-semantics limit, not a port bug.

## (d) Playable + fly-painted + compass (headless proof)

`node prove_playable_fold.mjs` (drives live keys through the SAME
`feedRecord` + `runToNextPresent` path fly.html uses):

* first frame byte-exact `615cc11b` ✓
* **18 / 18 input-driven frames distinct from idle** (the 18-distinct-input-frames
  proof holds under the fold) → "live keys move the player view"
* 20 / 26 total distinct frame SHAs (turn-right, forward, turn-left, fire all
  produce distinct views).

fly.html/index.html feed the fold+host-present framebuffer to the FlyPainter and
the CX ring-attractor compass exactly as before (the compass tracks held
arrow-keys; the fly paints the byte-exact frame).

## (e) Serve → URL

```
cd analysis/browser_doom
./serve.sh                       # http://localhost:8099/fly.html  (fly version)
                                 # http://localhost:8099/index.html (plain)
```

Rebuild inputs if absent:
```
python3 build_interactive_image.py --skip-ref --out web/doom_interactive_level32.c4img
./build_wasm.sh                  # -> web/browser_doom.wasm
ln -sf /path/to/doom1.wad web/doom1.wad   # or drag-drop your own in the page
```

Measure headless:
```
node measure_fold.mjs web/doom_interactive_level32.c4img web/doom1.wad 26
node prove_playable_fold.mjs web/doom_interactive_level32.c4img web/doom1.wad
```

Byte-exact gate (native CLI, both paths):
```
./target/release/c4verify --image web/doom_interactive_level32.c4img --wad DOOM1.WAD \
  --frames 26 --input "8:0:174,12:1:174,13:0:173,17:1:173,18:0:172,21:1:172,22:0:157,23:1:157" --fold
```

## (f) What landed

New/changed in `analysis/browser_doom/`:
* `src/fold.rs` — the 5 render-superinstruction matchers + descriptors + the
  `Vm::exec_macro` byte-exact macro executor (W32); `M_BYTE_EXACT` default mask.
* `src/vm.rs` — `Vm::run_fold`: W32-specialized tight dispatch + compact slot
  table + per-head macro dispatch + host-present.
* `src/lib.rs` — `Machine::step_fold`, fold state, wasm exports
  (`bd_step_fold` / `bd_set_fold_present` / `bd_presented_ptr` / `bd_presented_len`
  / `bd_present_ct`); optional `C4_FOLD_MASK` (native, for bisection).
* `src/main.rs` — `--fold` flag on the CLI verifier.
* `web/c4vm.js` — `stepFold` / `setFoldPresent` / `runToNextPresent` / `presentedFrame`.
* `web/fly.html`, `web/index.html` — use the fold + host-present frame path.
* `measure_fold.mjs`, `prove_playable_fold.mjs` — headless fps + playability harness.

The golden model + Doom bytecode are untouched. No c4_doom changes were needed or
made (the c4draft loopfuse was read-only reference).
