# Playable E1M1 in the browser — byte-exact c4 Doom, keyboard drives the marine

The predecessor [`BROWSER_DOOM_REPORT.md`](BROWSER_DOOM_REPORT.md) shipped the
byte-exact c4-Doom **title + menu** in the browser, with the honest caveat that
"in-game play is still engine-stubbed". **This closes that**: the browser now
boots straight into a fully-lit, **playable E1M1** where the keyboard drives the
DOOM marine (turn/move/fire), every frame **byte-for-byte identical** to the
Python reference `id_port/c4vm32.py`.

Everything lives in [`analysis/browser_doom/`](../analysis/browser_doom/).

![Playable E1M1 in the browser — first frame](assets/playable_browser_e1m1.png)
![…after turn-right + forward (view changed, weapon drawn)](assets/playable_browser_e1m1_moved.png)

*Left: the byte-exact E1M1 opening room (STARTAN panels, doorway, nukage, full HUD)
fly-painted in the browser. Right: after injecting turn-right + forward — the view
has moved and the pistol sprite is drawn, proving live keyboard control.*

## TL;DR

- The **interactive_full** E1M1 gameplay port (`id_port/interactive_full/`,
  built with `C4_DOOM_BOOT=level`) links the **real** game driver + full play sim
  (`G_Responder`/`G_BuildTiccmd`/`P_PlayerThink`/`P_TryMove`/BSP renderer/…). Input
  is un-stubbed: `fd0 → I_PumpInput → D_PostEvent → events[] → G_Responder →
  G_BuildTiccmd → P_PlayerThink`. It boots into a moving, textured E1M1.
- **The E1M1 gameplay port is byte-exact on the 32-bit-VALUE c4 stack** (c4vm32.py
  ↔ native c4draft; DEMO1 whole-run is byte-exact). Under 64-bit VALUES the port
  computes a **wild `char*`** during the first-tic render chain (a latent 32↔64
  pointer-width bug in the port) that **both `c4vm.py` (64-bit) and native x86_64
  `c4draft` FAULT on** — only a wasm32 `usize` truncation would paper over it, and
  that would NOT be byte-exact. So the browser runs this image in the c4 VM's
  **32-bit VALUE mode**.
- The shared **Rust c4 VM** (`src/vm.rs`, the same core the WASM build uses) gained
  a `WordCfg` selecting the VALUE width: **W64** (unchanged, byte-exact to
  `c4vm.py`; golden title frame `23ab4a99…` preserved) and **W32** (4-byte VALUES,
  8-byte stack stride, byte-exact to `c4vm32.py`). The loader auto-detects the image
  magic (`C4IMG64` → W64, `C4IMG32` → W32).
- **Byte-exact E1M1, four ways**: the first E1M1 frame is SHA `615cc11b…` on
  `c4vm32.py`, native `c4draft`, the native `c4verify`, **and the WASM VM** — all
  identical. A scripted turn/forward/turn-left/fire sequence produces the SAME
  per-frame SHAs across all four, frame-for-frame (26/26).
- **Input provably drives the player view**: frames 0–7 (idle) are a steady hash;
  the instant a turn key is injected (frame 8) the hash changes, and every frame
  while turning/moving/firing is a **distinct** hash (18 input-driven frames).
- **Measured WASM performance**: **~174M steps/s** (V8/node). Each E1M1 frame is a
  full 3D BSP render + play-sim tic ≈ **13.2M c4 instructions** ⇒ **~13 fps** —
  interactive (honestly heavier than the title's ~7M-instr frame; this is a real
  world render, not a static title). Boot to the first E1M1 frame is ~156M instrs
  (~1 s).
- The fly-paint frontend (`web/fly.html`) paints the live E1M1 gameplay frames; the
  fly-painted canvas is **byte-identical** to the raw byte-exact frame; the CX
  ring-attractor compass (real FlyWire connectome) reflects the view angle.

## The 32↔64 finding (why 32-bit VALUE mode)

The browser VM was originally a line-for-line port of `c4vm.py` (64-bit VALUES).
The interactive_full E1M1 gameplay port, however, was authored and validated on the
**32-bit** `c4vm32.py`/`c4draft` stack (all the CHECKPOINT loader fixes — `__rd16s`,
struct strides, byte-typedef colormaps — assume 4-byte int). Compiled to C4IMG64
and run 64-bit, it reaches E1M1 geometry load + the first tic, then computes a
`char*` of `0x24_0000_001E` in the render chain:

- **native x86_64 `c4draft` / `c4verify`**: `usize` is 64-bit → OOB → **panics** at
  cycle ~141M (before the first frame).
- **`c4vm.py` (64-bit)**: `bytearray[154618822686]` → **IndexError** at cycle ~141M.
- **wasm32**: `usize` is 32-bit → `0x24_0000_001E as usize == 0x1E == 30` →
  silently reads a wrong-but-in-bounds byte and limps through to a **non-byte-exact**
  frame. This is the ONLY reason a naive 64-bit WASM build "renders" E1M1 — it is
  masking a real port bug, not a valid run.

Since no 64-bit reference agrees, the honest, byte-exact path is to run E1M1 in the
**32-bit VALUE mode** the port was validated on. `src/vm.rs::WordCfg` (W32) makes
the browser VM byte-exact to `c4vm32.py`, where E1M1 is proven correct.

Fixing the port to be 64-bit-clean is a separate "big port tail" effort (the
CHECKPOINT documents an ongoing chain of exactly such fixes, all validated 32-bit);
it is not required to ship a byte-exact playable browser E1M1.

## Byte-exact evidence

`./verify_byte_exact.sh` (native `c4verify`, 32-bit VALUE mode) vs the
`c4vm32.py` reference JSON:

```
== E1M1 LEVEL byte-exact gate (Rust 32-bit VALUE mode vs c4vm32.py) ==
  26 frames checked vs c4vm32.py reference: ALL BYTE-EXACT
  input-driven frames (distinct from idle after key inject): 18 -> INPUT DRIVES THE PLAYER VIEW
  >>> E1M1 LEVEL BYTE-EXACT + PLAYABLE <<<
```

Per-frame SHAs (identical on c4vm32.py / native c4draft / c4verify / WASM):

```
FRAME  0 idle  615cc11b…   (E1M1 first 3D frame; 0.44% black, 138 palette idx)
FRAME  1..7 idle  794e7974…   (steady)
FRAME  8 turnR ea2797fa…   <- RIGHT injected: view starts turning
FRAME  9..12 turnR fbade662 / fdd3e2e0 / b0350fc2 / a4963a17   (all distinct)
FRAME 13..17 fwd   4b389e6b / 00df5be9 / bd7501d4 / 6096ff14 / 8c03b4da
FRAME 18..21 turnL 57f11a5d / ae35ae8b / bb34a056 / 4137e4a8
FRAME 22..25 fire  7005db41 / 9f56bf6e / 63c3d201 / a36e9ad0
```

Headless WASM proof (`node dump_fly_e1m1.mjs`):

```
E1M1 first frame  cycle=156000000  fb_sha256=615cc11b…   byte-exact vs c4vm32.py: MATCH
  fly-painted E1M1 frame == raw byte-exact frame: BYTE-IDENTICAL
after turn-right+forward: 12 frames, 12 distinct hashes; view CHANGED under input: YES (playable)
CX compass heading 360.0° --(→ turn)--> 201.5°  (47 EPG cells, real FlyWire connectome)
```

The 64-bit path is **unchanged / still byte-exact**: the C4IMG64 title image runs
W64 and produces the golden title frame `23ab4a99…` + stdout `f2a03561…`.

## Measured WASM performance (real numbers)

`node measure_wasm.mjs ./doom_interactive_level32.c4img <doom1.wad>`:

```
RAW step rate: ~174M steps/s (V8, node)
E1M1 first frame: cycle=156,000,000 sha256=615cc11b…   (boot ~1s)
steady steps/frame ≈ 13,200,000   (full 3D BSP render + play-sim tic)
=> ~13 fps
```

~13 fps is the honest steady-state for a real E1M1 world render in WASM. (It is
NOT the ~59 fps native `c4draft` figure — that backend uses render/loop
superinstruction folding not present in this straight per-op WASM VM; the WASM VM
is the byte-exact one.)

## How to run it in a browser

```sh
cd analysis/browser_doom

# 1. build the playable E1M1 image (C4IMG32) + the c4vm32.py reference (~3s + ~3min)
python3 build_interactive_image.py            # -> doom_interactive_level32.c4img + _ref.json
#   (needs id_port/interactive_full/doom_interactive.c, the C4_DOOM_BOOT=level source)

# 2. build the wasm module (rustup stable toolchain's wasm32 sysroot)
./build_wasm.sh                               # -> web/browser_doom.wasm (~32 KB)

# 3. put the assets next to the page and serve it
cp doom_interactive_level32.c4img web/
cp /path/to/doom1.wad web/doom1.wad           # 4.2 MB shareware WAD (id Software)
./serve.sh                                    # http://localhost:8099/fly.html
```

Open <http://localhost:8099/fly.html> (or `/index.html` for the plain canvas).
Wait ~1 s for E1M1 to boot, then:

- **← →** turn, **↑ ↓** move, **Ctrl** fire, **Space** use, **1–9** weapons.

The fly paints the byte-exact E1M1 frame; the CX compass reflects the view angle.

## Files (new / changed this task)

| path | what |
|------|------|
| `analysis/browser_doom/src/vm.rs` | c4 VM core — added `WordCfg` (W64/W32) VALUE-width selection; W64 byte-identical to before |
| `analysis/browser_doom/src/lib.rs` | image parser now auto-detects `C4IMG64`→W64 / `C4IMG32`→W32; `Machine` carries the `WordCfg` |
| `analysis/browser_doom/build_interactive_image.py` | rewritten: builds the E1M1 level-boot **C4IMG32** image + a **c4vm32.py** per-frame reference (scripted input) |
| `analysis/browser_doom/verify_byte_exact.sh` | added the E1M1 32-bit byte-exact + input-drives-view gate |
| `analysis/browser_doom/dump_fly_e1m1.mjs` | headless fly-paint E1M1 proof (screenshots + byte-exact + input-changes-view) |
| `analysis/browser_doom/web/fly.html` | points at the E1M1 level image; header/status reflect playable E1M1 |
| `analysis/browser_doom/web/index.html` | points at the E1M1 level image |
| `analysis/browser_doom/serve.sh` | comment reflects the playable E1M1 level image |

Generated artifacts (`doom_interactive_level32.c4img`, `web/doom1.wad`,
`*_ref.json`, `target/`) are `.gitignore`d — rebuild with the scripts above.

## Honest scope

- This is the **same computation** as `c4vm32.py`, not a Doom re-implementation:
  the browser executes the identical c4 bytecode and produces identical bytes.
- **Playable E1M1**: rendering, input, and the play sim are all real and byte-exact
  — a key sequence provably changes the player's rendered view (proven headlessly
  above and reproduced in the browser build).
- **Single level, single-player, no level-switch**: the boot is E1M1 only. The
  documented per-level re-init heap Heisenbug (`Z_ChangeTag2`) affects SWITCHING
  levels, not this single-E1M1 boot.
- **32-bit VALUE mode** is required for byte-exactness (see the 32↔64 finding). A
  64-bit-clean port would be a separate follow-on; the browser VM already runs any
  such image at W64 with no change.
- **~13 fps** in WASM for a full E1M1 world render per tic — interactive, honestly
  reported, not the folded-superinstruction native figure.
