# Browser-playable byte-exact c4 Doom

> **SUPERSEDED for gameplay** — this report shipped the byte-exact **title + menu**
> and noted "in-game play is still engine-stubbed". That caveat is now closed by
> [`PLAYABLE_BROWSER_DOOM_REPORT.md`](PLAYABLE_BROWSER_DOOM_REPORT.md): the browser
> boots straight into a **playable, byte-exact E1M1** (keyboard turns/moves/fires
> the marine) via the `interactive_full` gameplay port, run in the c4 VM's **32-bit
> VALUE mode** (byte-exact to `c4vm32.py`). The 64-bit title/menu path below is
> unchanged and still byte-exact.

A `<canvas>` + keyboard frontend running the ported id&nbsp;Software linuxdoom
engine as **c4 bytecode**, executed by a hand-written **Rust c4-ISA VM compiled to
`wasm32-unknown-unknown`**, byte-for-byte identical to the Python reference
`id_port/c4vm.py`.

Everything lives in [`analysis/browser_doom/`](../analysis/browser_doom/).

## TL;DR

- **Rust c4 VM**, a line-for-line port of `c4vm.py` (64-bit value width, 8-byte
  addressing stride, byte-addressable memory, classic c4 stack ABI, all 39 c4
  opcodes + `lseek`/`fstat`/`putchar`/`getchar` syscalls).
- **Byte-exact vs `c4vm.py`** on the real Doom bytecode (554,440 / 554,508
  instructions): the title frame matches at the register level (pc/sp/bp/ax),
  the whole-stdout SHA-256, and the 64,000-byte framebuffer SHA-256
  `23ab4a99…`. The title-frame line SHA is `2e883404…` — the documented
  gcc-reference golden.
- **wasm32 build**: a 29&nbsp;KB `#![no_std]` cdylib with **raw C-ABI exports and
  ZERO imports** (no wasm-bindgen, no emscripten — hand-written JS glue), because
  the wasm32 `std` sysroot is not installed here.
- **Measured WASM step rate: ~229M steps/s** (V8, node). Steady interactive frame
  ≈ 6.9M c4 instructions ⇒ **~33 fps** — playable. Boot to the first frame is
  ~115M instructions (~0.5&nbsp;s).
- **Interactive**: the title screen boots, **ESC opens the DOOM menu**, arrows
  move the skull cursor, Enter descends — all byte-exact, all rendered through
  the exact frontend path the browser uses. Gameplay (P_* / G_*) is still
  engine-stubbed (see "Honest scope").

## Files

| path | what |
|------|------|
| `analysis/browser_doom/src/vm.rs` | the c4 VM core (no_std, byte-exact port of `c4vm.py`) |
| `analysis/browser_doom/src/lib.rs` | image parser, in-memory file/WAD host, `Machine`, raw wasm exports |
| `analysis/browser_doom/src/main.rs` | native CLI verifier (`c4verify`) — the byte-exact gate |
| `analysis/browser_doom/build_doom_image.py` | compiles `doom_run.c` → `doom64.c4img` + runs `c4vm.py` reference (`doom64_ref.json`) |
| `analysis/browser_doom/build_interactive_image.py` | compiles `interactive/doom_interactive.c` → `doom_interactive64.c4img` |
| `analysis/browser_doom/build_wasm.sh` | builds `web/browser_doom.wasm` |
| `analysis/browser_doom/verify_byte_exact.sh` | one-shot byte-exact gate (title + interactive) |
| `analysis/browser_doom/measure_wasm.mjs` | headless WASM step-rate + per-frame SHA measurement (node) |
| `analysis/browser_doom/render_frontend_test.mjs` | renders a frame through the exact frontend path → PNG |
| `analysis/browser_doom/web/index.html` | the browser frontend (canvas + keyboard + rAF loop) |
| `analysis/browser_doom/web/c4vm.js` | JS glue over the raw wasm exports |
| `analysis/browser_doom/web/playpal.json` | Doom PLAYPAL palette (256 RGB, extracted from the WAD) |
| `analysis/browser_doom/web/title_reference.png` | the byte-exact title frame, colored |
| `analysis/browser_doom/serve.sh` | serve `web/` locally |

Generated artifacts (`*.c4img`, `web/doom1.wad`, `doom64_ref.json`, `target/`)
are `.gitignore`d — rebuild them with the scripts below.

## How to run it in a browser

```sh
cd analysis/browser_doom

# 1. build the c4 images (needs the c4_release compiler; ~3s each)
python3 build_doom_image.py                 # -> doom64.c4img + doom64_ref.json (title)
python3 build_interactive_image.py --skip-ref --out ./doom_interactive64.c4img

# 2. build the wasm module (uses the rustup `stable` toolchain's wasm32 sysroot)
./build_wasm.sh                             # -> web/browser_doom.wasm (29 KB)

# 3. put the assets next to the page and serve it
cp doom_interactive64.c4img web/
cp /path/to/doom1.wad web/doom1.wad         # 4.2 MB shareware WAD (id Software)
./serve.sh                                  # http://localhost:8099/index.html
```

Open <http://localhost:8099/index.html>. Wait ~0.5&nbsp;s for the title screen,
press **ESC** for the menu, use the **arrows** + **Enter**. (If `web/doom1.wad`
isn't served, the page lets you drag-and-drop your own.)

## How to reproduce the byte-exact match

```sh
cd analysis/browser_doom
./verify_byte_exact.sh
```

produces, on the machine this was authored on:

```
== TITLE-FRAME byte-exact gate (Rust vs c4vm.py) ==
  ran 91146805 cycles in 0.45s (202M steps/s); halted=true exit=0
FINAL cycle=91146805 pc=159800 sp=134217424 bp=134217472 ax=0 exit=0
       stdout_len=135377 stdout_sha256=f2a03561113d068ac21c4d9fea824cc20c8c14e1db8aacab6113cd5cdf2b2215
FRAME_SHA256 23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef
  rust  frame sha256 = 23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef
  c4vm  frame sha256 = 23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef
  >>> TITLE FRAME BYTE-EXACT MATCH <<<
```

Every field (cycle, pc, sp, bp, ax, whole-stdout SHA, framebuffer SHA) equals the
`c4vm.py` reference in `doom64_ref.json`. The interactive gate additionally shows
frames 0–7 with ESC@4 — frame 0 = golden title `23ab4a99…`, frame 5 = menu
`8157d3ef…`, matching `c4vm.py` frame-for-frame with identical input.

## Measured WASM performance (real numbers)

`node measure_wasm.mjs ./doom_interactive64.c4img <doom1.wad> 14`:

```
RAW step rate: 40,000,000 cycles in 0.175s = 229.0M steps/s
FRAME 0  cycle=115,000,000  sha256=23ab4a99…   (boot: ~0.5s)
FRAME 1..13  dcycle≈7,000,000 each  sha256=23ab4a99…
STEADY steps/frame ≈ 6,900,000
Implied WASM fps at 229M steps/s: 33.2 fps
observed (node, incl boot + frame-scan): 31.2 fps
```

So the browser runs the byte-exact c4 Doom title/menu at **~30 fps**, meeting the
"playable" bar. (V8's wasm JIT executes this tight integer dispatch loop at
essentially native speed — the native `c4verify` measures ~200–276M steps/s on
the same host.)

## Honest scope & what's needed for full gameplay

- **This is the SAME computation** as `c4vm.py`, not a re-implementation of Doom —
  the browser executes the identical c4 bytecode and produces identical bytes.
- **Rendering + input + menu are real and interactive.** The interactive build
  (`interactive/doom_interactive.c`) un-stubs input (`I_StartTic`/`read(fd0)`),
  loops forever emitting one 320×200 frame per tic, and links the real DOOM menu
  (M_Responder/M_Drawer/M_Ticker). ESC/arrows/Enter visibly change the render.
- **In-game play is still engine-stubbed.** In this port `G_Responder` /
  `G_Ticker` / `G_BuildTiccmd` / `P_*` return 0, so choosing a skill closes the
  menu instead of starting a level. That is a limitation of the **c4 Doom port
  itself** (documented in `id_port/interactive/README.md`), not of the browser
  VM — the VM would run a fully-un-stubbed image byte-exact at the same fps. To
  get walking-around gameplay in the browser you swap in a `doom_interactive.c`
  with the gameplay path linked (the port's STEP 2–3 follow-on); no VM change is
  needed.
- **Boot cost**: the first frame is ~115M c4 instructions (WAD load + zone init +
  first render) ≈ 0.5&nbsp;s in wasm. Subsequent frames are ~7M each.

## Why raw wasm (no wasm-bindgen)

The environment has `rustc`/`cargo` + the `wasm32-unknown-unknown` **target** but
no `wasm-pack`/`emcc`, and the system `rustc` has no wasm32 `std` sysroot. The
rustup `stable` toolchain *does* ship the wasm32 `core`/`alloc`/`std` rlibs, so
`build_wasm.sh` points cargo at that toolchain by absolute path (PATH resolves
`/usr/bin/rustc` first otherwise) and builds a `#![no_std]` cdylib with a small
bump `#[global_allocator]`. The resulting module imports **nothing** and exports a
flat C ABI (`bd_alloc`, `bd_set_image`, `bd_set_wad`, `bd_init`, `bd_step`,
`bd_stdout_ptr/len`, `bd_feed_input`, register getters, `memory`) that
`web/c4vm.js` drives directly. 29&nbsp;KB, no toolchain beyond `cargo` + a static
file server.
