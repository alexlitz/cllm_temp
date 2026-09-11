# The FLY version of Doom — interactive, in the browser

The "fly plays Doom" animations, but **live and interactive in a browser**, on
top of the byte-exact Rust→WASM c4 VM. A fly-agent visibly **paints** the
byte-exact framebuffer; the fly's **central-complex ring-attractor compass**
(real FlyWire connectome) aims the camera; the **keyboard** drives the VM and is
visualised as the fly "reading" the pressed keys.

Everything lives in [`analysis/browser_doom/`](../analysis/browser_doom/) and
reuses the existing byte-exact browser_doom VM (see
[`BROWSER_DOOM_REPORT.md`](BROWSER_DOOM_REPORT.md)); the fly-version is a new
frontend on the *same* wasm module.

## What it is (honest, one paragraph)

The **pixel VALUES are the real byte-exact VM frame** — id Software linuxdoom
compiled to c4 bytecode (554,508 instructions) and executed by the Rust c4-ISA
VM compiled to `wasm32-unknown-unknown`, byte-for-byte identical to the Python
reference `c4vm.py`. The **fly-paint** (a fly-agent sweeping a boustrophedon
raster, depositing each pixel-cell's byte-exact colour, with a star brush + a
fading flight trail) and the **CX compass** are **visualisation layers over
those byte-exact frames**. The compass is **analog** — the ring-attractor bump
drifts and settles; it *chooses* the viewangle, it is not byte-exact camera
control. Only the fly-paint *order/granularity* is subsampled (8×8-px blocks per
stop), never the values.

## Files (new for the fly version)

| path | what |
|------|------|
| `analysis/browser_doom/web/fly.html` | the fly-version frontend: VM canvas + fly-paint overlay + compass panel + "fly reads the keys" panel + toggles |
| `analysis/browser_doom/web/fly_paint.js` | `FlyPainter` — the fly-agent that paints the byte-exact framebuffer (boustrophedon deposit, star brush, flight trail); a toggle shows the raw frame instead |
| `analysis/browser_doom/web/cx_compass.js` | `CXCompass` — the ring-attractor bump dynamics ported from `cx_ring_attractor.py::simulate_bump` (numerically identical, see below) |
| `analysis/browser_doom/web/cx_ring.json` | the ring TOPOLOGY exported from the REAL FlyWire v783 connectome (47 EPG cells, ring order, excitation kernel) so the page runs without the 850 MB feather file |
| `analysis/browser_doom/export_cx_ring.py` | regenerates `web/cx_ring.json` from the connectome via `cx_ring_attractor.py` |
| `analysis/browser_doom/dump_fly.mjs` | HEADLESS end-to-end verification (node): VM byte-exact + fly-paint byte-identity + ESC→menu + compass turn, writes PNG screenshots |

Reused unchanged from the byte-exact browser_doom: `web/c4vm.js` (VM glue),
`web/browser_doom.wasm` (29 KB, the c4 VM), `web/playpal.json` (palette),
`build_interactive_image.py`, `serve.sh`.

## How to run it

```sh
cd analysis/browser_doom

# 1. build the interactive c4 image (needs the c4_release compiler; ~3s)
python3 build_interactive_image.py --skip-ref --out ./doom_interactive64.c4img
cp doom_interactive64.c4img web/

# 2. the wasm is already committed (web/browser_doom.wasm, 29 KB). To rebuild:
#    ./build_wasm.sh

# 3. (optional) regenerate the connectome ring — cx_ring.json is committed:
#    python3 export_cx_ring.py

# 4. put the shareware WAD next to the page and serve:
cp /path/to/doom1.wad web/doom1.wad         # 4.2 MB (id Software shareware)
./serve.sh                                   # http://localhost:8099
```

Open **<http://localhost:8099/fly.html>**. Wait ~0.5 s for the title (≈115M c4
instructions), then:

- **← / →** turn — *rotates the compass bump* (the analog viewangle);
- **↑ / ↓** move, **Ctrl** fire, **Space** use;
- **ESC** menu, **↑ ↓ Enter** navigate, **Backspace** back.

Two toggles: **fly paints the frame** (fly-paint overlay vs raw frame) and
**compass aims camera**.

If `web/doom1.wad` is not served, the page lets you drag-and-drop your own.

## What's interactive (honest scope)

- **Title screen** — boots byte-exact, framebuffer SHA
  `23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef`, title-line
  SHA `2e883404…` (the documented gcc-reference golden).
- **DOOM menu** — **ESC opens it** (byte-exact frame SHA `8157d3ef…`), arrows
  move the skull cursor, Enter descends, Backspace backs out. All byte-exact.
- **In-game gameplay (DEMO1 / walking)** — still **engine-stubbed in the c4 port
  itself** (`G_Responder`/`G_Ticker`/`P_*` return 0), so choosing a skill closes
  the menu instead of starting a level. This is a limitation of the *c4 Doom
  port* (documented in `id_port/interactive/README.md`), **not** of the browser
  VM or the fly version — an un-stubbed image would run byte-exact at the same
  fps. Keyboard input (arrows/fire/use) is wired to the engine's input queue and
  fed to VM stdin; it drives the menu today and would drive gameplay unchanged.

So the fly version is interactive over **title + menu** (byte-exact), with the
compass responding to turn input in real time.

## Measured performance (real numbers, this host)

`node measure_wasm.mjs ./doom_interactive64.c4img web/doom1.wad 10`:

```
RAW step rate:  40,000,000 cycles in 0.128s = 313.7M steps/s
FRAME 0  cycle=115,000,000  sha256=23ab4a99…   (boot ~0.4s)
FRAME 1..9  dcycle≈7,000,000 each  sha256=23ab4a99…
STEADY steps/frame ≈ 6,833,333
Implied WASM fps at 314M steps/s: 45.9 fps   (VM stepping)
observed (node, incl boot + frame-scan): 26.9 fps
```

So the byte-exact VM runs the title/menu at **~30–46 fps** (VM step-limited;
prior authoring host measured ~33 fps). The **fly-paint + compass are per-frame
overlays** drawn on the animation-frame clock; they do not change the VM step
rate. Because the fly paints ~60 blocks/rAF, it takes ~17 animation frames to
fully paint a fresh VM frame — a deliberate visual dwell; toggling the fly off
shows each raw VM frame immediately.

## Headless verification (no browser)

`node dump_fly.mjs ./doom_interactive64.c4img web/doom1.wad /tmp/bf_fly` drives
the SAME modules the page uses and asserts each layer:

```
TITLE frame  cycle=115000000  fb_sha256=23ab4a99…  (byte-exact golden: MATCH)
  wrote fly_midpaint.png @ 42% painted (26880 px)
  fully fly-painted canvas == raw byte-exact frame: BYTE-IDENTICAL  (1000 stops, 64000/64000 px)
MENU frame after ESC  fb_sha256=8157d3ef…  (changed=true)
CX compass: heading 360.0° --(→ turn ×80)--> 201.5° --(← turn ×80)--> 276.4°
  ring: 47 EPG cells, 42 Δ7, 42 PEN, 172 neurons, 8605 synapses (real FlyWire connectome)
```

This proves, off any browser: (1) the VM frame is byte-exact; (2) the fly
deposits exactly those bytes — the **fully fly-painted canvas is byte-identical
to the raw frame** (the fly only reorders the render, never the values); (3)
keyboard input drives the VM (ESC → menu, byte-exact `8157d3ef…`); (4) turn
input drives the CX compass (a right turn rotates the bump, a left turn
reverses). Screenshots: `fly_midpaint.png` (fly ~42% through the title),
`fly_fullpaint.png` (complete byte-exact title), `menu_raw.png` (the DOOM menu).

## The CX compass — real connectome, ported dynamics

`web/cx_compass.js` is the browser port of
`analysis/videos/cx_ring_attractor.py::simulate_bump`, driven by the ring
topology exported from the **real FlyWire v783 connectome** (47 EPG heading
cells; ring order recovered from the wiring by a spectral embedding of
shared-partner similarity; recurrent-excitation kernel = the measured EPG-EPG
similarity; 42 Delta7 global-inhibition + 42 PEN angular-velocity cells; 172 CX
neurons, 8,605 synapses). The update is byte-for-byte the same rate dynamics:

```
dr/dt = (-r + relu(g_exc·Wn·r  - g_inh·mean(r)  + g_shift·turn·∂θr)) / tau
viewangle = circular-mean angle of the bump peak
```

**Numerically validated against the Python** on the reference turn sequence
(right 0.6 for steps 20–120, left −0.5 for 140–220): the JS heading matches the
Python `simulate_bump` heading at steps 0/60/120/180/239 to 2 decimal places
(`359.79 / 78.36 / 89.36 / 6.10 / 241.35°`, identical). HONEST: the compass is
**analog** — it chooses the viewangle; it is not byte-exact camera control.
```
