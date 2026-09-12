# c4 media videos — byte-exact Doom + fly-in-env memory flight

Two short videos, each assembled ONLY from real byte-exact VM output (no
mockups, no faked footage). Scripts + small GIFs are committed; the larger MP4s
and the regenerable capture are `.gitignore`d (rebuild with the scripts).

Everything lives in [`analysis/videos/`](../analysis/videos/); the frame sources
are the existing `analysis/browser_doom/` (Doom) and `analysis/fly_in_env/` +
`analysis/world_memory/` (fly) pipelines.

---

## Video 1 — c4 Doom (title + menu)

- **Output:** `analysis/videos/c4_doom.mp4` (960×678, ~15 s @ 6 fps, ~420 KB) +
  `analysis/videos/c4_doom.gif` (~188 KB, committed).
- **What it shows:** boot → **byte-exact TITLE screen** → **ESC** → the real
  **DOOM menu** → several **arrow-key** presses that move the **skull cursor**
  down/up the menu items (New Game / Options / Load / Save / Read This! / Quit).
  Each state is a distinct byte-exact frame.
- **Byte-exact provenance (printed per frame):**
  - Title framebuffer SHA-256 `23ab4a99…` — identical to the `c4vm.py` reference.
  - Title **line** SHA-256 `2e883404…` — the documented **gcc-reference golden**.
  - Menu framebuffer SHA-256 `8157d3ef…` (appears the frame after ESC).
  - Each arrow-key press yields a new, distinct framebuffer SHA — the cursor
    genuinely moving, byte-exact.
- **HONEST SCOPE (captioned onto every frame):** in-game **LEVEL play is
  STUBBED** in this c4 Doom port (`G_*`/`P_*` return 0), so the video is the
  byte-exact **title + responsive menu**, NOT level footage. This is a limitation
  of the c4 Doom port itself, not the VM.

### How it was made
1. `analysis/browser_doom/build_doom_image.py` (title `.c4img` + `doom64_ref.json`
   reference; the c4vm.py reference confirms title fb `23ab4a99…`, line
   `2e883404…`) and `build_interactive_image.py` (interactive `.c4img`).
2. `analysis/browser_doom/build_wasm.sh` → `web/browser_doom.wasm` (32 KB, the
   Rust c4-ISA VM, byte-for-byte == `c4vm.py`).
3. **`analysis/browser_doom/dump_frames.mjs`** (new) — drives the wasm VM through
   the EXACT frontend path (`web/c4vm.js` glue + `web/playpal.json` PLAYPAL
   palette), feeds the ESC + arrow schedule, and writes numbered RGB PNGs +
   per-frame SHAs + `manifest.json`.
4. **`analysis/videos/make_doom_video.py`** (new) — upscales 3×, adds the honest
   caption bar (state label + SHA + cycle), holds each state, encodes mp4 + gif
   via the system `ffmpeg`.

Reproduce:
```sh
cd analysis/browser_doom
python3 build_doom_image.py
python3 build_interactive_image.py --skip-ref --out ./doom_interactive64.c4img
./build_wasm.sh
cp doom_interactive64.c4img web/ ; cp /path/to/doom1.wad web/doom1.wad
node dump_frames.mjs ./doom_interactive64.c4img /path/to/doom1.wad /tmp/doom_frames
cd ../.. ; python3 analysis/videos/make_doom_video.py /tmp/doom_frames analysis/videos
```

---

## Video 2 — fly-in-env memory flight

- **Output:** `analysis/videos/fly_memory.mp4` (1210×682, ~18 s @ 11 fps, ~1.1 MB)
  + `analysis/videos/fly_memory.gif` (~390 KB, committed).
- **What it shows:** the SPATIAL fly-in-env running the c4 **`rev`** program
  (`abc\ndef\n` → `cba\nfed\n`). The 2-D world of byte-cells; the **fly-agent**
  (star) flying a Manhattan path to each addressed tile; cells highlighted as
  they are **READ** (cyan) / **WRITTEN** (magenta); a caption with the current c4
  **op / access # / addr / value / flight-distance**. A side panel places the
  **356 controller neurons on the 138,625-neuron FlyWire graph** ("compute on the
  wiring") with active units pulsing per access.
- **The real run (gated byte-exact before any frame is drawn):**
  - `rev`: **853 steps**, **6,238 world accesses** (5,961 reads / 277 writes),
    34 occupied world cells, 53 distinct addresses.
  - **Compute genuinely on fly wiring:** 100 % on-wiring, §593/§591/§574 maps
    L-inf = 0 vs the min-flop reference.
  - **Memory genuinely in the world:** no CAM in the run path.
  - **BYTE-EXACT gate:** register L-inf = 0, memory L-inf = 0, stdout ==
    c4-reference == `gcc -m32 -std=c90` == `cba\nfed\n`.
- **SUBSAMPLED:** 6,238 accesses would be too many frames, so the animation keeps
  ~199 frames (every 41st access + every 6th write) — stated in the caption.
- **Y-axis note:** the true arena y spans ~1e6 tiles (stack near
  `0x400000 // arena_w`, data segment near 0). To show both memory bands at once
  the plot **rank-compresses** y (distinct rows packed); the x-axis and the
  flight-distance readout use the TRUE Manhattan distance.
- **HONEST SCOPE (captioned):** this is a **SIMULATION** — the world is a
  byte-cell array and the agent is a moving `(x,y)` pointer flying a Manhattan
  path (no aerodynamic flight model); we impose OUR min-flop weight VALUES on the
  fly's TOPOLOGY (its wiring, not its biological synapse strengths). The compute
  rides genuine fly synapses and the memory genuinely lives in the world;
  byte-exact is the gate.

### How it was made
1. **`analysis/fly_in_env/capture_flight_log.py`** (new) — builds the joined
   `ConnectomeCoupledVM` (fly-routed ALU) + `SpatialWorldMemory` from
   `run_fly_in_env.py`, runs `rev`, gates byte-exact, and dumps the FULL flight
   log (per-access op / addr / value / from-xy / to-xy / distance / PC) →
   `analysis/videos/_fly_rev.npz`.
2. **`analysis/videos/make_fly_video.py`** (new) — `matplotlib` `FuncAnimation` →
   mp4 via `FFMpegWriter` (+ a compact palette gif via ffmpeg; PillowWriter
   fallback if ffmpeg is unavailable).

Reproduce:
```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
  PYTHONPATH=$PWD python3 analysis/fly_in_env/capture_flight_log.py \
    --util rev --arena-w 4096 --out analysis/videos/_fly_rev.npz
python3 analysis/videos/make_fly_video.py analysis/videos/_fly_rev.npz analysis/videos
```

---

## Video 3 — the fly PAINTS 150 byte-exact E1M5 gameplay tics (DEMO1 motion)

- **Output:** `analysis/videos/fly_demo1_gameplay.mp4` (1232×704, **50 s @ 30 fps,
  1500 frames**, ~21 MB) + `analysis/videos/fly_demo1_gameplay.gif` (360×206,
  full-run sped-up preview, ~0.85 MB, committed).
- **What it shows:** the MOTION sequel to Video "fly plays Doom" (which painted the
  ONE static title frame). Here the fly-agent embodies the Doom renderer across a
  REAL **150-tic DEMO1 attract-mode playthrough of E1M5** — the player walks
  (motion begins at `lt=7`), fires the weapon, doors open, and monsters move. For
  each game tic the fly sweeps the framebuffer in a boustrophedon raster
  depositing that tic's byte-exact palette-indexed colours, so you see BOTH the
  gameplay motion AND the fly painting it. **One full screen-sweep == one game
  tic.** The right panel is a schematic fly + a live per-tic motion gauge
  (pixels-changed vs the previous tic — the real gameplay-motion magnitude,
  ~24k px/tic mean, ~37k px/tic peak).
- **Byte-exact provenance (gated at load; printed per tic):** the 150 frames are
  `frames.npy` (`uint8 [150,200,320]`, palette-indexed) from
  `c4_doom/.wt-gameplay-frames/id_port/gameplay_frames/`, produced by id linuxdoom
  compiled to c4 bytecode and run on the native c4 VM (byte-exact to the reference
  `c4vm32.py` AND to a gcc `-m32` ground truth). **The script hashes every frame's
  raw bytes with SHA-256 and asserts it equals that frame's `manifest.json`
  `sha256_full` before drawing anything — 150/150 must match or it aborts.**
  Verified 150/150 (e.g. lt=1..6 idle `c5fc6e7863df…`, lt=7 first-motion
  `0902071338544201…`, lt=150 `b0f302c6ce03…`); 145 distinct frames. These are
  **100% byte-exact** vs gcc for all 150 tics — unlike the earlier single ~87%
  steady title frame. RGB via the real `PLAYPAL.bin` (768 bytes).
- **CX-compass OMITTED (honesty):** the DEMO1 `manifest.json` carries only
  `{index, leveltime, sha256_full}` — there is **no per-tic angleturn/demo turn
  field** — so driving the `cx_ring_attractor.py` heading bump would be
  fabricated input. It is therefore omitted; the panel instead shows the
  honest measured per-tic pixel-change gauge.
- **SUBSAMPLED (captioned):** boustrophedon (snake) raster, **16×16-px block per
  fly-stop** (260 stops/tic), **26 stops per animation-frame** → 10
  animation-frames per tic → 1500 frames total. Every painted value is the
  byte-exact Doom pixel for that (tic, cell); subsampling only changes render
  ORDER / granularity, never the values.
- **HONEST SCOPE (captioned onto every frame):** pixel VALUES are byte-exact
  (SHA-gated); the fly's FLIGHT is the embodied RENDER-ORDER (a visualisation);
  it is a SIMULATION (agent = moving `(x,y)` point, screen = 2-D array, Manhattan
  flight, no aerodynamics). Every frame is drawn from a real byte-exact render —
  no mockups.

### How it was made
1. Frame source: `c4_doom/.wt-gameplay-frames/id_port/gameplay_frames/`
   (`build_e1m5_c4img.py` → `rust_byteexact_verify.py` → `export_gameplay_frames.py`;
   see that dir's `README.md`). Read-only inputs.
2. **`analysis/videos/fly_demo1_gameplay.py`** (new) — loads `frames.npy` +
   `PLAYPAL.bin` + `manifest.json`, GATES every frame's SHA-256, then drives a
   `matplotlib` `FuncAnimation` (boustrophedon paint sweep + fly glyph + motion
   gauge) → mp4 via `FFMpegWriter`, plus a small full-run GIF via an ffmpeg
   palette pass (PillowWriter fallback). Reuses the paint-sweep idiom from
   `fly_plays_doom.py`.

Reproduce:
```sh
PYTHONHASHSEED=0 python3 analysis/videos/fly_demo1_gameplay.py 16
# optional: point at a relocated frame dir
C4_DEMO1_FRAMES_DIR=/path/to/gameplay_frames \
  PYTHONHASHSEED=0 python3 analysis/videos/fly_demo1_gameplay.py 16
```

---

## How to view

```sh
# from the media-video worktree root
xdg-open analysis/videos/c4_doom.mp4              # or c4_doom.gif
xdg-open analysis/videos/fly_memory.mp4           # or fly_memory.gif
xdg-open analysis/videos/fly_demo1_gameplay.mp4   # or fly_demo1_gameplay.gif
```

The committed GIFs (`c4_doom.gif`, `fly_memory.gif`) render inline in any Markdown
viewer / browser. The MP4s and `_fly_rev.npz` are `.gitignore`d (regenerate with
the scripts above).

## Notes
- `imageio_ffmpeg` is absent in this environment, so videos are driven by the
  system `ffmpeg` binary (Doom: PIL frames → ffmpeg; fly: matplotlib
  `FFMpegWriter`). The fly GIF is shrunk via an ffmpeg palette pass (with a
  PillowWriter fallback).
- MEASURE-ONLY: everything is under `analysis/` — off every model build path.
  The golden is untouched.
