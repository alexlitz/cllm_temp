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

## How to view

```sh
# from the media-video worktree root
xdg-open analysis/videos/c4_doom.mp4        # or c4_doom.gif
xdg-open analysis/videos/fly_memory.mp4     # or fly_memory.gif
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
