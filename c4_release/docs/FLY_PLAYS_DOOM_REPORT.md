# The Fly Plays Doom

A short video in which a fly-agent EMBODIES the Doom renderer: it flies to each
framebuffer pixel-cell and deposits that pixel's **byte-exact** Doom colour, and
(enhancement) the fly's own **central-complex ring attractor** — built from the
real FlyWire connectome — aims the camera.

Everything is real: the pixel values are the byte-exact Doom title-screen output;
the compass is a ring attractor extracted from the real fly connectome. Honest
labels throughout. It is a **simulation** (agent = a moving point, screen/world =
a 2-D array, fly topology + our/attractor dynamics).

---

## Part A (priority) — the fly paints Doom by flying to each pixel

**Script:** [`analysis/videos/fly_plays_doom.py`](../analysis/videos/fly_plays_doom.py)
**Output:** `analysis/videos/fly_plays_doom.mp4` (~14 s, 334 frames @ 24 fps) +
`analysis/videos/fly_plays_doom.gif` (small, committed).

The fly-agent generalises the world-as-memory `SpatialWorldMemory`
(`analysis/world_memory/world.py`) from ADDRESS-cells to PIXEL-cells: there the fly
flew to an address to deposit a byte; here it flies to a pixel to deposit that
pixel's colour (stigmergy — embodiment IS the write head). As it sweeps the screen
in a boustrophedon (snake) raster, the byte-exact Doom title frame emerges under
its brush. The right panel shows a schematic flapping fly + live flight statistics
(stops, pixels painted, flight distance, current cell).

### Byte-exact pixel values (the load-bearing honesty claim)

The 320×200 palette-indexed framebuffer is the **real byte-exact Doom render** from
id linuxdoom compiled to c4 bytecode and run on the c4 VM (`c4vm.py`), read from
`/home/alexlitz/Documents/misc/c4_doom/id_port/c4_frame_hex.txt`. RGB via the real
Doom PLAYPAL (`analysis/browser_doom/web/playpal.json`). The loader **gates both
SHAs against the golden** and refuses to run on a mismatch:

| SHA                | value (first 8) | golden      | matches |
|--------------------|-----------------|-------------|---------|
| framebuffer SHA256 | `23ab4a99`      | `23ab4a99`  | ✅      |
| title-line SHA256  | `2e883404`      | `2e883404`  | ✅      |

`2e883404` is the gcc-reference golden title-line SHA. **No pixel is fabricated.**

### Subsampling (stated in the caption)

To keep the clip short the fly paints in a boustrophedon raster and deposits a
`STRIDE × STRIDE` block (default `8×8` px) per fly-stop → **1000 fly-stops**, 3
stops/frame → 334 frames. Subsampling changes only the render ORDER / granularity —
**never the pixel values** (each block is the byte-exact Doom colour for those
cells). The caption states the stride and stops/frame.

---

## Part B (enhancement) — the CX ring attractor aims the camera

**Scripts:** [`analysis/videos/cx_ring_attractor.py`](../analysis/videos/cx_ring_attractor.py)
(extraction + bump sim) and
[`analysis/videos/fly_compass_doom.py`](../analysis/videos/fly_compass_doom.py)
(2-panel video + static compass).
**Output:** `analysis/videos/fly_compass_doom.mp4` (~12 s, 240 frames @ 20 fps) +
`.gif` + a static `analysis/videos/cx_compass.png`.

### Real connectome subgraph (this is REAL, not idealized)

Pulled from `flywire_neuron_annotations.tsv` by `cell_type`, with internal edges
from `flywire_proofread_connections_783.feather`:

| cell_type       | n   | role in the compass                                    |
|-----------------|-----|--------------------------------------------------------|
| **EPG** (E-PG)  | 47  | heading / "compass" cells that tile the ellipsoid body |
| **PEN_a(PEN1)** | 20  | angular-velocity cells that shift the bump             |
| **PEN_b(PEN2)** | 22  | angular-velocity cells that shift the bump             |
| **PEG**         | 20  | EB↔PB relay                                             |
| **Delta7**      | 42  | protocerebral-bridge tangential → **global inhibition** (GABAergic) |
| **EL**          | 17  | EB ring                                                |
| **EPGt**        | 4   | EPG variant                                            |
| **total**       | 172 | **8605 real synaptic edges** (PB=3273, EB=3202 syn)    |

This is a genuine extracted CX compass circuit — the internal edges concentrate in
the two compass neuropils (protocerebral bridge + ellipsoid body), exactly as
expected.

### Ring order recovered FROM the wiring

The FlyWire annotations do not carry per-wedge (glomerulus) identity for the 47
EPGs, so we **recover the ring order from the connectivity**: EPGs that share
PEN/PEG/Delta7 partners are neighbours in the EB, so we build an EPG–EPG
shared-partner cosine similarity from the real synapse counts and order the 47 EPGs
by a spectral embedding (Fiedler angle `atan2(v₂,v₁)` of the similarity Laplacian).
A ring graph's two lowest non-trivial modes are `(cosθ, sinθ)` around the ring, so
this recovers the cyclic order **without us hand-assigning wedges**.

**Which did we use?** A **connectome-constrained ring attractor**: topology, ring
order, the recurrent-excitation footprint (real EPG–EPG shared-partner similarity),
and the inhibition sign/population (real Delta7) are all MEASURED from the
connectome. The rate dynamics / time-constants are the textbook ring-attractor
mechanism the CX is known to implement (we state this in the script header).

### Bump dynamics

`simulate_bump` runs standard ring-attractor rate dynamics:

```
dr/dt = (−r + relu( W_exc·r  −  g_inh·mean(r)  +  g_shift·turn·∂θr )) / τ
```

- `W_exc·r` — recurrent local excitation (real connectome shared-partner kernel),
- `−g_inh·mean(r)` — Delta7 GLOBAL inhibition → keeps a SINGLE bump,
- `+g_shift·turn·∂θr` — PEN-style angular-velocity term → ROTATES the bump.

Driven with a slow pan (rest → turn right → hold → turn left), the bump rotates
coherently: heading start/mid/end ≈ 0° → 89° → 241° (a real turn command shifts the
heading). The bump peak (circular mean over ring angle) is read as `viewangle`.

### The 2-panel figure

Per frame: (left) the ring-attractor compass with the moving bump + heading needle;
(right) the byte-exact Doom view with a heading-tagged horizon marker driven by the
bump, and a live `viewangle` / turn readout.

### Honesty for Part B

- The compass is **ANALOG** — the bump drifts and settles. It is **NOT** byte-exact
  camera control; it chooses the viewangle organically.
- The **painted pixels for a fixed angle are byte-exact** (title-line `2e883404`).
  We only have the byte-exact TITLE frame (gameplay render is stubbed in this c4
  port), so the "view for this angle" is that byte-exact frame with a
  heading-tagged marker — we do **not** fabricate rotated 3-D geometry.

---

## How to view

```bash
cd analysis/videos

# Part A — the fly paints Doom (byte-exact pixels):
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python3 fly_plays_doom.py        # → fly_plays_doom.mp4 + .gif
# optional: coarser/finer brush, e.g. stride 4 (more stops) or 16 (fewer):
#   python3 fly_plays_doom.py 4

# Part B — the CX ring attractor aims the camera (real connectome):
C4_VM_CACHE_DIR=/media/data/connectome/c4cache \
PYTHONHASHSEED=0 OMP_NUM_THREADS=4 python3 fly_compass_doom.py      # → fly_compass_doom.mp4 + .gif + cx_compass.png

# Just the ring extraction + bump sim (prints the numbers):
python3 cx_ring_attractor.py
```

Open the `.mp4`s in any player; the `.gif`s (committed) preview inline. The mp4s
are git-ignored (regenerate with the scripts above); the small gifs + `cx_compass.png`
are committed.

## Honesty summary

- **Pixel values** = the real byte-exact Doom render (fb SHA `23ab4a99`, title-line
  SHA `2e883404` == gcc golden). Not fabricated.
- **The fly's flight** = the embodied render-order, a **visualisation**; subsampled
  (boustrophedon, 8×8-px block/stop) — order only, values byte-exact.
- **The compass** = a ring attractor from the **real FlyWire connectome** (172 CX
  neurons, 8605 synapses); **analog** heading, not byte-exact.
- It is a **simulation**: agent = moving point, screen/world = 2-D array, fly
  topology + attractor dynamics. Every frame comes from a real render/run.
- Golden untouched (analysis-only; off every model build path).
