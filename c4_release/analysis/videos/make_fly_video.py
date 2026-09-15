#!/usr/bin/env python3
r"""make_fly_video.py — animate the fly-in-env MEMORY FLIGHT captured by
analysis/fly_in_env/capture_flight_log.py (the SPATIAL SpatialWorldMemory run of
the c4 `rev` program: compute on genuine fly wiring, memory in a 2-D world).

It draws the 2-D world of byte-cells, the fly-agent flying a Manhattan path to
each addressed tile, and highlights each cell as it is READ (cyan) or WRITTEN
(magenta), captioning the current c4 op / step / access #. Output: fly_memory.mp4
+ fly_memory.gif.

Every position, address, value and op comes from the REAL byte-exact run (the
capture gates reg/mem L-inf=0 and stdout==c4-ref==gcc before dumping). This is a
SIMULATION viz: world = byte-cell array, agent = moving (x,y) pointer flying a
Manhattan path (NO aerodynamics); our min-flop weights on the fly's TOPOLOGY.

The `rev` run makes 6,238 world accesses over 853 steps; we SUBSAMPLE to keep the
clip short (every Nth access, N chosen for ~200 frames) — noted in the caption.

Y-AXIS NOTE: the true arena y spans ~1e6 tiles (the stack lives near 0x400000 //
arena_w, the data segment near 0) — so to show BOTH memory bands at once the plot
uses a RANK-COMPRESSED y (distinct rows packed together), clearly labeled. The
x-axis and the flight-distance readout use the TRUE Manhattan distance.

Usage:
  python make_fly_video.py [npz] [out_dir]
Needs the system `ffmpeg` binary (matplotlib FFMpegWriter drives it); falls back
to a PillowWriter GIF if ffmpeg is unavailable.
"""
import os, sys, shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Rectangle

from fly_sprite import FlyMarker

NPZ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "_fly_rev.npz")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

d = np.load(NPZ, allow_pickle=True)
op = d["op"]; addr = d["addr"]; val = d["val"]
tx = d["tx"].astype(np.int64); ty = d["ty"].astype(np.int64)
dist = d["dist"]; opname_idx = d["opname_idx"]
opname_list = list(d["opname_list"])
arena_w = int(d["arena_w"]); util = str(d["util"]); n_steps = int(d["steps"])
on_wiring = float(d["on_wiring_pct"]); n_placed = int(d["n_placed"]); n_fly = int(d["n_fly"])
stdout = bytes(d["stdout"])
N = len(op)

# ---- rank-compress y so both memory bands are visible; keep true x. ----
uniq_y = np.array(sorted(set(ty.tolist())))
yrank = {int(y): i for i, y in enumerate(uniq_y)}
ty_r = np.array([yrank[int(y)] for y in ty], dtype=np.int64)
# a readable y-band label for each rank row (address range on that row)
row_addr_lo = {}
for a, y in zip(addr, ty):
    r = yrank[int(y)]
    row_addr_lo[r] = min(row_addr_lo.get(r, a), int(a))

# ---- subsample to ~180 frames.  Keep an even spread of accesses PLUS every 6th
# write (writes are the interesting stigmergy events, but 277 of them would blow
# the clip length) so the caption always visits both READ and WRITE states. ----
TARGET = 150
stride = max(1, N // TARGET)
write_idx = np.nonzero(op == 1)[0].tolist()
keep = sorted(set(range(0, N, stride)) | set(write_idx[::6]))
keep = keep[:220]  # hard cap -> ~20s @ 11fps
print(f"{N} accesses -> {len(keep)} animation frames (every {stride}th + every 6th write)")

# ---- build the figure ----
plt.rcParams["font.family"] = "monospace"
fig = plt.figure(figsize=(11, 6.2), dpi=110)
fig.patch.set_facecolor("#0d0d12")
ax = fig.add_axes([0.06, 0.11, 0.66, 0.76])
axc = fig.add_axes([0.75, 0.11, 0.22, 0.76])  # side panel: fly compute
for a in (ax, axc):
    a.set_facecolor("#111119")
    for s in a.spines.values():
        s.set_color("#333344")
    a.tick_params(colors="#8888aa", labelsize=7)

nrows = len(uniq_y)
ax.set_xlim(-arena_w * 0.03, arena_w * 1.03)
ax.set_ylim(-0.6, nrows - 0.4)
ax.set_xlabel("arena x  (addr mod W,  W=%d)" % arena_w, color="#8888aa", fontsize=9)
ax.set_ylabel("world memory band  (y rank-compressed)", color="#8888aa", fontsize=9)
ax.set_title("fly-in-env: c4 `%s` — memory lives in a 2-D world, the fly-agent flies to each cell"
             % util, color="#d0d0e0", fontsize=11)

# faint grid rows for the occupied bands
for r in range(nrows):
    ax.axhline(r, color="#20202c", lw=0.6, zorder=0)
    a0 = row_addr_lo.get(r, 0)
    band = "stack" if a0 > (1 << 22) else ("data/argv" if a0 >= (1 << 20) else "low")
    ax.text(arena_w * 1.035, r, f"0x{a0:06x} {band}", color="#55556a",
            fontsize=6, va="center", ha="left")

# static scatter of every occupied tile (dim), so the world is visible up front
occ = {}
for a, x, yr in zip(addr, tx, ty_r):
    occ[(int(x), int(yr))] = int(a)
ox = [k[0] for k in occ]; oy = [k[1] for k in occ]
ax.scatter(ox, oy, s=14, c="#2a2a3a", marker="s", zorder=1, label="occupied world cell")

# dynamic artists
trail_line, = ax.plot([], [], color="#3a5a7a", lw=0.8, alpha=0.6, zorder=2)
read_sc = ax.scatter([], [], s=70, marker="s", facecolors="none",
                     edgecolors="#33d6ff", linewidths=1.6, zorder=4, label="READ")
write_sc = ax.scatter([], [], s=90, marker="s", facecolors="none",
                      edgecolors="#ff5ce0", linewidths=2.0, zorder=5, label="WRITE")
flym = FlyMarker(ax, size_px=34, zorder=6)          # the fly-agent (real sprite)
ax.legend(loc="upper left", fontsize=7, facecolor="#15151f",
          edgecolor="#333344", labelcolor="#c0c0d0", framealpha=0.9)  # READ/WRITE

cap = fig.text(0.06, 0.955,
               "", color="#e0e0f0", fontsize=10, family="monospace")
sub = fig.text(0.06, 0.028,
               "SIMULATION: world = byte-cell array, agent = moving (x,y) pointer (Manhattan flight, no aerodynamics).",
               color="#777799", fontsize=7.5, family="monospace")
sub2 = fig.text(0.06, 0.005,
                "Compute rides GENUINE fly wiring (%.0f%% on-wiring); memory in the world (no CAM).  "
                "BYTE-EXACT: stdout==c4-ref==gcc." % on_wiring,
                color="#777799", fontsize=7.5, family="monospace")

# ---- side panel: the fly connectome compute (schematic of placed units) ----
axc.set_title("compute on the\nfly wiring", color="#d0d0e0", fontsize=9)
axc.set_xticks([]); axc.set_yticks([])
axc.set_xlim(0, 1); axc.set_ylim(0, 1)
rng = np.random.default_rng(0)
# scatter ~356 placed controller neurons in a fly-brain-ish blob (schematic layout)
cn = min(n_placed, 356)
theta = rng.uniform(0, 2 * np.pi, cn)
rad = np.sqrt(rng.uniform(0, 1, cn)) * 0.42
cxs = 0.5 + rad * np.cos(theta)
cys = 0.5 + rad * np.sin(theta) * 1.15
axc.scatter(cxs, cys, s=8, c="#3a6a4a", zorder=1)
active_pt = axc.scatter([], [], s=26, c="#7dff9a", edgecolors="#0d0d12",
                        linewidths=0.4, zorder=3)
axc.text(0.5, -0.02,
         f"{n_placed} controller units\non {n_fly:,} fly neurons\n§593/§591/§574 maps\nL-inf=0 vs min-flop",
         color="#88aa99", fontsize=6.8, ha="center", va="top", transform=axc.transAxes)

# precompute active-compute-unit sets per op (schematic pulse — a few units light
# up per access, deterministic per op index so the panel reads as 'op fired here')
def active_units(oi):
    k = 10
    base = (oi * 2654435761) % cn
    return [(base + i * 37) % cn for i in range(k)]

trail_x, trail_y = [], []

_hd = {"a": 0.0, "x": None, "y": None}

def init():
    return trail_line, read_sc, write_sc, active_pt

def update(fi):
    i = keep[fi]
    x, yr = int(tx[i]), int(ty_r[i])
    is_write = int(op[i]) == 1
    oi = int(opname_idx[i]); oname = opname_list[oi] if oi < len(opname_list) else "?"
    trail_x.append(x); trail_y.append(yr)
    if len(trail_x) > 40:
        del trail_x[0]; del trail_y[0]
    trail_line.set_data(trail_x, trail_y)
    if _hd["x"] is not None:
        dx, dy = x - _hd["x"], yr - _hd["y"]
        if dx or dy:
            _hd["a"] = np.degrees(np.arctan2(dx, dy))   # y-axis up -> 0=up
    _hd["x"], _hd["y"] = x, yr
    flym.set(x, yr, _hd["a"], np.sin(fi * 1.2))
    if is_write:
        write_sc.set_offsets([[x, yr]]); read_sc.set_offsets(np.empty((0, 2)))
    else:
        read_sc.set_offsets([[x, yr]]); write_sc.set_offsets(np.empty((0, 2)))
    au = active_units(oi)
    active_pt.set_offsets(np.column_stack([cxs[au], cys[au]]))
    opword = "WRITE" if is_write else "READ "
    cap.set_text(
        f"access {i:>4d}/{N}   op={oname:<4s} {opword} addr=0x{int(addr[i]):06x} "
        f"val=0x{int(val[i]) & 0xffffffff:08x}   flight={dist[i]:>10,.0f} tiles")
    return trail_line, read_sc, write_sc, active_pt, cap

anim = animation.FuncAnimation(fig, update, init_func=init,
                               frames=len(keep), interval=90, blit=False)

mp4 = os.path.join(OUT, "fly_memory.mp4")
gif = os.path.join(OUT, "fly_memory.gif")
wrote_mp4 = False
try:
    Writer = animation.writers["ffmpeg"]
    w = Writer(fps=11, bitrate=2400,
               metadata=dict(artist="c4 fly-in-env"))
    anim.save(mp4, writer=w, savefig_kwargs={"facecolor": fig.get_facecolor()})
    wrote_mp4 = True
    print(f"wrote {mp4} ({os.path.getsize(mp4):,} bytes)")
except Exception as e:
    print(f"ffmpeg writer failed ({e}); falling back to GIF only")

# a small, committable GIF.  Prefer ffmpeg (palette + downscale -> ~300 KB); fall
# back to a PillowWriter GIF (larger) if ffmpeg is unavailable.
gif_ok = False
if wrote_mp4:
    import subprocess
    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", mp4,
            "-vf", ("fps=6,scale=560:-1:flags=lanczos,split[s0][s1];"
                    "[s0]palettegen=max_colors=64[p];[s1][p]paletteuse=dither=bayer"),
            gif,
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        gif_ok = True
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via ffmpeg palette)")
    except Exception as e:
        print(f"ffmpeg gif shrink failed ({e}); falling back to PillowWriter")
if not gif_ok:
    try:
        from matplotlib.animation import PillowWriter
        anim_g = animation.FuncAnimation(fig, update, init_func=init,
                                         frames=range(0, len(keep), 3),
                                         interval=140, blit=False)
        anim_g.save(gif, writer=PillowWriter(fps=7),
                    savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via PillowWriter fallback)")
    except Exception as e:
        print(f"gif writer failed: {e}")

dur = len(keep) / 11.0
print(f"duration ~= {dur:.1f}s @ 11fps, {len(keep)} frames "
      f"(from {N} real accesses, stdout={stdout!r}, mp4={'yes' if wrote_mp4 else 'NO'})")
