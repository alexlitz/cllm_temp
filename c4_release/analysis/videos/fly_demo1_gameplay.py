#!/usr/bin/env python3
r"""fly_demo1_gameplay.py — THE FLY PAINTS 150 BYTE-EXACT E1M5 GAMEPLAY TICS.

This is the MOTION sequel to `fly_plays_doom.py` (which painted the ONE static
title frame).  Here the fly-agent EMBODIES the Doom renderer across a REAL
150-tic DEMO1 gameplay playthrough of E1M5 (the player walks, fires, doors open,
monsters move) — for each game tic the fly sweeps the framebuffer depositing
that tic's BYTE-EXACT palette-indexed colours, so you see BOTH the gameplay
motion AND the fly painting it.

WHAT IS REAL (honesty — captioned on the video)
================================================
  * PIXEL VALUES are the REAL BYTE-EXACT Doom render of the DEMO1 E1M5
    playthrough: 150 consecutive palette-indexed framebuffers (uint8 [200,320])
    produced by id linuxdoom compiled to c4 bytecode and run on the native c4 VM
    (byte-exact to the reference `c4vm32.py` AND to a gcc `-m32` ground truth).
    We GATE every frame's raw-bytes SHA-256 against `manifest.json` at load time
    (150/150 must match or we abort).  RGB via the real Doom PLAYPAL.bin.
    Unlike the earlier single ~87% steady title frame, these are 100% byte-exact
    vs gcc for all 150 tics (E1M5: player moving from lt=7, weapon, monsters;
    ~24k px change/tic).  We do NOT fabricate a single pixel.
  * The FLY'S FLIGHT is the embodied RENDER-ORDER — a VISUALISATION.  We
    generalise the world-as-memory demo (fly flies to a cell, deposits a byte);
    here it flies to a PIXEL cell and deposits that tic's byte-exact colour.
  * It is a SIMULATION: agent = a moving (x,y) point, screen = a 2-D array, fly
    TOPOLOGY + a Manhattan boustrophedon flight (NO aerodynamics).
  * SUBSAMPLING: to keep the clip watchable the fly paints in a BOUSTROPHEDON
    (snake) raster sweep and deposits a BLOCK of pixels per fly-stop (block =
    STRIDE x STRIDE); the caption states the stride and stops/animation-frame.
    ONE full screen-sweep == ONE game tic, so the picture the fly lays down IS
    that tic's byte-exact framebuffer and it advances to the next tic each sweep.
    Every painted value is the byte-exact Doom pixel for that (tic, cell) —
    subsampling only changes render ORDER / granularity, never the values.
  * The CX-compass panel from `cx_ring_attractor.py` is OMITTED: the DEMO1
    manifest carries only {index, leveltime, sha256} — no per-tic angleturn — so
    driving a heading bump would be fabricated.  Instead the right panel shows a
    schematic fly + HONEST per-tic statistics measured from the real frames
    (pixels-changed vs the previous tic = the gameplay motion magnitude).

Output: analysis/videos/fly_demo1_gameplay.mp4 + fly_demo1_gameplay.gif.
Needs the system `ffmpeg` binary (matplotlib FFMpegWriter drives it); GIF via
ffmpeg palette (small) with a PillowWriter fallback.

MEASURE-ONLY: analysis/, off every model build path.  Deterministic.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.environ.get(
    "C4_DEMO1_FRAMES_DIR",
    "/home/alexlitz/Documents/misc/c4_doom/.wt-gameplay-frames/id_port/gameplay_frames")

W, H = 320, 200


def load_byte_exact_frames(expected_n=None):
    """Load the byte-exact DEMO1 E1M5 gameplay framebuffers and GATE each
    frame's raw-bytes SHA-256 against manifest.json.  Returns
    (idx[N,H,W] uint8 palette indices, pal[256,3] uint8, manifest list)."""
    frames = np.load(os.path.join(FRAMES_DIR, "frames.npy"))
    assert frames.ndim == 3 and frames.shape[1:] == (H, W) \
        and frames.dtype == np.uint8, \
        f"frames.npy is {frames.shape} {frames.dtype}, expected (N,{H},{W}) uint8"
    pal = np.fromfile(os.path.join(FRAMES_DIR, "PLAYPAL.bin"), dtype=np.uint8)
    assert pal.size == 768, f"PLAYPAL.bin is {pal.size} bytes, expected 768"
    pal = pal.reshape(256, 3)
    manifest = json.load(open(os.path.join(FRAMES_DIR, "manifest.json")))
    if expected_n is not None:
        assert len(manifest) == expected_n, \
            f"manifest has {len(manifest)} entries, expected {expected_n}"
    assert len(manifest) == frames.shape[0], "frames.npy / manifest length disagree"
    # GATE: every frame's raw bytes must hash to its manifest sha256_full.
    for e in manifest:
        s = hashlib.sha256(frames[e["index"]].tobytes()).hexdigest()
        assert s == e["sha256_full"], \
            f"frame {e['index']} SHA {s[:12]} != manifest {e['sha256_full'][:12]}"
    return frames, pal, manifest


def boustrophedon_stops(stride):
    """The fly's render-order within ONE tic: a snake (boustrophedon) raster over
    STRIDE-blocks.  Returns a list of (bx, by) block-top-left coords in order."""
    stops = []
    ny = (H + stride - 1) // stride
    nx = (W + stride - 1) // stride
    for j in range(ny):
        by = j * stride
        cols = range(nx) if (j % 2 == 0) else range(nx - 1, -1, -1)
        for i in cols:
            stops.append((i * stride, by))
    return stops


def make_video(stride=16, stops_per_aframe=None, fps=30, aframes_per_tic=10,
               bitrate=3500, mp4_name="fly_demo1_gameplay.mp4",
               gif_name="fly_demo1_gameplay.gif"):
    frames, pal, manifest = load_byte_exact_frames()
    N = len(frames)                              # tics rendered in the export
    rgb_all = pal[frames]                        # (N,H,W,3) byte-exact RGB
    stops = boustrophedon_stops(stride)          # fly render-order within a tic
    n_stops = len(stops)

    # ONE full screen-sweep == ONE game tic.  Split each tic's sweep into a fixed
    # number of animation frames (paint several blocks per animation frame so the
    # fly visibly moves and each tic's picture builds in a watchable time).
    if stops_per_aframe is None:
        # aframes_per_tic animation frames per tic (param; 10 → the original
        # 150-tic clip pace, 150*10 = ~1500 frames ≈ 50s @30fps)
        stops_per_aframe = max(1, int(np.ceil(n_stops / aframes_per_tic)))
    aframes_per_tic = int(np.ceil(n_stops / stops_per_aframe))
    n_frames = N * aframes_per_tic
    print(f"{N} byte-exact tics x {n_stops} fly-stops/tic "
          f"(stride={stride} -> {stride}x{stride} px/stop), "
          f"{stops_per_aframe} stop(s)/animation-frame -> {aframes_per_tic} "
          f"animation-frames/tic -> {n_frames} frames total")

    # per-tic gameplay-motion magnitude (pixels changed vs previous tic).
    px_change = [0] + [int((frames[i] != frames[i - 1]).sum()) for i in range(1, N)]

    # the canvas the fly paints onto (persists across the sweep; re-swept each tic)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    plt.rcParams["font.family"] = "monospace"
    fig = plt.figure(figsize=(11.2, 6.4), dpi=110)
    fig.patch.set_facecolor("#0b0b10")
    ax = fig.add_axes([0.045, 0.135, 0.66, 0.75])
    axc = fig.add_axes([0.735, 0.135, 0.235, 0.75])
    for a in (ax, axc):
        a.set_facecolor("#111119")
        for s in a.spines.values():
            s.set_color("#333344")
        a.tick_params(colors="#8888aa", labelsize=7)

    im = ax.imshow(canvas, interpolation="nearest", origin="upper",
                   extent=[0, W, H, 0])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xlabel("screen x  (pixel-cell)", color="#8888aa", fontsize=9)
    ax.set_ylabel("screen y  (pixel-cell)", color="#8888aa", fontsize=9)
    ax.set_title("the fly PAINTS byte-exact E1M5 gameplay — one screen-sweep "
                 "= one game tic", color="#d0d0e0", fontsize=11)

    trail_line, = ax.plot([], [], color="#ffe14d", lw=0.7, alpha=0.35, zorder=3)
    brush = ax.scatter([], [], s=150, marker="*", c="#ffe14d",
                       edgecolors="#000000", linewidths=0.6, zorder=6)
    cell_hi = ax.scatter([], [], s=80, marker="s", facecolors="none",
                         edgecolors="#ff5ce0", linewidths=1.8, zorder=5)

    # right panel: schematic fly + a live motion bar-gauge + running statistics.
    axc.set_xticks([]); axc.set_yticks([])
    axc.set_xlim(0, 1); axc.set_ylim(0, 1)
    axc.set_title("fly-agent =\nembodied render head", color="#d0d0e0", fontsize=9)
    body, = axc.plot([], [], color="#ffe14d", lw=3, solid_capstyle="round", zorder=3)
    wingL, = axc.plot([], [], color="#9ad", lw=1.6, alpha=0.8, zorder=2)
    wingR, = axc.plot([], [], color="#9ad", lw=1.6, alpha=0.8, zorder=2)
    # motion gauge: a horizontal bar whose length = this tic's px-change fraction
    gauge_bg = axc.add_patch(plt.Rectangle((0.12, 0.44), 0.76, 0.05,
                             fc="#1c1c28", ec="#333344", lw=0.8, zorder=1))
    gauge = axc.add_patch(plt.Rectangle((0.12, 0.44), 0.0, 0.05,
                          fc="#ff8a3d", ec="none", zorder=2))
    axc.text(0.5, 0.535, "gameplay motion / tic\n(px changed vs prev)",
             color="#c8a", fontsize=7.2, ha="center", va="bottom",
             transform=axc.transAxes)
    stat = axc.text(0.5, 0.34, "", color="#9ad4a0", fontsize=8.2, ha="center",
                    va="top", transform=axc.transAxes, family="monospace")
    axc.text(0.5, 0.985,
             "world = 2-D pixel array\nfly flies to a cell,\ndeposits byte-exact\n"
             "Doom colour (stigmergy)",
             color="#88aa99", fontsize=7.4, ha="center", va="top",
             transform=axc.transAxes)

    cap = fig.text(0.045, 0.955, "", color="#e0e0f0", fontsize=10, family="monospace")
    fig.text(0.045, 0.070,
             f"PIXEL VALUES = REAL byte-exact Doom DEMO1 E1M5 gameplay "
             f"({N}/{N} "
             "frames SHA-256-gated vs manifest.json == gcc -m32 ground truth); "
             "RGB via real PLAYPAL.bin.",
             color="#8a8aac", fontsize=7.4, family="monospace")
    fig.text(0.045, 0.048,
             "The fly's flight is the embodied RENDER-ORDER (a visualisation). "
             "SIMULATION: agent=moving point, screen=2-D array, Manhattan flight "
             "(no aero). CX-compass omitted (no per-tic angleturn in manifest).",
             color="#8a8aac", fontsize=7.4, family="monospace")
    fig.text(0.045, 0.026,
             f"SUBSAMPLED: boustrophedon raster, {stride}x{stride}-px block per "
             f"fly-stop, {stops_per_aframe} stop(s)/frame; ONE full sweep = ONE "
             f"tic. Values byte-exact; only the render ORDER is subsampled.",
             color="#8a8aac", fontsize=7.4, family="monospace")

    trail_x, trail_y = [], []

    def fly_glyph(t):
        cxp, cyp = 0.5, 0.68
        body.set_data([cxp, cxp], [cyp - 0.08, cyp + 0.08])
        flap = 0.05 + 0.05 * abs(np.sin(t * 0.9))
        wingL.set_data([cxp, cxp - 0.12], [cyp + 0.02, cyp + 0.02 + flap])
        wingR.set_data([cxp, cxp + 0.12], [cyp + 0.02, cyp + 0.02 + flap])

    def init():
        return (im, trail_line, brush, cell_hi, body, wingL, wingR, gauge,
                stat, cap)

    def update(fi):
        tic = fi // aframes_per_tic                # which game tic (0..N-1)
        a_in_tic = fi % aframes_per_tic            # animation-frame within the tic
        rgb = rgb_all[tic]
        if a_in_tic == 0:
            # start of a new tic's sweep: repaint from black so the sweep is visible
            canvas[:] = 0
        s0 = a_in_tic * stops_per_aframe
        s1 = min(n_stops, s0 + stops_per_aframe)
        last_bx = last_by = 0
        painted_this_tic = s1 * stride * stride
        for s in range(s0, s1):
            bx, by = stops[s]
            y2 = min(H, by + stride); x2 = min(W, bx + stride)
            canvas[by:y2, bx:x2] = rgb[by:y2, bx:x2]
            last_bx, last_by = bx, by
        im.set_data(canvas)

        cx_c, cy_c = last_bx + 0.5 * stride, last_by + 0.5 * stride
        trail_x.append(cx_c); trail_y.append(cy_c)
        if len(trail_x) > 50:
            del trail_x[0]; del trail_y[0]
        trail_line.set_data(trail_x, trail_y)
        brush.set_offsets([[cx_c, cy_c]])
        cell_hi.set_offsets([[cx_c, cy_c]])
        fly_glyph(fi)

        # motion gauge: this tic's px-change as a fraction of the max over the run
        mx = max(px_change) or 1
        gauge.set_width(0.76 * px_change[tic] / mx)
        lt = manifest[tic]["leveltime"]
        sha12 = manifest[tic]["sha256_full"][:12]
        pct = 100.0 * min(s1, n_stops) / n_stops
        stat.set_text(f"tic {tic + 1:>3d}/{N}  lt={lt:<3d}\n"
                      f"sweep: {pct:5.1f}%\n"
                      f"px changed vs prev:\n  {px_change[tic]:>6d}\n"
                      f"cell: ({last_bx:>3d},{last_by:>3d})\n"
                      f"SHA {sha12}")
        cap.set_text(f"E1M5 DEMO1  ·  tic {tic + 1}/{N} (lt={lt})  ·  sweep "
                     f"{pct:4.0f}%  ·  byte-exact SHA {sha12}...")
        return (im, trail_line, brush, cell_hi, body, wingL, wingR, gauge,
                stat, cap)

    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=n_frames, interval=1000 / fps, blit=False)

    mp4 = os.path.join(HERE, mp4_name)
    gif = os.path.join(HERE, gif_name)
    wrote_mp4 = False
    try:
        Writer = animation.writers["ffmpeg"]
        w = Writer(fps=fps, bitrate=bitrate,
                   metadata=dict(artist="c4 fly-demo1-gameplay"))
        anim.save(mp4, writer=w, savefig_kwargs={"facecolor": fig.get_facecolor()})
        wrote_mp4 = True
        print(f"wrote {mp4} ({os.path.getsize(mp4):,} bytes)")
    except Exception as e:
        print(f"ffmpeg writer failed ({e}); GIF only")

    # small committable GIF (ffmpeg palette, downscaled); PillowWriter fallback.
    gif_ok = False
    if wrote_mp4:
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", mp4,
                "-vf", ("fps=12,scale=560:-1:flags=lanczos,split[s0][s1];"
                        "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"),
                gif,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            gif_ok = True
            print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via ffmpeg palette)")
        except Exception as e:
            print(f"ffmpeg gif shrink failed ({e}); PillowWriter fallback")
    if not gif_ok:
        from matplotlib.animation import PillowWriter
        anim_g = animation.FuncAnimation(fig, update, init_func=init,
                                         frames=range(0, n_frames, 4),
                                         interval=100, blit=False)
        anim_g.save(gif, writer=PillowWriter(fps=10),
                    savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via PillowWriter)")

    dur = n_frames / fps
    print(f"duration ~= {dur:.1f}s @ {fps}fps, {n_frames} frames; "
          f"{N}/{N} tics byte-exact (manifest SHA-gated)")
    return mp4, gif


if __name__ == "__main__":
    # usage: fly_demo1_gameplay.py [stride] [aframes_per_tic] [fps] [bitrate]
    #        [mp4_name] [gif_name]
    # Frames dir via C4_DEMO1_FRAMES_DIR (defaults to the committed 150-tic
    # export; set it to a longer export e.g. 600 tics for the long cut).
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--aframes-per-tic", type=int, default=10)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--bitrate", type=int, default=3500)
    ap.add_argument("--mp4-name", default="fly_demo1_gameplay.mp4")
    ap.add_argument("--gif-name", default="fly_demo1_gameplay.gif")
    a = ap.parse_args()
    make_video(stride=a.stride, aframes_per_tic=a.aframes_per_tic,
               fps=a.fps, bitrate=a.bitrate, mp4_name=a.mp4_name,
               gif_name=a.gif_name)
