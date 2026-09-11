#!/usr/bin/env python3
r"""fly_plays_doom.py — THE FLY PLAYS DOOM.

The fly-agent EMBODIES the Doom renderer: it flies to each framebuffer pixel-cell
and DEPOSITS that pixel's BYTE-EXACT Doom colour (generalising the world-as-memory
SpatialWorldMemory from address-cells to PIXEL-cells).  As the fly sweeps the
screen, the byte-exact Doom TITLE frame emerges under its brush.

WHAT IS REAL (honesty — captioned on the video)
================================================
  * PIXEL VALUES are the REAL BYTE-EXACT Doom render.  The 320x200 palette-indexed
    framebuffer comes from id linuxdoom compiled to c4 bytecode and run on the c4
    VM (c4vm.py), title frame framebuffer SHA 23ab4a99..., title-line SHA
    2e883404... == the gcc-reference golden.  RGB via the real Doom PLAYPAL
    (web/playpal.json).  We do NOT fabricate a single pixel.
  * The FLY'S FLIGHT is the embodied RENDER-ORDER — a VISUALISATION.  We generalise
    the world-as-memory demo (analysis/world_memory/SpatialWorldMemory): there the
    fly flew to an ADDRESS cell to deposit a byte; here it flies to a PIXEL cell to
    deposit that pixel's colour.  Same spirit — embodiment IS the write head.
  * It is a SIMULATION: agent = a moving (x,y) point, screen/world = a 2-D array,
    fly TOPOLOGY + a Manhattan flight (NO aerodynamics).
  * SUBSAMPLING: to keep the clip short we paint in a BOUSTROPHEDON (snake) raster
    sweep and deposit a BLOCK of pixels per fly-stop (block = STRIDE x STRIDE); the
    caption states the stride and the stops/frame.  Every painted value is the
    byte-exact Doom pixel for that cell — subsampling only changes render ORDER /
    granularity, never the values.

Output: analysis/videos/fly_plays_doom.mp4 + fly_plays_doom.gif.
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
FRAME_HEX = os.environ.get(
    "C4_DOOM_FRAME_HEX",
    "/home/alexlitz/Documents/misc/c4_doom/id_port/c4_frame_hex.txt")
PLAYPAL = os.path.join(HERE, "..", "browser_doom", "web", "playpal.json")

W, H = 320, 200
GOLDEN_FB_SHA = "23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef"
GOLDEN_LINE_SHA = "2e883404c9ebb30ef291f25aa94d205be55201cd6e86ece8da1f0c65b7da3ce9"


def load_byte_exact_frame():
    """Load the byte-exact Doom title framebuffer and GATE its SHAs against the
    golden.  Returns (idx[H,W] uint8 palette indices, rgb[H,W,3] uint8, sha)."""
    hx = open(FRAME_HEX).read().strip()
    fb = bytes.fromhex(hx)
    assert len(fb) == W * H, f"framebuffer is {len(fb)} bytes, expected {W*H}"
    fb_sha = hashlib.sha256(fb).hexdigest()
    line_sha = hashlib.sha256(hx.encode("ascii") + b"\n").hexdigest()
    assert fb_sha == GOLDEN_FB_SHA, f"framebuffer SHA {fb_sha[:8]} != golden 23ab4a99"
    assert line_sha == GOLDEN_LINE_SHA, f"title-line SHA {line_sha[:8]} != golden 2e883404"
    idx = np.frombuffer(fb, dtype=np.uint8).reshape(H, W)
    pal = np.array(json.load(open(PLAYPAL)), dtype=np.uint8)   # (256,3)
    rgb = pal[idx]                                             # (H,W,3)
    return idx, rgb, fb_sha


def boustrophedon_stops(stride):
    """The fly's render-order: a snake (boustrophedon) raster over STRIDE-blocks.
    Returns a list of (bx, by) block-top-left pixel coords in flight order."""
    stops = []
    ny = (H + stride - 1) // stride
    nx = (W + stride - 1) // stride
    for j in range(ny):
        by = j * stride
        cols = range(nx) if (j % 2 == 0) else range(nx - 1, -1, -1)
        for i in cols:
            stops.append((i * stride, by))
    return stops


def make_video(stride=8, target_frames=340, fps=24):
    idx, rgb, fb_sha = load_byte_exact_frame()
    stops = boustrophedon_stops(stride)          # fly-stops in flight order
    n_stops = len(stops)

    # Subsample stops -> ~target_frames animation frames (paint several blocks per
    # frame so the fly visibly moves and the picture builds in a watchable time).
    blocks_per_frame = max(1, int(np.ceil(n_stops / target_frames)))
    n_frames = int(np.ceil(n_stops / blocks_per_frame))
    print(f"{n_stops} fly-stops (stride={stride} → {stride}x{stride} px/stop), "
          f"{blocks_per_frame} stop(s)/frame → {n_frames} frames")

    # the canvas the fly paints onto (starts black; fills with byte-exact colour)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    # --- figure: left = the fly painting the Doom screen; right = flight readout ---
    plt.rcParams["font.family"] = "monospace"
    fig = plt.figure(figsize=(11.2, 6.4), dpi=110)
    fig.patch.set_facecolor("#0b0b10")
    ax = fig.add_axes([0.045, 0.115, 0.66, 0.78])
    axc = fig.add_axes([0.735, 0.115, 0.235, 0.78])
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
    ax.set_title("the fly PAINTS Doom — flies to each pixel-cell, deposits its "
                 "BYTE-EXACT colour", color="#d0d0e0", fontsize=11)

    trail_line, = ax.plot([], [], color="#ffe14d", lw=0.7, alpha=0.35, zorder=3)
    brush = ax.scatter([], [], s=170, marker="*", c="#ffe14d",
                       edgecolors="#000000", linewidths=0.6, zorder=6)
    cell_hi = ax.scatter([], [], s=90, marker="s", facecolors="none",
                         edgecolors="#ff5ce0", linewidths=1.8, zorder=5)

    # --- right panel: a schematic fly + running flight statistics ---
    axc.set_xticks([]); axc.set_yticks([])
    axc.set_xlim(0, 1); axc.set_ylim(0, 1)
    axc.set_title("fly-agent =\nembodied render head", color="#d0d0e0", fontsize=9)
    # a tiny fly glyph (body + wings) that sits in the panel, wings flap per frame
    body, = axc.plot([], [], color="#ffe14d", lw=3, solid_capstyle="round", zorder=3)
    wingL, = axc.plot([], [], color="#9ad", lw=1.6, alpha=0.8, zorder=2)
    wingR, = axc.plot([], [], color="#9ad", lw=1.6, alpha=0.8, zorder=2)
    stat = axc.text(0.5, 0.30, "", color="#9ad4a0", fontsize=8.5, ha="center",
                    va="top", transform=axc.transAxes, family="monospace")
    axc.text(0.5, 0.985,
             "world = 2-D pixel array\nfly flies to a cell,\ndeposits byte-exact\nDoom colour (stigmergy)",
             color="#88aa99", fontsize=7.6, ha="center", va="top",
             transform=axc.transAxes)

    cap = fig.text(0.045, 0.955, "", color="#e0e0f0", fontsize=10, family="monospace")
    fig.text(0.045, 0.052,
             "PIXEL VALUES = REAL byte-exact Doom (fb SHA 23ab4a99…, title-line "
             "2e883404… == gcc golden); RGB via real PLAYPAL.",
             color="#8a8aac", fontsize=7.6, family="monospace")
    fig.text(0.045, 0.030,
             "The fly's flight is the embodied RENDER-ORDER (a visualisation). "
             "SIMULATION: agent=moving point, screen=2-D array, Manhattan flight (no aero).",
             color="#8a8aac", fontsize=7.6, family="monospace")
    fig.text(0.045, 0.008,
             f"SUBSAMPLED: boustrophedon raster, {stride}x{stride}-px block per "
             f"fly-stop, {blocks_per_frame} stop(s)/frame — values byte-exact, only "
             f"the ORDER is subsampled.",
             color="#8a8aac", fontsize=7.6, family="monospace")

    trail_x, trail_y = [], []
    flight = {"dist": 0.0, "px": 0, "stops": 0, "px_x": 0.0, "px_y": 0.0}

    def fly_glyph(t):
        # a little animated fly in the panel: body vertical, wings flap with frame t
        cxp, cyp = 0.5, 0.62
        body.set_data([cxp, cxp], [cyp - 0.09, cyp + 0.09])
        flap = 0.05 + 0.05 * abs(np.sin(t * 0.9))
        wingL.set_data([cxp, cxp - 0.13], [cyp + 0.02, cyp + 0.02 + flap])
        wingR.set_data([cxp, cxp + 0.13], [cyp + 0.02, cyp + 0.02 + flap])

    def init():
        return im, trail_line, brush, cell_hi, body, wingL, wingR, stat, cap

    def update(fi):
        s0 = fi * blocks_per_frame
        s1 = min(n_stops, s0 + blocks_per_frame)
        last_bx = last_by = 0
        for s in range(s0, s1):
            bx, by = stops[s]
            # DEPOSIT the byte-exact block of pixels at this fly-stop
            y2 = min(H, by + stride); x2 = min(W, bx + stride)
            canvas[by:y2, bx:x2] = rgb[by:y2, bx:x2]
            # flight bookkeeping (Manhattan distance between successive stops)
            cx_new, cy_new = bx + 0.5 * stride, by + 0.5 * stride
            flight["dist"] += abs(cx_new - flight["px_x"]) + abs(cy_new - flight["px_y"])
            flight["px_x"], flight["px_y"] = cx_new, cy_new
            flight["px"] += (y2 - by) * (x2 - bx)
            flight["stops"] += 1
            last_bx, last_by = bx, by
        im.set_data(canvas)

        cx_c, cy_c = last_bx + 0.5 * stride, last_by + 0.5 * stride
        trail_x.append(cx_c); trail_y.append(cy_c)
        if len(trail_x) > 60:
            del trail_x[0]; del trail_y[0]
        trail_line.set_data(trail_x, trail_y)
        brush.set_offsets([[cx_c, cy_c]])
        cell_hi.set_offsets([[cx_c, cy_c]])
        fly_glyph(fi)

        pct = 100.0 * flight["px"] / (W * H)
        stat.set_text(f"stops: {flight['stops']:>5d}\n"
                      f"pixels painted:\n  {flight['px']:>6d} / {W*H} ({pct:4.1f}%)\n"
                      f"flight distance:\n  {flight['dist']:>8,.0f} px\n"
                      f"current cell:\n  ({last_bx:>3d},{last_by:>3d})")
        cap.set_text(f"painting Doom title  ·  {pct:5.1f}% of the byte-exact "
                     f"framebuffer deposited  ·  stop {flight['stops']}/{n_stops}")
        return im, trail_line, brush, cell_hi, body, wingL, wingR, stat, cap

    anim = animation.FuncAnimation(fig, update, init_func=init,
                                   frames=n_frames, interval=1000 / fps, blit=False)

    mp4 = os.path.join(HERE, "fly_plays_doom.mp4")
    gif = os.path.join(HERE, "fly_plays_doom.gif")
    wrote_mp4 = False
    try:
        Writer = animation.writers["ffmpeg"]
        w = Writer(fps=fps, bitrate=3000, metadata=dict(artist="c4 fly-plays-doom"))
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
                "-vf", ("fps=10,scale=620:-1:flags=lanczos,split[s0][s1];"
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
                                         frames=range(0, n_frames, 3),
                                         interval=100, blit=False)
        anim_g.save(gif, writer=PillowWriter(fps=8),
                    savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via PillowWriter)")

    dur = n_frames / fps
    print(f"duration ~= {dur:.1f}s @ {fps}fps, {n_frames} frames; "
          f"byte-exact fb SHA {fb_sha[:16]}")
    return mp4, gif


if __name__ == "__main__":
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    make_video(stride=stride)
