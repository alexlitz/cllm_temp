#!/usr/bin/env python3
r"""fly_compass_doom.py — PART B: the fly's CENTRAL-COMPLEX ring attractor AIMS the
Doom camera.  Two panels per frame: (left) the CX heading-bump compass built from
the REAL FlyWire connectome, (right) the fly painting the Doom view for that
viewangle.

HONEST (captioned):
  * The compass is a ring attractor extracted from the REAL FlyWire v783 connectome
    (172 CX neurons: 47 EPG heading cells, PEN angular-velocity cells, 42 Delta7
    global-inhibition cells; 8605 real synapses, EB+PB).  Ring ORDER of the 47 EPGs
    is recovered from the wiring (spectral embedding of shared-partner similarity);
    the rate dynamics (local excitation + Delta7 global inhibition + PEN-style
    turn-shift) are the textbook ring-attractor mechanism the CX implements.
  * The compass is ANALOG: the bump DRIFTS and settles.  It is NOT byte-exact camera
    control — it chooses the viewangle organically.
  * The PAINTED PIXELS for a FIXED angle are BYTE-EXACT Doom (fb SHA 23ab4a99…).  We
    only have ONE byte-exact frame (the title), so the "view for this angle" is that
    byte-exact frame with a heading-tagged horizon marker + a viewangle readout — we
    do NOT fabricate rotated 3-D geometry (gameplay render is stubbed in this port).

Output: fly_compass_doom.mp4 + fly_compass_doom.gif, and a static compass PNG
(cx_compass.png).
"""
from __future__ import annotations
import os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cx_ring_attractor import extract_cx_subgraph, build_ring, simulate_bump
from fly_plays_doom import load_byte_exact_frame, W, H
from fly_sprite import FlyMarker


def build_turn_sequence(T):
    """A slow pan: rest, turn right, hold, turn left, hold (drives the bump)."""
    turn = np.zeros(T)
    turn[int(0.10 * T):int(0.42 * T)] = 0.55     # pan right
    turn[int(0.55 * T):int(0.85 * T)] = -0.45    # pan left
    return turn


def draw_static_compass(ring, acts, heading, out_png):
    """A static illustration of the ring attractor + bump (for docs / fallback)."""
    plt.rcParams["font.family"] = "monospace"
    fig = plt.figure(figsize=(6.2, 6.4), dpi=120)
    fig.patch.set_facecolor("#0b0b10")
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.82], projection="polar")
    ax.set_facecolor("#111119")
    theta = ring["ring_theta"]
    r_final = acts[len(acts) // 2]               # bump mid-pan
    ax.scatter(theta, np.ones_like(theta), s=30, c="#3a6a8a", zorder=2,
               label="47 EPG heading cells")
    sc = ax.scatter(theta, np.ones_like(theta) * 1.0, c=r_final, s=180 * r_final + 12,
                    cmap="inferno", vmin=0, vmax=1, zorder=3)
    hd = heading[len(heading) // 2]
    ax.plot([hd, hd], [0, 1.25], color="#ffe14d", lw=2.4, zorder=4)
    ax.set_ylim(0, 1.3); ax.set_yticks([])
    ax.set_title("fly CX ring attractor — heading bump\n"
                 "(real FlyWire connectome: 47 EPG + Delta7 inhibition)",
                 color="#d0d0e0", fontsize=10, pad=16)
    ax.tick_params(colors="#8888aa", labelsize=8)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.12)
    cb.set_label("EPG activity (bump)", color="#aaa", fontsize=8)
    cb.ax.tick_params(colors="#8888aa", labelsize=7)
    fig.text(0.5, 0.02, f"viewangle (bump peak) = {np.degrees(hd):.0f}°  · "
             "ANALOG heading, not byte-exact", color="#8a8aac", fontsize=8, ha="center")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out_png} ({os.path.getsize(out_png):,} bytes)")


def make_video(fps=20, T=240):
    neu, edg = extract_cx_subgraph()
    ring = build_ring(neu, edg)
    turn = build_turn_sequence(T)
    acts, heading = simulate_bump(ring, turn)
    print(f"CX ring: {ring['n']} EPG, {ring['n_delta7']} Delta7, {ring['n_pen']} PEN; "
          f"{ring['n_total']} neurons / {ring['n_edges']} edges (real connectome)")

    draw_static_compass(ring, acts, heading, os.path.join(HERE, "cx_compass.png"))

    idx, rgb, fb_sha = load_byte_exact_frame()
    theta = ring["ring_theta"]

    plt.rcParams["font.family"] = "monospace"
    fig = plt.figure(figsize=(11.6, 5.9), dpi=110)
    fig.patch.set_facecolor("#0b0b10")
    axL = fig.add_axes([0.035, 0.12, 0.40, 0.74], projection="polar")   # compass
    axR = fig.add_axes([0.52, 0.12, 0.45, 0.74])                        # doom view
    axL.set_facecolor("#111119"); axR.set_facecolor("#111119")
    for s in axR.spines.values():
        s.set_color("#333344")
    axR.tick_params(colors="#8888aa", labelsize=7)

    # left: ring of EPGs, bump colour = activity
    base_ring = axL.scatter(theta, np.ones_like(theta), s=26, c="#2f4a5c", zorder=2)
    bump_sc = axL.scatter(theta, np.ones_like(theta), c=acts[0], s=60,
                          cmap="inferno", vmin=0, vmax=1, zorder=3)
    hd_line, = axL.plot([], [], color="#ffe14d", lw=2.6, zorder=4)
    axL.set_ylim(0, 1.35); axL.set_yticks([])
    axL.tick_params(colors="#8888aa", labelsize=8)
    axL.set_title("CX ring attractor (real FlyWire connectome)\n"
                  "47 EPG heading cells · Delta7 global inhibition · PEN turn-shift",
                  color="#d0d0e0", fontsize=9.5, pad=14)

    # right: the byte-exact Doom frame + a heading horizon marker driven by the bump
    im = axR.imshow(rgb, interpolation="nearest", origin="upper", extent=[0, W, H, 0])
    axR.set_xlim(0, W); axR.set_ylim(H, 0)
    axR.set_xlabel("screen x", color="#8888aa", fontsize=9)
    axR.set_title("byte-exact Doom view (fb SHA 23ab4a99…) — camera aimed by the bump",
                  color="#d0d0e0", fontsize=9.5)
    horizon, = axR.plot([], [], color="#ffe14d", lw=1.6, alpha=0.9, zorder=5)
    hmark = axR.scatter([], [], s=120, marker="v", c="#ffe14d",
                        edgecolors="#000", linewidths=0.5, zorder=6)
    # the fly hovers over the horizon marker, aimed by the bump heading
    cflym = FlyMarker(axR, size_px=32, zorder=7)

    cap = fig.text(0.035, 0.955, "", color="#e0e0f0", fontsize=10, family="monospace")
    fig.text(0.035, 0.045,
             "Compass = REAL FlyWire connectome ring attractor (172 CX neurons, "
             "8605 synapses).  ANALOG heading — the bump drifts/settles, NOT "
             "byte-exact camera control.",
             color="#8a8aac", fontsize=7.6, family="monospace")
    fig.text(0.035, 0.022,
             "Painted pixels for a FIXED angle are BYTE-EXACT Doom (title-line "
             "2e883404… == gcc golden).  Turn input (PEN-style) rotates the bump → "
             "sets the viewangle.",
             color="#8a8aac", fontsize=7.6, family="monospace")

    def init():
        return bump_sc, hd_line, im, horizon, hmark, cap

    def update(t):
        r = acts[t]
        bump_sc.set_array(r)
        bump_sc.set_sizes(60 + 200 * r)
        hd = heading[t]
        hd_line.set_data([hd, hd], [0, 1.28])
        # map heading [0,2π) -> a horizontal pan offset of the horizon marker
        px = (hd / (2 * np.pi)) * W
        horizon.set_data([0, W], [H * 0.46, H * 0.46])
        hmark.set_offsets([[px, H * 0.46]])
        # heading (math ccw-from-east) -> sprite angle (0=up, cw on screen)
        cflym.set(px, H * 0.46 - 20, np.degrees(np.arctan2(np.cos(hd), np.sin(hd))),
                  np.sin(t * 1.1))
        turn_now = turn[t]
        td = "right ▶" if turn_now > 0 else ("◀ left" if turn_now < 0 else "· hold ·")
        cap.set_text(f"t={t:>3d}/{len(acts)}   turn={turn_now:+.2f} ({td})   "
                     f"viewangle (bump peak) = {np.degrees(hd):5.1f}°")
        return bump_sc, hd_line, im, horizon, hmark, cap

    anim = animation.FuncAnimation(fig, update, init_func=init, frames=len(acts),
                                   interval=1000 / fps, blit=False)

    mp4 = os.path.join(HERE, "fly_compass_doom.mp4")
    gif = os.path.join(HERE, "fly_compass_doom.gif")
    wrote_mp4 = False
    try:
        Writer = animation.writers["ffmpeg"]
        w = Writer(fps=fps, bitrate=2600, metadata=dict(artist="c4 fly-compass-doom"))
        anim.save(mp4, writer=w, savefig_kwargs={"facecolor": fig.get_facecolor()})
        wrote_mp4 = True
        print(f"wrote {mp4} ({os.path.getsize(mp4):,} bytes)")
    except Exception as e:
        print(f"ffmpeg writer failed ({e}); GIF only")

    gif_ok = False
    if wrote_mp4:
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", mp4,
                "-vf", ("fps=10,scale=640:-1:flags=lanczos,split[s0][s1];"
                        "[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer"),
                gif,
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            gif_ok = True
            print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via ffmpeg palette)")
        except Exception as e:
            print(f"ffmpeg gif shrink failed ({e})")
    if not gif_ok:
        from matplotlib.animation import PillowWriter
        anim_g = animation.FuncAnimation(fig, update, init_func=init,
                                         frames=range(0, len(acts), 3), interval=100)
        anim_g.save(gif, writer=PillowWriter(fps=8),
                    savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via PillowWriter)")

    print(f"duration ~= {len(acts)/fps:.1f}s @ {fps}fps, {len(acts)} frames")
    return mp4, gif


if __name__ == "__main__":
    make_video()
