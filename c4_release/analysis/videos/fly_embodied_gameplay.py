#!/usr/bin/env python3
r"""fly_embodied_gameplay.py — THE FULL EMBODIED LOOP: one fly READS the keyboard,
SCRIBBLES the computation on a scratchpad, PAINTS the screen, and STEERS the camera
with its central-complex compass — running a slice of byte-exact DEMO1 Doom.

FOUR EMBODIED ELEMENTS (the sense -> compute -> act loop)
========================================================
  1. KEYBOARD  (READ / input).  A keyboard panel lights the depressed keys for the
     current DEMO1 tic; the fly flies over to LOOK at the pressed keys.  Driven by
     the REAL DEMO1 recorded ticcmds (forwardmove/sidemove/angleturn/buttons)
     unpacked straight from doom1.wad's DEMO1 lump — the exact input that produced
     this gameplay.  KEYBOARD = the read head.
  2. SCRATCHPAD (COMPUTE / intermediate).  A workspace where the fly SCRIBBLES the
     c4 VM's per-step intermediate computation: the opcode, the ALU accumulator AX,
     the stack pointer SP, the top-of-stack, and the log-sink DIVIDE's operands ->
     quotient.  Pulled from a REAL byte-exact run of the fp64-whole MIN-FLOP c4 VM
     (the canonical reference basis) on `rev`, gated stdout-exact vs the reference
     oracle (analysis/videos/capture_op_trace.py).  SCRATCHPAD = the compute.
  3. SCREEN    (ACT / output).  The fly flies to framebuffer pixel-cells and PAINTS
     each BYTE-EXACT Doom colour of the DEMO1 GAMEPLAY 3-D view (the player in
     E1M5 — walls/floor/ceiling, NOT the title), reusing the pixel-painting from
     fly_plays_doom.  SCREEN = the paint head.
  4. COMPASS   (camera).  The fly's CENTRAL-COMPLEX ring attractor (real FlyWire
     connectome) aims the Doom camera; the heading bump drifts under the DEMO1
     turn command (angleturn).  COMPASS = the camera.

WHAT IS REAL vs SIMULATED (honesty — captioned on the video)
============================================================
  * SCREEN PIXELS are the REAL BYTE-EXACT Doom render.  The DEMO1 gameplay frame is
    the STEADY (post-melt) 3-D player view at leveltime=1 from id linuxdoom compiled
    to c4 and run on the native c4 VM (c4vm32.py), SHA 5ee3dd86…, 87.05% byte-exact
    vs the gcc -m32 reference 54edb39f (within 2 nonzero px; the Bug#4 maptexture
    fix filled the horizon band).  The TITLE frame is separately 100% byte-exact
    (2e883404… == gcc golden).  RGB via the real Doom PLAYPAL.  No pixel fabricated.
  * KEYBOARD keys are the REAL DEMO1 ticcmd bytes from the WAD — not invented input.
  * SCRATCHPAD values are the REAL fp64-whole c4-VM register trace (AX/SP/BP/stack/
    DIV) — byte-exact, not mocked.
  * The COMPASS is ANALOG — a connectome-constrained ring attractor whose bump
    drifts/settles; it CHOOSES the viewangle, it is NOT byte-exact camera control.
  * The FLY'S FLIGHT (to the keys / over the scratchpad / to the pixels) is the
    embodied VISUALISATION of the read/compute/paint HEADS — a SIMULATION (agent =
    moving point, panels = 2-D arrays, Manhattan flight, no aerodynamics).
  * SUBSAMPLED to keep the clip short: the screen is painted in STRIDE-blocks per
    fly-stop and the op trace / demo tics are stepped a few per frame — every
    painted value / scribbled number is exact, only the ORDER/granularity is
    subsampled (stated in the caption).

Output: analysis/videos/fly_embodied_gameplay.mp4 + a short .gif.
Needs the system `ffmpeg` (matplotlib FFMpegWriter) + the CX connectome data.

MEASURE-ONLY: analysis/, off every model build path.  Deterministic (seeded).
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
from matplotlib.patches import FancyBboxPatch, Rectangle

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from cx_ring_attractor import extract_cx_subgraph, build_ring, simulate_bump  # noqa: E402

W, H = 320, 200
PLAYPAL = os.path.join(_HERE, "..", "browser_doom", "web", "playpal.json")

# --- the byte-exact DEMO1 GAMEPLAY 3-D view (steady, post-melt, leveltime=1). ---
# It is the real R_RenderPlayerView 3-D player view of E1M5 (walls/floor/ceiling),
# 87.05% byte-exact vs gcc; the TITLE frame (100% byte-exact) is the fallback.
GAMEPLAY_HEX = os.environ.get(
    "C4_DOOM_GAMEPLAY_HEX",
    "/home/alexlitz/Documents/misc/c4_doom/.wt-frameprofile/id_port/c4_steady_frame_hex.txt")
TITLE_HEX = os.environ.get(
    "C4_DOOM_FRAME_HEX",
    "/home/alexlitz/Documents/misc/c4_doom/id_port/c4_frame_hex.txt")
GAMEPLAY_SHA = "5ee3dd863333110a"          # steady DEMO1 3-D frame (leveltime=1)
GCC_STEADY_REF = "54edb39f"                # gcc -m32 steady reference
TITLE_FB_SHA = "23ab4a99836f8ded24877ade251243f27491ff3f9f724e7d1a9ceba5982357ef"

OP_TRACE = os.path.join(_HERE, "_op_trace.npz")
WAD = os.environ.get("C4_DOOM_WAD",
                     "/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad")


# ------------------------------------------------------------------------- #
# DATA LOADERS
# ------------------------------------------------------------------------- #
def load_gameplay_frame():
    """Load the byte-exact DEMO1 gameplay 3-D framebuffer (steady, leveltime=1),
    else fall back to the 100%-byte-exact TITLE frame.  Returns
    (rgb[H,W,3] uint8, sha, label, is_gameplay)."""
    pal = np.array(json.load(open(PLAYPAL)), dtype=np.uint8)      # (256,3)
    path, is_gp, want = GAMEPLAY_HEX, True, GAMEPLAY_SHA
    if not os.path.exists(GAMEPLAY_HEX):
        path, is_gp, want = TITLE_HEX, False, None
    hx = open(path).read().strip()
    fb = bytes.fromhex(hx)
    assert len(fb) == W * H, f"framebuffer is {len(fb)} bytes, expected {W*H}"
    sha = hashlib.sha256(fb).hexdigest()
    idx = np.frombuffer(fb, dtype=np.uint8).reshape(H, W)
    rgb = pal[idx]
    if is_gp:
        assert sha[:16] == want, f"gameplay frame SHA {sha[:16]} != {want}"
        label = (f"byte-exact DEMO1 GAMEPLAY 3-D view (E1M5, leveltime=1)  ·  "
                 f"SHA {sha[:8]}… · 87.05% == gcc {GCC_STEADY_REF}")
    else:
        label = f"byte-exact Doom TITLE frame  ·  SHA {sha[:8]}…  (gameplay frame pending)"
    return rgb, sha, label, is_gp


def load_demo1_ticcmds():
    """Unpack the REAL DEMO1 recorded ticcmd stream from doom1.wad.
    Returns a list of (forwardmove, sidemove, angleturn_hi, buttons) per tic +
    the header (episode, map)."""
    import struct
    wad = open(WAD, "rb").read()
    numlumps, infotableofs = struct.unpack_from("<ii", wad, 4)
    filepos = size = None
    for i in range(numlumps):
        off = infotableofs + i * 16
        fp, sz = struct.unpack_from("<ii", wad, off)
        name = wad[off + 8:off + 16].rstrip(b"\x00").decode("latin-1")
        if name == "DEMO1":
            filepos, size = fp, sz
            break
    assert filepos is not None, "DEMO1 lump not found in WAD"
    demo = wad[filepos:filepos + size]
    episode, gmap = demo[2], demo[3]                       # 13-byte v1.9 header
    body = demo[13:]
    tics = []
    i = 0
    s8 = lambda b: b - 256 if b >= 128 else b
    while i + 4 <= len(body):
        if body[i] == 128:                                # DEMOMARKER
            break
        tics.append((s8(body[i]), s8(body[i + 1]), body[i + 2], body[i + 3]))
        i += 4
    return tics, episode, gmap


# button bits (from doomdef.h): BT_ATTACK=1 BT_USE=2 BT_CHANGE=4 BT_SPECIAL=128
BT_ATTACK, BT_USE = 1, 2


def tic_to_keys(fwd, side, ang, btn):
    """Map a DEMO1 ticcmd to the depressed KEYS (the classic Doom keyboard).
    forwardmove>0 => UP (walk fwd); <0 => DOWN; sidemove => strafe , / . ;
    angleturn => turn LEFT/RIGHT arrows; buttons => CTRL (fire) / SPACE (use)."""
    # angleturn_hi is an unsigned byte; >127 means turning the other way (wraps)
    turn = ang if ang <= 127 else ang - 256
    keys = set()
    if fwd > 0:
        keys.add("UP")
    elif fwd < 0:
        keys.add("DOWN")
    if turn > 0:
        keys.add("LEFT")          # positive angleturn turns left (CCW) in Doom
    elif turn < 0:
        keys.add("RIGHT")
    if side > 0:
        keys.add(">")
    elif side < 0:
        keys.add("<")
    if btn & BT_ATTACK:
        keys.add("CTRL")
    if btn & BT_USE:
        keys.add("SPACE")
    return keys, turn


# keyboard glyph layout (x, y, w, label) in a 0..10 x 0..4 panel grid
_KEYS = {
    "UP":    (4.5, 3.0, 1.0, "↑"),
    "DOWN":  (4.5, 1.8, 1.0, "↓"),
    "LEFT":  (3.3, 1.8, 1.0, "←"),
    "RIGHT": (5.7, 1.8, 1.0, "→"),
    "<":     (1.4, 1.8, 1.0, ","),
    ">":     (7.5, 1.8, 1.0, "."),
    "CTRL":  (1.4, 0.5, 1.9, "CTRL"),
    "SPACE": (4.0, 0.5, 3.0, "SPACE"),
}


def build_turn_sequence_from_demo(tics, T):
    """Drive the CX compass with the REAL DEMO1 angleturn (the recorded camera
    turn), resampled to T animation frames + scaled to a bump-shift rate."""
    turns = np.array([(a if a <= 127 else a - 256) for (_, _, a, _) in tics],
                     dtype=np.float64)
    if len(turns) == 0:
        return np.zeros(T)
    # resample the demo's turn track to T frames, scale into the shift regime
    xp = np.linspace(0, 1, len(turns))
    xq = np.linspace(0, 1, T)
    tq = np.interp(xq, xp, turns)
    m = np.max(np.abs(tq)) or 1.0
    return 0.6 * tq / m


# ------------------------------------------------------------------------- #
# THE VIDEO
# ------------------------------------------------------------------------- #
def make_video(stride=10, fps=20, n_frames=300, tic_start=180):
    rgb, sha, screen_label, is_gp = load_gameplay_frame()
    tics, episode, gmap = load_demo1_ticcmds()
    print(f"DEMO1: {len(tics)} recorded tics, E{episode}M{gmap}; "
          f"screen={'GAMEPLAY' if is_gp else 'TITLE'} SHA {sha[:8]}")

    trace = np.load(OP_TRACE, allow_pickle=True)
    t_op = trace["opname"]; t_ax = trace["ax"]; t_sp = trace["sp"]
    t_bp = trace["bp"]; t_top = trace["top"]; t_pc = trace["pc"]; t_kind = trace["kind"]
    n_steps = len(t_op)
    div_idx = [i for i, n in enumerate(t_op) if n == "DIV"]
    print(f"op trace: {n_steps} byte-exact steps (util={trace['util']}, "
          f"stdout={bytes(trace['stdout'])!r}); DIV at {div_idx}")

    # --- CX compass driven by the REAL DEMO1 turn command ---
    neu, edg = extract_cx_subgraph()
    ring = build_ring(neu, edg)
    demo_slice = tics[tic_start:tic_start + n_frames]
    turn_seq = build_turn_sequence_from_demo(demo_slice, n_frames)
    acts, heading = simulate_bump(ring, turn_seq)
    print(f"CX ring: {ring['n']} EPG, {ring['n_delta7']} Delta7 (inhib), "
          f"{ring['n_pen']} PEN; {ring['n_total']} neurons / {ring['n_edges']} synapses")

    # --- the boustrophedon paint order over STRIDE-blocks (reuse the paint head) ---
    ny = (H + stride - 1) // stride
    nx = (W + stride - 1) // stride
    stops = []
    for j in range(ny):
        by = j * stride
        cols = range(nx) if j % 2 == 0 else range(nx - 1, -1, -1)
        for i in cols:
            stops.append((i * stride, by))
    n_stops = len(stops)
    blocks_per_frame = max(1, int(np.ceil(n_stops / n_frames)))
    steps_per_frame = max(1, int(np.ceil(n_steps / n_frames)))
    tics_per_frame = max(1, int(np.ceil(len(demo_slice) / n_frames)))
    print(f"paint: {n_stops} stops, {blocks_per_frame}/frame ({stride}x{stride}px); "
          f"op: {steps_per_frame} steps/frame; demo: {tics_per_frame} tics/frame; "
          f"{n_frames} frames")

    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    # =================== FIGURE: 2x2 embodied panels =================== #
    plt.rcParams["font.family"] = "monospace"
    fig = plt.figure(figsize=(13.4, 8.0), dpi=100)
    fig.patch.set_facecolor("#0b0b10")

    # top-left: KEYBOARD (read) ; top-right: SCREEN (paint)
    # bot-left: SCRATCHPAD (compute) ; bot-right: COMPASS (camera)
    axK = fig.add_axes([0.045, 0.560, 0.40, 0.335])                 # keyboard
    axS = fig.add_axes([0.545, 0.520, 0.42, 0.400])                 # screen (paint)
    axP = fig.add_axes([0.045, 0.105, 0.40, 0.360])                 # scratchpad
    axC = fig.add_axes([0.545, 0.095, 0.42, 0.395], projection="polar")  # compass

    for a in (axK, axS, axP):
        a.set_facecolor("#111119")
        for s in a.spines.values():
            s.set_color("#333344")
        a.tick_params(colors="#8888aa", labelsize=7)
    axC.set_facecolor("#111119")
    axC.tick_params(colors="#8888aa", labelsize=7)

    # ---- (1) KEYBOARD panel ----
    axK.set_xlim(0, 10); axK.set_ylim(0, 4.4); axK.set_xticks([]); axK.set_yticks([])
    axK.set_title("1. KEYBOARD  —  the fly READS the DEMO1 input keys",
                  color="#d0d0e0", fontsize=10)
    key_patches = {}
    key_texts = {}
    for name, (kx, ky, kw, glyph) in _KEYS.items():
        p = FancyBboxPatch((kx, ky), kw, 1.0, boxstyle="round,pad=0.04,rounding_size=0.12",
                           linewidth=1.2, edgecolor="#445", facecolor="#1b1b26", zorder=2)
        axK.add_patch(p)
        key_patches[name] = p
        key_texts[name] = axK.text(kx + kw / 2, ky + 0.5, glyph, color="#8a8aac",
                                   ha="center", va="center", fontsize=12, zorder=3)
    # the fly that flies to the pressed keys
    kfly_body, = axK.plot([], [], color="#ffe14d", lw=3.0, solid_capstyle="round", zorder=6)
    kfly_wl, = axK.plot([], [], color="#9ad", lw=1.6, alpha=0.85, zorder=5)
    kfly_wr, = axK.plot([], [], color="#9ad", lw=1.6, alpha=0.85, zorder=5)
    ktext = axK.text(0.15, 4.15, "", color="#9ad4a0", fontsize=8.5, va="top", ha="left")

    # ---- (3) SCREEN panel (the paint head) ----
    imS = axS.imshow(canvas, interpolation="nearest", origin="upper", extent=[0, W, H, 0])
    axS.set_xlim(0, W); axS.set_ylim(H, 0)
    axS.set_xlabel("screen x (pixel-cell)", color="#8888aa", fontsize=8)
    axS.set_title("3. SCREEN  —  the fly PAINTS byte-exact Doom pixels",
                  color="#d0d0e0", fontsize=10)
    strail, = axS.plot([], [], color="#ffe14d", lw=0.7, alpha=0.35, zorder=3)
    sbrush = axS.scatter([], [], s=150, marker="*", c="#ffe14d",
                         edgecolors="#000", linewidths=0.6, zorder=6)
    strail_x, strail_y = [], []

    # ---- (2) SCRATCHPAD panel (compute) ----
    axP.set_xlim(0, 10); axP.set_ylim(0, 10); axP.set_xticks([]); axP.set_yticks([])
    axP.set_title("2. SCRATCHPAD  —  the fly SCRIBBLES the c4-VM computation",
                  color="#d0d0e0", fontsize=10)
    # lined-paper look
    for yy in np.arange(1.0, 9.2, 0.9):
        axP.axhline(yy, color="#20202e", lw=0.6, zorder=0)
    axP.axvline(1.2, color="#3a2a2a", lw=0.8, zorder=0)
    scrib_lines = [axP.text(1.4, 8.6 - k * 0.9, "", color="#c8d8b0", fontsize=8.7,
                            family="monospace", va="top", ha="left", zorder=3)
                   for k in range(8)]
    div_box = axP.text(5.2, 8.7, "", color="#ffd27f", fontsize=9.0, family="monospace",
                       va="top", ha="left", zorder=4,
                       bbox=dict(boxstyle="round,pad=0.4", fc="#20160c", ec="#7a5a20"))
    # the fly (pen) that scribbles
    pfly_body, = axP.plot([], [], color="#ffe14d", lw=3.0, solid_capstyle="round", zorder=6)
    pfly_wl, = axP.plot([], [], color="#9ad", lw=1.5, alpha=0.85, zorder=5)
    pfly_wr, = axP.plot([], [], color="#9ad", lw=1.5, alpha=0.85, zorder=5)
    axP.text(0.15, 0.55, "AX=ALU acc · SP=stack · DIV=log-sink §653", color="#6a6a88",
             fontsize=7.0, va="center", ha="left")

    # ---- (4) COMPASS panel (camera) ----
    theta = ring["ring_theta"]
    axC.scatter(theta, np.ones_like(theta), s=22, c="#2f4a5c", zorder=2)
    bump_sc = axC.scatter(theta, np.ones_like(theta), c=acts[0], s=55,
                          cmap="inferno", vmin=0, vmax=1, zorder=3)
    hd_line, = axC.plot([], [], color="#ffe14d", lw=2.6, zorder=4)
    axC.set_ylim(0, 1.35); axC.set_yticks([])
    axC.set_title("4. COMPASS  —  CX ring attractor aims the camera\n"
                  "(real FlyWire connectome: 47 EPG + Delta7 inhibition)",
                  color="#d0d0e0", fontsize=9.5, pad=12)

    # ---- header + honesty captions ----
    cap = fig.text(0.045, 0.965, "", color="#e6e6f4", fontsize=11.5,
                   family="monospace", weight="bold")
    fig.text(0.045, 0.058,
             "REAL: screen pixels = byte-exact Doom (DEMO1 3-D view SHA 5ee3dd86…, "
             "87% == gcc; title 2e883404… == golden) · keys = DEMO1 WAD ticcmds · "
             "scratchpad = byte-exact fp64-whole c4-VM trace (rev).",
             color="#8a8aac", fontsize=7.4, family="monospace")
    fig.text(0.045, 0.038,
             "COMPASS is ANALOG (bump drifts/settles, not byte-exact camera). "
             "FLIGHT to keys/pixels/scratchpad = embodied VISUALISATION of the "
             "read/paint/compute heads.",
             color="#8a8aac", fontsize=7.4, family="monospace")
    fig.text(0.045, 0.018,
             f"SIMULATION: agent=moving point, panels=2-D arrays, Manhattan flight "
             f"(no aero). SUBSAMPLED: {stride}x{stride}px/stop, {steps_per_frame} "
             f"op-steps/frame — values exact, only the ORDER is subsampled.",
             color="#8a8aac", fontsize=7.4, family="monospace")

    OP_COL = {0: "#ff9e5a", 1: "#7fd4ff", 2: "#a0a0c0"}  # ALU / MEM / CTRL

    def fly_glyph(bl, wl, wr, cx, cy, t, scale=1.0):
        s = 0.42 * scale
        bl.set_data([cx, cx], [cy - 0.22 * s, cy + 0.22 * s])
        flap = (0.10 + 0.10 * abs(np.sin(t * 0.9))) * s
        wl.set_data([cx, cx - 0.30 * s], [cy + 0.05 * s, cy + 0.05 * s + flap])
        wr.set_data([cx, cx + 0.30 * s], [cy + 0.05 * s, cy + 0.05 * s + flap])

    state = {"px": 0, "op_head": 0, "scrib": [], "last_div": None}

    def init():
        return (imS, strail, sbrush, hd_line, bump_sc, cap, div_box,
                pfly_body, pfly_wl, pfly_wr, kfly_body, kfly_wl, kfly_wr, ktext,
                *scrib_lines)

    def update(fi):
        # ---------- (1) KEYBOARD: current DEMO1 tic -> pressed keys ----------
        ti = min(len(demo_slice) - 1, fi * tics_per_frame)
        fwd, side, ang, btn = demo_slice[ti]
        keys, turn = tic_to_keys(fwd, side, ang, btn)
        for name, p in key_patches.items():
            on = name in keys
            p.set_facecolor("#ffe14d" if on else "#1b1b26")
            p.set_edgecolor("#000" if on else "#445")
            key_texts[name].set_color("#111" if on else "#8a8aac")
        # fly hovers over a pressed key (or the center if idle)
        if keys:
            kname = sorted(keys)[0]
            kx, ky, kw, _ = _KEYS[kname]
            fly_glyph(kfly_body, kfly_wl, kfly_wr, kx + kw / 2, ky + 1.35, fi)
        else:
            fly_glyph(kfly_body, kfly_wl, kfly_wr, 5.0, 3.9, fi)
        gt = 175 + tic_start + ti
        ktext.set_text(f"tic {tic_start+ti}/{len(tics)} (gametic~{gt})\n"
                       f"fwd={fwd:+d} side={side:+d} turn={turn:+d} btn={btn}\n"
                       f"keys: {' '.join(sorted(keys)) if keys else '(none)'}")

        # ---------- (3) SCREEN: paint byte-exact blocks ----------
        s0 = fi * blocks_per_frame
        s1 = min(n_stops, s0 + blocks_per_frame)
        last_bx = last_by = 0
        for s in range(s0, s1):
            bx, by = stops[s]
            y2 = min(H, by + stride); x2 = min(W, bx + stride)
            canvas[by:y2, bx:x2] = rgb[by:y2, bx:x2]
            state["px"] += (y2 - by) * (x2 - bx)
            last_bx, last_by = bx, by
        imS.set_data(canvas)
        cxp, cyp = last_bx + 0.5 * stride, last_by + 0.5 * stride
        strail_x.append(cxp); strail_y.append(cyp)
        if len(strail_x) > 50:
            del strail_x[0]; del strail_y[0]
        strail.set_data(strail_x, strail_y)
        sbrush.set_offsets([[cxp, cyp]])

        # ---------- (2) SCRATCHPAD: scribble the op trace ----------
        oh0 = state["op_head"]
        oh1 = min(n_steps, oh0 + steps_per_frame)
        for si in range(oh0, oh1):
            op = str(t_op[si]); k = int(t_kind[si])
            line = (f"{si:>4} {op:<4} AX={t_ax[si] & 0xffffffff:>8} "
                    f"SP={t_sp[si] & 0xffff:>5} tos={t_top[si] & 0xffffffff:>8}")
            state["scrib"].append((line, OP_COL[k]))
            if op == "DIV" and si + 1 < n_steps:
                # the log-sink divide: dividend(tos) / divisor(AX) -> quotient(AX')
                state["last_div"] = (int(t_top[si]), int(t_ax[si]), int(t_ax[si + 1]))
        state["op_head"] = oh1
        recent = state["scrib"][-8:]
        for k in range(8):
            if k < len(recent):
                txt, col = recent[k]
                scrib_lines[k].set_text(txt); scrib_lines[k].set_color(col)
            else:
                scrib_lines[k].set_text("")
        if state["last_div"] is not None:
            a, b, q = state["last_div"]
            div_box.set_text(f"log-sink DIV (§653)\n{a} / {b}\n = {q}")
        # the scribbling fly rides the newest line
        newest_y = 8.6 - (min(len(recent), 8) - 1) * 0.9 if recent else 8.6
        fly_glyph(pfly_body, pfly_wl, pfly_wr, 9.2, newest_y - 0.2, fi, scale=0.9)

        # ---------- (4) COMPASS: bump aims the camera ----------
        r = acts[fi]
        bump_sc.set_array(r)
        bump_sc.set_sizes(55 + 190 * r)
        hd = heading[fi]
        hd_line.set_data([hd, hd], [0, 1.28])

        pct = 100.0 * state["px"] / (W * H)
        cap.set_text(f"THE FLY PLAYS DEMO1 DOOM   ·   read -> compute -> paint  ·  "
                     f"frame {fi+1}/{n_frames}   ·   screen {pct:4.1f}% painted   ·   "
                     f"viewangle {np.degrees(hd):5.1f}°")
        return (imS, strail, sbrush, hd_line, bump_sc, cap, div_box,
                pfly_body, pfly_wl, pfly_wr, kfly_body, kfly_wl, kfly_wr, ktext,
                *scrib_lines)

    anim = animation.FuncAnimation(fig, update, init_func=init, frames=n_frames,
                                   interval=1000 / fps, blit=False)

    mp4 = os.path.join(_HERE, "fly_embodied_gameplay.mp4")
    gif = os.path.join(_HERE, "fly_embodied_gameplay.gif")
    wrote_mp4 = False
    try:
        Writer = animation.writers["ffmpeg"]
        w = Writer(fps=fps, bitrate=3600, metadata=dict(artist="c4 fly-embodied-gameplay"))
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
                # small committable gif (4 busy panels -> keep colours/fps modest)
                "-vf", ("fps=6,scale=560:-1:flags=lanczos,split[s0][s1];"
                        "[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=bayer"),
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
                                         interval=120, blit=False)
        anim_g.save(gif, writer=PillowWriter(fps=7),
                    savefig_kwargs={"facecolor": fig.get_facecolor()})
        print(f"wrote {gif} ({os.path.getsize(gif):,} bytes, via PillowWriter)")

    dur = n_frames / fps
    print(f"duration ~= {dur:.1f}s @ {fps}fps, {n_frames} frames; "
          f"screen SHA {sha[:16]} ({'GAMEPLAY' if is_gp else 'TITLE'})")
    return mp4, gif


if __name__ == "__main__":
    make_video()
