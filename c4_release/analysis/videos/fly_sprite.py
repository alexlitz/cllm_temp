#!/usr/bin/env python3
r"""fly_sprite.py — a PROCEDURAL top-down Drosophila melanogaster sprite.

ONE design, TWO implementations (this PIL one for all analysis/videos/*.py fly
clips; a matching canvas-2D routine `drawFly()` in the browser overlay
fly_paint.js — same colours, same proportions).

The drawing (a ~100x100 model space, fly pointing UP, drawn at supersample
then downscaled for clean anti-aliased 30-60px video scale):
  * red-orange COMPOUND EYES bulging on both sides of a dark head
  * dark thorax with bristle hints, tan abdomen with the characteristic
    dark posterior stripes + darker tip
  * six legs (fore/mid/hind, splayed), antennae, halteres
  * translucent amber-tinted wings drawn BEHIND the body, sweeping back and
    out; `flap` in [-1, +1] rotates them (wing-beat) — pass a sinusoid when
    the fly is moving for a cheap-but-alive 2-phase beat
  * `angle` rotates the whole fly (0 = pointing up / screen -y)

Pure procedural (PIL vector shapes) — no downloaded/copyrighted assets.
MEASURE-ONLY: analysis/, off every model build path.  Deterministic.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

# shared palette (must match drawFly() in fly_paint.js)
COL_EYE      = (216, 66, 21)      # red-orange compound eye
COL_EYE_HI   = (245, 130, 70)     # eye highlight
COL_HEAD     = (43, 33, 24)       # dark head capsule
COL_THORAX   = (74, 59, 48)       # dark thorax
COL_THORAX_D = (52, 41, 33)       # thorax shading / bristles
COL_ABDOMEN  = (201, 167, 107)    # tan abdomen
COL_STRIPE   = (64, 46, 29)       # dark abdominal stripes
COL_LEG      = (36, 26, 18)       # legs / antennae
COL_WING     = (232, 196, 122)    # translucent amber wing (alpha ~120)
COL_WING_V   = (210, 170, 95)     # wing vein

MODEL = 100          # model-space canvas is MODEL x MODEL
_SS    = 4           # supersample factor


def _rot(pts, deg, cx, cy):
    import math
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(cx + (x - cx) * ca - (y - cy) * sa,
             cy + (x - cx) * sa + (y - cy) * ca) for x, y in pts]


def _draw_fly_model(flap=0.0, small=False):
    """Draw the fly in 100x100 model space (head UP) at supersample, RGBA.
    small=True: LOD for <=40px rendering — brighter wings, bigger eyes."""
    S = MODEL * _SS
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = _SS
    def E(x0, y0, x1, y1, fill, outline=None, ow=0):
        d.ellipse([x0 * s, y0 * s, x1 * s, y1 * s], fill=fill,
                  outline=outline, width=int(ow * s) if outline else 0)

    cx = 50.0
    flap_deg = float(flap) * 26.0   # +/-26 deg wing sweep

    # ---- wings (BEHIND the body) — translucent amber, sweeping back+out ----
    for side in (-1, 1):
        # wing: long ellipse attached at the thorax (50, 44), tip back+out
        wing = [(cx + side * 6, 42), (cx + side * 17, 48),
                (cx + side * 34, 80), (cx + side * 30, 88),
                (cx + side * 12, 60)]
        wing = _rot(wing, side * flap_deg, cx + side * 6, 44)
        wfill = (COL_WING if not small else (240, 208, 138)) + (175 if small else 150,)
        d.polygon([(x * s, y * s) for x, y in wing],
                  fill=wfill, outline=COL_WING_V + (230 if small else 210,))
        # a hint of a vein
        vein = [(cx + side * 7, 45), (cx + side * 30, 83)]
        vein = _rot(vein, side * flap_deg, cx + side * 6, 44)
        d.line([(x * s, y * s) for x, y in vein],
               fill=COL_WING_V + (200,), width=max(1, int(0.7 * s)))

    # ---- legs (behind body edges, six, fore/mid/hind) ----
    legs = [  # (side, attach_y, out_angle_tip_x, tip_y)
        (-1, 40, 20, 30), (-1, 47, 26, 50), (-1, 54, 28, 76),
        ( 1, 40, 80, 30), ( 1, 47, 74, 50), ( 1, 54, 72, 76),
    ]
    for side, ay, tx, ty in legs:
        ax0 = cx + side * 12
        mid = (cx + side * 26, ay + (ty - ay) * 0.45)
        d.line([(ax0 * s, ay * s), (mid[0] * s, mid[1] * s),
                (tx * s, ty * s)], fill=COL_LEG + (255,),
               width=max(1, int(1.4 * s)), joint="curve")

    # ---- halteres (tiny knobs behind the wings) ----
    E(cx - 15, 62, cx - 11, 66, COL_HEAD + (255,))
    E(cx + 11, 62, cx + 15, 66, COL_HEAD + (255,))

    # ---- abdomen (tan, striped, darker tip) ----
    E(cx - 13, 60, cx + 13, 92, COL_ABDOMEN, outline=COL_STRIPE + (255,), ow=0.8)
    # characteristic dark stripes across the rear tergites
    for y0, half in ((68, 9.0), (75, 10.0), (82, 8.5)):
        d.chord([(cx - half) * s, y0 * s, (cx + half) * s, (y0 + 7) * s],
                0, 180, fill=COL_STRIPE + (235,))
    E(cx - 7, 86, cx + 7, 91, COL_STRIPE + (255,))   # dark tip

    # ---- thorax (dark, bristle hints) ----
    E(cx - 15, 36, cx + 15, 64, COL_THORAX, outline=COL_THORAX_D + (255,), ow=1)
    # median line + bristle dots along the sides
    d.line([(cx * s, 40 * s), (cx * s, 60 * s)], fill=COL_THORAX_D + (255,),
           width=max(1, int(0.8 * s)))
    for side in (-1, 1):
        for yb in (39, 45, 51, 57):
            bx = cx + side * (12.5 - abs(yb - 48) * 0.12)
            d.line([(bx * s, yb * s), ((bx + side * 4.5) * s, (yb - 2.5) * s)],
                   fill=COL_THORAX_D + (255,), width=max(1, int(0.9 * s)))

    # ---- head + big red compound eyes ----
    E(cx - 12, 24, cx + 12, 40, COL_HEAD, outline=COL_LEG + (255,), ow=0.8)
    for side in (-1, 1):
        eg = 1.5 if small else 0.0
        E(cx + side * 12 - (6 + eg if side < 0 else 0) - eg, 25 - eg,
          cx + side * 12 + (6 + eg if side > 0 else 0) + eg, 39 + eg, COL_EYE)
        E(cx + side * 12 - (3 if side < 0 else 0), 27,
          cx + side * 12 + (1.5 if side > 0 else -1.5 + 3), 32, COL_EYE_HI + (200,))
    # antennae forward from the head
    for side in (-1, 1):
        d.line([((cx + side * 4) * s, 25 * s),
                ((cx + side * 7) * s, 15 * s),
                ((cx + side * 11) * s, 12 * s)],
               fill=COL_LEG + (255,), width=max(1, int(0.9 * s)))

    return img


_CACHE: dict = {}


def render_fly(size=60, angle=0.0, flap=0.0):
    """RGBA PIL image (size x size) of the fly. angle deg (0=head up),
    flap in [-1,1] (wing deflection). Cached on (size, angle, flap) buckets."""
    akey = round(angle / 15) * 15
    fkey = round(flap * 4) / 4
    key = (size, akey, fkey)
    if key in _CACHE:
        return _CACHE[key]
    img = _draw_fly_model(fkey, small=(size <= 40))
    if akey:
        img = img.rotate(-akey, resample=Image.BICUBIC, expand=False)
    img = img.resize((size, size), Image.LANCZOS)
    if len(_CACHE) > 512:
        _CACHE.clear()
    _CACHE[key] = img
    return img


class FlyMarker:
    """matplotlib overlay marker: a real fly sprite drawn at (x, y) in DATA
    coordinates, rotated to `angle_screen` (deg, 0=up, +cw on screen) with
    wing `flap`. Sizes are display pixels at the figure's dpi."""

    def __init__(self, ax, size_px=34, zorder=6, shadow=True):
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage
        self.size = size_px
        self.zorder = zorder
        self.shadow = shadow
        self._im = None
        self._ab = None
        self._ax = ax
        self._AnnotationBbox = AnnotationBbox
        self._OffsetImage = OffsetImage
        self._last = None

    def _mk(self, arr):
        oi = self._OffsetImage(arr, zoom=1.0)
        # default box_alignment=(0.5, 0.5): the (x, y) anchor = image CENTRE
        return self._AnnotationBbox(oi, (0, 0), xycoords="data",
                                    frameon=False, zorder=self.zorder)

    def set(self, x, y, angle_screen=0.0, flap=0.0):
        import numpy as np
        sprite = render_fly(self.size, angle=angle_screen, flap=flap)
        arr = np.asarray(sprite)
        if self._ab is None:
            self._ab = self._mk(arr)
            self._ax.add_artist(self._ab)
        else:
            self._ab.xybox = (x, y)
            self._ab.offsetbox.set_data(arr)   # swap sprite; marks artist stale
        self._ab.xybox = (x, y)

    def hide(self):
        if self._ab is not None:
            self._ab.set_visible(False)


if __name__ == "__main__":
    # legibility test sheet: the fly at 30 / 60 / 120 px + a wing-beat strip
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = Image.new("RGBA", (4 * 140, 200), (11, 11, 16, 255))
    for i, sz in enumerate((30, 60, 120, 120)):
        f = render_fly(sz, angle=0, flap=0.6 if i == 3 else 0.0)
        sheet.alpha_composite(f, (20 + i * 140 + (120 - sz) // 2,
                                  40 + (120 - sz) // 2))
    out = os.path.join(here, "fly_sprite_test.png")
    bg = Image.new("RGB", sheet.size, (11, 11, 16))
    bg.paste(sheet, (0, 0), sheet)
    bg.save(out)
    print("wrote", out)
