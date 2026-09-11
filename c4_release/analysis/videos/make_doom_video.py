#!/usr/bin/env python3
r"""make_doom_video.py — assemble the byte-exact c4 Doom frame sequence (rendered
by analysis/browser_doom/dump_frames.mjs) into c4_doom.mp4 + c4_doom.gif.

Every source frame is a REAL frame from the c4 VM (Rust c4-ISA VM -> wasm),
palette-blitted through the exact frontend path and byte-for-byte identical to
the Python reference c4vm.py. This script only upscales, captions and holds each
frame — it does NOT synthesize any pixels.

HONEST SCOPE (captioned onto the video):
  * The byte-exact TITLE screen (framebuffer SHA 23ab4a99..., title-line SHA
    2e883404... == the gcc-reference golden).
  * ESC opens the real DOOM menu; arrow keys move the skull cursor (each press is
    a distinct byte-exact frame).
  * In-game LEVEL play is STUBBED in this c4 Doom port (G_*/P_* return 0) — the
    video is title + responsive menu, NOT level footage.

Usage:
  python make_doom_video.py <frames_dir> [out_dir]
Needs the system `ffmpeg` binary (imageio_ffmpeg is absent here).
"""
import json, os, subprocess, sys, shutil
from PIL import Image, ImageDraw, ImageFont

FRAMES_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/doom_frames"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

SCALE = 3                       # 320x200 -> 960x600
CAP_H = 78                      # caption bar height (px)
FPS = 6                         # playback fps
GOLDEN_TITLE_FB = "23ab4a99"    # framebuffer SHA (byte-exact vs c4vm.py)
GOLDEN_TITLE_LINE = "2e883404"  # title-line SHA == gcc-reference golden
MENU_FB = "8157d3ef"            # DOOM menu framebuffer SHA

def _font(sz, bold=False):
    for p in ("/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf" if bold else
              "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
              "/usr/share/fonts/Adwaita/AdwaitaMono-Regular.ttf",
              "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()

F_BIG = _font(20, bold=True)
F_SM = _font(14)

manifest = json.load(open(os.path.join(FRAMES_DIR, "manifest.json")))

def state_label(rec):
    sh = rec["sha256"][:8]
    if sh == GOLDEN_TITLE_FB:
        return ("BYTE-EXACT TITLE  (fb sha 23ab4a99…, title-line 2e883404… == gcc golden)",
                (90, 220, 90))
    if sh == MENU_FB:
        return ("ESC → DOOM menu  (byte-exact, fb sha 8157d3ef…)", (240, 210, 80))
    return ("menu · skull cursor moved by arrow key  (each press = distinct byte-exact frame)",
            (240, 210, 80))

def hold_count(rec):
    # dwell longer on the two hero states (title + menu-open), less on cursor steps
    sh = rec["sha256"][:8]
    if sh == GOLDEN_TITLE_FB:
        return 4
    if sh == MENU_FB:
        return 4
    return 3

# Build the captioned, upscaled, held frame list.
tmp = os.path.join(OUT_DIR, "_doom_seq")
if os.path.isdir(tmp):
    shutil.rmtree(tmp)
os.makedirs(tmp)

W = 320 * SCALE
H = 200 * SCALE + CAP_H
out_idx = 0
for rec in manifest:
    src = Image.open(os.path.join(FRAMES_DIR, rec["file"])).convert("RGB")
    up = src.resize((320 * SCALE, 200 * SCALE), Image.NEAREST)
    canvas = Image.new("RGB", (W, H), (12, 12, 14))
    canvas.paste(up, (0, 0))
    d = ImageDraw.Draw(canvas)
    label, col = state_label(rec)
    d.text((12, 200 * SCALE + 8), label, font=F_BIG, fill=col)
    d.text((12, 200 * SCALE + 40),
           "c4 Doom: id linuxdoom compiled to c4 bytecode, run on a c4-ISA VM (wasm) — "
           "byte-for-byte == c4vm.py.  LEVEL PLAY IS STUBBED (title + menu only).",
           font=F_SM, fill=(170, 170, 175))
    d.text((12, 200 * SCALE + 58),
           f"frame {rec['frame']:02d}  cycle {rec['cycle']:,}  fb-sha {rec['sha256'][:16]}",
           font=F_SM, fill=(120, 150, 200))
    for _ in range(hold_count(rec)):
        canvas.save(os.path.join(tmp, f"seq_{out_idx:04d}.png"))
        out_idx += 1

print(f"built {out_idx} captioned frames ({W}x{H}) in {tmp}")

mp4 = os.path.join(OUT_DIR, "c4_doom.mp4")
gif = os.path.join(OUT_DIR, "c4_doom.gif")

# ---- mp4 via system ffmpeg ----
subprocess.run([
    "ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(tmp, "seq_%04d.png"),
    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
    "-pix_fmt", "yuv420p", "-crf", "20", mp4,
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f"wrote {mp4} ({os.path.getsize(mp4):,} bytes)")

# ---- gif via ffmpeg (palette for quality), downscaled to keep it small ----
pal = os.path.join(tmp, "_pal.png")
gif_scale = 480  # width
subprocess.run([
    "ffmpeg", "-y", "-i", os.path.join(tmp, "seq_%04d.png"),
    "-vf", f"scale={gif_scale}:-1:flags=lanczos,palettegen", pal,
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run([
    "ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(tmp, "seq_%04d.png"),
    "-i", pal, "-lavfi", f"scale={gif_scale}:-1:flags=lanczos[x];[x][1:v]paletteuse",
    gif,
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f"wrote {gif} ({os.path.getsize(gif):,} bytes)")

shutil.rmtree(tmp)
n = len(manifest)
print(f"duration ~= {out_idx / FPS:.1f}s @ {FPS}fps from {n} distinct VM frames")
