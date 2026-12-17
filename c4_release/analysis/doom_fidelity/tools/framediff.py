#!/usr/bin/env python3
"""Compare raw 320x200 frames: pixel count, bbox, view/status-bar split; optional PNG pair.
*[draft -- AI-written, pending review]*
  python3 framediff.py A.bin B.bin [--png OUT.png]"""
import sys
a = open(sys.argv[1], "rb").read(); b = open(sys.argv[2], "rb").read()
d = [i for i in range(64000) if a[i] != b[i]]
if not d:
    print("equal"); sys.exit(0)
ys = [i // 320 for i in d]; xs = [i % 320 for i in d]
view = sum(1 for y in ys if y < 168)
print(f"{len(d)} px differ; bbox x{min(xs)}..{max(xs)} y{min(ys)}..{max(ys)}; view(y<168) {view}, statusbar {len(d)-view}")
if "--png" in sys.argv:
    from PIL import Image
    wad = open("/home/alexlitz/Documents/misc/c4_doom/id_port/doom1.wad", "rb").read()
    import struct
    n, off = struct.unpack_from("<ii", wad, 4)
    pal = None
    for i in range(n):
        fp, sz, nm = struct.unpack_from("<ii8s", wad, off + 16 * i)
        if nm.rstrip(b"\0") == b"PLAYPAL":
            pal = wad[fp:fp + 768]; break
    im = Image.new("P", (640 + 8, 200)); im.putpalette(pal)
    ia = Image.frombytes("P", (320, 200), a); ib = Image.frombytes("P", (320, 200), b)
    im.paste(ia, (0, 0)); im.paste(ib, (328, 0))
    im = im.convert("RGB").resize((1296, 400), Image.NEAREST)
    out = sys.argv[sys.argv.index("--png") + 1]; im.save(out); print("png", out)
