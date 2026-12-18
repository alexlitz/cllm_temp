#!/usr/bin/env python3
"""Build LEAN E1M1 program images (a different program image from the committed
doom_interactive_level32.c4img, which stays the reference configuration).
*[draft — AI-written, pending review]*  docs/FRAMES_E1M1_MOE.md section "lean image".

Same source (c4_doom interactive_full/doom_interactive.c, E1M1 level boot), same compiler
(src/compiler.py via analysis/browser_doom/build_interactive_image.DoomCompiler), same stdlib;
only these source patches, each selectable:

  fix  P_SpawnPlayer: the port's `if (deathmatch) i=0; while (i<6) ...` reads an uninitialised
       local outside deathmatch (the one stale-stack read of the run, DOOM_REALTIME_2.md 2.2);
       restored to Doom's original `if (deathmatch) for (i=0; i<6; i++) ...`.  Needed by the
       compact translation, whose stack garbage differs.
  out  I_FinishUpdate: instead of 128,000 putchar calls (two hex digits per pixel, ~82 steps per
       pixel) build two NUL-free hex planes word-wise (4 pixels per iteration, SWAR nibble->hex)
       and print them with ONE printf("%s%s\\n") -- one tool request per frame.  The line is still
       128,000 lowercase hex chars + newline (the host's frame rule is unchanged); the frame
       bytes are decoded planar (doom_e1m1.decode_frame_line).
  mem  word-wise c4_memcpy (forward, when dst <= src or the ranges do not overlap -- the only case
       where a forward word copy equals the forward byte loop), c4_memmove's forward branch, and
       memset (stdlib); bytes only for the tails.

The compact translation (no stack-slot padding) is a translation option, not a source patch
(doom_frames.translate(compact=True)).

    python analysis/frames_e1m1/lean/build_lean.py --patches fix,out,mem --out ~/c4_runs/frames_e1m1/lean_fom.c4img
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "analysis" / "browser_doom"))

PATCHES = {}

# fix0: the committed run reads that uninitialised `i` as 0 (measured: the original image on the
# frame reference reads mem[BP-48] == 0 at step 179,120,313, so every card is given and the status
# bar shows the keys); fix0 makes that explicit (i = 0 always), keeping the committed frames on any
# stack layout.  (`fix`, Doom's original deathmatch-only loop, gives NO cards: frame 0 differs from
# the committed one in 141 status-bar pixels -- not usable against the committed hashes.)
PATCHES["fix0"] = [(
    """    if (deathmatch)
	i=0;
    while (i<6) {""",
    """    i=0;
    while (i<6) {""")]

PATCHES["fix"] = [(
    """    if (deathmatch)
	i=0;
    while (i<6) {
((p + 21))[i] = 1;
    i++;
    }""",
    """    if (deathmatch) {
	i=0;
    while (i<6) {
((p + 21))[i] = 1;
    i++;
    }
    }""")]

PATCHES["out"] = [(
    """    hex = "0123456789abcdef";
    scr = screens[0];
    n = 320 * 200;
    i = 0;
    while (i < n)
    {
	b = scr[i] & 255;
	putchar (hex[(b >> 4) & 15]);
	putchar (hex[b & 15]);
	i = i + 1;
    }
    putchar (10);
    __framecount = __framecount + 1;
    return 0;""",
    """    if (__fb_lo == 0) {
        __fb_lo = malloc(64008);
        __fb_hi = malloc(64008);
        __fb_lo[64000] = 0;
        __fb_hi[64000] = 0;
    }
    scr = screens[0];
    hex = __fb_lo;
    n = (int) __fb_hi;
    b = (int) (scr + 64000);
    while ((int) scr < b)
    {
	i = *(int *) scr;
	i = i & 252645135;
	*(int *) hex = i + 808464432 + ((((i + 101058054) >> 4) & 16843009) * 39);
	i = *(int *) scr;
	i = (i >> 4) & 252645135;
	*(int *) n = i + 808464432 + ((((i + 101058054) >> 4) & 16843009) * 39);
	scr = scr + 4;
	hex = hex + 4;
	n = n + 4;
    }
    printf ("%s%s\\n", __fb_lo, __fb_hi);
    __framecount = __framecount + 1;
    return 0;"""), (
    """int  I_FinishUpdate ()
{""",
    """char *__fb_lo;
char *__fb_hi;
int  I_FinishUpdate ()
{""")]

PATCHES["mem"] = [(
    """int c4_memcpy(char *dst, char *src, int n)
{
    int i;
    i = 0;
    while (i < n) { dst[i] = src[i]; i = i + 1; }
    return (int) dst;
}""",
    """int c4_memcpy(char *dst, char *src, int n)
{
    char *d;
    char *e;
    char *e4;
    d = dst;
    e = dst + n;
    if (dst <= src || dst >= src + n) {
        e4 = dst + (n & (0 - 4));
        while (d < e4) { *(int *) d = *(int *) src; d = d + 4; src = src + 4; }
    }
    while (d < e) { *d = *src; d = d + 1; src = src + 1; }
    return (int) dst;
}"""), (
    """    } else {
        i = 0;
        while (i < n) { dst[i] = src[i]; i = i + 1; }
    }
    return (int) dst;
}""",
    """    } else {
        c4_memcpy(dst, src, n);
    }
    return (int) dst;
}""")]

# loop: the two hottest pixel loops (R_DrawColumn, R_DrawSpan; DOOM_REALTIME_2.md 2.1) run as
# `__do_once0 = 1; while (__do_once0 || (count--)) { __do_once0 = 0; ...` (the transpiled do-while):
# count+1 iterations for count >= 0 (R_DrawColumn returns on count < 0; R_DrawSpan's count =
# ds_x2 - ds_x1 >= 0 or I_Error).  Neither body reads count; after the loop it is dead.
LOOP_FUNCS = [r"\nint R_DrawColumn \(\)\s*\n\{", r"\nint R_DrawSpan \(\)\s*\n\{"]
LOOP_OLD = """    __do_once0 = 1;
while (__do_once0 || (count--)) { __do_once0 = 0;"""
LOOP_NEW = """    count = count + 1;
while (count) { count = count - 1;"""


def patch_loops(text):
    import re
    for f in LOOP_FUNCS:
        ms = list(re.finditer(f, text))
        assert len(ms) == 1, f
        a = ms[0].end()
        b = text.index(LOOP_OLD, a)
        nxt = text.find("\n}", a)             # end of the function
        assert b < nxt, f
        text = text[:b] + LOOP_NEW + text[b + len(LOOP_OLD):]
    return text


STDLIB_PATCHES = {"mem": [(
    """    p = (char *)ptr;
    i = 0;

    while (i < size) {
        *p = val;
        p = p + 1;
        i = i + 1;
    }

    return ptr;""",
    """    p = (char *)ptr;
    i = val & 255;
    i = i | (i << 8);
    i = i | (i << 16);
    val = (int) (p + (size & (0 - 4)));
    while ((int) p < val) {
        *(int *) p = i;
        p = p + 4;
    }
    val = ptr + size;
    while ((int) p < val) {
        *p = i;
        p = p + 1;
    }

    return ptr;""")]}


def apply(text, patches, what):
    for old, new in patches:
        k = text.count(old)
        assert k == 1, f"{what}: patch anchor found {k} times: {old[:60]!r}"
        text = text.replace(old, new)
    return text


def build(patches, out_path, src=None):
    import build_interactive_image as B
    src_path = Path(src) if src else B._find_src()
    src = src_path.read_text()
    stdlib = (B.C4_RELEASE / "src" / "stdlib" / "memory.c4").read_text()
    for p in patches:
        if p == "loop":
            src = patch_loops(src)
            continue
        src = apply(src, PATCHES.get(p, []), p)
        stdlib = apply(stdlib, STDLIB_PATCHES.get(p, []), p + "/stdlib")
    # compile_doom reads the stdlib itself: reproduce it with the patched text
    sys.setrecursionlimit(1_000_000)
    probe = B.DoomCompiler()
    probe.compile(src + "\n" + stdlib)
    gtop = max((s.value for s in probe.symbols.values()
                if getattr(s, "sclass", "") == "Glo"), default=0x20000)
    heap_base = max(((gtop + 0x10000) + 0xFFFF) & ~0xFFFF, 0x100000)
    stdlib2 = stdlib.replace("__heap_ptr = 0x20000;", f"__heap_ptr = {hex(heap_base)};")
    bytecode, data = B.DoomCompiler().compile(src + "\n" + stdlib2)
    code = B.decode(bytecode)
    argc_at = B.compute_argc(code)
    B.write_image(str(out_path), code, data, argc_at)
    sha = hashlib.sha256(Path(out_path).read_bytes()).hexdigest()
    return dict(patches=list(patches), image=str(out_path), sha256=sha, n_code=len(code),
                n_data=len(data), heap_base=hex(heap_base), source=str(src_path),
                source_sha256=hashlib.sha256(src_path.read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="fix,out,mem")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", default=None, help="port source (default: the committed one); the faithful "
                    "image: analysis/doom_fidelity/fidelity_patches.py applied to it")
    a = ap.parse_args()
    ps = [p for p in a.patches.split(",") if p]
    r = build(ps, a.out, a.src)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
