"""Source rewrites of the hottest E1M1 loops for a stack machine (opt-in; applied on top of the lean
patches out,mem,loop).  *[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

Each patch is plain C in the compiler's subset: no new instruction, no host help.  Each keeps
every value the loop computes (same pixels, same game state); what changes is only how many
stack-machine instructions compute it.

  span  R_DrawSpan: the pixel loop counts with an end pointer instead of a counter (one compare
        per pixel instead of a decrement + test), `spot` is inlined into the index (no store +
        reload), `*dest++ =` becomes `*dest = ...; dest = dest + 1`.
  col   R_DrawColumn: the same end-pointer loop (dest steps by 320).
  fin   I_FinishUpdate (lean `out` hex planes): each plane word is one expression whose nibble
        word is assigned and immediately reused, so the optimizer's AX tracking drops its reload;
        the high plane is addressed as hex + (hi - lo) (one pointer increment less).
  fdiv  FixedDiv2: the 48-step restoring division becomes q = A / B plus 16 quotient bits in
        1/2/4/8/16 rounds of 16/8/4/2/1 bits (signed DIV on non-negative operands below 2^31);
        B = 0, A or B = 2^31, and B >= 2^30 keep the original loop.  Equality with the original
        function: analysis/doom_steps_opt/fdiv_check.c (battery, see the doc).
  span2 / col2 / fin4   the same loops unrolled x2 / x2 / x4 (an odd first pixel handled before
        the loop; 64,000 bytes = 4,000 x 16 exactly).
"""
import re

LOOP_HEAD = """    count = count + 1;
while (count) { count = count - 1;"""


def _norm(t):
    return re.sub(r"\s+", "", t)


def _in_function(text, fn_regex, old, new):
    """replace the region of the function that equals `old` up to whitespace: it starts at old's
    first line and has old's length in non-blank characters (asserted equal, whitespace-blind)."""
    ms = list(re.finditer(fn_regex, text))
    assert len(ms) == 1, fn_regex
    a = ms[0].end()
    end_fn = text.find("\n}\n", a)
    first = old.split("\n")[0]
    b = text.index(first, a)
    assert b < end_fn, (fn_regex, "anchor not inside the function")
    want = _norm(old)
    k, e = 0, b
    while k < len(want):
        if not text[e].isspace():
            assert text[e] == want[k], (fn_regex, "body differs", text[b:e + 1][-80:])
            k += 1
        e += 1
    return text[:b] + new + text[e:]


SPAN_OLD = LOOP_HEAD + """

\t
\tspot = ((yfrac>>(16-6))&(63*64)) + ((xfrac>>16)&63);

\t
\t
\t*dest++ = ds_colormap[ds_source[spot] & 255];

\t
\txfrac = (xfrac) + (ds_xstep);
\tyfrac = (yfrac) + (ds_ystep);"""
SPAN_NEW = """    count = (int) dest + count + 1;
while ((int) dest < count) {
\t*dest = ds_colormap[ds_source[((yfrac>>(16-6))&(63*64)) + ((xfrac>>16)&63)] & 255];
\tdest = dest + 1;
\txfrac = (xfrac) + (ds_xstep);
\tyfrac = (yfrac) + (ds_ystep);"""

COL_OLD = LOOP_HEAD + """

\t
\t
\t*dest = dc_colormap[dc_source[(frac>>(16))&127] & 255];
\t
\tdest = dest + ((320));
\tfrac = (frac) + (fracstep);"""
COL_NEW = """    count = (int) dest + (count + 1) * 320;
while ((int) dest < count) {
\t*dest = dc_colormap[dc_source[(frac>>(16))&127] & 255];
\tdest = dest + ((320));
\tfrac = (frac) + (fracstep);"""

FIN_OLD = """    n = (int) __fb_hi;
    b = (int) (scr + 64000);
    while ((int) scr < b)
    {
\ti = *(int *) scr;
\ti = i & 252645135;
\t*(int *) hex = i + 808464432 + ((((i + 101058054) >> 4) & 16843009) * 39);
\ti = *(int *) scr;
\ti = (i >> 4) & 252645135;
\t*(int *) n = i + 808464432 + ((((i + 101058054) >> 4) & 16843009) * 39);
\tscr = scr + 4;
\thex = hex + 4;
\tn = n + 4;
    }"""
FIN_NEW = """    n = (int) __fb_hi - (int) __fb_lo;
    b = (int) (scr + 64000);
    while ((int) scr < b)
    {
\t*(int *) hex = (i = *(int *) scr & 252645135) + (((((i + 101058054) >> 4) & 16843009) * 39) + 808464432);
\t*(int *) (hex + n) = (i = (*(int *) scr >> 4) & 252645135) + (((((i + 101058054) >> 4) & 16843009) * 39) + 808464432);
\tscr = scr + 4;
\thex = hex + 4;
    }"""

FDIV_OLD = """    bb = b & 0xFFFFFFFF;
    q = 0; rem = 0; i = 47;
    while (i >= 0) {
        if (i >= 16) { bit = (a >> (i - 16)) & 1; } else { bit = 0; }
        rem = ((rem << 1) | bit) & 0xFFFFFFFF;
        q = (q << 1) & 0xFFFFFFFF;
        fr = (rem ^ 0x80000000) & 0xFFFFFFFF;
        fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;
        if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q | 1) & 0xFFFFFFFF; }
        i = i - 1;
    }"""
FDIV_NEW = """    if (a >= 0 && b > 0 && b < 1073741824) {
        q = a / b; rem = a - q * b;
        if (b < 32768) { i = 1; bit = 16; }
        else if (b < 8388608) { i = 2; bit = 8; }
        else if (b < 134217728) { i = 4; bit = 4; }
        else if (b < 536870912) { i = 8; bit = 2; }
        else { i = 16; bit = 1; }
        while (i) {
            rem = rem << bit; fr = rem / b;
            q = (q << bit) + fr; rem = rem - fr * b;
            i = i - 1;
        }
    } else {
    bb = b & 0xFFFFFFFF;
    q = 0; rem = 0; i = 47;
    while (i >= 0) {
        if (i >= 16) { bit = (a >> (i - 16)) & 1; } else { bit = 0; }
        rem = ((rem << 1) | bit) & 0xFFFFFFFF;
        q = (q << 1) & 0xFFFFFFFF;
        fr = (rem ^ 0x80000000) & 0xFFFFFFFF;
        fb = (bb  ^ 0x80000000) & 0xFFFFFFFF;
        if (fr >= fb) { rem = (rem - bb) & 0xFFFFFFFF; q = (q | 1) & 0xFFFFFFFF; }
        i = i - 1;
    }
    }"""

HOT = {
    "span": lambda t: _in_function(t, r"\nint R_DrawSpan \(\)\s*\n\{", SPAN_OLD, SPAN_NEW),
    "col": lambda t: _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", COL_OLD, COL_NEW),
    "fin": lambda t: _in_function(t, r"\nint  I_FinishUpdate \(\)\s*\n\{", FIN_OLD, FIN_NEW),
    "fdiv": lambda t: _in_function(t, r"\nFixedDiv2 \( int a, int b \)\s*\n\{", FDIV_OLD, FDIV_NEW),
}

# ---- unrolled variants (alternatives to span / col / fin; same values in the same order)
_SPX = "ds_colormap[ds_source[((yfrac>>(16-6))&(63*64)) + ((xfrac>>16)&63)] & 255]"
_SADV = "\txfrac = (xfrac) + (ds_xstep);\n\tyfrac = (yfrac) + (ds_ystep);\n"
SPAN2_NEW = ("""    __do_once0 = (count + 1) & 1;
    count = (int) dest + count + 1;
    if (__do_once0) {
\t*dest = """ + _SPX + """;
\tdest = dest + 1;
""" + _SADV + """    }
while ((int) dest < count) {
\t*dest = """ + _SPX + """;
""" + _SADV + """\t*(dest + 1) = """ + _SPX + """;
""" + _SADV + """\tdest = dest + 2;""")

_CPX = "dc_colormap[dc_source[(frac>>(16))&127] & 255]"
COL2_NEW = ("""    __do_once0 = (count + 1) & 1;
    count = (int) dest + (count + 1) * 320;
    if (__do_once0) {
\t*dest = """ + _CPX + """;
\tdest = dest + ((320));
\tfrac = (frac) + (fracstep);
    }
while ((int) dest < count) {
\t*dest = """ + _CPX + """;
\tfrac = (frac) + (fracstep);
\t*(dest + 320) = """ + _CPX + """;
\tfrac = (frac) + (fracstep);
\tdest = dest + 640;""")

_LO = "(((((i + 101058054) >> 4) & 16843009) * 39) + 808464432)"
FIN4_NEW = """    n = (int) __fb_hi - (int) __fb_lo;
    b = (int) (scr + 64000);
    while ((int) scr < b)
    {
"""
for _k in range(4):
    _o = "" if _k == 0 else " + %d" % (4 * _k)
    _rd = "*(int *) scr" if _k == 0 else "*(int *) (scr%s)" % _o
    FIN4_NEW += "\t*(int *) (hex%s) = (i = %s & 252645135) + %s;\n" % (_o, _rd, _LO)
    FIN4_NEW += "\t*(int *) (hex + n%s) = (i = (%s >> 4) & 252645135) + %s;\n" % (_o, _rd, _LO)
FIN4_NEW += """\tscr = scr + 16;
\thex = hex + 16;
    }"""

HOT.update({
    "span2": lambda t: _in_function(t, r"\nint R_DrawSpan \(\)\s*\n\{", SPAN_OLD, SPAN2_NEW),
    "col2": lambda t: _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", COL_OLD, COL2_NEW),
    "fin4": lambda t: _in_function(t, r"\nint  I_FinishUpdate \(\)\s*\n\{", FIN_OLD, FIN4_NEW),
})


def apply_hot(text, names):
    for n in names:
        text = HOT[n](text)
    return text

# ---- round 2 (docs/DOOM_STEPS_OPT.md §8): word-hex frame line (opt-in; needs the host's word-hex
# frame decoder, doom_e1m1.decode_frame_line(line, "word") / LLMVM_DOOM_WORDHEX=1 / REFVM_WORDHEX=1).
# The framebuffer is printed as 16,000 little-endian words with printf "%08x" -- the existing printf
# conversion of the tool I/O, no new instruction: FINX_K words per printf (the format string is
# FINX_K * 4 = 4,000 chars, under the I/O's default 4,096-byte C-string limit), then putchar(10).
# The line is still 128,000 lowercase hex chars + newline (the host's frame-detection rule is
# unchanged); only the pixel order inside each 8-char group differs (pixels 4j+3 .. 4j).  The two
# 64,008-byte hex-plane buffers stay allocated on the first call (same heap layout as lean).
FINX_K = 1000
_FIN_PRINTF = "\n    printf (\"%s%s\\n\", __fb_lo, __fb_hi);"
FINX_NEW = ("""    b = (int) (scr + 64000);
    while ((int) scr < b)
    {
\tprintf (\"""" + "%08x" * FINX_K + "\",\n" +
            ",\n".join("\t\t*(int *) scr" if k == 0 else "\t\t*(int *) (scr + %d)" % (4 * k)
                       for k in range(FINX_K)) +
            """);
\tscr = scr + """ + str(4 * FINX_K) + """;
    }
    putchar (10);""")
HOT["finx"] = lambda t: _in_function(t, r"\nint  I_FinishUpdate \(\)\s*\n\{", FIN_OLD + _FIN_PRINTF, FINX_NEW)

# ---- round 2: rotated colormap copy (needs finx: it reuses finx's unused 64,008-byte __fb_lo buffer,
# so the heap layout is unchanged).  The texel load LC sign-extends, so the original pixel is
# colormap[LC(src) & 255].  __cmr is a copy of the 34 colormap rows, each rotated by 128
# (__cmr[r*256 + j] = colormaps[r*256 + ((j + 128) & 255)]), and __cmr points 128 bytes in; then
# colormap[v & 255] == *(__cmr + (colormap - colormaps) + v) for every signed byte v when the
# colormap pointer is a whole row of the COLORMAP lump (checked per call; otherwise the original
# loop runs).  off = pointer - __cmb; the test (off & -16129) == 0 && off < 8704 is 0 <= off < 8704
# and off a multiple of 256.  __cmb = 2^30 from R_InitColormaps until the copy exists (every VM
# address is below 2^28, so the test fails), then __cmb = colormaps.  Filled once, on the first span/column after the first frame (colormaps are static).
# Saves the `PSH ; IMM 255 ; AND` (3 steps) per pixel of R_DrawSpan and R_DrawColumn.
CMR_INIT = """char *__cmr;
int __cmo;
int __cmr_init ()
{
int n;
    if (__cmr == 0) {
        n = 0;
        while (n < 8704) {
            __fb_lo[n] = colormaps[(n & (0 - 256)) + ((n + 128) & 255)];
            n = n + 1;
        }
        __cmr = __fb_lo + 128;
        __cmb = (int) colormaps;
    }
    return 0;
}

int R_DrawColumn () """
_SPX3 = "*(char *) (spot + ds_source[((yfrac>>(16-6))&(63*64)) + ((xfrac>>16)&63)])"
_CPX3 = "*(char *) (__cmo + dc_source[(frac>>(16))&127])"
_SPAN_PRO = """    __do_once0 = (count + 1) & 1;
    count = (int) dest + count + 1;
"""
_COL_PRO = """    __do_once0 = (count + 1) & 1;
    count = (int) dest + (count + 1) * 320;
"""
SPAN3_NEW = (_SPAN_PRO + """    spot = (int) ds_colormap - __cmb;
    if ((spot & (0 - 16129)) == 0 && spot < 8704) {
    spot = (int) __cmr + spot;
""" + SPAN2_NEW[len(_SPAN_PRO):].replace(_SPX, _SPX3) + """
}
    return;
    }
    if (__fb_lo) __cmr_init ();
""" + SPAN2_NEW[len(_SPAN_PRO):])
COL3_NEW = (_COL_PRO + """    __cmo = (int) dc_colormap - __cmb;
    if ((__cmo & (0 - 16129)) == 0 && __cmo < 8704) {
    __cmo = (int) __cmr + __cmo;
""" + COL2_NEW[len(_COL_PRO):].replace(_CPX, _CPX3) + """
}
    return;
    }
    if (__fb_lo) __cmr_init ();
""" + COL2_NEW[len(_COL_PRO):])
assert SPAN2_NEW.startswith(_SPAN_PRO) and COL2_NEW.startswith(_COL_PRO)


def _cmr(t):
    assert t.count("\nint R_DrawColumn () ") == 1
    t = t.replace("\nint R_InitColormaps ()", "\nint __cmb;\nint R_InitColormaps ()", 1)
    t = _in_function(t, r"\nint R_InitColormaps \(\)\s*\n\{", "    W_ReadLump (lump,colormaps);",
                     "    W_ReadLump (lump,colormaps);\n    __cmb = 1073741824;")
    t = t.replace("\nint R_DrawColumn () ", "\n" + CMR_INIT, 1)
    t = _in_function(t, r"\nint R_DrawSpan \(\)\s*\n\{", SPAN_OLD, SPAN3_NEW)
    return _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", COL_OLD, COL3_NEW)


HOT["cmr"] = _cmr      # use instead of span2,col2 (it contains them as the fallback)

# ---- round 2: FixedMul with one product less and no stores of partial sums.  With b == bh*2^16 + bl
# (mod 2^32, for any >>), ((ah*bh) << 16) + ah*bl == ah*b (mod 2^32), so
#   r = ah*b + bh*al + (((al*bl) >> 16) & 65535)
# is the original r in 32-bit wrap-around arithmetic.  Checks: fmul_check.c (exhaustive over
# structured classes + random battery) and fmul_z3.py (Z3 equivalence over all 2^64 pairs).
FMUL_OLD = """    ah = a >> 16; al = a & 65535;
    bh = b >> 16; bl = b & 65535;
    r = (ah * bh) << 16;
    r = r + ah * bl + bh * al;
    r = r + (((al * bl) >> 16) & 65535);
    return r;"""
FMUL_NEW = """    al = a & 65535;
    return (a >> 16) * b + (b >> 16) * al + (((al * (b & 65535)) >> 16) & 65535);"""
HOT["fmul"] = lambda t: _in_function(t, r"\nFixedMul \( int a, int b \)\s*\n\{", FMUL_OLD, FMUL_NEW)

# ---- round 2: cmr4 = cmr with the fast loops unrolled x4 and the per-pixel coordinate adds replaced by
# offsets: pixel k of a group uses xfrac + k*xstep (k*xstep precomputed into locals; 32-bit wrap-around
# addition, so xfrac + 2*xstep == (xfrac + xstep) + xstep exactly), and xfrac/yfrac/frac advance once
# per 4 pixels.  The first (n & 3) pixels run one at a time.  Same texels, same order of stores.
def _spx(x, y):
    return "*(char *) (spot + ds_source[(((%s)>>(16-6))&(63*64)) + (((%s)>>16)&63)])" % (y, x)


def _cpx(f):
    return "*(char *) (__cmo + dc_source[((%s)>>(16))&127])" % f


SPAN4_FAST = """    spot = (int) __cmr + spot;
    __do_once0 = (int) dest + ((count - (int) dest) & 3);
    while ((int) dest < __do_once0) {
\t*dest = """ + _spx("xfrac", "yfrac") + """;
\tdest = dest + 1;
""" + _SADV + """    }
    sx1 = ds_xstep; sy1 = ds_ystep; sx2 = sx1 + sx1; sy2 = sy1 + sy1;
    sx3 = sx2 + sx1; sy3 = sy2 + sy1; sx4 = sx2 + sx2; sy4 = sy2 + sy2;
    while ((int) dest < count) {
\t*dest = """ + _spx("xfrac", "yfrac") + """;
\t*(dest + 1) = """ + _spx("xfrac + sx1", "yfrac + sy1") + """;
\t*(dest + 2) = """ + _spx("xfrac + sx2", "yfrac + sy2") + """;
\t*(dest + 3) = """ + _spx("xfrac + sx3", "yfrac + sy3") + """;
\txfrac = xfrac + sx4;
\tyfrac = yfrac + sy4;
\tdest = dest + 4;
    }
    return;
    }
"""
COL4_FAST = """    __cmo = (int) __cmr + __cmo;
    __do_once0 = (int) dest + ((dc_yh - dc_yl + 1) & 3) * 320;
    while ((int) dest < __do_once0) {
\t*dest = """ + _cpx("frac") + """;
\tdest = dest + 320;
\tfrac = frac + fracstep;
    }
    cf2 = fracstep + fracstep; cf3 = cf2 + fracstep; cf4 = cf2 + cf2;
    while ((int) dest < count) {
\t*dest = """ + _cpx("frac") + """;
\t*(dest + 320) = """ + _cpx("frac + fracstep") + """;
\t*(dest + 640) = """ + _cpx("frac + cf2") + """;
\t*(dest + 960) = """ + _cpx("frac + cf3") + """;
\tfrac = frac + cf4;
\tdest = dest + 1280;
    }
    return;
    }
"""
SPAN4_NEW = (_SPAN_PRO + """    spot = (int) ds_colormap - __cmb;
    if ((spot & (0 - 16129)) == 0 && spot < 8704) {
""" + SPAN4_FAST + """    if (__fb_lo) __cmr_init ();
""" + SPAN2_NEW[len(_SPAN_PRO):])
COL4_NEW = (_COL_PRO + """    __cmo = (int) dc_colormap - __cmb;
    if ((__cmo & (0 - 16129)) == 0 && __cmo < 8704) {
""" + COL4_FAST + """    if (__fb_lo) __cmr_init ();
""" + COL2_NEW[len(_COL_PRO):])


def _cmr4(t):
    assert t.count("\nint R_DrawColumn () ") == 1
    t = t.replace("\nint R_InitColormaps ()", "\nint __cmb;\nint R_InitColormaps ()", 1)
    t = _in_function(t, r"\nint R_InitColormaps \(\)\s*\n\{", "    W_ReadLump (lump,colormaps);",
                     "    W_ReadLump (lump,colormaps);\n    __cmb = 1073741824;")
    t = t.replace("\nint R_DrawColumn () ", "\n" + CMR_INIT, 1)
    t = _in_function(t, r"\nint R_DrawSpan \(\)\s*\n\{", "int spot;",
                     "int spot;\nint sx1;\nint sy1;\nint sx2;\nint sy2;\nint sx3;\nint sy3;\nint sx4;\nint sy4;")
    t = _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", "int fracstep;",
                     "int fracstep;\nint cf2;\nint cf3;\nint cf4;")
    t = _in_function(t, r"\nint R_DrawSpan \(\)\s*\n\{", SPAN_OLD, SPAN4_NEW)
    return _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", COL_OLD, COL4_NEW)


HOT["cmr4"] = _cmr4    # use instead of span2,col2 / cmr

# ---- round 2: visplanes (R_FindPlane / R_CheckPlane / R_DrawPlanes).
#   * the 320-int "top = 0xff" fills of a new visplane: pointer loop unrolled x8 (320 = 40 x 8);
#   * the search loops written as plain conditions instead of the port's __brk flag loops
#     (same visits, same exit value of check / x; the flags are not read after the loops);
#   * R_DrawPlanes calls R_MakeSpans(x, t1, b1, t2, b2) only when t1 != t2 or b1 != b2: with t1 == t2
#     and b1 == b2 all four of its while conditions are false on entry, so the call does nothing.
_FILL_OLD = "    __vp_i = 0; while (__vp_i < (320)) { ((%s + 6))[__vp_i] = 0xff; __vp_i = __vp_i + 1; }"
_FILL_NEW = ("    __vq = %s + 6; __ve = __vq + 320;\n    while (__vq < __ve) { " +
             " ".join("__vq[%d] = 0xff;" % k for k in range(8)) + " __vq = __vq + 8; }")
FIND_OLD = """    check=visplanes;
    __brk0 = 0;
while ((check<lastvisplane) && __brk0 == 0) {
__cont0 = 0;
if (__brk0 == 0 && __cont0 == 0) { if (height == check[0]
	    && picnum == check[1]
	    && lightlevel == check[2])
	{if (__brk0 == 0 && __cont0 == 0) { __brk0 = 1; }
	} }
if (__brk0 == 0) { check = check + 649; }
}"""
FIND_NEW = """    check=visplanes;
    while (check < lastvisplane && (height != check[0] || picnum != check[1] || lightlevel != check[2]))
        check = check + 649;"""
CHECK_OLD = """    x=intrl;
    __brk1 = 0;
while ((x<= intrh) && __brk1 == 0) {
__cont1 = 0;
if (__brk1 == 0 && __cont1 == 0) { if (((pl + 6))[x] != 0xff)
	    __brk1 = 1; }
if (__brk1 == 0) { x++; }
}"""
CHECK_NEW = """    x=intrl;
    while (x <= intrh && ((pl + 6))[x] == 0xff) x++;"""
MSPAN_OLD = """if (__brk2 == 0 && __cont2 == 0) { while (x<= stop) {
	    R_MakeSpans(x,((pl + 6))[x-1],
			((pl + 328))[x-1],
			((pl + 6))[x],
			((pl + 328))[x]);
    x++;
    } }"""
MSPAN_NEW = """if (__brk2 == 0 && __cont2 == 0) { __mq = pl + 5 + x; while (x<= stop) {
\t    if (__mq[0] != __mq[1] || __mq[322] != __mq[323])
\t    R_MakeSpans(x, __mq[0], __mq[322], __mq[1], __mq[323]);
    x++; __mq = __mq + 1;
    } }"""


def _planes(t):
    fp = r"\nR_FindPlane\n\( int\theight,"
    cp = r"\nR_CheckPlane\n\( int \*\tpl,"
    dp = r"\nint R_DrawPlanes \(\)\s*\n\{"
    t = _in_function(t, fp, "int __vp_i;", "int __vp_i;\nint *__vq;\nint *__ve;")
    t = _in_function(t, fp, FIND_OLD, FIND_NEW)
    t = _in_function(t, fp, _FILL_OLD % "check", _FILL_NEW % "check")
    t = _in_function(t, cp, "int __vp_i;", "int __vp_i;\nint *__vq;\nint *__ve;")
    t = _in_function(t, cp, CHECK_OLD, CHECK_NEW)
    t = _in_function(t, cp, _FILL_OLD % "pl", _FILL_NEW % "pl")
    t = _in_function(t, dp, "int angle;", "int angle;\nint *__mq;")
    return _in_function(t, dp, MSPAN_OLD, MSPAN_NEW)


HOT["planes"] = _planes

# ---- round 2: R_RenderSegLoop keeps ceilingclip[rw_x] / floorclip[rw_x] in two locals for the
# column (each array read was ~10 steps: global base, global index, scale, add, load).  Both are
# read unconditionally at the top of every column in the original, so loading them there adds no
# read; every store `Xclip[rw_x] = E` becomes `Xclip[rw_x] = (local = E)`, so the local equals the
# array element at every read.  rw_x changes only at the end of the iteration, and nothing called in
# the loop (FixedMul, __udiv32, R_GetColumn, call_draw0 -> the column drawers) writes the clip arrays.
def _segclip(t):
    fn = r"\nint R_RenderSegLoop \(\)\s*\n\{"
    import re as _re
    m = _re.search(fn, t)
    a = m.end()
    e = t.index("\n}\n", a)
    body = t[a:e]
    head = "    while (rw_x < rw_stopx) {\n"
    assert body.count(head) == 1
    n_st = len(_re.findall(r"(ceiling|floor)clip\[rw_x\] = ", body))
    body = _re.sub(r"ceilingclip\[rw_x\] = ([^;]*);", r"ceilingclip[rw_x] = (__scc = \1);", body)
    body = _re.sub(r"floorclip\[rw_x\] = ([^;]*);", r"floorclip[rw_x] = (__sfc = \1);", body)
    # every remaining occurrence that is not the target of a store is a read
    body = _re.sub(r"ceilingclip\[rw_x\](?! = )", "__scc", body)
    body = _re.sub(r"floorclip\[rw_x\](?! = )", "__sfc", body)
    assert len(_re.findall(r"(ceiling|floor)clip\[rw_x\] = \(__s[cf]c = ", body)) == n_st == 8, n_st
    body = body.replace(head, head + "\t__scc = ceilingclip[rw_x]; __sfc = floorclip[rw_x];\n", 1)
    body = body.replace("\nint bottom;", "\nint bottom;\nint __scc;\nint __sfc;", 1)
    return t[:a] + body + t[e:]


HOT["segclip"] = _segclip
