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
        if "=" in n:                       # parameterised patch, e.g. finc=<address>
            k, v = n.split("=", 1)
            text = HOT[k](text, v)
            continue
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
""" + _COL_PRO + """    if (__fb_lo) __cmr_init ();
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

# =====================================================================================================
# ---- round 3 (docs/DOOM_STEPS_OPT.md §9).  All on top of cmr4 (+ finx for the buffers it reuses).
# Same rule as before: plain C in the compiler's subset, same values in the same order of side effects
# that anything later reads; only the instruction count changes.
#
# Colormap-check cache (used by span8 / col5): the per-call test of cmr/cmr4 (is the colormap a whole
# row of the COLORMAP lump, and does the rotated copy exist) is a pure function of the colormap pointer
# once __cmb / __cmr are set, and they never change after __cmr_init.  The last pointer that PASSED
# the test and its translated base are kept in (__cmls, __cmvs) for spans and (__cmlc, __cmvc) for
# columns; both start at -1 (R_InitColormaps), which is no VM address (all are below 2^28), so a miss
# runs the original test.  A pointer is entered only after the test passed, so a hit gives exactly the
# value the test would have produced.
def _cmcache_init(t):
    t = t.replace("\nint __cmb;\nint R_InitColormaps ()",
                  "\nint __cmb;\nint __cmls;\nint __cmvs;\nint __cmlc;\nint __cmvc;\nint R_InitColormaps ()", 1)
    return _in_function(t, r"\nint R_InitColormaps \(\)\s*\n\{", "    __cmb = 1073741824;",
                        "    __cmb = 1073741824; __cmls = -1; __cmlc = -1;")


# span8: R_DrawSpan fast path unrolled x8; the n mod 8 leading pixels are done by three straight-line
# blocks (1, 2, 4 pixels) selected by the bits of n mod 8 instead of a one-pixel loop.  Pixel k of a
# block / group uses xfrac + k*xstep (k*xstep precomputed; 32-bit wrap-around addition, so this is
# k successive additions); xfrac / yfrac / dest advance once per block / group.  Every pixel gets the
# same texel as in cmr4 (and hence as in the original loop); the stores go to distinct bytes and
# nothing in the loop reads the destination, so their order within a block does not matter.
def _spk(k):
    if k == 0:
        return _spx("xfrac", "yfrac")
    return _spx("xfrac + sx%d" % k, "yfrac + sy%d" % k)


def _sblock(n):
    s = "".join("\t*%s = %s;\n" % ("dest" if k == 0 else "(dest + %d)" % k, _spk(k)) for k in range(n))
    return s + "\txfrac = xfrac + sx%d;\n\tyfrac = yfrac + sy%d;\n\tdest = dest + %d;\n" % (n, n, n)


SPAN8_FAST = ("""    __do_once0 = (count - (int) dest) & 7;
    sx1 = ds_xstep; sy1 = ds_ystep;
    if (__do_once0 & 1) {
""" + _sblock(1) + """    }
    sx2 = sx1 + sx1; sy2 = sy1 + sy1;
    if (__do_once0 & 2) {
""" + _sblock(2) + """    }
    sx3 = sx2 + sx1; sy3 = sy2 + sy1; sx4 = sx2 + sx2; sy4 = sy2 + sy2;
    if (__do_once0 & 4) {
""" + _sblock(4) + """    }
    if ((int) dest < count) {
    sx5 = sx4 + sx1; sy5 = sy4 + sy1; sx6 = sx4 + sx2; sy6 = sy4 + sy2;
    sx7 = sx4 + sx3; sy7 = sy4 + sy3; sx8 = sx4 + sx4; sy8 = sy4 + sy4;
    while ((int) dest < count) {
""" + _sblock(8) + """    }
    }
    return;
    }
""")
SPAN8_NEW = (_SPAN_PRO + """    if ((int) ds_colormap == __cmls) spot = __cmvs;
    else {
    spot = (int) ds_colormap - __cmb;
    if ((spot & (0 - 16129)) == 0 && spot < 8704) { spot = (int) __cmr + spot; __cmls = (int) ds_colormap; __cmvs = spot; }
    else spot = 0;
    }
    if (spot) {
""" + SPAN8_FAST + """    if (__fb_lo) __cmr_init ();
""" + SPAN2_NEW[len(_SPAN_PRO):])


def _span8(t):
    fn = r"\nint R_DrawSpan \(\)\s*\n\{"
    t = _in_function(t, fn, "int sy4;", "int sy4;\nint sx5;\nint sy5;\nint sx6;\nint sy6;\nint sx7;\nint sy7;\nint sx8;\nint sy8;")
    return _in_function(t, fn, SPAN4_NEW, SPAN8_NEW)


# col5: R_DrawColumn fast path: cached colormap check; the n mod 4 leading pixels by two straight-line
# blocks (1, 2 pixels) instead of a one-pixel loop; cf2..cf4 only when a group of 4 follows.
def _cblock(n):
    s = "".join("\t*%s = %s;\n" % ("dest" if k == 0 else "(dest + %d)" % (320 * k),
                                   _cpx("frac" if k == 0 else "frac + %s" % ("fracstep" if k == 1 else "cf%d" % k)))
                for k in range(n))
    return s + "\tfrac = frac + %s;\n\tdest = dest + %d;\n" % ("fracstep" if n == 1 else "cf%d" % n, 320 * n)


COL5_NEW = ("""    if ((int) dc_colormap == __cmlc) __cmo = __cmvc;
    else {
    __cmo = (int) dc_colormap - __cmb;
    if ((__cmo & (0 - 16129)) == 0 && __cmo < 8704) { __cmo = (int) __cmr + __cmo; __cmlc = (int) dc_colormap; __cmvc = __cmo; }
    else __cmo = 0;
    }
    if (__cmo) {
    __do_once0 = count + 1;
    count = (int) dest + __do_once0 * 320;
    if (__do_once0 & 1) {
""" + _cblock(1) + """    }
    cf2 = fracstep + fracstep;
    if (__do_once0 & 2) {
""" + _cblock(2) + """    }
    if ((int) dest < count) {
    cf3 = cf2 + fracstep; cf4 = cf2 + cf2;
    while ((int) dest < count) {
""" + _cblock(4) + """    }
    }
    return;
    }
""" + _COL_PRO + """    if (__fb_lo) __cmr_init ();
""" + COL2_NEW[len(_COL_PRO):])


def _col5(t):
    return _in_function(t, r"\nint R_DrawColumn \(\)\s*\n\{", COL4_NEW, COL5_NEW)


def _r3cm(t):
    return _cmcache_init(t)


HOT["span8"] = lambda t: _span8(t)
HOT["col5"] = lambda t: _col5(t)
HOT["cmcache"] = _r3cm      # needed by span8 / col5 (the cache's globals + their reset)

# seg3: R_RenderSegLoop (on top of segclip), same per-column computation with
#   * one byte offset o = 8 * rw_x (the int stride) instead of rw_x * 8 at every array access;
#     rw_x / rw_scale / topfrac / bottomfrac live in locals for the loop and are written back after it
#     (nothing called in the loop -- R_GetColumn and what it calls, R_DrawColumn / call_draw0, __udiv32 --
#     reads them; the loop's final values are stored, so the memory state after the loop is the same);
#   * FixedMul(finetangent[angle], rw_distance) inlined as the fmul expression, with rw_distance's halves
#     (loop-invariant) computed once;
#   * __udiv32(0xffffffff, rw_scale) inlined for rw_scale >= 0 as __udiv32's own a < 0 branch with
#     a = -1 substituted ((a >> 1) & 0x7fffffff == 0x7fffffff); rw_scale < 0 still calls __udiv32;
#   * call_draw0(colfunc) becomes R_DrawColumn() when colfunc == 120 (call_draw0's own first case).
SEG3_FN = """int R_RenderSegLoop ()
{
int angle;
int index;
int yl;
int yh;
int mid;
int texturecolumn;
int top;
int bottom;
int __scc;
int __sfc;
int o;
int oe;
int scale;
int tf;
int bf;
int bh;
int bl;
int al;
int q;
int cc;
int fc;
int xv;
int cpt;
int cpb;
int fpt;
int fpb;
int mtc;

    o = rw_x * 8; oe = rw_stopx * 8;
    scale = rw_scale; tf = topfrac; bf = bottomfrac;
    bh = rw_distance >> 16; bl = rw_distance & 65535;
    cc = (int) ceilingclip; fc = (int) floorclip; xv = (int) xtoviewangle;
    cpt = (int) (ceilingplane + 6); cpb = (int) (ceilingplane + 328);
    fpt = (int) (floorplane + 6); fpb = (int) (floorplane + 328);
    mtc = (int) maskedtexturecol;
    while (o < oe) {
\t__scc = *(int *) (cc + o); __sfc = *(int *) (fc + o);
\tyl = (tf+((1<<(12)))-1)>>(12);
\tif (yl < __scc+1)
\t    yl = __scc+1;
\tif (markceiling)
\t{
\t    top = __scc+1;
\t    bottom = yl-1;
\t    if (bottom >= __sfc)
\t\tbottom = __sfc-1;
\t    if (top <= bottom)
\t    {
\t\t*(int *) (cpt + o) = top;
\t\t*(int *) (cpb + o) = bottom;
\t    }
\t}
\tyh = bf>>(12);
\tif (yh >= __sfc)
\t    yh = __sfc-1;
\tif (markfloor)
\t{
\t    top = yh+1;
\t    bottom = __sfc-1;
\t    if (top <= __scc)
\t\ttop = __scc+1;
\t    if (top <= bottom)
\t    {
\t\t*(int *) (fpt + o) = top;
\t\t*(int *) (fpb + o) = bottom;
\t    }
\t}
\tif (segtextured)
\t{
\t    angle = ((((rw_centerangle + *(int *) (xv + o))) >> (19)) & (8191));
\t    al = finetangent[angle];
\t    texturecolumn = rw_offset - ((al >> 16) * rw_distance + bh * (al & 65535) + ((((al & 65535) * bl) >> 16) & 65535));
\t    texturecolumn = (texturecolumn) >> ((16));
\t    index = scale>>(12);
\t    if (index >=  (48) )
\t\tindex = (48)-1;
\t    dc_colormap = walllights[index];
\t    dc_x = o >> 3;
\t    if (scale < 0) dc_iscale = __udiv32(0xffffffff, scale);
\t    else {
\t\tq = (2147483647 / scale) << 1;
\t\tif (((-1 - q * scale) ^ 0x80000000) >= (scale ^ 0x80000000)) q = q + 1;
\t\tdc_iscale = q;
\t    }
\t}
\tif (midtexture)
\t{
\t    dc_yl = yl;
\t    dc_yh = yh;
\t    dc_texturemid = rw_midtexturemid;
\t    dc_source = R_GetColumn(midtexture,texturecolumn);
\t    if (colfunc == 120) R_DrawColumn(); else call_draw0(colfunc);
\t    *(int *) (cc + o) = (__scc = viewheight);
\t    *(int *) (fc + o) = (__sfc = -1);
\t}
\telse
\t{
\t    if (toptexture)
\t    {
\t\tmid = pixhigh>>(12);
\t\tpixhigh = (pixhigh) + (pixhighstep);
\t\tif (mid >= __sfc)
\t\t    mid = __sfc-1;
\t\tif (mid >= yl)
\t\t{
\t\t    dc_yl = yl;
\t\t    dc_yh = mid;
\t\t    dc_texturemid = rw_toptexturemid;
\t\t    dc_source = R_GetColumn(toptexture,texturecolumn);
\t\t    if (colfunc == 120) R_DrawColumn(); else call_draw0(colfunc);
\t\t    *(int *) (cc + o) = (__scc = mid);
\t\t}
\t\telse
\t\t    *(int *) (cc + o) = (__scc = yl-1);
\t    }
\t    else
\t    {
\t\tif (markceiling)
\t\t    *(int *) (cc + o) = (__scc = yl-1);
\t    }
\t    if (bottomtexture)
\t    {
\t\tmid = (pixlow+((1<<(12)))-1)>>(12);
\t\tpixlow = (pixlow) + (pixlowstep);
\t\tif (mid <= __scc)
\t\t    mid = __scc+1;
\t\tif (mid <= yh)
\t\t{
\t\t    dc_yl = mid;
\t\t    dc_yh = yh;
\t\t    dc_texturemid = rw_bottomtexturemid;
\t\t    dc_source = R_GetColumn(bottomtexture,texturecolumn);
\t\t    if (colfunc == 120) R_DrawColumn(); else call_draw0(colfunc);
\t\t    *(int *) (fc + o) = (__sfc = mid);
\t\t}
\t\telse
\t\t    *(int *) (fc + o) = (__sfc = yh+1);
\t    }
\t    else
\t    {
\t\tif (markfloor)
\t\t    *(int *) (fc + o) = (__sfc = yh+1);
\t    }
\t    if (maskedtexture)
\t    {
\t\t*(int *) (mtc + o) = texturecolumn;
\t    }
\t}
\tscale = (scale) + (rw_scalestep);
\ttf = (tf) + (topstep);
\tbf = (bf) + (bottomstep);
\to = o + 8;
    }
    rw_x = o >> 3; rw_scale = scale; topfrac = tf; bottomfrac = bf;
}
"""


def _seg3(t):
    fn = r"\nint R_RenderSegLoop \(\)\s*\n\{"
    m = list(re.finditer(fn, t))
    assert len(m) == 1
    a = m[0].start() + 1
    e = t.index("\n}\n", a) + 3
    body = t[a:e]
    # the segclip text this replaces (anchors; the whole function is rewritten)
    for anchor in ["__scc = ceilingclip[rw_x]; __sfc = floorclip[rw_x];",
                   "texturecolumn = rw_offset-FixedMul(finetangent[angle],rw_distance);",
                   "dc_iscale = __udiv32(0xffffffff, rw_scale);", "maskedtexturecol[rw_x] = texturecolumn;",
                   "rw_scale = (rw_scale) + (rw_scalestep);", "    rw_x++;"]:
        assert anchor in body, anchor
    assert body.count("R_GetColumn(") == 3 and body.count("call_draw0(colfunc)") == 3
    return t[:a] + SEG3_FN + t[e:]


HOT["seg3"] = _seg3

# frot (needs span8; needs finx's buffers): column-rotated copies of the flats, so that the span
# drawer's x term ((x >> 16) & 63) becomes one arithmetic shift.  With X = x << 10 (mod 2^32), bits
# 26..31 of X + k*(xstep << 10) are bits 16..21 of x + k*xstep (left shift is multiplication by 2^10
# mod 2^32), so s = (X + k*SX) >> 26 is the signed 6-bit value with s & 63 == u.  The copy C of a flat F
# has every 64-byte row rotated by 32: C[r*64 + j] = F[r*64 + ((j + 32) & 63)], and the drawer reads
# (C + 32)[v*64 + s] = C[v*64 + s + 32] = F[v*64 + ((s + 64) & 63)] = F[v*64 + u].  The y term is
# unchanged.
#   * Copies are keyed by flat lump number (lump contents never change; the cached lump itself is
#     purgeable after R_DrawPlanes, so its address is not a key).  R_DrawPlanes records the lump it
#     is about to cache (__flump; the same expression, evaluated once, then passed to W_CacheLumpNum)
#     and __flsel() selects (and on first use fills) the copy.
#   * Storage: finx's unused hex-plane buffers (allocated anyway; heap layout unchanged): a lump->copy
#     map at __fb_lo + 8704 (after cmr's 8,704 bytes), copies at __fb_lo + 16384 + 4096k (11) and
#     __fb_hi + 4096k (15).  The map is zeroed on first use.  Copies are made with aligned word moves
#     only; a flat whose lump or slot is not 4-aligned, a flat index out of range, or a 27th flat
#     simply keeps the existing path.
#   * R_DrawSpan takes the rotated path only when __fsrc is set and ds_source is the pointer the copy
#     was selected for (__fsfor); otherwise span8's path runs.
FLSEL = """int __flump;
int __fsrc;
int __fsfor;
int __flmap;
int __flk;
int __flsel ()
{
int i;
int p;
int q;
int r;
int e;
    __fsrc = 0;
    if (__fb_lo == 0) return 0;
    if (__flmap == 0) {
        if (numflats * 8 > 7168) { __flmap = -1; return 0; }
        __flmap = (int) __fb_lo + 8704;
        i = 0;
        while (i < numflats) { *(int *) (__flmap + i * 8) = 0; i = i + 1; }
        __flk = 0;
    }
    if (__flmap < 0) return 0;
    i = __flump - firstflat;
    if (i < 0 || i >= numflats) return 0;
    p = *(int *) (__flmap + i * 8);
    if (p == 0) {
        if ((int) ds_source & 3) return 0;
        if (__flk < 11) p = (int) __fb_lo + 16384 + __flk * 4096;
        else if (__flk < 26) p = (int) __fb_hi + (__flk - 11) * 4096;
        else return 0;
        if (p & 3) return 0;
        __flk = __flk + 1;
        q = p; r = (int) ds_source; e = r + 4096;
        while (r < e) {
""" + "".join("            *(int *) (q + %d) = *(int *) (r + %d);\n" % (4 * w, 32 + 4 * w) for w in range(8)) + \
    "".join("            *(int *) (q + %d) = *(int *) (r + %d);\n" % (32 + 4 * w, 4 * w) for w in range(8)) + """            q = q + 64; r = r + 64;
        }
        *(int *) (__flmap + i * 8) = p;
    }
    __fsrc = p + 32; __fsfor = (int) ds_source;
    return 0;
}

int R_DrawPlanes () """


def _rpx(k):
    x = "xfrac" if k == 0 else "xfrac + sx%d" % k
    y = "yfrac" if k == 0 else "yfrac + sy%d" % k
    return "*(char *) (spot + __fsl[(((%s)>>(16-6))&(63*64)) + ((%s) >> 26)])" % (y, x)


def _rblock(n):
    s = "".join("\t*%s = %s;\n" % ("dest" if k == 0 else "(dest + %d)" % k, _rpx(k)) for k in range(n))
    return s + "\txfrac = xfrac + sx%d;\n\tyfrac = yfrac + sy%d;\n\tdest = dest + %d;\n" % (n, n, n)


ROT8_FAST = ("""    if (__fsrc) if ((int) ds_source == __fsfor) {
    __fsl = (char *) __fsrc;
    xfrac = xfrac << 10;
    __do_once0 = (count - (int) dest) & 7;
    sx1 = ds_xstep << 10; sy1 = ds_ystep;
    if (__do_once0 & 1) {
""" + _rblock(1) + """    }
    sx2 = sx1 + sx1; sy2 = sy1 + sy1;
    if (__do_once0 & 2) {
""" + _rblock(2) + """    }
    sx3 = sx2 + sx1; sy3 = sy2 + sy1; sx4 = sx2 + sx2; sy4 = sy2 + sy2;
    if (__do_once0 & 4) {
""" + _rblock(4) + """    }
    if ((int) dest < count) {
    sx5 = sx4 + sx1; sy5 = sy4 + sy1; sx6 = sx4 + sx2; sy6 = sy4 + sy2;
    sx7 = sx4 + sx3; sy7 = sy4 + sy3; sx8 = sx4 + sx4; sy8 = sy4 + sy4;
    while ((int) dest < count) {
""" + _rblock(8) + """    }
    }
    return;
    }
""")


def _frot(t):
    fn = r"\nint R_DrawSpan \(\)\s*\n\{"
    t = _in_function(t, fn, "int sy8;", "int sy8;\nchar *__fsl;")
    old = "    if (spot) {\n" + SPAN8_FAST
    t = _in_function(t, fn, old, "    if (spot) {\n" + ROT8_FAST + SPAN8_FAST)
    assert t.count("\nchar *__cmr;\n") == 1
    t = t.replace("\nchar *__cmr;\n", "\n" + FLSEL[:FLSEL.rindex("int R_DrawPlanes")] + "char *__cmr;\n", 1)
    return _in_function(t, r"\nint R_DrawPlanes \(\)\s*\n\{",
                        "ds_source = W_CacheLumpNum(firstflat +\n flattranslation[pl[1]],\n (1));",
                        "__flump = firstflat + flattranslation[pl[1]]; ds_source = W_CacheLumpNum(__flump, (1)); __flsel();")


HOT["frot"] = _frot

# planes2 (on top of planes):
#   * the 0xff fills store the 8 ints of a group through one chained assignment
#     (q[0] = q[1] = ... = q[7] = 0xff): the 8 addresses are pushed, then one IMM and 8 SI (each SI
#     leaves the stored value in AX).  Same 8 stores, in the reverse order within the group (distinct
#     words, nothing reads them in between);
#   * R_DrawPlanes' column loop walks the pointer only (x is recomputed from it for the rare call:
#     __mq == pl + 5 + x), and tests the bottom pair only when the top pair is equal -- the same
#     condition (t1 != t2 || b1 != b2) and the same call with the same arguments.
_FILL2_OLD = " ".join("__vq[%d] = 0xff;" % k for k in range(8))
_FILL2_NEW = " = ".join("__vq[%d]" % k for k in range(8)) + " = 0xff;"
MSPAN2_NEW = """if (__brk2 == 0 && __cont2 == 0) { __mq = pl + 5 + x; __me = pl + 5 + stop; while (__mq <= __me) {
\t    if (__mq[0] != __mq[1]) R_MakeSpans((((int) __mq - (int) pl) >> 3) - 5, __mq[0], __mq[322], __mq[1], __mq[323]);
\t    else if (__mq[322] != __mq[323]) R_MakeSpans((((int) __mq - (int) pl) >> 3) - 5, __mq[0], __mq[322], __mq[1], __mq[323]);
\t    __mq = __mq + 1;
    } }"""


def _planes2(t):
    fp = r"\nR_FindPlane\n\( int\theight,"
    cp = r"\nR_CheckPlane\n\( int \*\tpl,"
    dp = r"\nint R_DrawPlanes \(\)\s*\n\{"
    t = _in_function(t, fp, _FILL2_OLD, _FILL2_NEW)
    t = _in_function(t, cp, _FILL2_OLD, _FILL2_NEW)
    t = _in_function(t, dp, "int *__mq;", "int *__mq;\nint *__me;")
    return _in_function(t, dp, MSPAN_NEW, MSPAN2_NEW)


HOT["planes2"] = _planes2

# finc=<A> (on top of finx): when screens[0] == A, the 16 frame-line printfs take their 16,000 word
# arguments from constant addresses (*(int *) A, *(int *) (A + 4), ...: IMM ; LI ; PSH = 3 steps per word
# instead of 7 through the walking pointer).  A is the framebuffer address of this image (build.py
# --hot ...,finc=auto reads it after frame 0 of a first build of the same source without finc: the heap
# base is fixed at 0x100000 and the allocations before V_Init are the same, so A is the same).  Any
# other screens[0] runs finx's loop unchanged.  The format string is the same literal, stored once in
# a global (__ffmt) so the data segment does not grow by 15 copies; the host's printf reads the format
# through the pointer argument as before.  Same requests, same arguments, same frame line.
def _finc(t, a):
    a = int(a, 0)
    assert 0 < a < (1 << 28)
    fn = r"\nint  I_FinishUpdate \(\)\s*\n\{"
    calls = "".join("\tprintf (__ffmt,\n" + ",\n".join("\t\t*(int *) %d" % (a + 4 * (FINX_K * j + k))
                                                     for k in range(FINX_K)) + ");\n"
                    for j in range(64000 // (4 * FINX_K)))
    new = ("""    if (__ffmt == 0) __ffmt = \"""" + "%08x" * FINX_K + """\";
    if ((int) scr == """ + str(a) + """) {
""" + calls + """\tputchar (10);
    } else {
""" + FINX_NEW + """
    }""")
    t = _in_function(t, fn, FINX_NEW, new)
    assert t.count("\nint  I_FinishUpdate ()") == 1
    return t.replace("\nint  I_FinishUpdate ()", "\nchar *__ffmt;\nint  I_FinishUpdate ()", 1)


HOT["finc"] = _finc

# mcpy4: c4_memcpy's word loop unrolled x4 (word k of a group: *(int *) (d + 4k) = *(int *) (src + 4k),
# in the same order, so even the overlapping forward case dst < src reads and writes the same words in
# the same sequence), then the remaining words one at a time, then the bytes as before.
MCPY_OLD = """        e4 = dst + (n & (0 - 4));
        while (d < e4) { *(int *) d = *(int *) src; d = d + 4; src = src + 4; }"""
MCPY_NEW = """        e4 = dst + (n & (0 - 16));
        while (d < e4) { *(int *) d = *(int *) src; *(int *) (d + 4) = *(int *) (src + 4);
            *(int *) (d + 8) = *(int *) (src + 8); *(int *) (d + 12) = *(int *) (src + 12); d = d + 16; src = src + 16; }
        e4 = dst + (n & (0 - 4));
        while (d < e4) { *(int *) d = *(int *) src; d = d + 4; src = src + 4; }"""
HOT["mcpy4"] = lambda t: _in_function(t, r"\nint c4_memcpy\(char \*dst, char \*src, int n\)\s*\n\{", MCPY_OLD, MCPY_NEW)

# gcol: R_GetColumn with W_CacheLumpNum(lump, PU_CACHE) -> Z_ChangeTag -> Z_ChangeTag2 inlined for the
# case that occurs every time after a lump's first use: lump < numlumps, lumpcache[lump] != 0, the
# block's id is 0x1d4a11 and its user >= 0x100.  In exactly that case the original call chain stores
# tag 101 into the block header and returns lumpcache[lump]; the inlined code does the same store and
# returns the same pointer.  Every other case (first load, an error case) calls W_CacheLumpNum as before.
GCOL_OLD = """    if (lump > 0)
\treturn (char *)W_CacheLumpNum(lump,(101))+ofs;"""
GCOL_NEW = """    if (lump > 0) {
\tif (lump < numlumps) {
\t    __gcp = lumpcache[lump];
\t    if (__gcp) {
\t\t__gcb = (int *) (((char *) __gcp) - 48);
\t\tif (__gcb[3] == 0x1d4a11) if (__gcb[1] >= 0x100) { __gcb[2] = 101; return (char *) __gcp + ofs; }
\t    }
\t}
\treturn (char *)W_CacheLumpNum(lump,(101))+ofs;
    }"""


def _gcol(t):
    # numlumps / lumpcache are declared after R_GetColumn and the compiler needs a global declared
    # before use, so the function moves to the end of the source (functions may be called before
    # their definition; only code addresses change)
    fn = r"\nR_GetColumn\n\( int\t\ttex,"
    t = _in_function(t, fn, GCOL_OLD, GCOL_NEW)
    t = _in_function(t, fn, "int ofs;", "int ofs;\nint __gcp;\nint *__gcb;")
    m = list(re.finditer(fn, t))
    assert len(m) == 1
    a = t.rindex("\n", 0, m[0].start()) + 1          # the return-type line before the name
    assert t[a:m[0].start()].strip() == "char *"
    e = t.index("\n}\n", m[0].end()) + 3
    fn_text = t[a:e]
    return t[:a] + t[e:] + "\n" + fn_text


HOT["gcol"] = _gcol
