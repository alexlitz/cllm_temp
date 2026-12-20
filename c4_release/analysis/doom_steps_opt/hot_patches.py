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
