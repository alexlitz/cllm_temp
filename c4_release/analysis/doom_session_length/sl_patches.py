"""Session-length source patches for the fewer-steps E1M1 images (opt-in, on top of doom_steps_opt's).
*[draft -- AI-written, pending review]*  analysis/doom_session_length/NOTES.md

Every tool answer is appended to the machine's input region (0xC00000 + i, i < 2^21 - 1) and never leaves it, so
the bytes a session may ask the host for are a fixed budget.  These patches change how many bytes the program
asks for; they are plain C in the compiler's subset, base ISA, no new instruction, no host or model change:

  fin1        the frame line in ONE printf (16,000 `%08x` arguments, a 64,000-char format the program builds
              once in its own heap) instead of finx's 16 printfs: 4 result bytes per frame instead of 64.
              Same 128,000 hex characters + newline.
  fin1c=A     fin1 with the arguments at constant addresses when screens[0] == A (what finc is to finx).
  lres        the level load reserves its lumps' zone blocks (same allocations, same order, same addresses) but
              reads only each lump's first 128 bytes (and a patch's column offsets); a lump's bytes are read at
              its first real use.  See _lres.
              (A first version, lhdr + noprecache, read headers into a scratch buffer and dropped the precache:
              it moved the zone's blocks, and 11 of 2,200 gate frames then differed in vanilla's out-of-block
              texel pixels -- NOTES.md section 3.  Removed.)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "doom_steps_opt"))
import hot_patches as H  # noqa: E402

W = 16000                                    # framebuffer words
FMTW = int.from_bytes(b"%08x", "little")     # the four format characters as one little-endian word
_FN = r"\nint  I_FinishUpdate \(\)\s*\n\{"

_FMT_INIT = """    if (__ffm1 == 0) {
        __ffm1 = malloc(64008);
        n = (int) __ffm1;
        b = n + 64000;
        while (n < b) { *(int *) n = %d; n = n + 4; }
        __ffm1[64000] = 0;
    }
""" % FMTW


def _one(args):
    return "\tprintf (__ffm1,\n" + ",\n".join(args) + ");\n\tputchar (10);\n"


_WALK = _one(["\t\t*(int *) scr" if k == 0 else "\t\t*(int *) (scr + %d)" % (4 * k) for k in range(W)])


def _decl(t):
    assert t.count("\nint  I_FinishUpdate ()") == 1
    return t.replace("\nint  I_FinishUpdate ()", "\nchar *__ffm1;\nint  I_FinishUpdate ()", 1)


def _fin1(t):
    return _decl(H._in_function(t, _FN, H.FINX_NEW, _FMT_INIT + _WALK))


def _fin1c(t, a):
    a = int(a, 0)
    assert 0 < a < (1 << 28)
    const = _one(["\t\t*(int *) %d" % (a + 4 * k) for k in range(W)])
    new = _FMT_INIT + "    if ((int) scr == %d) {\n%s    } else {\n%s    }\n" % (a, const, _WALK)
    return _decl(H._in_function(t, _FN, H.FINX_NEW, new))


# ---- lres: the level load without its WAD traffic, with every zone block where it was.
# The zone is a bump allocator: a block's address is fixed by the sequence of Z_Malloc sizes before it.  Vanilla's
# out-of-block texel reads (docs/DOOM_PORT_FIDELITY.md 5.2: R_DrawColumn's dc_source[(frac>>16)&127] at a column's
# edge) make some pixels depend on what lies behind a lump, so:
#   * the Z_Malloc sequence is kept EXACTLY.  The three places that cache lumps ahead of their use
#     (R_InitSpriteLumps: every sprite, for 8 header bytes; R_GenerateLookup: every wall patch, for its width and
#     column offsets; R_PrecacheLevel: the level's flats, patches and sprites, for nothing) call __W_Reserve instead
#     of W_CacheLumpNum: the same Z_Malloc (same size, tag, owner slot) or the same Z_ChangeTag, but no read of the
#     whole lump;
#   * the first 128 bytes of every reserved lump ARE read, into the block itself (and a patch's column offsets when
#     they reach further).  An out-of-block texel read is at most 127 bytes past a pointer into a lump, i.e. at
#     most 127 bytes past the lump's end: block headers (48 bytes, unchanged -- the unfilled mark is NOT in the
#     header) and the first < 80 bytes of the blocks that follow.  Those bytes are therefore the same as in the
#     image that read every lump whole;
#   * "unfilled" is kept in a table of its own (__lfl, one word per lump, stdlib malloc at the first reserve: after
#     the zone and every allocation of the level-independent start-up before R_Init);
#     W_CacheLumpNum -- every real use goes through it, and round 3's inlined copy in R_GetColumn gets the same
#     test -- reads the lump when it meets an unfilled block.
# (Version 2 of this patch read only the header bytes and kept the mark in block-header word 5: god-mode trace frame
# 57 then differed from e8d9b910 in one pixel, 127 -> 0, a texel read from the first bytes of the NEXT sprite lump.)
HEAD = 128
_LRES_FN = """
int __W_Reserve (int lump, int tag, int n)
{
    int *slot;
    int *rec;
    int w;
    if (lump >= numlumps)
        I_Error("__W_Reserve: lump out of range");
    if (__lfl == 0) {
        w = numlumps * sizeof(int);
        __lfl = malloc(w);
        memset(__lfl, 0, w);
    }
    slot = lumpcache + lump;
    if (slot[0] == 0) {
        Z_Malloc(W_LumpLength(lump), tag, (int) slot);
        __lfl[lump] = 1;
    }
    else {
        Z_ChangeTag(slot[0], tag);
    }
    if (__lfl[lump]) if (__lfl[lump] < n) {
        rec = lumpinfo + lump * 11;
        if (__lfl[lump] < 2) {
            w = %(HEAD)d;
            if (w > rec[10]) w = rec[10];
            lseek(rec[8], rec[9], 0);
            if (read(rec[8], (char *) slot[0], w) < w)
                I_Error("__W_Reserve: short read");
        }
        if (n == 3) {
            w = 8 + __rd16s((char *) slot[0], 0) * 4;
            if (w > rec[10]) w = rec[10];
            if (w > %(HEAD)d) {
                lseek(rec[8], rec[9] + %(HEAD)d, 0);
                if (read(rec[8], ((char *) slot[0]) + %(HEAD)d, w - %(HEAD)d) < w - %(HEAD)d)
                    I_Error("__W_Reserve: short read");
            }
        }
        __lfl[lump] = n;
    }
    return slot[0];
}
""" % dict(HEAD=HEAD)
_WC_OLD = """        W_ReadLump(lump, (char *) slot[0]);
    }
    else {
        Z_ChangeTag(slot[0], tag);
    }"""
_WC_NEW = """        W_ReadLump(lump, (char *) slot[0]);
        if (__lfl) __lfl[lump] = 0;
    }
    else {
        Z_ChangeTag(slot[0], tag);
        if (__lfl) if (__lfl[lump]) {
            W_ReadLump(lump, (char *) slot[0]);
            __lfl[lump] = 0;
        }
    }"""
_GC_OLD = "if (__gcb[3] == 0x1d4a11) if (__gcb[1] >= 0x100) {"
_GC_NEW = "if (__gcb[3] == 0x1d4a11) if (__gcb[1] >= 0x100) if (__lfl[lump] == 0) {"


def _lres(t):
    assert t.count("\nint* lumpcache;") == 1
    t = t.replace("\nint* lumpcache;", "\nint *__lfl;\nint* lumpcache;", 1)
    wc = r"\nint W_CacheLumpNum\(int lump, int tag\)\s*\n\{"
    t = H._in_function(t, wc, _WC_OLD, _WC_NEW)
    t = H._in_function(t, r"\nint R_InitSpriteLumps \(\)\s*\n\{",
                       "\tpatch = W_CacheLumpNum (firstspritelump+i, (101));",
                       "\tpatch = __W_Reserve (firstspritelump+i, (101), 2);")
    t = H._in_function(t, r"\nint R_GenerateLookup \(int texnum\)\s*\n\{",
                       "\trealpatch = W_CacheLumpNum (patch[2], (101));",
                       "\trealpatch = __W_Reserve (patch[2], (101), 3);")
    ms = list(re.finditer(r"\nint R_PrecacheLevel \(\)\s*\n\{", t))
    assert len(ms) == 1
    a = ms[0].end()
    e = t.index("\n{\n", a)                      # the next function body
    body, k = re.subn(r"W_CacheLumpNum\(lump\s*, \(101\)\);", "__W_Reserve(lump, (101), 2);", t[a:e])
    assert k == 3, k
    t = t[:a] + body + t[e:]
    if _GC_OLD in t:                   # round 3's gcol inlines W_CacheLumpNum's cached case: an unfilled block takes the call
        assert t.count(_GC_OLD) == 1
        t = t.replace(_GC_OLD, _GC_NEW)
    return t + _LRES_FN


H.HOT["fin1"] = _fin1
H.HOT["fin1c"] = _fin1c
H.HOT["lres"] = _lres
