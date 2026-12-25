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
              reads only the header bytes it uses; a lump's bytes are read at its first real use.  See _lres.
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
# out-of-block texel reads (docs/DOOM_PORT_FIDELITY.md 5.2) make some pixels depend on that layout, so the
# Z_Malloc sequence is kept EXACTLY: the three places that cache lumps ahead of their use (R_InitSpriteLumps: every
# sprite, for 8 header bytes; R_GenerateLookup: every wall patch, for its width and column offsets;
# R_PrecacheLevel: the level's flats, patches and sprites, for nothing) call __W_Reserve instead of
# W_CacheLumpNum: the same Z_Malloc (same size, tag, owner slot) or the same Z_ChangeTag, but no read of the
# lump -- only the header bytes the caller uses, into the block itself, where they would be.  The block is
# marked unfilled in header word 5 (written 0 by Z_Malloc and read by nothing in the allocator), and
# W_CacheLumpNum -- every real use goes through it -- reads the lump when it meets an unfilled block.
_LRES_FN = """
int __W_Reserve (int lump, int tag, int n)
{
    int *slot;
    int *rec;
    int *blk;
    int w;
    if (lump >= numlumps)
        I_Error("__W_Reserve: lump out of range");
    slot = lumpcache + lump;
    if (slot[0] == 0) {
        Z_Malloc(W_LumpLength(lump), tag, (int) slot);
        blk = (int *) (((char *) slot[0]) - 48);
        blk[5] = 1;
    }
    else {
        Z_ChangeTag(slot[0], tag);
        blk = (int *) (((char *) slot[0]) - 48);
    }
    if (n) if (blk[5]) if (blk[5] < n) {
        rec = lumpinfo + lump * 11;
        w = 8;
        if (w > rec[10]) w = rec[10];
        lseek(rec[8], rec[9], 0);
        if (read(rec[8], (char *) slot[0], w) < w)
            I_Error("__W_Reserve: short read");
        if (n == 3) {
            w = __rd16s((char *) slot[0], 0) * 4;
            if (w > rec[10] - 8) w = rec[10] - 8;
            if (w > 0) {
                if (read(rec[8], ((char *) slot[0]) + 8, w) < w)
                    I_Error("__W_Reserve: short read");
            }
        }
        blk[5] = n;
    }
    return slot[0];
}
"""
_WC_OLD = """    else {
        Z_ChangeTag(slot[0], tag);
    }"""
_WC_NEW = """    else {
        Z_ChangeTag(slot[0], tag);
        blk = (int *) (((char *) slot[0]) - 48);
        if (blk[5]) {
            W_ReadLump(lump, (char *) slot[0]);
            blk[5] = 0;
        }
    }"""
_GC_OLD = "if (__gcb[3] == 0x1d4a11) if (__gcb[1] >= 0x100) {"
_GC_NEW = "if (__gcb[3] == 0x1d4a11) if (__gcb[1] >= 0x100) if (__gcb[5] == 0) {"


def _lres(t):
    wc = r"\nint W_CacheLumpNum\(int lump, int tag\)\s*\n\{"
    t = H._in_function(t, wc, _WC_OLD, _WC_NEW)
    t = H._in_function(t, wc, "    int  ptr;", "    int  ptr;\n    int *blk;")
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
    body, k = re.subn(r"W_CacheLumpNum\(lump\s*, \(101\)\);", "__W_Reserve(lump, (101), 0);", t[a:e])
    assert k == 3, k
    t = t[:a] + body + t[e:]
    if _GC_OLD in t:                   # round 3's gcol inlines W_CacheLumpNum's cached case: an unfilled block takes the call
        assert t.count(_GC_OLD) == 1
        t = t.replace(_GC_OLD, _GC_NEW)
    return t + _LRES_FN


H.HOT["fin1"] = _fin1
H.HOT["fin1c"] = _fin1c
H.HOT["lres"] = _lres
