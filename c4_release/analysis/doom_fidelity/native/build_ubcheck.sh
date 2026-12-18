#!/usr/bin/env bash
# build_ubcheck.sh -- the native reference + a LOG-ONLY probe of vanilla's out-of-block texel
# reads.  R_DrawColumn reads dc_source[(frac>>16)&127]; dc_source points into a cached patch lump
# (sprites, single-patch wall columns) or a composite texture block.  When the byte read lies
# outside that block, its value depends on the zone allocator's layout: undefined behaviour that
# a port with a different allocator cannot reproduce.  The probe writes "frame x y" for each such
# screen pixel to $FID_UBLOG; it does not change what is drawn (run it to classify differences).
# *[draft -- AI-written, pending review]*
set -euo pipefail
OUT="${OUT:-/tmp/doom_fid_native}"
rm -rf "$OUT/src_ub"; cp -r "$OUT/src" "$OUT/src_ub"; cd "$OUT/src_ub"
python3 - <<'PYEOF'
from pathlib import Path
def sub(f, old, new):
    p = Path(f); t = p.read_text(encoding="latin-1")
    assert t.count(old) == 1, (f, old, t.count(old)); p.write_text(t.replace(old, new), encoding="latin-1")
# 1. the block dc_source points into, recorded where the block is chosen
sub("r_data.c", "byte*\nR_GetColumn\n(", "byte *fid_ub_lo, *fid_ub_hi;\nbyte*\nR_GetColumn\n(")
sub("r_data.c", "    if (lump > 0)\n\treturn (byte *)W_CacheLumpNum(lump,PU_CACHE)+ofs;",
    "    if (lump > 0) {\n\tbyte *b = (byte *)W_CacheLumpNum(lump,PU_CACHE);\n"
    "\tfid_ub_lo = b; fid_ub_hi = b + W_LumpLength(lump);\n\treturn b+ofs; }")
sub("r_data.c", "    return texturecomposite[tex] + ofs;",
    "    fid_ub_lo = texturecomposite[tex]; fid_ub_hi = fid_ub_lo + texturecompositesize[tex];\n"
    "    return texturecomposite[tex] + ofs;")
sub("r_things.c", "    patch = W_CacheLumpNum (vis->patch+firstspritelump, PU_CACHE);\n",
    "    patch = W_CacheLumpNum (vis->patch+firstspritelump, PU_CACHE);\n"
    "    { extern byte *fid_ub_lo, *fid_ub_hi; fid_ub_lo = (byte*)patch;"
    " fid_ub_hi = (byte*)patch + W_LumpLength(vis->patch+firstspritelump); }\n")
# 2. the check, in the (first, active) R_DrawColumn
sub("r_draw.c", "void R_DrawColumn (void) \n{ \n    int\t\t\tcount; \n    byte*\t\tdest; \n    fixed_t\t\tfrac;",
    "extern byte *fid_ub_lo, *fid_ub_hi;\nvoid fid_ub_log(int ofs);\n"
    "void R_DrawColumn (void) \n{ \n    int\t\t\tcount; \n    byte*\t\tdest; \n    fixed_t\t\tfrac;")
sub("r_draw.c", "\t*dest = dc_colormap[dc_source[(frac>>FRACBITS)&127]];\n\t\n\tdest += SCREENWIDTH; ",
    "\t{ byte *a = dc_source + ((frac>>FRACBITS)&127);\n"
    "\t  if (fid_ub_hi && (a < fid_ub_lo || a >= fid_ub_hi)) fid_ub_log(dest - screens[0]); }\n"
    "\t*dest = dc_colormap[dc_source[(frac>>FRACBITS)&127]];\n\t\n\tdest += SCREENWIDTH; ")
# 3. the log (frame index = frames completed so far)
sub("i_video.c", "void I_FinishUpdate (void)\n{",
    "void fid_ub_log(int ofs)\n{\n    static FILE *f; const char *p = getenv(\"FID_UBLOG\");\n"
    "    if (!p || ofs < 0 || ofs >= 64000) return; if (!f) f = fopen(p, \"w\");\n"
    "    fprintf(f, \"%d %d %d\\n\", framecount, ofs % 320, ofs / 320); fflush(f);\n}\n"
    "void I_FinishUpdate (void)\n{")
PYEOF
gcc -m32 -O1 -g -fwrapv -fno-strict-aliasing -fcommon -std=gnu89 -msse2 -mfpmath=sse -ffp-contract=off -w \
    -DNORMALUNIX -DLINUX *.c -o "$OUT/linuxdoom_ubcheck" -lm
echo "built $OUT/linuxdoom_ubcheck"
