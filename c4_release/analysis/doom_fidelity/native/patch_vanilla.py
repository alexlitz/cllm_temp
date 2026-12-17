#!/usr/bin/env python3
"""Stage linuxdoom-1.10 (unmodified id source) for the native E1M1 reference and apply the
HARNESS patches only -- the same boot/loop choices the c4 port's assemble_interactive.py makes.
*[draft -- AI-written, pending review]*
  python3 patch_vanilla.py VANILLA_DIR OUT_DIR
Harness patches (each asserted to apply exactly once):
  d_main.c  singletics = true            (port patch 4)
  d_main.c  no title->level melt wipe    (port patch 6b)
  d_main.c  boot straight into E1M1: G_InitNew(startskill,1,1) instead of D_StartTitle (port patch 6)
  i_system.c I_GetTime returns 0         (the port's fake clock gives 0 tics for the whole run;
                                          with singletics this only keeps NetUpdate a no-op, as the
                                          port's NetUpdate stub is)
  info.c/h  sprnames[NUMSPRITES+1]       (vanilla's initializer has a NULL terminator one past the
                                          declared size; gcc drops it and R_InitSprites reads past
                                          the array.  The port keeps the terminator.)
i_video.c / i_sound.c / i_net.c are replaced by the headless shims in this directory."""
import shutil, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    shutil.rmtree(out)
shutil.copytree(src, out)
here = Path(__file__).resolve().parent

def sub(fn, old, new):
    p = out / fn
    t = p.read_text(encoding="latin-1")
    assert t.count(old) == 1, (fn, old[:60], t.count(old))
    p.write_text(t.replace(old, new), encoding="latin-1")

sub("d_main.c", "boolean\t\tsingletics = false;", "boolean\t\tsingletics = true; /* harness: port patch 4 */")
sub("d_main.c", "    if (gamestate != wipegamestate)\n    {\n\twipe = true;",
    "    if (0 && gamestate != wipegamestate) /* harness: port patch 6b */\n    {\n\twipe = true;")
sub("d_main.c", "\tif (autostart || netgame)\n\t    G_InitNew (startskill, startepisode, startmap);\n\telse\n\t    D_StartTitle ();",
    "\t/* harness: port patch 6 -- boot straight into E1M1 */\n\tG_InitNew (startskill, 1, 1);")
sub("i_system.c", "    gettimeofday(&tp, &tzp);\n    if (!basetime)\n\tbasetime = tp.tv_sec;\n    newtics = (tp.tv_sec-basetime)*TICRATE + tp.tv_usec*TICRATE/1000000;\n    return newtics;",
    "    return 0; /* harness: the port's fake clock reads 0 tics */")
sub("info.c", "char *sprnames[NUMSPRITES] = {", "char *sprnames[NUMSPRITES+1] = {")
sub("info.h", "extern char *sprnames[NUMSPRITES];", "extern char *sprnames[NUMSPRITES+1];")
for f in ("i_video.c", "i_sound.c", "i_net.c"):
    shutil.copy(here / f, out / f)
print("staged", out)
