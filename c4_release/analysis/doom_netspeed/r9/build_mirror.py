"""(round 9) build the fast draft's generated mirror for an image ahead of the runs (gen_fastpass.build, cached under
FRREF_CACHE).  *[draft -- AI-written, pending review]*
    python analysis/doom_netspeed/r9/build_mirror.py IMG [jobs]"""
import os
import sys

sys.path.insert(0, os.getcwd())
from c4_min.minparam_frames import e1m1_faithful as E  # noqa: E402
from c4_min.minparam_frames.gen_fastpass import build  # noqa: E402

prog = E.load_program(sys.argv[1], None, True)
print(build(prog, log=print, jobs=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
