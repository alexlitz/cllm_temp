#!/usr/bin/env python3
"""inject.py FILE ANCHOR TEXT [--before]: insert TEXT after (or before) the unique ANCHOR. Debug aid.
*[draft -- AI-written, pending review]*"""
import sys
f, anc, txt = sys.argv[1:4]
anc = anc.encode().decode("unicode_escape"); txt = txt.encode().decode("unicode_escape")
t = open(f, encoding="latin-1").read()
assert t.count(anc) == 1, (anc, t.count(anc))
t = t.replace(anc, txt + anc if "--before" in sys.argv else anc + txt)
open(f, "w", encoding="latin-1").write(t)
