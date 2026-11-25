#!/usr/bin/env python3
"""Assemble a deployable page directory dist/canonical/ (a candidate replacement for
/doom/canonical/; NOT deployed) and dist/MANIFEST.json with the md5 of every file.
*[draft -- AI-written, pending review]*"""
import hashlib, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
WC = os.path.join(HERE, "..", "web_canonical", "web")
BW = os.path.join(HERE, "..", "browser_webgpu", "web")
OUT = os.path.join(HERE, "dist", "canonical")
FILES = [(os.path.join(WEB, f), f) for f in sorted(os.listdir(WEB)) if f.endswith((".js", ".html", ".wasm"))]
FILES += [(os.path.join(WC, "doom_title.c4img"), "doom_title.c4img")]
FILES += [(os.path.join(BW, f), f) for f in ("doom1.wad", "doom_interactive_level32.c4img",
                                             "doom_interactive_level32_ref.json", "playpal.json")]
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
man = {}
for src, name in FILES:
    shutil.copyfile(src, os.path.join(OUT, name))
    man[name] = hashlib.md5(open(src, "rb").read()).hexdigest()
json.dump(man, open(os.path.join(HERE, "dist", "MANIFEST.json"), "w"), indent=1, sort_keys=True)
print(json.dumps(man, indent=1, sort_keys=True))
