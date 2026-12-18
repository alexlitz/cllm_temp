#!/usr/bin/env python3
"""Assemble a page directory dist/canonical/ (a candidate replacement for /doom/canonical/;
NOT deployed) and dist/MANIFEST.json with the md5 and sha256 of every file.

E1M1 runs the faithful image (analysis/doom_fidelity/doom_fidelity.c4img, sha256 b0737433...)
with the checkpoint-parallel draft (web/doom_fast.wasm, built by build_wasm_mirror.sh for that
image) and the ported-step verifiers (web/doom_rt.wasm, build_wasm.sh); the scripted frames
0-25 are compared with native linuxdoom-1.10 (doom_fidelity_native_ref.json).
The old E1M1 image (doom_interactive_level32.c4img) is no longer shipped.
*[draft -- AI-written, pending review]*"""
import hashlib, json, os, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
WC = os.path.join(HERE, "..", "web_canonical", "web")
BW = os.path.join(HERE, "..", "browser_webgpu", "web")
FID = os.path.join(HERE, "..", "doom_fidelity")
OUT = os.path.join(HERE, "dist", "canonical")
FID_SHA = "b0737433e832fcfd469412374dfcc4fb2c6e27d6105cd75b2e941fc85560b43a"
FILES = [(os.path.join(WEB, f), f) for f in sorted(os.listdir(WEB)) if f.endswith((".js", ".html", ".wasm"))]
FILES += [(os.path.join(WC, "doom_title.c4img"), "doom_title.c4img")]
FILES += [(os.path.join(BW, f), f) for f in ("doom1.wad", "playpal.json")]
FILES += [(os.path.join(FID, "doom_fidelity.c4img"), "doom_fidelity.c4img"),
          (os.path.join(FID, "results", "fidelity_script26_ref.json"), "doom_fidelity_native_ref.json")]
assert "doom_fast.wasm" in [n for _, n in FILES], "web/doom_fast.wasm missing: run build_wasm_mirror.sh"
assert hashlib.sha256(open(os.path.join(FID, "doom_fidelity.c4img"), "rb").read()).hexdigest() == FID_SHA
if os.path.isdir(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT)
man = {}
for src, name in FILES:
    shutil.copyfile(src, os.path.join(OUT, name))
    b = open(src, "rb").read()
    man[name] = {"md5": hashlib.md5(b).hexdigest(), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
json.dump(man, open(os.path.join(HERE, "dist", "MANIFEST.json"), "w"), indent=1, sort_keys=True)
print(json.dumps(man, indent=1, sort_keys=True))
