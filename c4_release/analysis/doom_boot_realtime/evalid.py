"""(wave 16) STATIC gate: the boot change touches only the two driver files.  Every file under c4_release/c4_min/ of this
tree except minparam_frames/e1m1_faithful.py and minparam_frames/fast_segments.py must have the git blob id recorded from the
base commit (`git ls-tree -r BASE c4_release/c4_min`, written at freeze time); no file may be missing and no .py file added.  The
kernel gates of the base commit then apply unchanged (they import neither driver file).  *[draft -- AI-written, pending review]*
usage: evalid.py --list base_c4min.lstree [--out X.json]"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # c4_release
ALLOW = {"c4_release/c4_min/minparam_frames/e1m1_faithful.py", "c4_release/c4_min/minparam_frames/fast_segments.py"}
ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out", default=None)
a = ap.parse_args()
base = {}
for line in Path(a.list).read_text().splitlines():
    meta, path = line.split("\t", 1)
    base[path] = meta.split()[2]


def blob(p):
    b = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


here = {}
for p in (ROOT / "c4_min").rglob("*"):
    if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts and not p.name.endswith((".so", ".o", ".pyc")):
        here["c4_release/" + str(p.relative_to(ROOT))] = blob(p)
diff = sorted(k for k in base if k not in ALLOW and here.get(k) != base[k])
added = sorted(k for k in here if k not in base)
changed_allowed = sorted(k for k in ALLOW if here.get(k) != base.get(k))
res = dict(files=len(base), differing=diff, added=added, changed_allowed=changed_allowed)
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
added_py = [k for k in added if k.endswith(".py")]      # (build products may appear beside the sources; a new module may not)
ok = not diff and not added_py
print(json.dumps(dict(files=len(base), differing=diff[:10], added=added[:10], changed_allowed=changed_allowed)))
print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} {len(base)} files under c4_min/ compared with the base commit's blob ids: "
      f"{len(diff)} differ outside the two driver files, {len(added)} added; driver files changed: {len(changed_allowed)}")
raise SystemExit(0 if ok else 1)
