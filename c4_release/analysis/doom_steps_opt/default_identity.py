#!/usr/bin/env python3
"""Default compiler output is unchanged: the 1,096 corpus listings (code words + data) from this
branch's src/compiler.py and src/compiler32.py (optimize left at its default) == the listings from
the canonical branch's files (git show <base>:path), program by program; plus the package compiler
(hf_release, not modified).  Also the same with optimize=2 for the record (must differ).
*[draft — AI-written, pending review]*  docs/DOOM_STEPS_OPT.md

    python analysis/doom_steps_opt/default_identity.py --base 255501276 --out results/default_identity.json
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(ROOT / "hf_release" / "c4-vm-minflop"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def listing(mod, src, **kw):
    try:
        w, d = mod.compile_c(src, link_stdlib=True, **kw)
    except Exception as e:  # noqa
        return "ERR:" + type(e).__name__
    return hashlib.sha256(repr([int(x) for x in w]).encode() + bytes(int(b) & 255 for b in d)).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="255501276")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    assert len(progs) == 1096
    tmp = Path(tempfile.mkdtemp(prefix="c4defid_"))
    res = {}
    for f in ("compiler.py", "compiler32.py"):
        old = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{a.base}:c4_release/src/{f}"])
        (tmp / "src").mkdir(exist_ok=True)
        (tmp / "src" / f).write_bytes(old)
        # the canonical file reads stdlib/memory.c4 next to itself
        (tmp / "src" / "stdlib").mkdir(exist_ok=True)
        (tmp / "src" / "stdlib" / "memory.c4").write_bytes((REPO / "src" / "stdlib" / "memory.c4").read_bytes())
        m_old = load(tmp / "src" / f, "old_" + f[:-3])
        m_new = load(REPO / "src" / f, "new_" + f[:-3])
        h_old = [listing(m_old, s) for s, _e, _d in progs]
        h_new = [listing(m_new, s) for s, _e, _d in progs]
        h_opt = [listing(m_new, s, optimize=2) for s, _e, _d in progs]
        res[f] = dict(programs=len(progs), identical_default=sum(x == y for x, y in zip(h_old, h_new)),
                      differ_with_optimize2=sum(x != y for x, y in zip(h_old, h_opt)),
                      all_sha256_base=hashlib.sha256("".join(h_old).encode()).hexdigest(),
                      all_sha256_head_default=hashlib.sha256("".join(h_new).encode()).hexdigest())
        print(f, json.dumps(res[f]), flush=True)
    from c4vm_minflop import compiler32 as P
    hp = [listing(P, s) for s, _e, _d in progs]
    res["package compiler32 (unmodified)"] = dict(all_sha256=hashlib.sha256("".join(hp).encode()).hexdigest())
    diff = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", a.base, "--",
                           "hf_release/c4-vm-minflop/c4vm_minflop/compiler32.py"]).returncode
    res["package compiler32 git diff vs base"] = "none" if diff == 0 else "DIFFERS"
    res["base"] = a.base
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
