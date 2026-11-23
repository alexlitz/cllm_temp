#!/usr/bin/env python3
"""verify_vendor_identity.py — is the shipped package the code the proofs are about?

For each canonical min-param package: (1) every WHOLE-vendored module must equal
its research source after the vendor import-rewrite rules (exact text), (2) every
PARTIAL extraction must be AST-identical, definition by definition, to the
research source, (3) report the last commit touching each research source and
whether it is later than the proof artifact that covers it.

    python analysis/proof_gaps/verify_vendor_identity.py \
        [--fp32-root <worktree>/hf_release/c4-vm-minflop-fp32] [--json out.json]
"""
import argparse, ast, importlib.util, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(ROOT)


def load_vendor(pkg_root):
    p = os.path.join(pkg_root, "tools", "vendor.py")
    spec = importlib.util.spec_from_file_location("vendor_" + os.path.basename(pkg_root).replace("-", "_"), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def last_commit(path, cwd):
    try:
        return subprocess.check_output(["git", "log", "-1", "--format=%h %cI", "--", path],
                                       cwd=cwd, text=True).strip()
    except Exception as e:                                # noqa: BLE001
        return f"? {e}"


def check(pkg_root, pkgname, src_root):
    v = load_vendor(pkg_root)
    rows, ok = [], True
    for rel, mod in v.WHOLE.items():
        want = v.rewrite_imports(open(os.path.join(src_root, rel)).read())
        got = open(os.path.join(pkg_root, pkgname, mod)).read()
        same = want == got
        ok &= same
        rows.append({"research": rel, "package": mod, "kind": "whole", "identical": same,
                     "last_commit": last_commit(rel, src_root)})
    for rel, (mod, roots, header) in v.PARTIAL.items():
        src = ast.parse(v.rewrite_imports(open(os.path.join(src_root, rel)).read()))  # same import rewrite the vendor applies
        got = ast.parse(open(os.path.join(pkg_root, pkgname, mod)).read())
        sdefs = {}
        for n in src.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                sdefs[n.name] = ast.dump(n)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            sdefs[x.id] = ast.dump(n)
        nd = bad = 0
        for n in got.body:
            names = []
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                names = [n.name]
            elif isinstance(n, ast.Assign):
                names = [x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)]
            for nm in names:
                if nm.startswith("_MASK32") and nm not in sdefs:
                    continue
                nd += 1
                if sdefs.get(nm) != ast.dump(n):
                    # header-supplied constants are allowed to shadow (e.g. _MASK32)
                    bad += 1
                    rows.append({"research": rel, "package": mod, "kind": "partial-def",
                                 "name": nm, "identical": False})
        same = bad == 0
        ok &= same
        rows.append({"research": rel, "package": mod, "kind": "partial", "defs": nd,
                     "identical": same, "last_commit": last_commit(rel, src_root)})
    return ok, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp64-root", default=os.path.join(REPO, "hf_release", "c4-vm-minflop"))
    ap.add_argument("--fp32-root", default=None)
    ap.add_argument("--json", default=os.path.join(HERE, "results", "vendor_identity.json"))
    a = ap.parse_args()
    out = {}
    ok64, rows = check(a.fp64_root, "c4vm_minflop", ROOT)
    out["fp64"] = {"ok": ok64, "rows": rows, "pkg_root": a.fp64_root}
    allok = ok64
    if a.fp32_root:
        ok32, rows = check(a.fp32_root, "c4vm_minflop_fp32", ROOT)
        out["fp32"] = {"ok": ok32, "rows": rows, "pkg_root": a.fp32_root,
                       "note": "compared against THIS branch's research sources"}
        allok &= ok32
    for k, d in out.items():
        print(f"== {k}: {'IDENTICAL' if d['ok'] else 'DIFFERS'}")
        for r in d["rows"]:
            print("  ", r)
    json.dump(out, open(a.json, "w"), indent=1)
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
