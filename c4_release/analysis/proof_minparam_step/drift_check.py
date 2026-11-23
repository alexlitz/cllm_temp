#!/usr/bin/env python3
r"""drift_check.py — do the Nov-13 proof artifacts still describe the shipped packages?

Two questions, answered mechanically:

 (1) SOURCE IDENTITY.  The packages are vendored copies (tools/vendor.py: whole-file
     copies with import lines rewritten).  The Nov-13 proofs ran on the research
     sources.  For every vendored module that is on the step path, the package file
     must equal the research file after normalising the import rewrites.
 (2) ARTIFACT FRESHNESS.  For every proof artifact (results JSON), the last commit
     that touched it must not be older than the last commit that touched any source
     it is about.  An older artifact is DRIFT: it was produced by different code.

Prints a table, writes results/drift_check.json, exits non-zero only on (1).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R = os.path.join(REPO, "c4_release")
FP64 = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop"))
FP32 = os.environ.get("C4_FP32_PKG", os.path.abspath(
    os.path.join(REPO, "..", "pkg-fp32", "hf_release", "c4-vm-minflop-fp32")))

STEP_PATH = {   # research source -> package module
    "examples/clever_vm_runtime.py": "vm_runtime.py",
    "examples/clever_vm_fullisa.py": "vm_fullisa.py",
    "examples/clever_fp64_whole_runtime.py": "fp64_whole.py",
    "examples/clever_minflop_fp32_runtime.py": "fp32_limb.py",
    "c4_min/isa.py": "isa.py",
    "c4_min/nibble_io_position.py": "nibble_io_position.py",
    "c4_min/nibble_filesys.py": "nibble_filesys.py",
}
PARTIAL = {     # vendored subsets: every top-level def in the package module must appear verbatim
    "examples/clever_fp32_fullops.py": "limbs.py",
    "examples/coreutils_on_minflop_cpu.py": "abi.py",
}
ARTIFACTS = {
    "analysis/interp_deployed/results/deployed_proof.json": [
        "examples/clever_vm_runtime.py", "examples/clever_vm_fullisa.py",
        "examples/clever_fp64_whole_runtime.py", "c4_min/nibble_io_position.py"],
    "analysis/interp_deployed/results/deployed_proof_full.json": [
        "examples/clever_vm_runtime.py", "examples/clever_vm_fullisa.py",
        "examples/clever_fp64_whole_runtime.py", "c4_min/nibble_io_position.py"],
    "analysis/interp_fp32limb/results/proof_limbs.json": [
        "examples/clever_minflop_fp32_runtime.py", "examples/clever_fp32_fullops.py",
        "examples/clever_vm_fullisa.py"],
}

_IMPORT = re.compile(r"^\s*(from\s+\S+\s+import|import\s+\S+)|PFC\b|^\s*SP_INIT\s*=")


def norm(path):
    """File text with import lines (and the two vendored-constant lines) removed."""
    out = []
    cont = False
    for line in open(path, encoding="utf-8").read().splitlines():
        if cont:
            cont = not line.rstrip().endswith(")")
            continue
        if _IMPORT.search(line):
            cont = line.rstrip().endswith("(") or (line.count("(") > line.count(")"))
            continue
        out.append(line.rstrip())
    return "\n".join(out)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def last_commit(path, cwd=R):
    r = subprocess.run(["git", "log", "-1", "--format=%h %ct %ci", "--", path],
                       cwd=cwd, capture_output=True, text=True)
    parts = r.stdout.strip().split(" ", 2)
    return (parts[0], int(parts[1]), parts[2]) if len(parts) == 3 else ("?", 0, "?")


def main():
    out = {"source_identity": [], "artifact_freshness": [], "packages": {"fp64": FP64, "fp32": FP32}}
    ok = True
    for pkg, pdir, sub in (("fp64", FP64, "c4vm_minflop"), ("fp32", FP32, "c4vm_minflop_fp32")):
        for src, mod in STEP_PATH.items():
            pp = os.path.join(pdir, sub, mod)
            if not os.path.exists(pp):
                continue
            a, b = norm(os.path.join(R, src)), norm(pp)
            same = a == b
            ok = ok and same
            out["source_identity"].append({"package": pkg, "module": mod, "research": src,
                                           "identical_modulo_imports": same,
                                           "sha_research": sha(a), "sha_package": sha(b),
                                           "sha256_package_file": hashlib.sha256(
                                               open(pp, "rb").read()).hexdigest()})
        for src, mod in PARTIAL.items():
            pp = os.path.join(pdir, sub, mod)
            import ast
            rs = open(os.path.join(R, src), encoding="utf-8").read()
            ps = open(pp, encoding="utf-8").read()
            missing = []
            for node in ast.parse(ps).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    seg = ast.get_source_segment(ps, node)
                    seg_n = "\n".join(l for l in seg.splitlines() if not _IMPORT.search(l))
                    rs_n = "\n".join(l for l in rs.splitlines() if not _IMPORT.search(l))
                    if seg_n not in rs_n:
                        missing.append(node.name)
            ok = ok and not missing
            out["source_identity"].append({"package": pkg, "module": mod, "research": src,
                                           "identical_modulo_imports": not missing,
                                           "defs_not_verbatim": missing})
    for art, srcs in ARTIFACTS.items():
        ah, at, ad = last_commit(art)
        newer = []
        for s in srcs:
            sh, stime, sd = last_commit(s)
            if stime > at:
                newer.append({"source": s, "commit": sh, "date": sd})
        out["artifact_freshness"].append({"artifact": art, "commit": ah, "date": ad,
                                          "sources_changed_after_artifact": newer,
                                          "DRIFT": bool(newer)})
    try:
        out["fp32_package_commit"] = subprocess.run(
            ["git", "log", "-1", "--format=%h %ci"], cwd=FP32, capture_output=True, text=True).stdout.strip()
        out["fp64_package_commit"] = subprocess.run(
            ["git", "log", "-1", "--format=%h %ci", "--", "."], cwd=FP64, capture_output=True,
            text=True).stdout.strip()
    except Exception:
        pass
    out["source_identity_ok"] = ok
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "drift_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in out["source_identity"]:
        print(f"[{'same' if r['identical_modulo_imports'] else 'DIFF'}] {r['package']}/{r['module']:<24s} "
              f"<- {r['research']} {r.get('defs_not_verbatim', '')}")
    for r in out["artifact_freshness"]:
        print(f"[{'DRIFT' if r['DRIFT'] else 'fresh'}] {r['artifact']} @ {r['commit']} {r['date']}")
        for n in r["sources_changed_after_artifact"]:
            print(f"         newer: {n['source']} @ {n['commit']} {n['date']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
