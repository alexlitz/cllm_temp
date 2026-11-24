#!/usr/bin/env python3
"""run_on_package.py — re-run an existing proof script against the SHIPPED package.

The 2026-11-13 proof scripts import their subjects from the research tree
(`examples.clever_*`, `c4_min.*`).  The canonical packages are vendored copies
(`hf_release/c4-vm-minflop/c4vm_minflop`, `hf_release/c4-vm-minflop-fp32/
c4vm_minflop_fp32`).  This launcher pre-registers `sys.modules` aliases so that
every research-tree module name that the package vendors WHOLE resolves to the
PACKAGE module object; the proof script then exercises the shipped code.

    python analysis/proof_gaps/run_on_package.py --pkg fp64 analysis/interp_deployed/proof_deployed.py [args]
    python analysis/proof_gaps/run_on_package.py --pkg fp32 --pkg-root <worktree>/hf_release/c4-vm-minflop-fp32 \
        analysis/interp_fp32limb/proof_limbs.py --quick --json /tmp/x.json

It prints the alias table and, at exit, verifies that every aliased name still
points at the package module (a proof script cannot have silently re-imported
the research copy).  Modules the package vendors only PARTIALLY (limbs.py,
abi.py) are not aliased; verify_vendor_identity.py covers them by AST identity.
"""
import argparse, atexit, importlib, os, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))            # c4_release/c4_release
REPO = os.path.dirname(ROOT)

PKGS = {
    "fp64": ("hf_release/c4-vm-minflop", "c4vm_minflop", {
        "c4_min.isa": "isa", "c4_min.opconfig": "opconfig",
        "c4_min.nibble_runtime": "nibble_runtime", "c4_min.nibble_filesys": "nibble_filesys",
        "c4_min.nibble_io_position": "nibble_io_position",
        "c4_min.blogspec_model": "blogspec_model", "c4_min.nibble_rope": "nibble_rope",
        "c4_min.flash_softmax1": "flash_softmax1",
        "examples.clever_vm_runtime": "vm_runtime", "examples.clever_vm_fullisa": "vm_fullisa",
        "examples.clever_realtime_cells": "cells",
        "examples.clever_fp64_whole_runtime": "fp64_whole"}),
    "fp32": ("hf_release/c4-vm-minflop-fp32", "c4vm_minflop_fp32", {
        "c4_min.isa": "isa", "c4_min.opconfig": "opconfig",
        "c4_min.nibble_runtime": "nibble_runtime", "c4_min.nibble_filesys": "nibble_filesys",
        "c4_min.nibble_io_position": "nibble_io_position",
        "c4_min.blogspec_model": "blogspec_model", "c4_min.nibble_rope": "nibble_rope",
        "c4_min.flash_softmax1": "flash_softmax1",
        "examples.clever_vm_runtime": "vm_runtime", "examples.clever_vm_fullisa": "vm_fullisa",
        "examples.clever_realtime_cells": "cells",
        "examples.clever_minflop_fp32_runtime": "fp32_limb"}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, choices=sorted(PKGS))
    ap.add_argument("--pkg-root", default=None)
    ap.add_argument("script")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rel, name, table = PKGS[a.pkg]
    pkg_root = os.path.abspath(a.pkg_root or os.path.join(REPO, rel))
    sys.path.insert(0, ROOT)
    sys.path.insert(0, pkg_root)
    import c4_min, examples                               # parent packages (research tree)
    alias = {}
    for research, mod in table.items():
        m = importlib.import_module(f"{name}.{mod}")
        assert os.path.abspath(m.__file__).startswith(pkg_root), m.__file__
        sys.modules[research] = m
        parent, leaf = research.rsplit(".", 1)
        setattr(sys.modules[parent], leaf, m)
        alias[research] = m
        print(f"[alias] {research:42s} -> {m.__file__}")

    def check():
        bad = [k for k, m in alias.items() if sys.modules.get(k) is not m]
        print(f"[alias] exit check: {len(alias)} aliases, {len(bad)} displaced {bad}")
    atexit.register(check)
    sys.argv = [a.script] + a.rest
    runpy.run_path(a.script, run_name="__main__")


if __name__ == "__main__":
    main()
