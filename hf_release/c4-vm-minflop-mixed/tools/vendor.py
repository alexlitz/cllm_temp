#!/usr/bin/env python3
"""Regenerate the self-contained ``c4vm_minflop_mixed`` package from the research tree.

Sibling of ``../c4-vm-minflop/tools/vendor.py`` (the fp64 machine): copies the exact
source of the deployed fp32-LIMB min-flop machine (``Fp32LimbFullISAVM``) plus the
shared machinery it imports, rewriting ONLY imports so the package has no dependency
on ``c4_min/`` / ``examples/`` / ``src/``.  Where a research module carries far more
than the machine needs, the needed top-level definitions are extracted with their
transitive dependencies (AST walk).

    python tools/vendor.py [--src /path/to/c4_release/c4_release]
"""
from __future__ import annotations

import argparse
import ast
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # hf_release/c4-vm-minflop-fp32
PKG = HERE / "c4vm_minflop_mixed"

# whole-file copies: research path -> package module
# (everything except fp64_whole.py — the fp64 machine is NOT part of this package)
WHOLE = {
    "c4_min/isa.py": "isa.py",
    "c4_min/opconfig.py": "opconfig.py",
    "c4_min/nibble_runtime.py": "nibble_runtime.py",
    "c4_min/nibble_filesys.py": "nibble_filesys.py",
    "c4_min/nibble_io_position.py": "nibble_io_position.py",
    "c4_min/blogspec_model.py": "blogspec_model.py",
    "examples/clever_vm_runtime.py": "vm_runtime.py",
    "examples/clever_vm_fullisa.py": "vm_fullisa.py",
    "examples/clever_realtime_cells.py": "cells.py",
    "examples/clever_minflop_fp32_runtime.py": "fp32_limb.py",
    "src/compiler32.py": "compiler32.py",
    "c4_min/nibble_rope.py": "nibble_rope.py",
    "c4_min/flash_softmax1.py": "flash_softmax1.py",
}
# partial extractions: research path -> (package module, root names, extra header)
PARTIAL = {
    "examples/clever_fp32_fullops.py": ("limbs.py", [
        "limb_mul_from_limbs", "MUL_LIMBS", "MUL_OUT_LIMBS", "MUL_LIMB_RADIX",
        "_shl1_or_bit_halves", "_ge_halves", "_sub_halves", "_u32_to_halves", "_H"],
        "import numpy as np\nimport torch\n"),
    "examples/coreutils_on_minflop_cpu.py": ("abi.py", [
        "CompilerABINeuralIO", "_install_compiler_abi", "tag_syscalls", "_argv_data",
        "ref_trace_compiler_abi", "WORD", "DATA_BASE", "ARGV_BASE", "STACK_TOP",
        "_SYSCALL_ARGC_OPS", "_BRANCH_OPS", "ADJ_OP", "LEA_OP", "ENT_OP", "_MASK32"],
        "from typing import Dict, List, Tuple\n\nimport torch\n\n"
        "from . import isa\nfrom . import nibble_filesys as NFS\n"
        "from . import vm_fullisa as FI\n"
        "from .vm_fullisa import (FullISACleverVM, NeuralIO, IO_SYSCALL_OPS)\n"
        "from .vm_runtime import SP_INIT, ADJ as ADJ_ISA\n\n_MASK32 = 0xFFFFFFFF\n"),
}

IMPORT_RULES = [
    (r"^(\s*)import c4_min\.nibble_pure_forward_complete as PFC\s*$", r"\1PFC = None  # vendored: only SP_INIT was used"),
    (r"PFC\.SP_INIT", "65536"),
    (r"^(\s*)from \.nibble_pure_forward import SP_INIT\s*$", r"\1SP_INIT = 65536  # vendored constant"),
    (r"^(\s*)from c4_min\.nibble_pure_forward import SP_INIT\s*$", r"\1SP_INIT = 65536  # vendored constant"),
    (r"^(\s*)from c4_min\.(\w+) import", r"\1from .\2 import"),
    (r"^(\s*)from c4_min import", r"\1from . import"),
    (r"^(\s*)import c4_min\.(\w+) as (\w+)", r"\1from . import \2 as \3"),
    (r"^(\s*)from examples\.clever_vm_runtime import", r"\1from .vm_runtime import"),
    (r"^(\s*)from examples\.clever_vm_fullisa import", r"\1from .vm_fullisa import"),
    (r"^(\s*)import examples\.clever_vm_fullisa as (\w+)", r"\1from . import vm_fullisa as \2"),
    (r"^(\s*)from examples\.clever_realtime_cells import", r"\1from .cells import"),
    (r"^(\s*)from examples\.clever_fp32_fullops import", r"\1from .limbs import"),
    (r"^(\s*)import examples\.clever_minflop_fp32_runtime as (\w+)", r"\1from . import fp32_limb as \2"),
    (r"^(\s*)from examples\.clever_minflop_fp32_runtime import", r"\1from .fp32_limb import"),
    (r"^(\s*)import compiler32 as (\w+)", r"\1from . import compiler32 as \2"),
]


def rewrite_imports(text: str) -> str:
    out = []
    for line in text.splitlines():
        for pat, rep in IMPORT_RULES:
            line = re.sub(pat, rep, line)
        out.append(line)
    return "\n".join(out) + "\n"


def extract(src: str, roots, header: str) -> str:
    tree = ast.parse(src)
    defs = {}
    for node in tree.body:
        names = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        for n in names:
            defs[n] = node
    keep, todo = set(), list(roots)
    while todo:
        n = todo.pop()
        if n in keep or n not in defs:
            continue
        keep.add(n)
        for sub in ast.walk(defs[n]):
            if isinstance(sub, ast.Name) and sub.id in defs:
                todo.append(sub.id)
    nodes = sorted({id(defs[n]): defs[n] for n in keep}.values(), key=lambda d: d.lineno)
    lines = src.splitlines()
    body = "\n\n".join("\n".join(lines[d.lineno - 1 - len(d.decorator_list)
                                        if hasattr(d, "decorator_list") else d.lineno - 1:
                                        d.end_lineno]) for d in nodes)
    return ("# Vendored subset (tools/vendor.py) — definitions copied verbatim.\n"
            "from __future__ import annotations\n\n" + header + "\n\n" + body + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE.parents[1] / "c4_release"))
    a = ap.parse_args()
    root = Path(a.src)
    if PKG.exists():
        shutil.rmtree(PKG)
    PKG.mkdir(parents=True)
    for rel, mod in WHOLE.items():
        (PKG / mod).write_text(rewrite_imports((root / rel).read_text()))
    for rel, (mod, roots, header) in PARTIAL.items():
        (PKG / mod).write_text(rewrite_imports(extract((root / rel).read_text(), roots, header)))
    shutil.copytree(root / "src" / "stdlib", PKG / "stdlib")
    for f in (HERE / "handwritten").glob("*.py"):
        shutil.copy(f, PKG / f.name)
    (PKG / "__init__.py").write_text(
        '"""c4vm_minflop_mixed — the min-flop c4 VM, fp32 half-limb datapath, self-contained."""\n'
        "from .api import compile_c, run_c, reference_run_c  # noqa: F401\n")
    shutil.copy(HERE / "handwritten" / "system_prompt.c", PKG / "system_prompt.c")
    # build the system prompt (the compiler's bytecode) and the tokenizer files
    import importlib, sys
    sys.path.insert(0, str(HERE))
    for m in [m for m in sys.modules if m.startswith("c4vm_minflop_mixed")]:
        del sys.modules[m]
    api = importlib.import_module("c4vm_minflop_mixed.api")
    api.build_system_prompt(str(PKG / "system_prompt.c"))
    importlib.import_module("c4vm_minflop_mixed.prompt").write_tokenizer_files(str(HERE))
    n = sum(len(p.read_text().splitlines()) for p in PKG.glob("*.py"))
    print(f"vendored {len(list(PKG.glob('*.py')))} modules, {n} lines -> {PKG}")


if __name__ == "__main__":
    main()
