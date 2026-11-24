#!/usr/bin/env python3
"""Regenerate the self-contained ``llmvm_qwen05b`` package from the research tree.

Copies the exact source of the END-park build of the autonomous stock-config
Qwen2.5-0.5B VM (and the C compiler used to feed it), rewriting ONLY imports,
module names and the config lookup, so the package has no dependency on
``c4_min/`` and needs no network access to build.

    python tools/vendor.py [--src /path/to/c4_release/c4_release] [--fp64-pkg ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent           # hf_release/llmvm-qwen2.5-0.5b
PKG = HERE / "llmvm_qwen05b"

# research path (relative to c4_release/c4_release) -> package module
WHOLE = {
    "c4_min/isa.py": "isa.py",
    "c4_min/byte_memory_oracle_divmod.py": "byte_memory_oracle_divmod.py",
    "c4_min/divide_radix16_feasibility.py": "divide_radix16_feasibility.py",
    "c4_min/divide_radix16_divmod.py": "divide_radix16_divmod.py",
    "c4_min/autonomous_phase_compensation.py": "autonomous_phase_compensation.py",
    "c4_min/autonomous_qwen05b_divmod_base.py": "autonomous_qwen05b_divmod_base.py",
    "c4_min/autonomous_qwen05b_divmod.py": "autonomous_qwen05b_divmod.py",
    "c4_min/autonomous_qwen05b_divmod_endpark.py": "autonomous_qwen05b_divmod_endpark.py",
    "c4_min/autonomous_qwen05b_v2_fixes.py": "autonomous_qwen05b_v2_fixes.py",
}
# from the shipped fp64 package (the compiler the corpus validator uses)
FP64 = {
    "c4vm_minflop/compiler32.py": "compiler32.py",
    "c4vm_minflop/stdlib/memory.c4": "stdlib/memory.c4",
}

CONFIG_LOOKUP = ('Qwen2Config.from_json_file(str(__import__("pathlib").Path(__file__)'
                 '.with_name("qwen2.5-0.5b.config.json")))')
RULES = [
    # the base only needs the SP_INIT constant from the big research module
    (r"^from \.nibble_pure_forward_complete import ref_interpret, SP_INIT\s*$",
     "from .byte_memory_oracle_divmod import SP_INIT  # vendored: only the constant is used"),
    # module names used by the importlib loaders
    (r'"c4_min\.', '"llmvm_qwen05b.'),
    # build from the shipped copy of the stock config: no network needed
    (r'Qwen2Config\.from_pretrained\("Qwen/Qwen2\.5-0\.5B"\)', CONFIG_LOOKUP),
]
HEADER = "# VENDORED by tools/vendor.py from {src} (sha256 {sha}). Do not edit; edit the source and re-vendor.\n"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    root = HERE.parent.parent                             # repo root
    ap.add_argument("--src", type=Path, default=root / "c4_release")
    ap.add_argument("--fp64-pkg", type=Path, default=root / "hf_release/c4-vm-minflop")
    ap.add_argument("--config", type=Path, default=None,
                    help="stock Qwen/Qwen2.5-0.5B config.json (default: keep the shipped copy)")
    a = ap.parse_args()
    PKG.mkdir(exist_ok=True)
    manifest = {}
    for rel, dst in WHOLE.items():
        raw = (a.src / rel).read_bytes()
        text = raw.decode()
        n = 0
        for pat, rep in RULES:
            text, k = re.subn(pat, lambda m, rep=rep: rep, text, flags=re.M)
            n += k
        if text.startswith('"""') or text.startswith("#!"):
            out = text                                    # keep docstring first; header goes in manifest
        else:
            out = text
        (PKG / dst).write_text(out)
        manifest[dst] = dict(source=rel, source_sha256=sha(raw), rewrites=n,
                             vendored_sha256=sha(out.encode()))
    for rel, dst in FP64.items():
        raw = (a.fp64_pkg / rel).read_bytes()
        (PKG / dst).parent.mkdir(parents=True, exist_ok=True)
        (PKG / dst).write_bytes(raw)
        manifest[dst] = dict(source="hf_release/c4-vm-minflop/" + rel, source_sha256=sha(raw),
                             rewrites=0, vendored_sha256=sha(raw))
    if a.config:
        shutil.copyfile(a.config, PKG / "qwen2.5-0.5b.config.json")
    cfg = PKG / "qwen2.5-0.5b.config.json"
    assert cfg.exists(), "missing stock config; pass --config /path/to/Qwen2.5-0.5B/config.json"
    manifest["qwen2.5-0.5b.config.json"] = dict(source="Qwen/Qwen2.5-0.5B config.json",
                                                vendored_sha256=sha(cfg.read_bytes()))
    for name in ("api.py", "sparse_io.py", "__init__.py"):
        shutil.copyfile(HERE / "handwritten" / name, PKG / name)
        manifest[name] = dict(source="handwritten/" + name,
                              vendored_sha256=sha((PKG / name).read_bytes()))
    (HERE / "vendor_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"vendored {len(manifest)} files into {PKG}")


if __name__ == "__main__":
    main()
