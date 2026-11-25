#!/usr/bin/env python3
"""Run the own-forward self-emulation gate (c4_min.ownforward.gen_emulator) against a
chosen fp64 package directory instead of the hard-wired hf_release/c4-vm-minflop.

The package's modules are imported FIRST from --pkg, so gen_emulator's own
sys.path.insert of the v1 directory cannot take effect (module cache wins); the
script asserts that every c4vm_minflop module came from --pkg and reports whether
the SP/BP wrap cell is present.

    PYTHONHASHSEED=0 python3 ownforward_on_pkg.py --pkg <dir> [--only divide]

Ends with one line: PROOF_RESULT: PROVEN|REFUTED <summary> (TEST job).
"""
import os
import runpy
import sys

args = sys.argv[1:]
pkg = os.path.abspath(args[args.index("--pkg") + 1])
rest = [a for i, a in enumerate(args) if a != "--pkg" and (i == 0 or args[i - 1] != "--pkg")]
sys.path.insert(0, pkg)
import c4vm_minflop                                          # noqa: E402
import c4vm_minflop.isa, c4vm_minflop.api, c4vm_minflop.abi  # noqa: E402,F401
import c4vm_minflop.fp64_whole as FW                         # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "..")))      # c4_release/
mods = {n: getattr(m, "__file__", "") for n, m in sys.modules.items() if n.startswith("c4vm_minflop")}
assert all(f.startswith(pkg) for f in mods.values() if f), mods
wrap = hasattr(FW.Fp64WholeFullISAVM, "_wrap_ptr_candidates")
print(f"package {pkg}  wrap_cell={wrap}  modules={len(mods)}", flush=True)

sys.argv = ["gen_emulator", *rest]
try:
    runpy.run_module("c4_min.ownforward.gen_emulator", run_name="__main__")
    rc = 0
except SystemExit as e:
    rc = int(e.code or 0)
mods2 = {n: getattr(m, "__file__", "") for n, m in sys.modules.items() if n.startswith("c4vm_minflop")}
assert all(f.startswith(pkg) for f in mods2.values() if f), mods2
tag = f"own-forward gate {' '.join(rest) or '(default battery)'} on {os.path.basename(pkg)} (wrap_cell={wrap})"
print(f"PROOF_RESULT: {'PROVEN' if rc == 0 else 'REFUTED'} (TEST) {tag}: exit {rc}")
sys.exit(rc)
