#!/usr/bin/env python3
"""Run a release package's own tests from a CLEAN copy, with no research-repo imports.

The clean copy is a `git archive` export of the package directory (committed state only).
Every command runs under an isolated interpreter (a venv whose only extra path is the
base site-packages directory, added WITHOUT processing its .pth files, so the repo's
editable install is invisible), PYTHONPATH unset, user site disabled, cwd = package dir.
After each command, every imported module's file is checked: anything outside the
package dir, the stdlib or site-packages fails the run.

    python3 run_pkg_tests.py --pkg <clean package dir> --venv <venv> \
        --step "pytest tests/test_corpus.py -q" --step "script example.py" [--gpu-wait-mb 6000]

Ends with exactly one line: PROOF_RESULT: PROVEN|REFUTED|INCONCLUSIVE <summary>
(this is a TEST job: PROVEN means every step passed).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

AUDIT = r'''
import atexit, json, os, runpy, sys
mode, out = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
def _audit():
    files = sorted({getattr(m, "__file__", None) or "" for m in list(sys.modules.values())})
    json.dump([f for f in files if f], open(out, "w"))
atexit.register(_audit)
if mode == "pytest":
    import pytest
    rc = pytest.main(args)
    _audit()
    os._exit(int(rc))
else:
    sys.argv = args
    sys.path[0] = os.path.dirname(os.path.abspath(args[0]))   # as `python <script>` does
    runpy.run_path(args[0], run_name="__main__")
'''


def wait_gpu(need_mb: int) -> str:
    while True:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
            best = max(((int(f), i.strip()) for i, f in
                        (l.split(",") for l in out.strip().splitlines())), default=(0, ""))
            if best[0] >= need_mb:
                print(f"GPU {best[1]} has {best[0]} MiB free", flush=True)
                return best[1]
            print(f"waiting for {need_mb} MiB free GPU memory (best {best})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print("nvidia-smi failed:", exc, flush=True)
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--venv", required=True)
    ap.add_argument("--step", action="append", required=True,
                    help='"pytest <args>" or "script <file> <args>"')
    ap.add_argument("--gpu-wait-mb", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--report", default="")
    a = ap.parse_args()

    pkg = Path(a.pkg).resolve()
    py = str(Path(a.venv) / "bin" / "python")
    base = sys.base_prefix
    allowed = [str(pkg), base, str(Path(a.venv).resolve())]
    forbidden_markers = ["/Documents/misc/", "/c4_wt/", "/.claude/worktrees/"]
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV")}
    env.update(PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    if a.gpu_wait_mb:
        env["CUDA_VISIBLE_DEVICES"] = wait_gpu(a.gpu_wait_mb)
    audit_py = pkg.parent / f".audit_{os.getpid()}.py"
    audit_py.write_text(AUDIT)

    results = []
    for i, step in enumerate(a.step):
        kind, *rest = shlex.split(step)
        out = pkg.parent / f".audit_{os.getpid()}_{i}.json"
        cmd = [py, str(audit_py), "pytest" if kind == "pytest" else "script", str(out), *rest]
        t0 = time.time()
        print(f"=== step {i}: {step}", flush=True)
        rc = subprocess.run(cmd, cwd=pkg, env=env).returncode
        dt = time.time() - t0
        bad_imports = []
        if out.exists():
            for f in json.load(open(out)):
                if not os.path.isabs(f) or f == str(audit_py):
                    continue      # torch pseudo-modules ('_classes.py') and the audit shim
                if any(m in f for m in forbidden_markers) or not any(f.startswith(p) for p in allowed):
                    bad_imports.append(f)
            out.unlink()
        else:
            bad_imports.append("<no import audit written>")
        ok = rc == 0 and not bad_imports
        results.append(dict(step=step, rc=rc, seconds=round(dt, 1), ok=ok, bad_imports=bad_imports))
        print(f"=== step {i}: rc={rc} {dt:.0f}s bad_imports={bad_imports[:5]}", flush=True)
    audit_py.unlink()
    if a.report:
        json.dump(dict(pkg=str(pkg), results=results), open(a.report, "w"), indent=1)
    n_ok = sum(r["ok"] for r in results)
    summ = "; ".join(f"[{r['step']}] rc={r['rc']} {r['seconds']}s" for r in results)
    if n_ok == len(results):
        print(f"PROOF_RESULT: PROVEN (TEST) {pkg.name}: {n_ok}/{len(results)} steps pass from a clean copy, no repo imports; {summ}")
        sys.exit(0)
    first = next(r for r in results if not r["ok"])
    print(f"PROOF_RESULT: REFUTED (TEST) {pkg.name}: {n_ok}/{len(results)} pass; first failure {first}")
    sys.exit(1)


if __name__ == "__main__":
    main()
