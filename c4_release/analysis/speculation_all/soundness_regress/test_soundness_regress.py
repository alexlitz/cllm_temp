"""pytest wrapper: every counterexample found by the proof agent (branch
proof/complete-all-verify, queue jobs ca-verify-*-cex) is a regression test here.
Each script prints exactly one PROOF_RESULT line and exits 0 only when the fixed code
rejects its counterexample (and its control shows the pre-fix code accepted it).

    cd c4_release && python -m pytest -q analysis/speculation_all/soundness_regress
"""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CR = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SCRIPTS = ["label_replay.py", "io_stdout.py", "short_round.py", "fd_ext.py", "fromhex.py",
           "shim_resume.py"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_counterexample_rejected(script):
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONHASHSEED="0")
    p = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=CR, env=env,
                       capture_output=True, text=True, timeout=1800)
    last = [ln for ln in p.stdout.splitlines() if ln.startswith("PROOF_RESULT:")]
    assert p.returncode == 0 and last and last[-1].startswith("PROOF_RESULT: PROVEN"), \
        (p.stdout[-2000:], p.stderr[-2000:])
