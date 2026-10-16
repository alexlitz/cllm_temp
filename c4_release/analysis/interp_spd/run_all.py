#!/usr/bin/env python3
"""Reproduce the whole INTERP_SPD experiment (CPU, fp64; ~1.5 h at 4x3 threads).

  PYTHONHASHSEED=0 python analysis/interp_spd/run_all.py

1. substrate checks (MLP inert for the SAE readout; bus readout byte-exact;
   READ-head per-matrix knockouts) + zero-patch ACDC gold circuits
2. S1 protocol sweep (S1-noZD: norm x p x C x 3 seeds = 24 runs) + arms
   (ulp / plain-MSE / random-init / b_i 1e-4 / b_i 1e-2 / full MLP with the zd
   triple; 3 seeds each = 18 runs)
3. S2 READ-head sweep (norm x loss x p x C x 3 seeds = 48 runs)
4. mechanism read-out of one decomposition (mech.py) + summary tables
Scratch: /dev/shm/wave3_spd/ ; compact results: analysis/interp_spd/results/.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def sh(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([PY, *args], check=True, cwd=os.path.dirname(os.path.dirname(HERE)))


if __name__ == "__main__":
    sh(os.path.join(HERE, "substrate.py"))
    sh(os.path.join(HERE, "run_s1.py"), "--sweep", "--variants", "--procs", "4")
    sh(os.path.join(HERE, "run_s2.py"), "--sweep", "--procs", "4")   # 48 runs
    for init, seeds in (("svd", (0, 1, 2)), ("rand", (0, 1))):
        for s in seeds:
            os.environ.update(SEED=str(s), INIT=init)
            sh(os.path.join(HERE, "mech.py"))
            sh(os.path.join(HERE, "mech_groups.py"))
    os.environ.update(SEED="0", INIT="svd_untrained")
    sh(os.path.join(HERE, "mech_groups.py"))
    sh(os.path.join(HERE, "summarize.py"))
