#!/usr/bin/env python3
"""Negative controls for parallel.py's chain checks: a wrong boundary state D_1 (one memory
cell, or one register) and a wrong assumed executor state must make the chain fail; the
honest plan must pass.  Workload: the L1 `loop` compile, P=3, B=16, K=64, fp64 (or --machine)."""
import argparse, json, sys, os
sys.argv_saved = list(sys.argv)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parallel as PA


def run(machine, tamper):
    orig = PA.plan
    def plan(*a, **k):
        pl = orig(*a, **k)
        if tamper == "mem":
            r, m = pl["bounds"][0]; m = dict(m); k0 = max(m); m[k0] ^= 1; pl["bounds"][0] = (r, m)
        elif tamper == "reg":
            r, m = pl["bounds"][0]; pl["bounds"][0] = ((r[0], r[1] ^ 1, r[2], r[3]), m)
        elif tamper == "stdin":
            pl["stdin_pos"] -= 1
        return pl
    PA.plan = plan
    sys.argv = ["parallel.py", "--machine", machine, "--P", "3", "--B", "16", "--K", "64",
                "--threads", "1", "--src", "loop", "--tag", f"neg_{tamper}"]
    try:
        rc = PA.main()
    finally:
        PA.plan = orig
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--machine", default="fp64"); a = ap.parse_args()
    res = {t: run(a.machine, t) for t in ["honest", "mem", "reg", "stdin"]}
    ok = res["honest"] == 0 and all(res[t] != 0 for t in ("mem", "reg", "stdin"))
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} parallel chain negative controls [{a.machine}]: "
          + ", ".join(f"{t} rc={r}" for t, r in res.items()))
