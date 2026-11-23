#!/usr/bin/env python3
r"""rerun_nov13.py — regenerate a Nov-13 proof artifact on the CURRENT sources and
judge it (queue wrapper; the Nov-13 scripts print no PROOF_RESULT line).

  --which deployed   analysis/interp_deployed/proof_deployed.py --full  (W0-W7, fp64 machine)
  --which limbs      analysis/interp_fp32limb/proof_limbs.py            (L0-L14 + W, fp32 limb)

Both scripts import the RESEARCH sources; drift_check.py is run first and must
confirm every step-path package module equals its research source modulo the
vendoring import rewrite (otherwise the regenerated artifact would not be about
the shipped package -> INCONCLUSIVE).

Verdicts:
  deployed -> REFUTED if any 'violations' counter is non-zero, a candidate lane is
              non-finite, or W1 proves fewer lemmas than Nov-13; otherwise
              INCONCLUSIVE (zero violations) because W2b/W2e/W4/W7 are sampled
              batteries by construction — the artifact as a whole is not a proof.
  limbs    -> PROVEN iff the script's own ok == True (all lemmas pass).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", ".."))
ANA = os.path.join(R, "analysis")


def nz(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float)):
        return x != 0
    if isinstance(x, (list, dict)):
        return len(x) != 0
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["deployed", "limbs"])
    args = ap.parse_args()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    d = subprocess.run([sys.executable, os.path.join(HERE, "drift_check.py")], cwd=R, env=env,
                       capture_output=True, text=True)
    print(d.stdout[-3000:], d.stderr[-1500:])
    dj = json.load(open(os.path.join(HERE, "results", "drift_check.json")))
    if not dj.get("source_identity_ok"):
        print("PROOF_RESULT: INCONCLUSIVE package modules differ from research sources; "
              "a research-source artifact would not describe the shipped package")
        return 2
    if args.which == "deployed":
        old = json.load(open(os.path.join(ANA, "interp_deployed", "results", "deployed_proof_full.json")))
        p = subprocess.run([sys.executable, os.path.join(ANA, "interp_deployed", "proof_deployed.py"),
                            "--full"], cwd=R, env=env)
        if p.returncode != 0:
            print(f"PROOF_RESULT: INCONCLUSIVE proof_deployed.py exited {p.returncode}")
            return 2
        new = json.load(open(os.path.join(ANA, "interp_deployed", "results", "deployed_proof_full.json")))
        bad = []
        for sec, v in new.items():
            if not isinstance(v, dict):
                continue
            for k, x in v.items():
                if "violations" in k and nz(x):
                    bad.append(f"{sec}.{k}={x}")
        if new.get("W3", {}).get("candidates_all_finite") is False:
            bad.append("W3 non-finite candidate lane")
        if new.get("W1", {}).get("n_proven", 0) < old.get("W1", {}).get("n_proven", 0):
            bad.append(f"W1 n_proven {new['W1'].get('n_proven')} < Nov-13 {old['W1'].get('n_proven')}")
        if bad:
            print(f"PROOF_RESULT: REFUTED regenerated deployed_proof_full has violations: {bad[:10]}")
            return 1
        print("PROOF_RESULT: INCONCLUSIVE deployed_proof --full regenerated on current sources: 0 violations "
              f"in every section, W1 {new['W1'].get('n_proven')}/{new['W1'].get('n_total')}, W2d eps_r="
              f"{new.get('W2d', {}).get('eps_r')}; artifact mixes exhaustive parts with sampled batteries "
              "(W2b mid-k, W2e, W4, W7), so it is not a proof as a whole")
        return 2
    out = os.path.join(ANA, "interp_fp32limb", "results", "proof_limbs.json")
    p = subprocess.run([sys.executable, os.path.join(ANA, "interp_fp32limb", "proof_limbs.py"),
                        "--json", out], cwd=R, env=env)
    j = json.load(open(out))
    if p.returncode != 0 or not j.get("ok"):
        failed = [k for k, v in j.get("results", {}).items() if not v.get("ok", True)]
        print(f"PROOF_RESULT: REFUTED proof_limbs on current sources: rc={p.returncode} failed={failed}")
        return 1
    print("PROOF_RESULT: PROVEN proof_limbs.py (Nov-13 W-A6: L0-L14 + W) re-run on current sources, "
          "which equal the shipped fp32 package modulo vendored imports (drift_check): ALL lemmas pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
