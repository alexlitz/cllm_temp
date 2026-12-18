"""The 1,096 corpus on the package reference VM under layout="default" vs layout="above_data".
*[draft — AI-written, pending review]*  docs/CLOSEOUT_2026_12_18.md §2.2 (would the default flip change outputs?)

    python analysis/closeout/heap_ptr_above_data_1096.py --pkg fp64 --out X.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PKGS = {"fp64": ("c4-vm-minflop", "c4vm_minflop"), "fp32": ("c4-vm-minflop-fp32", "c4vm_minflop_fp32"),
        "mixed": ("c4-vm-minflop-mixed", "c4vm_minflop_mixed")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="fp64")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d, mod = PKGS[a.pkg]
    sys.path.insert(0, str(ROOT / "hf_release" / d))
    sys.path.insert(0, str(ROOT / "c4_release" / "tests"))
    api = __import__(mod + ".api", fromlist=["x"])
    from test_suite_1000 import generate_test_programs
    progs = generate_test_programs()
    rows, diff, exp_ok = [], [], {"default": 0, "above_data": 0}
    for i, (src, exp, desc) in enumerate(progs):
        r = {}
        for lay in ("default", "above_data"):
            rr = api.reference_run_c(src, max_steps=2_000_000, layout=lay)
            r[lay] = (rr.stdout.hex(), rr.exit_code)
            exp_ok[lay] += rr.exit_code == (exp & 0xFFFFFFFF)
        if r["default"] != r["above_data"]:
            diff.append(dict(i=i, desc=desc, default=r["default"], above_data=r["above_data"]))
        rows.append(i)
    rep = dict(pkg=a.pkg, programs=len(progs), identical=len(progs) - len(diff), differing=diff[:50],
               exit_equals_expected=exp_ok)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "differing"}), "differing", [x["i"] for x in diff][:50])
    ok = not diff
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          f"1,096 corpus on the {a.pkg} package reference VM: stdout+exit identical under default and above_data on "
          f"{rep['identical']}/{len(progs)}; exit == expected {exp_ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
