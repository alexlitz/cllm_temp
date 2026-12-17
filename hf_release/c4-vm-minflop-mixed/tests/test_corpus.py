"""Byte-exact gate: the fp32-limb min-flop machine vs the expected value and the
reference c4 interpreter, over 2 programs from every cluster of the 1,096-program
corpus (the same 88-program sample as the fp64 sibling repo).

    PYTHONHASHSEED=0 python tests/test_corpus.py      (or: pytest tests/)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from c4vm_minflop_mixed import run_c, reference_run_c  # noqa: E402

M32 = 0xFFFFFFFF
SAMPLE = json.load(open(os.path.join(os.path.dirname(__file__), "corpus_sample.json")))


def check(p):
    r = run_c(p["src"])
    ref = reference_run_c(p["src"])
    exp = p["expected"] & M32
    return r.halted and r.exit_code == exp == ref.exit_code and r.stdout == ref.stdout, r, ref


def test_corpus_sample():
    bad = []
    for p in SAMPLE:
        ok, r, ref = check(p)
        if not ok:
            bad.append((p["desc"], r.exit_code, ref.exit_code, p["expected"] & M32))
    assert not bad, bad


if __name__ == "__main__":
    n_ok = 0
    for p in SAMPLE:
        ok, r, ref = check(p)
        n_ok += ok
        if not ok:
            print(f"FAIL {p['desc']}: minflop-fp32={r.exit_code} ref={ref.exit_code} "
                  f"expected={p['expected'] & M32}")
    print(f"{n_ok}/{len(SAMPLE)} byte-exact")
    sys.exit(0 if n_ok == len(SAMPLE) else 1)
