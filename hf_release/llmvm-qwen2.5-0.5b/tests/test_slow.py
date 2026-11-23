"""Slow gates (not run when this package was prepared; a GPU is strongly advised).

    PYTHONHASHSEED=0 python -m pytest tests/test_slow.py -m slow -q

* ``test_battery``: the build's own program battery (immediates, stack, arithmetic incl.
  32-bit carries, compares, bitwise, shifts, DIV/MOD, loads/stores, calls) through the
  plain greedy loop, every frame compared with the reference.
* ``test_corpus_sample``: the 88-program C sample (tests/corpus_sample.json) through
  ``compile_c`` + the same loop.  Programs the standalone adapter cannot express are
  reported as skipped, never as passes.

The published numbers for these gates come from the research validators, whose reports
are cited in the README; this file is the package-side way to re-run them.
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from llmvm_qwen05b import api  # noqa: E402

SPARSE = os.path.join(HERE, "weights", "llmvm_qwen05b.sparse.npz")
DEVICE = os.environ.get("LLMVM_DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def model():
    return api.load_sparse(SPARSE, device=DEVICE)


@pytest.mark.slow
def test_battery(model):
    programs = api._M._programs()
    bad = {}
    for name, code in programs.items():
        r = api.check(model, code, max_steps=64)
        if not r["exact"]:
            bad[name] = r["first_bad"] or dict(frames=r["frames"], steps=r["steps"], halted=r["halted"])
    assert not bad, bad


@pytest.mark.slow
def test_corpus_sample(model):
    sample = json.load(open(os.path.join(HERE, "tests", "corpus_sample.json")))
    passed, skipped, bad = 0, [], []
    for p in sample:
        try:
            code = api.compile_c(p["src"])
        except ValueError as exc:
            skipped.append((p["id"], str(exc)))
            continue
        try:
            r = api.check(model, code, max_steps=int(os.environ.get("LLMVM_MAX_STEPS", "900")))
        except ValueError as exc:                 # exceeds the context window
            skipped.append((p["id"], str(exc)))
            continue
        if r["exact"] and r["exit_code"] == (p["expected"] & 0xFFFFFFFF):
            passed += 1
        else:
            bad.append((p["id"], r["first_bad"]))
    print(f"corpus sample: {passed} passed, {len(skipped)} skipped, {len(bad)} failed of {len(sample)}")
    assert not bad, bad
