#!/usr/bin/env python3
r"""Run analysis/proof_05b_radix16/ses_z3.py unchanged except for ONE access: the S1 lemma reads
`out[VAL + k - 1]`, which raises KeyError when no unit writes that VALID channel (the
unit-wise `trained` composition REMOVES every divide unit that missed its local check). The
big-stage lemma of the same script already reads `out.get(VAL + k - 1, [])` (a channel with
no writer is 0); this wrapper applies the same convention to S1, so a removed writer shows
up as a SAT counterexample (REFUTED) instead of a crash. On weights where every channel has
a writer (canonical, diag) the two accesses are identical.

*[draft — AI-written, pending review]*
"""
import os
import sys

SES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "analysis", "proof_05b_radix16",
                   "ses_z3.py")
SES = os.path.abspath(SES)
src = open(SES).read()
old = "to_z3(out[VAL + k - 1], zv, bad)"
assert src.count(old) == 1, src.count(old)
src = src.replace(old, "to_z3(out.get(VAL + k - 1, []), zv, bad)")
sys.path.insert(0, os.path.dirname(SES))
sys.argv = [SES] + sys.argv[1:]
os.chdir(os.path.dirname(SES))
exec(compile(src, SES, "exec"), {"__name__": "__main__", "__file__": SES})
