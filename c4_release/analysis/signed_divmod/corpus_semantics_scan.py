"""Which corpus programs can tell signed DIV/MOD from unsigned?

For every program of the 1,096-program corpus (tests/test_suite_1000.py) this runs the
version-3 package REFERENCE interpreter (``reference_run_c``: plain Python, the
compiler32 bytecode) twice — once with the signed DIV/MOD of version 3 and once with
the version-2 unsigned DIV/MOD swapped in — and records

  * every executed DIV/MOD whose dividend or divisor is >= 2^31 (a negative int),
  * whether exit code or stdout differ between the two semantics,
  * which of the two matches the corpus' expected value.

    python3 corpus_semantics_scan.py [--shard i/n] [--out scan.json]

Reference only (no machine), so it is fast.  Prints one PROOF_RESULT line (TEST).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(REPO)
sys.path.insert(0, os.path.join(ROOT, "hf_release", "c4-vm-minflop-v3"))
sys.path.insert(0, os.path.join(REPO, "tests"))

from c4vm_minflop import isa, reference_run_c  # noqa: E402
from test_suite_1000 import generate_test_programs  # noqa: E402

M32 = 0xFFFFFFFF
S31 = 1 << 31
SIGNED = (isa.sdiv32, isa.smod32)


def udiv(v, d):
    v &= M32; d &= M32
    return (v // d) & M32 if d else 0


def umod(v, d):
    v &= M32; d &= M32
    return (v % d) & M32 if d else 0


class Counter:
    def __init__(self):
        self.n = 0
        self.neg = []

    def wrap(self, f, name):
        def g(v, d):
            self.n += 1
            if (v & M32) >= S31 or (d & M32) >= S31:
                if len(self.neg) < 8:
                    self.neg.append((name, v & M32, d & M32))
                self.neg_count = getattr(self, "neg_count", 0) + 1
            return f(v, d)
        return g


def run(src, signed):
    c = Counter()
    fd, fm = SIGNED if signed else (udiv, umod)
    isa.sdiv32, isa.smod32 = c.wrap(fd, "DIV"), c.wrap(fm, "MOD")
    try:
        r = reference_run_c(src)
    finally:
        isa.sdiv32, isa.smod32 = SIGNED
    return r, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))
    progs = generate_test_programs()
    rows, t0 = [], time.time()
    n_div = n_neg_prog = n_diff = n_exp_s = n_exp_u = 0
    for k, (src, expected, desc) in enumerate(progs):
        if k % n != i:
            continue
        rs, cs = run(src, True)
        ru, cu = run(src, False)
        exp = expected & M32
        diff = (rs.exit_code != ru.exit_code) or (rs.stdout != ru.stdout)
        negc = getattr(cs, "neg_count", 0)
        n_div += cs.n > 0
        n_neg_prog += negc > 0
        n_diff += diff
        n_exp_s += rs.exit_code == exp
        n_exp_u += ru.exit_code == exp
        if cs.n or diff:
            rows.append(dict(id=k, desc=desc, divmods=cs.n, negative_divmods=negc,
                             examples=cs.neg, signed_exit=rs.exit_code, unsigned_exit=ru.exit_code,
                             expected=exp, differ=diff))
    sel = len(range(i, len(progs), n))
    summary = dict(programs=sel, of=len(progs), shard=a.shard, with_divmod=n_div,
                   with_negative_operand=n_neg_prog, results_differ=n_diff,
                   signed_matches_expected=n_exp_s, unsigned_matches_expected=n_exp_u,
                   wall_s=round(time.time() - t0, 1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        if r["negative_divmods"] or r["differ"]:
            print("NEG/DIFF", json.dumps(r))
    if a.out:
        json.dump(dict(summary=summary, rows=rows), open(a.out, "w"), indent=1)
    ok = n_exp_s == sel
    print(f"PROOF_RESULT: {'PROVEN' if ok else 'REFUTED'} corpus semantics scan shard {a.shard}: "
          f"{sel} programs, {n_div} execute DIV/MOD, {n_neg_prog} with a negative operand, "
          f"{n_diff} differ signed vs unsigned; expected value matched signed {n_exp_s}/{sel}, "
          f"unsigned {n_exp_u}/{sel}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
