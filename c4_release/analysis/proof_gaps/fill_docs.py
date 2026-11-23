#!/usr/bin/env python3
"""fill_docs.py — refresh the generated sections of the ledger / gaps docs from the queue."""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
T = os.path.join(HERE, "ledger_queue_table.py")


def run(*a):
    return subprocess.check_output([sys.executable, T, *a], text=True).rstrip()


def put(path, key, body):
    p = os.path.join(ROOT, path)
    s = open(p).read()
    s = re.sub(rf"<!-- BEGIN {key} -->.*?<!-- END {key} -->",
               lambda m: f"<!-- BEGIN {key} -->\n{body}\n<!-- END {key} -->", s, flags=re.S)
    open(p, "w").write(s)


put("docs/PROOF_LEDGER_2026_11_23.md", "QUEUE", run())
put("docs/PROOF_LEDGER_2026_11_23.md", "COUNTS",
    "Queue jobs by target × verdict:\n\n| target | verdict | jobs |\n|---|---|---|\n" + run("--counts"))
put("docs/PROOF_COVERAGE_GAPS.md", "VERDICTS", run("--prefix", "gaps-"))
print("filled")
