#!/usr/bin/env python3
"""Check the JS fromhex automaton (web/doom_io.js fromhexStep, dumped by
gates/soundness_node.mjs as results/soundness_node_fromhex_table.json) against CPython's
bytes.fromhex on every string <= 5 over the 10-class alphabet.  [fix/spec-verifier-soundness]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results",
                                                        "soundness_node_fromhex_table.json")


def valid(b):
    try:
        bytes.fromhex(b.decode("ascii"))
        return True
    except ValueError:
        return False


def hx_ref(b):
    return 0 if valid(b) else 1 if valid(b + b"0") else 2


tab = json.load(open(p))
bad = [(s, h) for s, h in tab if hx_ref(bytes(s)) != h]
print(f"{len(tab)} strings, {len(bad)} mismatches", bad[:3])
print("PROOF_RESULT:", "PROVEN" if tab and not bad else "REFUTED",
      f"JS fromhexStep == bytes.fromhex on {len(tab)} strings (<= 5 chars, 10 classes)")
sys.exit(0 if tab and not bad else 1)
