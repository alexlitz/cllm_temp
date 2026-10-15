#!/usr/bin/env python3
"""run_all.py — run every wave-2 interpretability experiment in order."""
import runpy, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
EXPS = ["exp7_edge_patching", "exp13_magnitude_pruning", "exp11_depth_scan",
        "exp9_trace_probing", "exp8_causal_scrubbing",
        "exp10_dictionary_bakeoff", "exp12_cam_counterfactuals",
        "exp14_attention_faithfulness"]

for e in EXPS:
    print(f"\n{'='*88}\n# {e}\n{'='*88}", flush=True)
    runpy.run_path(os.path.join(HERE, e + ".py"), run_name="__main__")
