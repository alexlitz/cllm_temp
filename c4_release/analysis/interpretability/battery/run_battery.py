#!/usr/bin/env python3
"""run_battery.py — the broad-battery re-test harness (wave-1/2 verdicts).

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
        python analysis/interpretability/battery/run_battery.py [--quick]

Writes analysis/interpretability/battery/results/battery_results.json.
CPU-only, RSS < 2 GB, no model-build path touched (golden untouched).
"""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time

_BAT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_BAT)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402  (after CUDA_VISIBLE_DEVICES)

from analysis.interpretability.battery import (  # noqa: E402
    v1_attention, v2_patching, v3_probing, v4_gradients, v5_scale, v6_cam,
    v7_acdc_div, v8_errata)
from analysis.interpretability.battery.batteries import SEEDS  # noqa: E402

OUT_DIR = os.path.join(_BAT, "results")


def main():
    quick = "--quick" in sys.argv
    torch.set_num_threads(4)
    mods = [
        ("v1_attention", v1_attention.run),
        ("v2_patching", v2_patching.run),
        ("v3_probing", v3_probing.run),
        ("v4_gradients", v4_gradients.run),
        ("v5_scale", v5_scale.run),
        ("v6_cam", v6_cam.run),
        ("v7_acdc_div", v7_acdc_div.run),
        ("v8_errata", v8_errata.run),
    ]
    results = {}
    t_all = time.time()
    for name, fn in mods:
        t0 = time.time()
        print(f"[battery] running {name} ...", flush=True)
        results[name] = fn()
        print(f"[battery] {name} done in {time.time() - t0:.1f}s", flush=True)
        if quick:
            break
    meta = {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "seeds": SEEDS,
        "env": {"PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "C4_OPT_MAGIC_FOLD_default": "1 (ON)"},
        "wall_s": time.time() - t_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "battery_results.json")
    with open(out, "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1,
                  default=str)
    print(f"[battery] results -> {out}")
    print(f"[battery] wall {meta['wall_s']:.1f}s peak RSS "
          f"{meta['peak_rss_mb']:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
