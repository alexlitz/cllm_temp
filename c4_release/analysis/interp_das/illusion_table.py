#!/usr/bin/env python3
"""illusion_table.py — markdown tables from results/illusion.json."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "illusion.json")))
print("| construction | θ (rad) | sinθcosθ | exact IIA (floor) | GT label | C1 | C2 | C2c | restricted DAS LM / Adam (3 each) | seeded DAS: stays (LM/Adam, noise 0) | seeded, init noise 1e-6/2e-6 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in d["constructions"]:
    e = r["eval"]
    rd = r["restricted_das"]
    lm = [x for x in rd if x["opt"] == "lm"]; ad = [x for x in rd if x["opt"] == "adam"]
    def rs(L):
        return "/".join(f"{x['iia']:.2f}" for x in L)
    sd = r["seeded_das"]
    s0 = [x for x in sd if x["init_noise"] == 0.0]
    sn = [x for x in sd if x["init_noise"] > 0.0]
    stay = "/".join(f"{x['iia']:.2f}" for x in s0)
    noisy = "/".join(f"{x['iia']:.2f}" for x in sn)
    print(f"| {r['name']} | {r['theta_rad']:.3g} | {r['sin_cos']:.3g} | {r['best_iia']:.4f} ({e['floor']:.3f}) | "
          f"{e['gt_label']} | {'Y' if e['C1_flag'] else 'n'} | {'Y' if e['C2_flag'] else 'n'} | "
          f"{'Y' if e['C2c_flag'] else 'n'} | {rs(lm)} / {rs(ad)} | {stay} | {noisy} |")
print()
print("| hidden-site construction (−SCALE half) | IIA | GT label | max angle to designed unit (deg) | C1 | C2 | C2c | E_write (designed / other active / dormant) |")
print("|---|---|---|---|---|---|---|---|")
for r in d["hidden"]:
    e = r["eval"]
    W = e.get("E_write", {})
    ws = " / ".join(f"{W.get(k, float('nan')):.2f}" for k in ("designed", "active", "dormant"))
    print(f"| {r['name']} | {r['best_iia']:.4f} | {e['gt_label']} | {e.get('max_angle_deg', float('nan')):.1f} | "
          f"{'Y' if e['C1_flag'] else 'n'} | {'Y' if e['C2_flag'] else 'n'} | {'Y' if e['C2c_flag'] else 'n'} | {ws} |")
