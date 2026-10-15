# summarize.py — pull the headline numbers out of /dev/shm/sae_results/*.json.
import json
from collections import defaultdict

R = json.load(open("/dev/shm/sae_results/sweep.json"))


def curve(site, norm, method_substr, metric="frac_aligned"):
    pts = defaultdict(list)
    for r in R["results"]:
        if r["site"] == site and r["norm"] == norm and method_substr in r["method"]:
            pts[r["K"]].append(r[metric])
    return {k: (sum(v) / len(v), len(v)) for k, v in sorted(pts.items())}


print("== ALIGNMENT CURVES (mean over seeds; x1 site) ==")
for site, norm in (("x1", False), ("x1", True), ("h", False), ("h", True)):
    for m in ("sae_l1", "sae_topk", "nmf", "aa"):
        c = curve(site, norm, m)
        if c:
            print(f"{site}{'/std' if norm else '':8s} {m:9s} "
                  + "  ".join(f"K{k}:{v[0]:.2f}" for k, v in c.items()))

print("\n== DEAD-ATOM FRACTION (sae_l1, seed0, c=1.0) ==")
for site, norm in (("x1", False), ("x1", True), ("h", False), ("h", True)):
    row = []
    for r in R["results"]:
        if (r["site"] == site and r["norm"] == norm
                and r["method"].startswith("sae_l1") and r["method"].endswith("s0")
                and abs(float(r["method"].split("_")[2].rstrip("s0_")) - 1.0) < 1e-6):
            row.append((r["K"], r["dead_atoms"] / r["K"]))
    # fall back: just list all seed0 rows
    row2 = [(r["K"], r["dead_atoms"] / r["K"]) for r in R["results"]
            if r["site"] == site and r["norm"] == norm
            and r["method"].startswith("sae_l1") and r["method"].endswith("s0")]
    print(f"{site}{'/std' if norm else '':8s} " + "  ".join(f"K{k}:{d:.2f}" for k, d in row2))

print("\n== PER-UNIT BEST CORR at x1/std K=512 (sae_l1 c0.3 s0), by family ==")
fam_stats = defaultdict(list)
for r in R["results"]:
    if (r["site"] == "x1" and r["norm"] and r["K"] == 512
            and r["method"] == "sae_l1_0.325346_s0"):
        for nm, pu in r["per_unit"].items():
            fam_stats[pu["family"]].append((nm, pu["corr"], pu["tiny"], pu["dir_cos"]))
for fam, lst in fam_stats.items():
    al = sum(1 for _, c, _, _ in lst if c >= 0.95)
    print(f"  {fam:10s}: {al}/{len(lst)} aligned; "
          + ", ".join(f"{n}={c:.2f}" for n, c, _, _ in sorted(lst, key=lambda x: -x[1])[:6]))

print("\n== TINY UNITS across ALL runs: ever aligned? ==")
n_tiny_runs = 0
tiny_al = []
for r in R["results"]:
    if r["n_tiny"] and r["tiny_aligned"] is not None:
        n_tiny_runs += 1
        tiny_al.append(r["tiny_aligned"])
print(f"  runs with tiny units: {n_tiny_runs}; max tiny-alignment anywhere = "
      f"{max(tiny_al) if tiny_al else 0:.3f}; mean = "
      f"{sum(tiny_al)/len(tiny_al) if tiny_al else 0:.3f}")

print("\n== NMF / AA rows (bake-off) ==")
for r in R["results"]:
    if r["method"] in ("nmf", "aa"):
        print(f"  {r['site']}{'/std' if r['norm'] else ''} K={r['K']} {r['method']}: "
              f"fvu={r['fvu']:.3f} L0={r['l0']:.1f} al={r['frac_aligned']:.2f} "
              f"ded={r['frac_dedicated']:.2f} dir={r['frac_diralign']:.2f}")
