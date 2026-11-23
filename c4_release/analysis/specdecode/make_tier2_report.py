#!/usr/bin/env python3
"""Render the measured tier-2 tables from the result JSONs (no hand-copied numbers)."""
import glob
import json
import os

H = os.path.dirname(os.path.abspath(__file__))


def L(name):
    p = os.path.join(H, name)
    return json.load(open(p)) if os.path.exists(p) else None


def util(c):
    if not c or "gpus" not in c:
        return "-"
    g = [x for x in c["gpus"] if x.startswith("1,")]
    return (g[0].split(",")[1].strip() + "% util, " + g[0].split(",")[2].strip()
            + " MiB used, " + str(c.get("compute_apps")) + " procs") if g else "-"


out = []
out.append("| machine | device | pass | mode | B | K | accepted | div | verify acc/s | e2e acc/s | ms/step | GPU-1 contention at launch |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for f in sorted(glob.glob(os.path.join(H, "results_tier2_bench_*.json"))):
    if "smoke" in f:
        continue
    for r in json.load(open(f)):
        r["run"] = "2" if "rerun" in os.path.basename(f) else "1"
        rows.append(r)
rows.sort(key=lambda r: (r["machine"], r["device"], r["B"], r["K"], r["run"], r["mode"]))
for r in rows:
    out.append(f"| {r['machine']} | {r['device']} | {r['run']} | {r['mode']} | {r['B']} | {r['K']} | "
               f"{r['accepted']:,} | {r['divergences']} | {r['accepted_per_s_verify']:,.0f} | "
               f"{r['accepted_per_s_e2e']:,.0f} | {r['ms_per_machine_step']:.2f} | {util(r['contention'])} |")
out.append("")
out.append("| corpus run (1,096 programs) | programs accepted | steps exact | div | verify acc/s | notes |")
out.append("|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(H, "results_tier2_corpus_*.json"))):
    if "part" in f:
        continue
    s = json.load(open(f))["summary"]
    name = os.path.basename(f)[len("results_tier2_corpus_"):-5]
    if "matched_steps" in s:
        out.append(f"| {name} (STOCK step(), own CAM, B=1) | {s['programs_accepted']}/{s['programs']} | "
                   f"{s['matched_steps']:,}/{s['total_steps']:,} | {s['total_steps'] - s['matched_steps']} | "
                   f"{s['steps_per_s']:,.0f} steps/s | serial |")
    else:
        mc = s.get("memcheck")
        note = (f"memcheck {mc['segments_checked']} segs / {mc['cells_compared']:,} cells / "
                f"{mc['bad_segments']} bad" if mc else util(s.get("contention")))
        out.append(f"| {name} | {s['programs_accepted']}/{s['programs']} | "
                   f"{s['accepted_steps']:,}/{s['total_steps']:,} | {s['divergent_steps']} | "
                   f"{s['accepted_per_s_verify']:,.0f} | {note} |")
parts = sorted(glob.glob(os.path.join(H, "results_tier2_corpus_fp32_stock_part*.json")))
if parts:
    ss = [json.load(open(p))["summary"] for p in parts]
    out.append(f"| fp32_stock ({len(parts)} parallel slices; STOCK step(), own CAM, B=1) | "
               f"{sum(s['programs_accepted'] for s in ss)}/{sum(s['programs'] for s in ss)} | "
               f"{sum(s['matched_steps'] for s in ss):,}/{sum(s['total_steps'] for s in ss):,} | "
               f"{sum(s['total_steps'] - s['matched_steps'] for s in ss)} | "
               f"{sum(s['total_steps'] for s in ss) / max(s['wall_s'] for s in ss):,.0f} steps/s aggregate | "
               f"per-slice {min(s['steps_per_s'] for s in ss):.0f}-{max(s['steps_per_s'] for s in ss):.0f} steps/s |")
out.append("")
g = L("results_bridge_gate_corpus.json")
if g:
    s = g["summary"]
    out.append(f"Bridge gate (from boot, no reseeding): {s['programs_equivalent']}/{s['programs']} programs, "
               f"{s['exact_steps']:,}/{s['total_steps']:,} steps state-exact; AX plain-identical on "
               f"{s['steps_ax_plain_identical']:,} steps, stack-address-isomorphic on "
               f"{s['steps_ax_stack_addr_isomorphic']:,}; diverged-first-op histogram {s['diverged_first_op_histogram']}.")
c = L("results_bridge_corpus_cpu.json")
if c:
    s = c["summary"]
    out.append(f"Cell as verifier, corpus: {s['programs_accepted']}/{s['programs']} programs, "
               f"{s['accepted_steps']:,}/{s['total_steps']:,} steps, {s['accepted_per_s_verify']:,.0f} verify acc/s.")
out.append("")
out.append("| compact cell as verifier | device | B | K | accepted | div | verify acc/s | us/lane-step |")
out.append("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(H, "results_bridge_bench_*.json"))):
    for r in json.load(open(f)):
        out.append(f"| {r['program']} | {r['device']} | {r['B']} | {r['K']} | {r['accepted']:,} | "
                   f"{r['divergences']} | {r['accepted_per_s_verify']:,.0f} | {r['us_per_lane_step']:.1f} |")
print("\n".join(out))
