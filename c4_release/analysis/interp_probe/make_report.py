"""Generate docs/INTERP_PROBING.md from the probe + steering results.
Analysis-only."""
from __future__ import annotations

import json
import os

import numpy as np

SHM = "/dev/shm/interp_probe"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "docs", "INTERP_PROBING.md")

# fits construction map (block index -> name) — read from the capture
FITS_NAMES = None


def load_fits_names():
    global FITS_NAMES
    t = np.load(os.path.join(SHM, "fits_targets.npz"), allow_pickle=True)
    FITS_NAMES = [str(x) for x in t["block_names"]]


def first_at(recs, key="lin_crossp", thresh=0.95):
    for r in recs:
        if r.get(key) is not None and r[key] >= thresh:
            return r["depth"]
    return None


def fmt(x):
    return "--" if x is None else f"{x:.3f}"


def limb_tables():
    r = json.load(open(os.path.join(SHM, "results_limb.json")))
    lines = []
    for machine in ("fp64", "fp32"):
        lines.append(f"\n### {machine}\n")
        lines.append("| dataset/var | D | chance | maj | lin crossp (PRIMARY) "
                     "| lin random | mlp crossp | mlp random | untrained | "
                     "first depth lin>=0.95 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for k, recs in r[machine].items():
            last = recs[-1]
            fa = first_at(recs)
            best = max(recs, key=lambda x: x.get("lin_crossp") or -1)
            lines.append(
                f"| {k} | {best['depth']} (best) | {fmt(best.get('chance'))} | "
                f"{fmt(best.get('majority'))} | {fmt(best.get('lin_crossp'))} | "
                f"{fmt(best.get('lin_random'))} | {fmt(best.get('mlp_crossp'))} | "
                f"{fmt(best.get('mlp_random'))} | {fmt(best.get('untrained'))} | "
                f"{fa if fa is not None else 'never'} |")
    return "\n".join(lines)


def fits_tables():
    res = json.load(open(os.path.join(SHM, "results_fits.json")))
    lines = []
    lines.append("\n### fits-0.5B (139 blocks + final norm = depths 0..139)\n")
    lines.append("| variable | K | chance | majority | first depth lin>=0.95 "
                 "(block) | acc at first | final-depth lin (block) | "
                 "lin crossp best | lin random best | mlp crossp best | "
                 "crossp-vs-random gap at final |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for v, recs in res.items():
        chance = recs[0]["chance"]
        maj = recs[0]["majority"]
        fa = first_at(recs)
        blk = FITS_NAMES[fa] if fa is not None and fa < len(FITS_NAMES) else \
            ("final-norm" if fa == len(FITS_NAMES) else "?")
        fin = recs[-1]
        fblk = FITS_NAMES[min(fin["depth"], len(FITS_NAMES) - 1)]
        lb = max(x["lin_crossp"] for x in recs)
        lrb = max(x.get("lin_random") or 0 for x in recs)
        mb = max((x.get("mlp_crossp") or 0) for x in recs)
        gap = None
        if fin.get("lin_random") is not None:
            gap = round(fin["lin_crossp"] - fin["lin_random"], 3)
        lines.append(
            f"| {v} | {len(json.dumps(recs[0]))*0+ {'op':40,'pre_pc':64,'pc_next':64,'ax_nib0':16,'ax_nib1':16,'pre_ax_nib0':16,'sp_depth':16,'stk_nib0':16}.get(v,'?')} "
            f"| {chance} | {maj} | {fa} ({blk}) | "
            f"{fmt(recs[fa]['lin_crossp']) if fa is not None else '--'} | "
            f"{fmt(fin['lin_crossp'])} ({fblk}) | {fmt(lb)} | {fmt(lrb)} | "
            f"{fmt(mb)} | {fmt(gap)} |")
    # per-depth availability table for the headline variables
    lines.append("\nPer-depth linear cross-program accuracy (selected depths):\n")
    hdr = ["depth/block"] + list(res.keys())
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for dep in range(0, len(next(iter(res.values())))):
        if dep % 4 and dep not in (135, 136, 137, 138, 139):
            continue
        name = FITS_NAMES[dep] if dep < len(FITS_NAMES) else "final-norm"
        row = [f"{dep} {name}"]
        for v, recs in res.items():
            row.append(fmt(recs[dep].get("lin_crossp")))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def steer_section():
    p = os.path.join(SHM, "steer_results.json")
    if not os.path.exists(p):
        return "(steering results missing)"
    r = json.load(open(p))
    return "```json\n" + json.dumps(r, indent=1)[:4000] + "\n```"


def main():
    load_fits_names()
    md = open(os.path.join(os.path.dirname(OUT), "INTERP_PROBING_HEAD.md")).read()
    md += "\n## Measured results\n### Limb machines (stage-ladder probes)\n"
    md += limb_tables()
    md += fits_tables()
    md += "\n## Steering (causal) validations\n"
    md += steer_section()
    open(OUT, "w").write(md)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
