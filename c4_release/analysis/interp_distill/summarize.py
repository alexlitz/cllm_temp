#!/usr/bin/env python3
"""summarize.py — turn results/*.json into the INTERP_DISTILL.md tables.

Usage: python -m analysis.interp_distill.summarize [--W 8 16 32]
Prints markdown fragments to stdout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from .alu import OPS

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def curve_table(tag):
    d = json.load(open(os.path.join(RES, f"curve_{tag}.json")))
    pts = d["points"]
    cfg = d["config"]
    lines = [f"### learning curve {tag} "
             f"(W={cfg['W']}, d={cfg['d_model']}, steps={cfg['steps']}, "
             f"train={d['train_n']}, params={d['params']}, "
             f"wall={round(d['wall_s'])}s, grokking_step={d['grokking_step']})",
             "", "| step | train loss | val exact | val digit |",
             "|---|---|---|---|"]
    keep = [p for p in pts if p["step"] in
            (1, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000, 50000,
             60000, 80000, 100000)] or pts[::max(1, len(pts) // 12)]
    for p in keep:
        lines.append(f"| {p['step']} | {p['loss']:.4f} | "
                     f"{p['val_exact']:.4f} | {p['val_digit']:.4f} |")
    fin = d["final"]
    lines += ["", "**final per-op byte-exact (held-out)**", "",
              "| op | val | uniform | edges | band_a | band_b |", "|---|---|---|---|---|---|"]
    for op in OPS:
        row = [fin[s].get(op) for s in
               ("val", "test_uniform", "test_edges", "band_a", "band_b")]
        lines.append("| " + op + " | " + " | ".join(
            f"{v:.4f}" if isinstance(v, float) else "—" for v in row) + " |")
    lines.append("| **all** | " + " | ".join(
        f"**{fin[s]['exact']:.4f}**" for s in
        ("val", "test_uniform", "test_edges", "band_a", "band_b")) + " |")
    return "\n".join(lines)


def shift_table(tag):
    d = json.load(open(os.path.join(RES, f"shift_{tag}.json")))
    lines = [f"### shift {tag}", "",
             "| split | exact | | per-op detail |", "|---|---|---|---|"]
    for s, v in d.items():
        per = " ".join(f"{o}:{v[o]:.3f}" for o in OPS
                       if isinstance(v.get(o), float))
        lines.append(f"| {s} | {v['exact']:.4f} | | {per} |")
    return "\n".join(lines)


def ablation_table(tag, topn=12):
    d = json.load(open(os.path.join(RES, f"ablation_{tag}.json")))
    z = [u for u in d["units"] if u["mode"] == "zero" and u.get("brk") is not None]
    m = [u for u in d["units"] if u["mode"] == "mean" and u.get("brk") is not None]
    nb = sum(1 for u in z if u["brk"] > 0.02)
    nbm = sum(1 for u in m if u["brk"] > 0.02)
    lines = [f"### ablation {tag} (base exact {d['base_exact']:.4f}, "
             f"{len(z)} units zero-ablated, {nb} with excess break >2%; "
             f"mean-ablation: {nbm} of {len(m)} with >2%)", ""]
    top = sorted(z, key=lambda u: -u["brk"])[:topn]
    lines += ["top zero-ablated units (excess break = base-correct rows newly wrong):",
              "", "| unit | layer | idx | excess break | dominant op (break) | "
              "top selectivity |", "|---|---|---|---|---|---|"]
    for u in top:
        bpo = u["break_per_op"]
        dom = max(bpo, key=bpo.get) if bpo else "—"
        sel = u.get("selectivity", {})
        tops = sorted(sel.items(), key=lambda kv: -kv[1])[:2]
        tops = ", ".join(f"{k}={v:.2f}" for k, v in tops)
        lines.append(f"| {u['kind']} | {u['layer']} | {u['unit']} | "
                     f"{u['brk']:.3f} | {dom} "
                     f"({bpo.get(dom, 0):.2f}) | {tops} |")
    # per-op census of causal units
    import collections
    cnt = collections.Counter()
    for u in z:
        for op, v in u["break_per_op"].items():
            if v > 0.05:
                cnt[op] += 1
    lines += ["", "units whose zero-ablation newly-breaks >5% of an op's "
              "base-correct rows: " + ", ".join(
                  f"{op}:{c}" for op, c in cnt.most_common())]
    hp = d.get("head_probe", [])
    if hp:
        lines += ["", "head carry probes (carry-in c_1, ADD rows, ridge on the "
                  "head's own pre-proj output):",
                  "", "| layer | head | R^2 eval | AUC |", "|---|---|---|---|"]
        for h in hp:
            auc = f"{h['auc']:.3f}" if h.get("auc") is not None else "—"
            lines.append(f"| {h['layer']} | {h['head']} | "
                         f"{h['r2_eval']:.3f} | {auc} |")
    return "\n".join(lines)


def probe_table(tag, min_r2=0.9, max_rows=60):
    rows = json.load(open(os.path.join(RES, f"probe_{tag}.json")))
    const = [r for r in rows if r.get("const")]
    var = [r for r in rows if not r.get("const") and r.get("r2_eval") is not None]
    lines = [f"### probes {tag}: {len(rows)} records "
             f"({len(const)} constant-target CONST, {len(var)} with R^2)", ""]
    # best site per (op, target)
    best = {}
    for r in var:
        key = (r["op"], r["target"])
        if key not in best or r["r2_eval"] > best[key]["r2_eval"]:
            best[key] = r
    strong = [(k, v) for k, v in best.items() if v["r2_eval"] >= min_r2]
    weak = [(k, v) for k, v in best.items() if v["r2_eval"] < min_r2]
    lines += [f"targets with best-site R^2 >= {min_r2}: {len(strong)} / "
              f"{len(best)}", ""]
    sel_ops = ["ADD", "SUB", "EQ", "LT", "DIV", "MOD", "MUL", "ANY"]
    lines += ["| op | target | best site | R^2 train | R^2 eval | AUC | nunique |",
              "|---|---|---|---|---|---|---|"]
    shown = 0
    for op in sel_ops:
        for (o, t), v in sorted(strong, key=lambda kv: -kv[1]["r2_eval"]):
            if o != op or shown >= max_rows:
                continue
            auc = f"{v['auc']:.3f}" if v.get("auc") is not None else ""
            lines.append(f"| {o} | {t} | {v['site']}@{v['pos']} | "
                         f"{v['r2_train']:.3f} | {v['r2_eval']:.3f} | {auc} | "
                         f"{v['nunique']} |")
            shown += 1
    lines += ["", f"weaker targets (best R^2 < {min_r2}): "
              + ", ".join(f"{o}:{t}={v['r2_eval']:.2f}"
                          for (o, t), v in sorted(
                              weak, key=lambda kv: -kv[1]["r2_eval"])[:20])
              + (" ..." if len(weak) > 20 else "")]
    if const:
        from collections import Counter
        cc = Counter((r["op"], r["target"]) for r in const)
        lines += ["", "constant targets (reported CONST, no R^2): "
                  + ", ".join(f"{o}:{t}" for (o, t) in sorted(cc))]
    return "\n".join(lines)


def scrub_table(tag):
    hyps = json.load(open(os.path.join(RES, f"scrub_{tag}.json")))
    lines = [f"### scrubbing {tag} (mid site unless noted; retention = "
             "byte-exact match of x's result at the target positions after "
             "conditionally-resampling the patched positions from a matched "
             "partner)", "",
             "| hypothesis | matched on / note | n | retention | baseline |",
             "|---|---|---|---|---|"]
    for h in hyps:
        if "retention" in h:
            bb = h.get("baseline_same_rows")
            lines.append(f"| {h['name']} | {h['note']} | {h['n']} | "
                         f"{h['retention']:.4f} | "
                         f"{bb:.4f}" if isinstance(bb, float) else
                         f"| {h['name']} | {h['note']} | {h['n']} | "
                         f"{h['retention'] if h['retention'] is None else round(h['retention'],4)} | — |")
            if "retention_by_bucket" in h:
                lines[-1] = lines[-1].rstrip(" |") + " " + str(
                    h["retention_by_bucket"]) + " |"
    disp = [h for h in hyps if h["name"] == "H_op_dispatch"]
    if disp:
        sw = np.array([[np.nan if v is None else v for v in row]
                       for row in disp[0]["switch_matrix"]])
        lines += ["", f"H_op_dispatch switch matrix (min {np.nanmin(sw):.3f}, "
                  f"mean {np.nanmean(sw):.3f}, max {np.nanmax(sw):.3f}; "
                  "entry [i][j] = fraction matching op-j's result when ONLY "
                  "the op token is patched from an op-j example)"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, nargs="*", default=None)
    ap.add_argument("--tag", type=str, nargs="*", default=None)
    ap.add_argument("--what", type=str,
                    default="curve,shift,ablation,probe,scrub")
    args = ap.parse_args()
    tags = args.tag if args.tag else (
        [f"W{w}" for w in args.W] if args.W else sorted(
        {os.path.basename(p)[6:-5] for p in glob.glob(
            os.path.join(RES, "curve_*.json"))}))
    for tag in tags:
        for what in args.what.split(","):
            fn = {"curve": curve_table, "shift": shift_table,
                  "ablation": ablation_table, "probe": probe_table,
                  "scrub": scrub_table}.get(what)
            path = os.path.join(RES, f"{what}_{tag}.json")
            if fn and os.path.exists(path):
                try:
                    print(fn(tag))
                    print()
                except Exception as e:  # noqa: BLE001
                    print(f"### {what} {tag}: FAILED {e}\n")


if __name__ == "__main__":
    main()
