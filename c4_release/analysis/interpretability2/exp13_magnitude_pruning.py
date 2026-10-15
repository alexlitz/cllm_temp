#!/usr/bin/env python3
"""EXP 13 — MAGNITUDE-vs-CAUSAL PRUNING on the min-flop cells.

The construction predicts |w|-ranked pruning FAILS: weights come in
±SCALE / ±1 / ±1/SCALE pairs, so TINY weights (1e-6) are as load-bearing as
huge ones (1e6).  We prune the union of designed ALU edges (from exp7) in
three orders — (a) ascending |w|, (b) descending |w|, (c) random — and measure
per-op byte-exactness vs fraction pruned.  Quantified: at what pruned fraction
do tiny-but-causal weights die, vs the causal-informed order (dead edges first).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harness import (add_staged, mul_staged, div_staged, bitwise_staged, cmp_staged,
                     battery, save_json)

N = 800
HERE = os.path.dirname(os.path.abspath(__file__))
E7 = json.load(open(os.path.join(HERE, "results", "exp7_edge_patching.json")))

# CMP battery with equal pairs (EQ path) and DIV small-divisor battery, as exp7.
import numpy as np
rng = np.random.default_rng(31)
CA = torch.from_numpy(rng.integers(0, 1 << 32, N, dtype=np.int64)).to(torch.float64)
CB = CA.clone(); CB[N // 2:] = torch.from_numpy(
    rng.integers(0, 1 << 32, N - N // 2, dtype=np.int64)).to(torch.float64)
rng = np.random.default_rng(21)
DA = torch.from_numpy(rng.integers(1 << 24, 1 << 32, N, dtype=np.int64)).to(torch.float64)
DB = torch.from_numpy(rng.integers(1, 4096, N, dtype=np.int64)).to(torch.float64)
OPDATA = {"ADD": battery(N, seed=1), "MUL": battery(N, seed=2),
          "DIV": (DA, DB), "XOR": battery(N, seed=4), "CMP": (CA, CB)}


def run_op(op, pruned):
    """Run op with the pruned edge set zeroed; return (byte-exact frac, L-inf)."""
    a, b = OPDATA[op]
    edges = {p["edge"]: 0.0 for p in pruned if p["op"] == op}
    if op == "CMP":
        worst, exact = 0, 1.0
        for p in ("EQ", "NE", "LT", "GT", "LE", "GE"):
            base = cmp_staged(a, b, p)["out"]
            got = cmp_staged(a, b, p, edges=edges)["out"]
            worst = max(worst, int((got.to(torch.int64) - base.to(torch.int64)).abs().max()))
            exact = min(exact, float((got == base).float().mean()))
        return exact, worst
    f = {"ADD": add_staged, "MUL": mul_staged, "DIV": div_staged,
         "XOR": lambda x, y, edges=None: bitwise_staged(x, y, "XOR", edges=edges)}[op]
    base = f(a, b)["out"]; got = f(a, b, edges=edges)["out"]
    return float((got == base).float().mean()), int(
        (got.to(torch.int64) - base.to(torch.int64)).abs().max())


def main():
    edges = []
    for op, d in E7.items():
        for e, r in d["edges"].items():
            edges.append({"op": op, "edge": e, "w": r["|w|"],
                          "causal": r["causal"], "linf": r["linf"]})
    n = len(edges)

    def sweep(order, label):
        rows = []
        alive = list(order)
        for k in range(0, n + 1, max(1, n // 20)):
            pruned = alive[:k]
            per = {op: run_op(op, pruned) for op in OPDATA}
            n_exact = sum(1 for op, (ex, _) in per.items() if ex == 1.0)
            rows.append({"frac_pruned": k / n, "ops_byte_exact": n_exact,
                         "max_linf": max(li for _, li in per.values())})
            print(f"  [{label}] pruned {k/n:.2f}  ops byte-exact {n_exact}/5  "
                  f"max L-inf {rows[-1]['max_linf']}")
        first = next((r["frac_pruned"] for r in rows if r["ops_byte_exact"] < 5), None)
        return {"curve": rows, "first_break_frac": first}

    asc = sorted(edges, key=lambda e: abs(e["w"]))
    desc = sorted(edges, key=lambda e: -abs(e["w"]))
    rnd = sorted(edges, key=lambda e: hash((e["op"], e["edge"])) % 10000)
    dead_first = (sorted([e for e in edges if not e["causal"]], key=lambda e: abs(e["w"]))
                  + sorted([e for e in edges if e["causal"]], key=lambda e: abs(e["w"])))

    print("ascending |w| pruning (smallest first — the classic heuristic):")
    A = sweep(asc, "asc|w|")
    print("\ndescending |w| (largest first):")
    D = sweep(desc, "desc|w|")
    print("\nrandom order:")
    R = sweep(rnd, "random")
    print("\ncausal-informed (dead edges first, then asc |w|):")
    C = sweep(dead_first, "dead-first")

    # where do the TINY causal weights sit in the |w| order?
    causal_w = sorted(abs(e["w"]) for e in edges if e["causal"])
    tiny = causal_w[0]
    rank_tiny = sorted(abs(e["w"]) for e in edges).index(tiny) + 1
    spear = _spearman(edges)
    print(f"\nsmallest CAUSAL |w| = {tiny:.3g} — |w|-rank {rank_tiny}/{n} "
          f"(pruned at fraction {rank_tiny/n:.3f} by the heuristic)")
    print(f"Spearman |w| vs causal effect (causal edges only): {spear:.3f}")
    save_json("exp13_magnitude_pruning.json", {
        "n_edges": n, "asc": A, "desc": D, "random": R, "dead_first": C,
        "smallest_causal_w": tiny, "rank_of_smallest_causal": rank_tiny,
        "spearman_w_vs_effect": spear})


def _spearman(edges):
    from scipy.stats import spearmanr
    c = [e for e in edges if e["causal"]]
    return float(spearmanr([abs(e["w"]) for e in c],
                           [min(e["linf"], 2 ** 31) for e in c]).statistic)


if __name__ == "__main__":
    main()
