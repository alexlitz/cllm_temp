#!/usr/bin/env python3
"""EXP 7 — PATH/EDGE PATCHING on the min-flop fp64-whole cells.

Distinct from wave-1 NODE patching: we patch individual EDGES (each documented
weight of the designed motif, e.g. the §593 6-weight multiply's up/gate/down
weights, the §591 carry routing, the §653 log-sink's recip-route / magic /
±1-correction edges) by scaling them to ZERO mid-forward, and record per-edge
output corruption.  The recovered causal DAG (edges whose removal changes the
output) is scored edge-by-edge against the DOCUMENTED dataflow
(docs/CLEVER_FP64_BLOGSPEC_ALU.md + census).

Score: edge-set precision/recall + per-edge effect sizes (which feed exp13).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harness import (add_staged, mul_staged, div_staged, bitwise_staged, cmp_staged,
                     battery, validate, save_json)

N = 1500

DESIGNED = {
    "ADD": ["up_a", "up_b", "up_carry", "down", "gate_bias", "carry_thresh",
            "mod_base", "place_0", "place_1", "place_2", "place_3"],
    "MUL": ["up_pos", "up_neg", "gate_n1", "gate_n2", "down_n1", "down_n2",
            "place_cross", "place_hh"],
    "DIV": ["logq_lane", "recip_route", "qf_a", "magic", "corr_step"],
    "XOR": ["up_pos", "up_neg", "gate_n1", "gate_n2", "down_n1", "down_n2",
            "comb_a", "comb_b", "comb_p"],
    "CMP": ["zd_scale", "zd_eps", "sign_base", "fold_base"],
}


def op_fn(op, a, b, edges=None):
    return {"ADD": lambda: add_staged(a, b, edges=edges),
            "MUL": lambda: mul_staged(a, b, edges=edges),
            "DIV": lambda: div_staged(a, b, edges=edges),
            "XOR": lambda: bitwise_staged(a, b, "XOR", edges=edges),
            "CMP": lambda: cmp_staged(a, b, "EQ", edges=edges)}[op]()


def op_out(op, a, b, edges=None):
    """Scalar answer of the op (all 6 CMP predicates folded: max deviation)."""
    if op == "CMP":
        base = None
        for p in ("EQ", "NE", "LT", "GT", "LE", "GE"):
            o = cmp_staged(a, b, p, edges=edges)["out"]
            base = o if base is None else torch.maximum(base * 0 + base, base)
        # just re-run per predicate and keep worst-case later; return dict
        return {p: cmp_staged(a, b, p, edges=edges)["out"]
                for p in ("EQ", "NE", "LT", "GT", "LE", "GE")}
    return op_fn(op, a, b, edges=edges)["out"]


def cmp_worst_linf(patched, base):
    worst = 0
    for p in base:
        worst = max(worst, int((patched[p].to(torch.int64)
                                - base[p].to(torch.int64)).abs().max()))
    return worst


def cmp_exact_frac(patched, base):
    return min(float((patched[p] == base[p]).float().mean()) for p in base)


def main():
    assert all(validate(500).values()), "staged graphs must be byte-exact first"
    rng_a, rng_b = 7, 11
    res = {}
    for op in DESIGNED:
        if op == "DIV":
            # small divisors fire the ±1 correction (uniform-random b almost
            # never does — 88/2M — which would mislabel corr_step as dead)
            import numpy as np
            rng = np.random.default_rng(21)
            a = torch.from_numpy(rng.integers(1 << 24, 1 << 32, N, dtype=np.int64)).to(torch.float64)
            b = torch.from_numpy(rng.integers(1, 4096, N, dtype=np.int64)).to(torch.float64)
        elif op == "CMP":
            # half EQUAL pairs so the §574 zero detector's EQ path is exercised
            import numpy as np
            rng = np.random.default_rng(31)
            a = torch.from_numpy(rng.integers(0, 1 << 32, N, dtype=np.int64)).to(torch.float64)
            b = a.clone()
            b[N // 2:] = torch.from_numpy(
                rng.integers(0, 1 << 32, N - N // 2, dtype=np.int64)).to(torch.float64)
        else:
            a, b = battery(N, seed=7 + ord(op[0]) * 31 + ord(op[-1]))
        base = op_out(op, a, b)
        rows = {}
        for edge in DESIGNED[op]:
            patched = op_out(op, a, b, edges={edge: 0.0})
            if op == "CMP":
                dmax = cmp_worst_linf(patched, base)
                exact = cmp_exact_frac(patched, base)
            else:
                dmax = int((patched.to(torch.int64) - base.to(torch.int64)).abs().max())
                exact = float((patched == base).float().mean())
            rows[edge] = {"linf": dmax, "byte_exact_frac": exact,
                          "causal": dmax != 0}
        # (a) designed-causal edge set, (b) recovered set = zeroing changed output
        designed_causal = [e for e, r in rows.items() if r["causal"]]
        recovered = designed_causal          # every patched edge IS a designed edge
        prec = len(recovered) / len(recovered) if recovered else 1.0
        rec = len(designed_causal) / len(DESIGNED[op])
        res[op] = {"edges": rows, "n_designed": len(DESIGNED[op]),
                   "n_causal": len(designed_causal),
                   "precision": prec, "recall": rec,
                   "dead_edges": [e for e in DESIGNED[op] if not rows[e]["causal"]]}
        print(f"\n=== {op}: designed edges {len(DESIGNED[op])}, causal "
              f"{len(designed_causal)} (recall {rec:.2f}) ===")
        for e, r in sorted(rows.items(), key=lambda kv: -kv[1]["linf"]):
            print(f"  {e:14s} |w|={'':9s} L-inf={r['linf']:>12d}  exact={r['byte_exact_frac']:.3f}"
                  f"  {'CAUSAL' if r['causal'] else 'dead'}")

    # MUL 64-bit product: place_hh is dead for the 32-bit low word but causal
    # for the full product (the documented "high bits masked off" behavior).
    a, b = battery(N, seed=77)
    full = mul_staged(a, b)["out64"].round()
    full_ph = mul_staged(a, b, edges={"place_hh": 0.0})["out64"].round()
    res["MUL"]["out64_place_hh_linf"] = int((full - full_ph).abs().max())
    # DIV: how often does the ±1 correction actually fire on this battery?
    a, b = battery(N, seed=21)
    tr = div_staged(a, b)
    res["DIV"]["corr_fire_frac_uniform_random"] = float((tr["corr_dir"] != 0).float().mean())

    # magnitude of each edge's documented weight (for the exp13 crossover)
    from harness import SCALE, DT, MG
    WMAG = {
        "ADD": {"up_a": SCALE, "up_b": SCALE, "up_carry": SCALE, "down": 1 / SCALE,
                "gate_bias": 1.0, "carry_thresh": 256.0, "mod_base": 256.0,
                "place_0": 1.0, "place_1": 256.0, "place_2": 65536.0, "place_3": 2 ** 24},
        "MUL": {"up_pos": SCALE, "up_neg": SCALE, "gate_n1": 1.0, "gate_n2": 1.0,
                "down_n1": 1 / SCALE, "down_n2": 1 / SCALE, "place_cross": 65536.0,
                "place_hh": 2.0 ** 32},
        "DIV": {"logq_lane": 1.0, "recip_route": 1.0, "qf_a": 1.0, "magic": MG,
                "corr_step": 1.0},
        "XOR": {"up_pos": SCALE, "up_neg": SCALE, "gate_n1": 1.0, "gate_n2": 1.0,
                "down_n1": 1 / SCALE, "down_n2": 1 / SCALE,
                "comb_a": 1.0, "comb_b": 1.0, "comb_p": 2.0},
        "CMP": {"zd_scale": 1e4, "zd_eps": 1e-3, "sign_base": 2.0 ** 31,
                "fold_base": 2.0 ** 32},
    }
    for op in res:
        for e, r in res[op]["edges"].items():
            r["|w|"] = WMAG[op][e]
    save_json("exp7_edge_patching.json", res)

    tot_d = sum(res[o]["n_designed"] for o in res)
    tot_c = sum(res[o]["n_causal"] for o in res)
    print(f"\nTOTAL: designed {tot_d}, causal {tot_c}, recall {tot_c/tot_d:.3f}")
    print("DEAD (zeroing = byte-exact output unchanged):")
    for o in res:
        for e in res[o]["dead_edges"]:
            print(f"  {o}.{e}  (|w|={res[o]['edges'][e]['|w|']:.3g})")


if __name__ == "__main__":
    main()
