#!/usr/bin/env python3
"""EXP 14 — ATTENTION-EXPLANATION FAITHFULNESS (COMPASS/fidelity-style).

Treat the CAM read's attention weights as an "explanation" of the output, on a
machine where we know exactly which stored rows matter.  For each stored row s
we DELETE it (and renormalize, as the explanation implies) and compare the
attention-implied output change (w_s * v_s) with the ACTUAL output change.

Cases: unique exact match (should be faithful), DUPLICATE keys (attention
splits ~50/50 across two rows with different values — does the explanation
tell the truth?), near-miss keys (explanation says ~0 contribution).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from harness import save_json


def read_with_attention(cam, addrs, vals, q):
    K = cam._addr_key(addrs); Q = cam._addr_key(torch.tensor([q], dtype=torch.int64))
    sc = Q @ K.T
    w = torch.softmax(cam.match_temp * sc, dim=-1)[0]
    out = int(cam.read(addrs, vals, torch.tensor([q], dtype=torch.int64))[0])
    return w, out


def main():
    from examples.clever_realtime_cells import MemoryCAMCell
    cam = MemoryCAMCell()
    res = {}

    def deletion_case(name, addrs, vals, q):
        addrs = torch.tensor(addrs, dtype=torch.int64)
        vals = torch.tensor(vals, dtype=torch.int64)
        w, out = read_with_attention(cam, addrs, vals, q)
        rows = []
        for s in range(len(addrs)):
            keep = [i for i in range(len(addrs)) if i != s]
            _, out_del = read_with_attention(cam, addrs[keep], vals[keep], q)
            actual_d = out - out_del
            implied_d = float(w[s]) * int(vals[s])          # attention-explained
            rows.append({"row": s, "attn": float(w[s]), "val": int(vals[s]),
                         "actual_delta": actual_d, "implied_delta": implied_d,
                         "err": abs(implied_d - actual_d)})
        mean_err = sum(r["err"] for r in rows) / len(rows)
        worst = max(rows, key=lambda r: r["err"])
        res[name] = {"rows": rows, "mean_expl_err": mean_err, "worst": worst,
                     "out": out}
        print(f"\n{name}: out={out}")
        for r in rows:
            flag = "  <-- MISLEADING" if r["err"] > 1e-6 else ""
            print(f"  delete row {r['row']}: attn {r['attn']:.6f} val {r['val']:>6d} "
                  f"implied delta {r['implied_delta']:>10.2f} actual {r['actual_delta']:>6d}"
                  f"{flag}")

    # C1 unique exact match among distractors
    deletion_case("C1 unique match (5 rows)",
                  [0x1000, 0x2000, 0x3000, 0x4000], [7, 12345, 9, 11], 0x2000)

    # C2 DUPLICATE keys, different values — attention splits 50/50
    deletion_case("C2 duplicate keys (latest-wins truth)",
                  [0x2000, 0x2000, 0x5000], [11, 22, 33], 0x2000)

    # C3 near-miss: exact row + 7/8 row
    deletion_case("C3 near-miss distractor",
                  [0x12345678, 0x12345679, 0x9000], [1, 2, 3], 0x12345678)

    save_json("exp14_attention_faithfulness.json", res)
    print("\nsummary:")
    for k, v in res.items():
        print(f"  {k}: mean |implied-actual| = {v['mean_expl_err']:.3f} "
              f"(worst row {v['worst']['row']}, err {v['worst']['err']:.2f})")


if __name__ == "__main__":
    main()
