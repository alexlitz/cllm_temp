#!/usr/bin/env python3
"""Per-step-row FFN work of the MoE organisation vs evaluating every step cell, weighted by the
E1M1 opcode frequencies measured on the frame reference.  *[draft — AI-written, pending review]*

Work of a step row = FFN units evaluated and their non-zero weights (affine read + gate read +
output weights + bias), over all FFN sublayers: non-step cells (every row) + shared step cells +
the routed expert's cells (MoE) or every step cell (all-cells).  Router weights are added to the
MoE side.  Attention is not touched by routing and is reported separately.  Counts are taken from
the built weights; the frequencies from analysis/frames_e1m1/reference.json (opcode histogram of
the executed translated stream).

    python analysis/frames_e1m1/moe_work.py --kind fp64 --hist analysis/frames_e1m1/reference.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def nz(u):
    vals = [w for _, w in u.w] + [u.b] + [w for _, w in u.out]
    if u.kind == "swiglu":
        vals += [w for _, w in u.gw] + [u.gb]
    if u.kind == "sink":
        for kw, kb in u.keys:
            vals += [w for _, w in kw] + [kb]
    return sum(1 for v in vals if v != 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--hist", type=Path, default=ROOT / "analysis/frames_e1m1/reference.json")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    from c4_min.minparam_frames import moe as MO
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.doom_run import build_net
    spec, _ = build_net(a.kind, moe=True)
    asg = spec.moe["assign"]
    units = [u for L in spec.sub for u in L if not isinstance(u, Head)]
    heads = [h for L in spec.sub for h in L if isinstance(h, Head)]
    nonstep = [u for u in units if not u.step]
    shared = [u for u in units if u.step and not asg.get(u.name)]
    by_fam = {}
    for u in units:
        if u.step and asg.get(u.name):
            by_fam.setdefault(asg[u.name], []).append(u)
    rw_layer = {s: sum(len(r["W"][e]) for e in r["W"]) + sum(1 for b in r["b"].values() if b)
                for s, r in spec.moe["routers"].items()}
    router_w = sum(rw_layer.values())
    all_u = len(nonstep) + len(shared) + sum(len(v) for v in by_fam.values())
    all_w = sum(nz(u) for u in units)
    hist = {int(k): v for k, v in json.loads(a.hist.read_text())["opcode_hist"].items()}
    total = sum(hist.values())
    per_op, mu, mw = {}, 0.0, 0.0
    for op, n in sorted(hist.items()):
        f = MO.family(op)
        ex = by_fam.get(f, [])
        u_ = len(nonstep) + len(shared) + len(ex)
        w_ = sum(nz(u) for u in nonstep + shared + ex) + router_w
        per_op[op] = dict(count=n, family=f, units=u_, weights=w_)
        mu += n * u_
        mw += n * w_
    fam_freq = {}
    for op, n in hist.items():
        fam_freq[MO.family(op)] = fam_freq.get(MO.family(op), 0) + n
    rep = dict(kind=a.kind, moe_fingerprint=spec.fingerprint()[:16], steps_in_histogram=total,
               histogram_source=str(a.hist),
               family_share={f: round(n / total, 4) for f, n in sorted(fam_freq.items(), key=lambda kv: -kv[1])},
               cells=dict(nonstep=len(nonstep), shared_step=len(shared),
                          experts={f: len(v) for f, v in by_fam.items()}),
               weights=dict(nonstep=sum(nz(u) for u in nonstep), shared_step=sum(nz(u) for u in shared),
                            experts={f: sum(nz(u) for u in v) for f, v in by_fam.items()},
                            router=router_w),
               all_cells_per_step_row=dict(units=all_u, weights=all_w),
               moe_mean_per_step_row=dict(units=round(mu / total, 1), weights=round(mw / total, 1)),
               removed_fraction=dict(units=round(1 - mu / total / all_u, 4),
                                     weights=round(1 - mw / total / all_w, 4)),
               attention_heads=len(heads), per_op=per_op)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_op"}, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
