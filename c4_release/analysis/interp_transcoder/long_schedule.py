# long_schedule.py — Q2 control: is the trained skip-transcoder's ADD failure
# an OPTIMIZATION-PRECISION floor?  fp64, skip, TopK-8, K=200, std; 20k Adam
# steps with cosine decay to lr*1e-7 (vs 4k steps to lr*1e-3), MSE and e2e-MSE.
from __future__ import annotations

import json
import os
import sys
import time

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_transcoder.transcoders import Transcoder, build_corpus  # noqa: E402
from analysis.interp_transcoder.substrate import R1Machine, mixed_battery  # noqa: E402
from analysis.interp_transcoder.tiny_units import evaluate, make_e2e, _targets, _TKEYS  # noqa: E402

torch.set_num_threads(8)
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    c = build_corpus()
    M = R1Machine()
    tr = c["train"]
    bat = mixed_battery(512, seed=31337)
    Tall = _targets(tr["xa"] + tr["y"])
    Tstd = {k: float(Tall[k].std()) for k in _TKEYS}
    out = []
    for loss in ("mse", "e2e_mse"):
        t0 = time.time()
        tc = Transcoder(64, 64, 200, topk=8, skip=True, seed=0, norm="std", steps=20000,
                        dtype=torch.float64, lr=1e-3)
        tc.eta_min_frac = 1e-7
        tc.fit(tr["xa"], tr["y"], loss_fn=None if loss == "mse" else make_e2e("mse", Tstd))
        r = dict(loss=loss, steps=20000, eta_min_frac=1e-7, trained=evaluate(tc, M, c, bat),
                 loss_trace=tc.loss_trace, wall=time.time() - t0)
        out.append(r)
        t = r["trained"]
        print(f"[{loss}] ADD={t['exact']['ADD']:.3f} bytes={t['byte_correct']['ADD']} "
              f"SUB={t['exact']['SUB']:.3f} AND4={t['exact']['AND4']:.3f} EQ={t['exact']['EQ']:.3f} "
              f"MUL={t['exact']['MUL']:.3f} loss_trace={[round(x, 7) for x in tc.loss_trace[-4:]]} "
              f"({r['wall']:.0f}s)", flush=True)
    with open(os.path.join(RES, "long_schedule.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
