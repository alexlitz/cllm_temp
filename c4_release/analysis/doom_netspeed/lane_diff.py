#!/usr/bin/env python3
"""Where GpuFrameRunner2 (and so v3) differs from core.Runner on one corpus program: per lane, the
rows (with their frame role), the values on both sides, and whether any later cell reads that lane
on those rows.  *[draft — AI-written, pending review]*

    lane_diff.py --kind fp32 --program 1046 --dev cuda:0
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp32")
    ap.add_argument("--program", default=None)
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=35 * 64)
    a = ap.parse_args()
    import numpy as np
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.netspeed_gate import core_run, gpu_run
    spec, net = get(a.kind, "doom")
    inv = {v: k for k, v in spec.lanes.items()}
    progs = [(str(pid), code) for pid, desc, exp, code, reasons in VC.programs("88") if not reasons]
    name, code = next(p for p in progs if a.program in (None, p[0]))
    ref, want = RR.reference_tokens(code)
    want = [t - C.VBASE for t in want]
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    seq = prompt + want[:-1]
    G = make_runner(net, a.dev, check=True, ev="v2")
    pg, Xg = gpu_run(G, seq, a.chunk)
    pc, Xc = core_run(net, seq)
    out = dict(program=name, rows=len(seq), prompt=len(prompt), tokens_equal=bool(np.array_equal(pg, pc)), lanes={})
    step = spec.lanes[spec.step_lane]
    for l in np.nonzero(np.any(Xc != Xg, axis=0))[0]:
        rws = np.nonzero(Xc[:, l] != Xg[:, l])[0]
        out["lanes"][inv[int(l)]] = dict(
            n_rows=int(len(rws)), in_prompt=int((rws < len(prompt)).sum()),
            step_rows=int((Xg[rws, step] != 0).sum()),
            examples=[dict(row=int(r), core=float(Xc[r, l]), gpu=float(Xg[r, l]),
                           tok=int(seq[r])) for r in rws[:6]],
            max_abs=float(np.abs(Xc[rws, l] - Xg[rws, l]).max()))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
