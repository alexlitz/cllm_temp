#!/usr/bin/env python3
r"""Submit the v4 divide proofs (order_free, ses_z3, decoders) on the divide units of a
COMPOSED unit-wise-trained 0.5B to the proof queue (CEGIS against the existing proofs).

*[draft — AI-written, pending review]*

  python unitwise05b_submit.py --variant trained   # units file from unitwise05b_divproof.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
C4R = HERE.parents[1]
Q = Path.home() / "c4_runs" / "proof_queue" / "pending"


def submit(job):
    tmp = Q / f".{job['id']}.tmp"
    tmp.write_text(json.dumps(job, indent=1))
    os.rename(tmp, Q / f"{job['id']}.json")
    print("submitted", job["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--units", default=None)
    a = ap.parse_args()
    units = Path(a.units or (HERE / "results" / "u05b" / f"units_{a.variant}.json")).resolve()
    sha = hashlib.sha256(units.read_bytes()).hexdigest()[:16]
    out = HERE / "results" / "u05b"
    of = C4R / "analysis" / "rebuild_05b_v4_divide"
    r16 = C4R / "analysis" / "proof_05b_radix16"
    common = dict(threads=2, mem_gb=4, author="train-followups (unit-wise 0.5B)")
    tgt = f"llmvm-qwen05b v4 divide units of the unit-wise-trained composed model ({a.variant}, units {sha})"
    submit(dict(common, id=f"tfu-05b-unitwise-{a.variant}-order-free", target=tgt, method="Z3",
                claim=("every DIV/MOD accumulator of L2..L23 (gate/up dot products, silu regimes, ON products, "
                       "down rows, residual adds) built from the divide units of the composed unit-wise-trained "
                       f"0.5B ({a.variant}; units file {sha}) is exact in every fp32 summation order incl. FMA, for "
                       "all 32-bit a, b (big/small/b=0, DIV/MOD)"),
                domain="all a, b in [0, 2^32), both opcodes, every summation tree",
                cwd=str(of), timeout_s=3600,
                cmd=f"RADIX16_UNITS={units} python3 order_free.py --layers 2:24 --json {out}/order_free_{a.variant}.json"))
    submit(dict(common, id=f"tfu-05b-unitwise-{a.variant}-ses-z3", target=tgt, method="Z3",
                claim=("SES digit-step lemmas B1/B2/B3/BA, S1/S2, INV hold in exact arithmetic over the divide units "
                       f"of the composed unit-wise-trained 0.5B ({a.variant}; units {sha})"),
                domain="full integer domains of every stage (Z3 unsat)", cwd=str(r16), timeout_s=3600,
                cmd=f"RADIX16_UNITS={units} RADIX16_SES_OUT={out}/ses_z3_{a.variant}.json OMP_NUM_THREADS=2 python3 ses_z3.py"))
    submit(dict(common, id=f"tfu-05b-unitwise-{a.variant}-decoders", target=tgt, method="EXH",
                claim=(f"SEQ32 MOD decoders of the composed unit-wise-trained 0.5B ({a.variant}; units {sha}) are "
                       "within the decoder tolerance of ideal on their full domains"),
                domain="D-small all b<=255, r<b; D-big all lo,hi<65536; D-byte2 all v<256", cwd=str(r16),
                timeout_s=1800,
                cmd=f"RADIX16_UNITS={units} RADIX16_SES_OUT={out}/ses_z3_{a.variant}.json OMP_NUM_THREADS=2 python3 decoders.py"))


if __name__ == "__main__":
    main()
