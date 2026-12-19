"""s0_residuals.py -- where the named forward's values differ from the shipped numpy evaluator's.
*[draft -- AI-written, pending review]*

For corpus88 programs: the shipped fast evaluator (core.Runner, numpy/BLAS, numpy exp) with
record=True, and the native named forward (hw build, same tables as the c4 program) dumping the
final residual of every row.  Reports, over all rows: rows bit-identical, rows value-identical
(differing at most in the sign of zero), and per lane the number of rows whose value differs.

    python s0_residuals.py --kind fp64 --n 12 --out results/s0_residuals_fp64.json
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "c4_release", ROOT / "hf_release/c4-vm-minflop", ROOT / "c4_release/tests"):
    sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="fp64")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as R
    from c4_min.minparam_frames.validate_corpus import programs
    from c4_min.selfsim_l5b import build_native as B
    from c4_min.minparam_frames.core import Runner
    exe = B.build(a.kind, "hw", cape=20000, outdir=f"/tmp/l5b_res_{a.kind}")
    from c4_min.selfsim_l5b.gen import get_net
    spec, comp = get_net(a.kind)
    names = {v: k for k, v in spec.lanes.items()}
    dt = spec.dtype
    lane_diff, rows, bit_eq, val_eq, progs = {}, 0, 0, 0, []
    maxrel = {}
    k = 0
    for pid, desc, ee, code, reasons in programs("88"):
        if code is None or reasons:
            continue
        k += 1
        if k > a.n:
            break
        ref, exp = R.reference_tokens(code)
        run = Runner(comp, mode="fast", step_lane="ROLE_END_0", record=True)
        prompt = [t - C.VBASE for t in C.build_prompt(code)]
        for t in prompt:
            nxt = run.feed(t)
        for t in exp[:-1]:
            run.feed(t - C.VBASE)
        dump = f"/tmp/l5b_res_{a.kind}/dump.bin"
        if os.path.exists(dump):
            os.remove(dump)
        inp = f"{len(prompt)} {len(exp)}\n" + " ".join(map(str, prompt)) + "\n"
        out = subprocess.run([str(exe)], input=inp, text=True, capture_output=True,
                             env={**os.environ, "L5B_DUMP": dump}).stdout
        em = [int(x) for x in out.split("\n")[0].split()[2:]]
        X = np.fromfile(dump, dtype=dt).reshape(-1, comp.D)
        Y = np.stack(run.residuals)
        n = min(len(X), len(Y))
        X, Y = X[:n], Y[:n]
        be = (X.view(np.uint8 if False else (np.uint64 if dt == np.float64 else np.uint32)) ==
              Y.view(np.uint64 if dt == np.float64 else np.uint32))
        ve = X == Y
        rows += n
        bit_eq += int(be.all(axis=1).sum())
        val_eq += int(ve.all(axis=1).sum())
        for l in np.nonzero(~ve.all(axis=0))[0]:
            nm = names[int(l)]
            lane_diff[nm] = lane_diff.get(nm, 0) + int((~ve[:, l]).sum())
            d = np.abs(X[:, l].astype(np.float64) - Y[:, l]) / np.maximum(np.abs(Y[:, l].astype(np.float64)), 1e-300)
            maxrel[nm] = max(maxrel.get(nm, 0.0), float(d[~ve[:, l]].max()))
        progs.append(dict(id=pid, rows=n, tokens_equal=em == [t - C.VBASE for t in exp]))
        print(pid, n, bit_eq, val_eq, flush=True)
    rec = dict(kind=a.kind, programs=progs, rows=rows, rows_bit_identical=bit_eq,
               rows_value_identical=val_eq, lanes_differing_rows=lane_diff, lanes_max_rel_diff=maxrel)
    a.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
