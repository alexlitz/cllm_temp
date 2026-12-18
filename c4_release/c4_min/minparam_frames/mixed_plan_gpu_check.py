"""llmvm-mixed on the GPU teacher-forced evaluator (gpu_frames2.GpuFrameRunner2) under the dtype plan.
*[draft — AI-written, pending review]*  docs/LLMVM_MIXED.md §5.5

Per program (Doom variant, 9-token entries, signed reference): the prompt and the reference stream are
fed teacher-forced through GpuFrameRunner2 over mixed.compile_plan(spec) (fp32 cells in float32 on the
GPU, fused kernels) in chunks.  Pass = every prediction == the reference token AND every residual lane
of every row bit-identical to the same GPU evaluator running the network wholly in float64.  (GPU vs CPU
residuals are recorded with --cpu for information only: the divide's order-sensitive fp64 lanes and
attention exp() last bits differ between the libraries for the all-fp64 evaluation as well.)

    python -m c4_min.minparam_frames.mixed_plan_gpu_check --what corpus --shard 0/4 --dev cuda:1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.mixed_plan_gpu_check",
                               *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["corpus", "corpus1096"], default="corpus")
    ap.add_argument("--kind", choices=["mixed-plan", "mixed"], default="mixed-plan")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=35 * 64)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--no-fp64", action="store_true", help="skip the all-fp64 GPU residual comparison")
    ap.add_argument("--cpu", action="store_true", help="also record GPU-vs-CPU residual differences (info)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from c4_min.minparam_frames import codec as C, run as RR, validate_corpus as VC
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.batch_u import EvictBatchRunner
    from c4_min.minparam_frames.doom_gpu import make_runner
    spec, net = get(a.kind, "doom")
    net64 = None if (a.no_fp64 or a.kind != "mixed-plan") else get("mixed", "doom")[1]
    si, sn = map(int, a.shard.split("/"))
    corpus = "88" if a.what == "corpus" else "1096"
    cases = [(str(pid), code) for k, (pid, desc, exp, code, reasons)
             in enumerate(VC.programs(corpus)) if k % sn == si and not reasons]
    rep = dict(what=a.what, kind=a.kind, shard=a.shard, fingerprint=spec.fingerprint()[:16],
               evaluator="gpu_frames2.GpuFrameRunner2 (doom_gpu.make_runner) teacher-forced",
               plan_fp32_cells=sum(v == "fp32" for v in (net.plan or {}).values()), dev=a.dev, rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("what", "kind", "shard", "fingerprint")):
            rep["rows"] = prev["rows"]
    t0 = time.time()
    for name, code in cases:
        if name in rep["rows"]:
            continue
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            rep["rows"][name] = dict(verdict="reference_" + ref["status"])
            continue
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
        seq = prompt + want[:-1]                     # teacher-forced rows
        def gpu_run(nt):
            G = make_runner(nt, a.dev, check=True)
            preds, X = [], []
            for i in range(0, len(seq), a.chunk):
                p = G.feed_chunk(seq[i:i + a.chunk], record=True)
                preds.append(p.cpu().numpy())
                X.append(G.last_X.T.cpu().numpy())       # staged through host memory
            del G
            torch.cuda.empty_cache()
            return np.concatenate(preds), np.concatenate(X)
        preds, Xg = gpu_run(net)
        got = preds[len(prompt) - 1:]
        tok_ok = bool(len(got) == len(want) and np.array_equal(got, np.array(want)))
        row = dict(tokens=len(want), rows=len(seq), tokens_equal=tok_ok)
        if not tok_ok:
            bad = int(np.nonzero(got != np.array(want))[0][0]) if len(got) == len(want) else -1
            row["first_bad"] = bad
        inv = {v: k for k, v in spec.lanes.items()}
        if net64 is not None:
            # the same network on the same GPU evaluator wholly in float64: every residual lane of
            # every row must be bit-identical (running the fp32 cells in float32 changes no bit)
            _, X64 = gpu_run(net64)
            row["residuals_equal_gpu_fp64"] = bool(X64.shape == Xg.shape and np.array_equal(X64, Xg))
            if not row["residuals_equal_gpu_fp64"] and X64.shape == Xg.shape:
                d = np.nonzero(np.any(X64 != Xg, axis=1))[0]
                row["fp64_diff"] = dict(rows=int(len(d)), lanes=sorted(
                    {inv[int(l)] for r_ in d[:50] for l in np.nonzero(X64[r_] != Xg[r_])[0]})[:20])
        if a.cpu:
            # informational: GPU vs CPU BatchRunner on the same network.  The order-sensitive fp64
            # lanes of the divide (non-dyadic PWL-ln slopes, the sink, QY = A*RECIP, then Q0 before
            # the +-1 corrector) and attention exp() last bits differ between the two libraries /
            # summation orders, for the all-fp64 evaluation too (gpu_frames2 docstring)
            R = EvictBatchRunner(net, record=True)
            for i in range(0, len(seq), a.chunk):
                R.feed_many(seq[i:i + a.chunk]); R.commit()
            Xc = np.stack(R.residuals)
            if Xc.shape == Xg.shape:
                d = np.nonzero(np.any(Xc != Xg, axis=1))[0]
                ls = sorted({int(l) for r_ in d for l in np.nonzero(Xc[r_] != Xg[r_])[0]})
                row["cpu_diff"] = dict(rows=int(len(d)), max_abs={
                    inv[l]: float(np.abs(Xc[:, l] - Xg[:, l]).max()) for l in ls})
        row["verdict"] = "pass" if tok_ok and row.get("residuals_equal_gpu_fp64", True) else "fail"
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        _save(rep, a.out)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated(a.dev) / 2 ** 30, 3)
    _save(rep, a.out)
    rows = [r for r in rep["rows"].values()]
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") not in ("pass",)]
    toks = sum(r.get("tokens", 0) for r in rows)
    line = (f"llmvm-mixed {spec.fingerprint()[:8]} {a.kind} on GpuFrameRunner2 ({a.dev}) {a.what} shard "
            f"{a.shard}: {n_ok}/{len(rows)} programs, every teacher-forced prediction == reference"
            f"{'' if net64 is None else ' AND every residual lane of every row bit-identical to the all-fp64 GPU evaluation'}, {toks} tokens")
    print(("PROOF_RESULT: PROVEN " if not bad else "PROOF_RESULT: REFUTED ") + line +
          (f"; failing {bad[:5]}" if bad else ""))
    return 0 if not bad else 1


def _save(rep, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
