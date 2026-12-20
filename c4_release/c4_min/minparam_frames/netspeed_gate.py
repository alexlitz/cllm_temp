"""Gate for the faster GPU frame evaluators (gpu_frames3, two-GPU segments) against core.Runner.
*[draft — AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.11

Per program (Doom variant build, 9-token entries, signed DIV/MOD reference): the prompt and the
reference stream are fed teacher-forced
  * token by token through core.Runner(mode="fast", evict=True)  (the reference evaluator),
  * in chunks through GpuFrameRunner2 (v2, the evaluator of every earlier Doom run), and
  * in chunks through the evaluator under test (v3),
recording every residual lane of every row.  Pass = every v3 prediction == the reference token,
v3's residuals bit-identical to v2's on every lane of every row, and v3 == core.Runner on every
lane of every row except the lanes where v2 already differs from core.Runner (fp64: the divide's
order-sensitive log-sink lanes, docs/DOOM_REAL_VERIFY.md §3.1; none expected on fp32).

Negative controls (--controls): a weight of the v3 evaluator flipped (an FFN input weight, an FFN
output weight and an attention value weight, one at a time) and a draft token replaced: each must
make a prediction or residual differ (caught).

    python -m c4_min.minparam_frames.netspeed_gate --kind fp32 --what corpus --shard 0/2 --dev cuda:1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402


def cases(what, shard, n_battery):
    from c4_min.minparam_frames import validate_corpus as VC
    si, sn = map(int, shard.split("/"))
    out = []
    if what in ("corpus", "both"):
        out += [(f"c88:{pid}", code) for pid, desc, exp, code, reasons in VC.programs("88") if not reasons]
    if what in ("battery", "both"):
        import random
        from c4_min.minparam_frames import battery as B
        rng = random.Random(7)
        for op in B.BINOPS:
            pairs = [(a, b) for a in B.EDGE[::5] for b in B.EDGE[::7]]
            for _ in range(n_battery):
                a = rng.getrandbits(32)
                b = rng.randrange(0, 40) if op in ("SHL", "SHR") else rng.getrandbits(rng.randrange(1, 33))
                pairs.append((a, b))
            out += [(f"bat:{op}({a:#x},{b:#x})", B.binprog(op, a, b)) for a, b in pairs]
        out += [(f"bat:{k}", v) for k, v in B.micro().items()]
    return [c for k, c in enumerate(out) if k % sn == si]


def gpu_run(G, seq, chunk):
    G.reset()
    preds, X = [], []
    for i in range(0, len(seq), chunk):
        p = G.feed_chunk(seq[i:i + chunk], record=True)
        preds.append(p.cpu().numpy())
        if hasattr(G, "last_X_rows"):                # two-GPU runner: rows of both halves
            X.append(G.last_X_rows)
        else:
            X.append(G.last_X.T.cpu().numpy())       # staged through host memory
    return np.concatenate(preds), np.concatenate(X)


def core_run(net, seq):
    from c4_min.minparam_frames.core import Runner
    run = Runner(net, mode="fast", step_lane="ROLE_END_0", record=True, evict=True)
    preds = [run.feed(t) for t in seq]
    return np.asarray(preds, np.int64), np.stack(run.residuals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed-plan"], default="fp32")
    ap.add_argument("--what", choices=["corpus", "battery", "both"], default="both")
    ap.add_argument("--n-battery", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=35 * 64)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--ev", default="v3")
    ap.add_argument("--devs", default=None, help="evaluate the two-GPU row split (fast_verify2) as the runner under test; "
                    "set NS_SPLIT_MIN=2 to split every chunk")
    ap.add_argument("--no-core", action="store_true")
    ap.add_argument("--nocheck", action="store_true", help="runner under test without its internal checks "
                    "(as in the Doom runs; with NS_GRAPH=1 its CUDA-graph path is then used)")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    spec, net = get(a.kind, "doom")
    inv = {v: k for k, v in spec.lanes.items()}
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    if a.devs:
        from c4_min.minparam_frames.fast_verify2 import TwoGpuProc
        G3 = TwoGpuProc(net, a.kind, a.devs.split(","), ev=a.ev)
    else:
        G3 = make_runner(net, a.dev, check=not a.nocheck, ev=a.ev)
    rep = dict(kind=a.kind, what=a.what, shard=a.shard,
               ev=a.ev + ("@" + a.devs if a.devs else "") + ("+graph" if os.environ.get("NS_GRAPH") == "1" else "")
               + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
               + ("+nogen" if os.environ.get("NS5_NOGEN") == "1" else "")
               + ("-nocheck" if a.nocheck else ""), fingerprint=spec.fingerprint()[:16], dev=a.dev,
               chunk=a.chunk, rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("kind", "what", "shard", "ev", "fingerprint")):
            rep["rows"] = prev["rows"]
    t0 = time.time()
    todo = cases(a.what, a.shard, a.n_battery)
    for name, code in todo:
        if name in rep["rows"]:
            continue
        ref, want = RR.reference_tokens(code)
        if ref["status"] != "halted":
            rep["rows"][name] = dict(verdict="reference_" + ref["status"])
            continue
        want = [t - C.VBASE for t in want]
        prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
        seq = prompt + want[:-1]
        p3, X3 = gpu_run(G3, seq, a.chunk)
        p2, X2 = gpu_run(G2, seq, a.chunk)
        got = p3[len(prompt) - 1:]
        row = dict(tokens=len(want), rows=len(seq),
                   tokens_equal=bool(len(got) == len(want) and np.array_equal(got, np.array(want))),
                   v3_eq_v2=bool(X3.shape == X2.shape and np.array_equal(X3, X2) and np.array_equal(p3, p2)))
        if not a.no_core:
            pc, Xc = core_run(net, seq)
            row["core_tokens_equal"] = bool(np.array_equal(pc[len(prompt) - 1:], np.array(want)))
            for tag, Xg in (("v2", X2), ("v3", X3)):
                d = np.nonzero(np.any(Xc != Xg, axis=0))[0] if Xc.shape == Xg.shape else None
                row[f"{tag}_core_diff_lanes"] = "shape" if d is None else sorted(inv[int(x)] for x in d)
            row["v3_core_ok"] = row["v3_core_diff_lanes"] == row["v2_core_diff_lanes"]
        row["verdict"] = "pass" if (row["tokens_equal"] and row["v3_eq_v2"] and row.get("v3_core_ok", True)) else "fail"
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        _save(rep, a.out)
    if a.controls:
        rep["controls"] = controls(G3, G2, todo, a.chunk, RR, C)
        print(json.dumps(rep["controls"]), flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["stats"] = {k: v for k, v in G3.stats.items() if isinstance(v, (int, float))}
    _save(rep, a.out)
    rows = list(rep["rows"].values())
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") != "pass"]
    ctl_ok = all(v.get("caught") for v in rep.get("controls", {}).values())
    toks = sum(r.get("tokens", 0) for r in rows)
    rws = sum(r.get("rows", 0) for r in rows)
    lanes = sorted({l for r in rows for l in (r.get("v2_core_diff_lanes") or []) if isinstance(r.get("v2_core_diff_lanes"), list)})
    line = (f"{a.ev} evaluator, {a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}): {n_ok}/{len(rows)} programs, "
            f"{toks} reference tokens / {rws} rows: every prediction == reference, every residual lane of every row "
            f"bit-identical to GpuFrameRunner2" + ("" if a.no_core else f" and to core.Runner outside v2's own lanes {lanes}")
            + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else ""))
    return 0 if ok else 1


def controls(G3, G2, todo, chunk, RR, C):
    """each control perturbs the run under test; caught = predictions or residuals differ from v2's"""
    import torch
    name, code = next((n, c) for n, c in todo if n.startswith("c88:")) if any(n.startswith("c88:") for n, _ in todo) else todo[0]
    ref, want = RR.reference_tokens(code)
    want = [t - C.VBASE for t in want]
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    seq = prompt + want[:-1]
    p2, X2 = gpu_run(G2, seq, chunk)
    out = {}

    regen = getattr(G3, "regen", lambda: None)      # v5: generated kernels hold the weights as literals

    def flip(tag, t, idx):
        old = t[idx].clone()
        t[idx] = old + 1.0 if bool(old == 0) else -old
        try:
            regen()
            p, X = gpu_run(G3, seq, chunk)
        finally:
            t[idx] = old
            regen()
        out[tag] = dict(program=name, caught=bool(not np.array_equal(p, p2) or not np.array_equal(X, X2)),
                        tokens_differ=bool(not np.array_equal(p, p2)))
    ffn = next(L for L in G3.L if L is not None and L["kind"] == "ffn" and L["parts"][0][0]["ns"] is not None)
    flip("ffn_input_weight", ffn["parts"][0][0]["ns"]["Win"].w, (0, 0))
    flip("ffn_output_weight", ffn["parts"][0][0]["ns"]["Wo"].w, (0, 0))
    att = next(L for L in G3.L if L is not None and L["kind"] == "attn")
    flip("attn_value_weight", att["heads"][0]["V"].w, (0, 0))
    # a wrong draft token at a step row inside the run: the network's prediction there must differ
    k = len(prompt) + 35 * 2 + 3
    bad = list(seq)
    bad[k] = (bad[k] + 1) % 256
    p, _ = gpu_run(G3, bad, chunk)
    out["wrong_draft_token"] = dict(program=name, row=k, caught=bool(p[k - 1] != bad[k]))
    return out


def _save(rep, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
