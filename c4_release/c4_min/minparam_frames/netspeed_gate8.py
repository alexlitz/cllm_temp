"""Gate for evaluator v8 (role-specialised rows) against v2.  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.17

Per program (corpus88 / battery, Doom variant build), the prompt and the reference stream teacher-forced in chunks
through v2 (GpuFrameRunner2) and through v8, every residual lane of every row recorded; v8's array is REBUILT from
its two paths (dense rows: v7's full residual; classified rows: the lanes check_roles says the class needs, from the
per-class kernels' registers; every other lane NaN).  Pass =
  * every v8 prediction == the reference token and == v2's;
  * dense rows: every lane bit-identical to v2;
  * classified rows (class k): every lane k NEEDS bit-identical to v2; every lane PROVEN ZERO on k is exactly +0 in
    v2 (the static claim (b), checked on the real rows); the other lanes (written by v2 but read by nothing on k)
    are not compared -- they are listed.
With NS7_POISON=1 the kept storage (v7's residual, v8's carried lanes and entry buffers) is NaN-filled before every
chunk.  Negative controls (--controls): weight flips with every generated kernel rebuilt (an FFN input weight of the
class-independent front, an output weight of the emission select, an attention value weight), a wrong draft token,
and a class mask with one needed lane removed (the evaluator built from it must differ or the checker refute it).

    python -m c4_min.minparam_frames.netspeed_gate8 --kind fp32 --what corpus --shard 0/2 --dev cuda:1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate8", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402


def gpu_run(G, seq, chunk):
    G.reset()
    preds, X, cls = [], [], []
    for i in range(0, len(seq), chunk):
        p = G.feed_chunk(seq[i:i + chunk], record=True)
        preds.append(p.cpu().numpy())
        X.append(G.last_X.T.cpu().numpy())
        c = getattr(G, "last_cls", None)
        cls.append(np.full(len(p), 255, np.uint8) if c is None else c.cpu().numpy())
        G.last_cls = None
    return np.concatenate(preds), np.concatenate(X), np.concatenate(cls)


def compare(spec, P, X8, X2, cls, p8, p2):
    """-> (ok, info)"""
    lanes = spec.lanes
    info = dict(rows=int(len(cls)), classified=int((cls != 255).sum()), lanes_compared=0, lanes_zero_checked=0,
                diff=[])
    if X8.shape != X2.shape:
        return False, dict(info, diff=["shape"])
    ok = bool(np.array_equal(p8, p2))
    if not ok:
        info["diff"].append(f"predictions differ at {int(np.argmax(p8 != p2))}")
    d = cls == 255
    if d.any():
        a, b = X8[d], X2[d]
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        if not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
            bad = np.nonzero(np.any(a.view(np.uint8).reshape(a.shape[0], a.shape[1], -1) !=
                                    b.view(np.uint8).reshape(b.shape[0], b.shape[1], -1), axis=(0, 2)))[0]
            info["diff"].append(f"dense rows: lanes {[k for k, v in lanes.items() if v in set(bad.tolist())][:5]}")
            ok = False
    for c in P.classes:
        m = cls == c["id"]
        if not m.any():
            continue
        live = [lanes[l] for l in c["live"] if l != c["role_lane"]] + [lanes[c["role_lane"]]]
        zero = [lanes[l] for l in c["zero_lanes"]]
        a, b = X8[m][:, live], X2[m][:, live]
        info["lanes_compared"] += int(a.size)
        # the role lane: v8 holds the literal 1 (not stored); v2's value must be exactly 1
        if not np.all(b[:, -1] == 1.0):
            info["diff"].append(f"{c['cls']}: v2 role lane != 1")
            ok = False
        if not np.array_equal(np.ascontiguousarray(a[:, :-1]).view(np.uint8), np.ascontiguousarray(b[:, :-1]).view(np.uint8)):
            j = np.nonzero(np.any(a[:, :-1] != b[:, :-1], axis=0) | np.any(np.isnan(a[:, :-1]), axis=0))[0]
            info["diff"].append(f"{c['cls']}: needed lanes differ {[c['live'][x] for x in j[:5]] if len(j) else 'bits'}")
            ok = False
        z = X2[m][:, zero]
        info["lanes_zero_checked"] += int(z.size)
        if not (np.all(z == 0) and not np.any(np.signbit(z))):
            j = np.nonzero(np.any(z != 0, axis=0))[0]
            info["diff"].append(f"{c['cls']}: lanes proven zero are not 0 in v2: {[c['zero_lanes'][x] for x in j[:5]]}")
            ok = False
    return ok, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed-plan"], default="fp32")
    ap.add_argument("--what", choices=["corpus", "battery", "both"], default="both")
    ap.add_argument("--n-battery", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=35 * 64)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.gpu_frames8 import V8Runner
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    G8 = V8Runner(net, dev=a.dev, evict=True, check=False)
    P = G8._P8
    rep = dict(kind=a.kind, what=a.what, shard=a.shard, ev="v8" + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
               + ("+poison" if os.environ.get("NS7_POISON") == "1" else ""), fingerprint=spec.fingerprint()[:16],
               dev=a.dev, chunk=a.chunk, rows={})
    if a.out.exists():
        prev = json.loads(a.out.read_text())
        if all(prev.get(k) == rep[k] for k in ("kind", "what", "shard", "ev", "fingerprint")):
            rep["rows"] = prev["rows"]
    t0 = time.time()
    todo = cases(a.what, a.shard, a.n_battery)
    if a.limit:
        todo = todo[:a.limit]
    tot = dict(classified=0, rows=0, lanes_compared=0, lanes_zero_checked=0)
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
        p8, X8, cls = gpu_run(G8, seq, a.chunk)
        p2, X2, _ = gpu_run(G2, seq, a.chunk)
        got = p8[len(prompt) - 1:]
        ok, info = compare(spec, P, X8, X2, cls, p8, p2)
        row = dict(tokens=len(want), tokens_equal=bool(len(got) == len(want) and np.array_equal(got, np.array(want))),
                   v8_eq_v2=ok, **info)
        row["verdict"] = "pass" if (row["tokens_equal"] and ok) else "fail"
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        _save(rep, a.out)
    if a.controls:
        rep["controls"] = controls(G8, G2, P, spec, todo, a.chunk, RR, C)
        print(json.dumps(rep["controls"]), flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["stats"] = {k: v for k, v in G8.stats.items() if isinstance(v, (int, float))}
    rows = list(rep["rows"].values())
    for r in rows:
        for k in tot:
            tot[k] += r.get(k, 0)
    rep["totals"] = tot
    _save(rep, a.out)
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") != "pass"]
    ctl_ok = all(v.get("caught") for v in rep.get("controls", {}).values())
    toks = sum(r.get("tokens", 0) for r in rows)
    line = (f"v8 evaluator, {a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}): {n_ok}/{len(rows)} programs, "
            f"{toks} reference tokens, {tot['rows']} rows of which {tot['classified']} role-specialised: every prediction == "
            f"reference == v2; dense rows bit-identical on every lane; {tot['lanes_compared']} needed (row, lane) values "
            f"bit-identical; {tot['lanes_zero_checked']} proven-zero (row, lane) values exactly 0 in v2"
            + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else ""))
    return 0 if ok else 1


def controls(G8, G2, P, spec, todo, chunk, RR, C):
    name, code = next((n, c) for n, c in todo if n.startswith("c88:")) if any(n.startswith("c88:") for n, _ in todo) else todo[0]
    ref, want = RR.reference_tokens(code)
    want = [t - C.VBASE for t in want]
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    seq = prompt + want[:-1]
    p2, X2, _ = gpu_run(G2, seq, chunk)
    out = {}

    def run_cmp():
        p, X, cls = gpu_run(G8, seq, chunk)
        ok, info = compare(spec, G8._P8, X, X2, cls, p, p2)
        return ok, p

    def flip(tag, t, idx):
        old = t[idx].clone()
        t[idx] = old + 1.0 if bool(old == 0) else -old
        try:
            G8.regen()
            ok, p = run_cmp()
        finally:
            t[idx] = old
            G8.regen()
        out[tag] = dict(program=name, caught=not ok, tokens_differ=bool(not np.array_equal(p, p2)))
    # the front's first FFN (dist detectors): an input weight
    ffn = next(L for L in G8.L if L is not None and L["kind"] == "ffn" and L["parts"][0][0]["ns"] is not None)
    flip("front_ffn_input_weight", ffn["parts"][0][0]["ns"]["Win"].w, (0, 0))
    # the emission select (the last non-step FFN): an output weight
    li = max(li for li, L in enumerate(G8.L) if L is not None and L["kind"] == "ffn" and L["parts"][0][0]["ns"] is not None
             and int(L["parts"][0][0]["ns"]["H"]) > 8)
    flip("select_ffn_output_weight", G8.L[li]["parts"][0][0]["ns"]["Wo"].w, (0, 0))
    att = next(L for L in G8.L if L is not None and L["kind"] == "attn")
    flip("attn_value_weight", att["heads"][0]["V"].w, (0, 0))
    k = len(prompt) + 35 * 2 + 3
    bad = list(seq)
    bad[k] = (bad[k] + 1) % 256
    p, _, _ = gpu_run(G8, bad, chunk)
    out["wrong_draft_token"] = dict(program=name, row=k, caught=bool(p[k - 1] != bad[k]))
    # a class mask with one needed lane removed: the static checker refutes it
    import copy
    from c4_min.minparam_frames.proofs import check_roles as CR
    m = copy.deepcopy(dict(classes=G8._v8cls))
    tgt = next(c for c in m["classes"] if not c["step"] and len(c["live"]) > 2)
    lane = next(l for l in tgt["live"] if l not in ("X", tgt["role_lane"]))
    tgt["live"].remove(lane)
    out["mask_lane_removed"] = dict(cls=tgt["cls"], lane=lane, caught=bool(CR.verify(spec, m)))
    return out


def _save(rep, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=1))
    tmp.rename(out)


if __name__ == "__main__":
    raise SystemExit(main())
