"""Gate for evaluator v9 (v8 + opcode-class step rows + the memory cache's kernel commit) against v2.
*[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.18

netspeed_gate8's gate with v9: per program (corpus88 / battery, Doom variant build), the prompt and the reference
stream teacher-forced in chunks through v2 and through v9, every residual lane of every row recorded.  Pass =
  * every v9 prediction == the reference token and == v2's;
  * role-specialised rows (class k): every lane k needs bit-identical to v2, every lane proven zero exactly +0 in v2
    (gate8's comparison);
  * dense rows that are step rows of an opcode class C (the run-time class check passed): every lane LIVE on C
    (check_steps.class_mask) bit-identical to v2; the other lanes are not compared (no reader on C reads them);
  * every other dense row (generic class, prompt / input rows): every lane bit-identical to v2.
With NS7_POISON=1 the kept storage is NaN-filled before every chunk.  The memory cache's commit runs the kernel
commit (lsm.LSMCache._commit9); the caches' states are compared with v2's after every chunk (positions, keys, values
of the canonical arrays, bit for bit).  Negative controls (--controls): gate8's (weight flips with every generated
kernel rebuilt, wrong draft token, role mask with a lane removed) plus: one computed cell removed from the CTRL
opcode class's kernels (NS9_CTL_DROPCELL) -- the gate must fail; one computed cell removed from a class mask -- the
static verifier (check_steps.verify_class) must refute it.

    python -m c4_min.minparam_frames.netspeed_gate9 --kind fp32 --what corpus --shard 0/2 --dev cuda:1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate9", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

from c4_min.minparam_frames import netspeed_gate8 as G8M  # noqa: E402


def caches_state(G):
    from c4_min.minparam_frames.doom_gpu import unique_caches
    out = []
    for c in unique_caches(G):
        out.append(tuple(np.ascontiguousarray(t.detach().cpu().numpy()) for t in (c.pos, c.K, c.V)))
    return out


def gpu_run(G, seq, chunk, cache_log=None):
    G.reset()
    preds, X, cls, opc = [], [], [], []
    for i in range(0, len(seq), chunk):
        G.last_cls = None
        G.last_dense_opc = None
        p = G.feed_chunk(seq[i:i + chunk], record=True)
        preds.append(p.cpu().numpy())
        X.append(G.last_X.T.cpu().numpy())
        c = getattr(G, "last_cls", None)
        c = np.full(len(p), 255, np.uint8) if c is None else c.cpu().numpy()
        cls.append(c)
        o = np.full(len(p), 255, np.uint8)
        do = getattr(G, "last_dense_opc", None)
        if do is not None:
            o[np.nonzero(c == 255)[0]] = do.cpu().numpy()
        opc.append(o)
        if cache_log is not None:
            cache_log.append(caches_state(G))
    return np.concatenate(preds), np.concatenate(X), np.concatenate(cls), np.concatenate(opc)


def compare(spec, P, OPC, X9, X2, cls, opc, p9, p2):
    lanes = spec.lanes
    ok, info = G8M.compare(spec, P, X9, X2, np.where((cls == 255) & (opc != 255), 254, cls).astype(np.uint8), p9, p2)
    info["classified"] -= int(((cls == 255) & (opc != 255)).sum())
    info["step_rows_classed"] = 0
    info["step_lanes_compared"] = 0
    for m in OPC:
        r = (cls == 255) & (opc == m["id"])
        if not r.any():
            continue
        live = sorted(lanes[l] for l in m["live"])
        a = np.ascontiguousarray(X9[r][:, live])
        b = np.ascontiguousarray(X2[r][:, live])
        info["step_rows_classed"] += int(r.sum())
        info["step_lanes_compared"] += int(a.size)
        if not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
            inv = {v: k for k, v in lanes.items()}
            j = np.nonzero(np.any(a.view(np.uint8).reshape(a.shape[0], a.shape[1], -1) !=
                                  b.view(np.uint8).reshape(b.shape[0], b.shape[1], -1), axis=(0, 2)))[0]
            info["diff"].append(f"opcode class {m['name']}: live lanes differ {[inv[live[x]] for x in j[:5]]}")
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
    from c4_min.minparam_frames.gpu_frames9 import V9Runner
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    G9 = V9Runner(net, dev=a.dev, evict=True, check=False)
    assert G9._opc is not None, G9.stats.get("opc_off")
    P, OPC = G9._P8, G9._opc[2]
    rep = dict(kind=a.kind, what=a.what, shard=a.shard, ev="v9" + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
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
    keys = ("classified", "rows", "lanes_compared", "lanes_zero_checked", "step_rows_classed", "step_lanes_compared",
            "cache_states")
    tot = {k: 0 for k in keys}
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
        c9, c2 = [], []
        p9, X9, cls, opc = gpu_run(G9, seq, a.chunk, c9)
        p2, X2, _, _ = gpu_run(G2, seq, a.chunk, c2)
        got = p9[len(prompt) - 1:]
        ok, info = compare(spec, P, OPC, X9, X2, cls, opc, p9, p2)
        csame = len(c9) == len(c2) and all(len(x) == len(y) and all(u.shape == v.shape and np.array_equal(
            u.view(np.uint8), v.view(np.uint8)) for s, t in zip(x, y) for u, v in zip(s, t)) for x, y in zip(c9, c2))
        info["cache_states"] = len(c9)
        if not csame:
            info["diff"].append("cache states differ from v2's")
            ok = False
        row = dict(tokens=len(want), tokens_equal=bool(len(got) == len(want) and np.array_equal(got, np.array(want))),
                   v9_eq_v2=ok, **info)
        row["verdict"] = "pass" if (row["tokens_equal"] and ok) else "fail"
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        G8M._save(rep, a.out)
    if a.controls:
        rep["controls"] = controls(G9, G2, P, OPC, spec, net, todo, a.chunk, RR, C, a.dev)
        print(json.dumps(rep["controls"]), flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["stats"] = {k: v for k, v in G9.stats.items() if isinstance(v, (int, float))}
    rows = list(rep["rows"].values())
    for r in rows:
        for k in tot:
            tot[k] += r.get(k, 0)
    rep["totals"] = tot
    G8M._save(rep, a.out)
    n_ok = sum(r.get("verdict") == "pass" for r in rows)
    bad = [k for k, r in rep["rows"].items() if r.get("verdict") != "pass"]
    ctl_ok = all(v.get("caught") for v in rep.get("controls", {}).values())
    toks = sum(r.get("tokens", 0) for r in rows)
    line = (f"v9 evaluator, {a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}): {n_ok}/{len(rows)} programs, "
            f"{toks} reference tokens, {tot['rows']} rows ({tot['classified']} role-specialised, {tot['step_rows_classed']} "
            f"opcode-class step rows): every prediction == reference == v2; role rows: {tot['lanes_compared']} needed "
            f"(row, lane) values bit-identical, {tot['lanes_zero_checked']} proven-zero values exactly 0 in v2; opcode-class "
            f"step rows: {tot['step_lanes_compared']} live (row, lane) values bit-identical; every other row bit-identical on "
            f"every lane; {tot['cache_states']} cache states == v2's"
            + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else ""))
    return 0 if ok else 1


def controls(G9, G2, P, OPC, spec, net, todo, chunk, RR, C, dev):
    name, code = next((n, c) for n, c in todo if n.startswith("c88:")) if any(n.startswith("c88:") for n, _ in todo) else todo[0]
    out = G8M.controls(G9, G2, P, spec, todo, chunk, RR, C)
    ref, want = RR.reference_tokens(code)
    want = [t - C.VBASE for t in want]
    prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
    seq = prompt + want[:-1]
    p2, X2, _, _ = gpu_run(G2, seq, chunk)
    # one computed CTRL cell (a writer of a next-PC emission lane) removed from the kernels: the gate must fail
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.gpu_frames9 import V9Runner
    from c4_min.minparam_frames.proofs import check_roles as CR
    from c4_min.minparam_frames.proofs import check_steps as CS
    ctrl = OPC[[m["name"] for m in OPC].index("CTRL")]
    cells = {c.name: c for L in spec.sub for c in L if not isinstance(c, Head)}
    cell = next(n for n in ctrl["computed"] if any(l.startswith("NB_PC") for l in CR.writes(cells[n])))
    os.environ["NS9_CTL_DROPCELL"] = cell
    try:
        Gx = V9Runner(net, dev=dev, evict=True, check=False)
        p, X, cls, opc = gpu_run(Gx, seq, chunk)
        ok, _ = compare(spec, Gx._P8, Gx._opc[2], X, X2, cls, opc, p, p2)
    finally:
        os.environ.pop("NS9_CTL_DROPCELL", None)
        del Gx
    out["opc_cell_removed"] = dict(program=name, cell=cell, caught=not ok)
    # a class mask with one computed cell removed: the static verifier refutes it
    import copy
    from c4_min.minparam_frames.gpu_frames9 import step_classes
    m = copy.deepcopy(ctrl)
    m["computed"].remove(cell)
    plan = getattr(net, "plan", None)
    fails = []
    from c4_min.minparam_frames.proofs import check_premise_h as PH
    hb, _, _ = CR.head_bounds(spec, plan, PH.skip_fn(spec)[0], fails)
    toks = CR.token_sets(spec)[("END", 0)]
    ol = CS.opc_lanes(spec)
    F = CS.fetch_sublayer(spec, ol)
    per, snaps = {}, {}
    for o in m["ops"]:
        r, sn = CS.analyse_op(spec, plan, o, ol, F, toks, hb, fails)
        per[o], snaps[o] = r, sn
    _, _, forced = step_classes(spec, plan)
    out["opc_mask_cell_removed"] = dict(cell=cell, caught=bool(CS.verify_class(spec, plan, F, m, per, snaps, forced)))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
