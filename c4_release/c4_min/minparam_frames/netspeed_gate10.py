"""Gate for evaluator v10 (v9 + gen10's step-row kernels) against v2.  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.21

netspeed_gate9's gate with v10: per program (corpus88 / battery, Doom variant build), the prompt and the reference
stream teacher-forced in chunks through v2 and through v10, every residual lane of every row recorded.  Pass =
  * every v10 prediction == the reference token and == v2's;
  * role-specialised rows (class k): every lane k needs bit-identical to v2, every lane proven zero exactly +0 in v2;
  * step rows evaluated by v10's kernels in opcode class C: every lane v10 HOLDS on C (END-live and C-live,
    proofs/check_v10.py) bit-identical to v2 -- GENERIC rows (the opcode check failed): every END-live lane;
  * every other row (v9 / safe path: prompt rows, merged chunks): every lane bit-identical to v2;
  * the caches' canonical entries == v2's after every chunk.
A chunk whose dense rows are not all step rows (a prompt chunk) fails v10's role check and is evaluated again in
safe mode, as any premise failure.  With NS7_POISON=1 the kept storage (and v10's carry buffers) is NaN-filled
before every chunk.  Negative controls (--controls): gate9's (weight flips with every generated kernel rebuilt, wrong
draft token, role mask with a lane removed, an opcode-class cell removed from v9's kernels / mask) plus v10's: one
computed cell removed from v10's LI-class kernels (NS10_CTL_DROPCELL) and one needed memory head pruned on the LI class
(NS10_CTL_DROPHEAD) -- the gate must fail.

    python -m c4_min.minparam_frames.netspeed_gate10 --kind fp32 --what corpus --shard 0/2 --dev cuda:1 --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("LLMVM_SIGNED_DIVMOD") != "1":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.netspeed_gate10", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0", "LLMVM_SIGNED_DIVMOD": "1"})
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402

from c4_min.minparam_frames import netspeed_gate8 as G8M  # noqa: E402
from c4_min.minparam_frames import netspeed_gate9 as G9M  # noqa: E402


def v10_classes(G):
    """the step-row lane sets v10's kernels hold, per class id written to last_dense_opc (GENERIC: 253)"""
    P = getattr(G, "_p10", None)
    if P is None:
        return G._opc[2] if G._opc is not None else []
    el = set(P.e_live)
    out = [dict(id=m["id"], name=m["name"], live=sorted(el & set(m["live"]))) for m in G._cls10]
    out.append(dict(id=253, name="GENERIC", live=sorted(el)))
    return out


def gpu_run10(G, seq, chunk, first, cache_log=None):
    """netspeed_gate9.gpu_run with the chunk boundaries [0, first, first + chunk, ...]: the prompt (first rows) is its
    own chunk, so every later chunk holds stream rows only and its step rows run v10's kernels (a chunk with a prompt
    row fails v10's role check and is evaluated in safe mode).  The same boundaries for v2 (chunk-independent)."""
    G.reset()
    preds, X, cls, opc = [], [], [], []
    bounds = [0] + list(range(first, len(seq), chunk)) + [len(seq)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        G.last_cls = None
        G.last_dense_opc = None
        p = G.feed_chunk(seq[a:b], record=True)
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
            cache_log.append(G9M.caches_state(G))
    return np.concatenate(preds), np.concatenate(X), np.concatenate(cls), np.concatenate(opc)


def run_one(G, G2, spec, seq, chunk, first=None):
    c10, c2 = [], []
    if first:
        p10, X10, cls, opc = gpu_run10(G, seq, chunk, first, c10)
        p2, X2, _, _ = gpu_run10(G2, seq, chunk, first, c2)
    else:
        p10, X10, cls, opc = G9M.gpu_run(G, seq, chunk, c10)
        p2, X2, _, _ = G9M.gpu_run(G2, seq, chunk, c2)
    ok, info = G9M.compare(spec, G._P8, v10_classes(G), X10, X2, cls, opc, p10, p2)
    csame = len(c10) == len(c2) and all(len(x) == len(y) and all(u.shape == v.shape and np.array_equal(
        u.view(np.uint8), v.view(np.uint8)) for s, t in zip(x, y) for u, v in zip(s, t)) for x, y in zip(c10, c2))
    info["cache_states"] = len(c10)
    if not csame:
        info["diff"].append("cache states differ from v2's")
        ok = False
    return p10, ok, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["fp64", "fp32", "mixed-plan"], default="fp32")
    ap.add_argument("--what", choices=["corpus", "battery", "both"], default="both")
    ap.add_argument("--n-battery", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--chunk", type=int, default=280)
    ap.add_argument("--dev", default="cuda:1")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--split-prompt", action="store_true", help="the prompt its own chunk: every stream chunk runs v10")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as RR
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.doom_gpu import make_runner
    from c4_min.minparam_frames.gpu_frames10 import V10Runner
    from c4_min.minparam_frames.netspeed_gate import cases
    spec, net = get(a.kind, "doom")
    G2 = make_runner(net, a.dev, check=True, ev="v2")
    G10 = V10Runner(net, dev=a.dev, evict=True, check=False)
    rep = dict(kind=a.kind, what=a.what, shard=a.shard, ev="v10" + ("+retry" if os.environ.get("NS5_FORCE_RETRY") == "1" else "")
               + ("+poison" if os.environ.get("NS7_POISON") == "1" else "") + ("+split" if a.split_prompt else ""),
               fingerprint=spec.fingerprint()[:16],
               dev=a.dev, chunk=a.chunk, v10_on=bool(G10._p10 is not None), rows={})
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
        p10, ok, info = run_one(G10, G2, spec, seq, a.chunk, first=len(prompt) if a.split_prompt else None)
        got = p10[len(prompt) - 1:]
        row = dict(tokens=len(want), tokens_equal=bool(len(got) == len(want) and np.array_equal(got, np.array(want))),
                   v10_eq_v2=ok, **info)
        row["verdict"] = "pass" if (row["tokens_equal"] and ok) else "fail"
        rep["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        G8M._save(rep, a.out)
    if a.controls:
        rep["controls"] = controls(G10, G2, spec, net, todo, a.chunk, RR, C, a.dev)
        print(json.dumps(rep["controls"]), flush=True)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["stats"] = {k: v for k, v in G10.stats.items() if isinstance(v, (int, float))}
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
    line = (f"v10 evaluator ({'step kernels on' if rep['v10_on'] else 'step kernels OFF for this build: v9 path'}), "
            f"{a.kind} {spec.fingerprint()[:8]} ({a.what} shard {a.shard}, {a.dev}): {n_ok}/{len(rows)} programs, "
            f"{toks} reference tokens, {tot['rows']} rows ({tot['classified']} role-specialised, {tot['step_rows_classed']} "
            f"v10 step rows): every prediction == reference == v2; role rows: {tot['lanes_compared']} needed (row, lane) "
            f"values bit-identical, {tot['lanes_zero_checked']} proven-zero values exactly 0 in v2; v10 step rows: "
            f"{tot['step_lanes_compared']} held (row, lane) values bit-identical; every other row bit-identical on every "
            f"lane; {tot['cache_states']} cache states == v2's" + ("" if not a.controls else f"; negative controls caught: {ctl_ok}"))
    ok = not bad and ctl_ok
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + (f"; failing {bad[:5]}" if bad else ""))
    return 0 if ok else 1


def controls(G10, G2, spec, net, todo, chunk, RR, C, dev):
    """gate9's controls on the v10 runner, plus v10's: a computed IMM-class cell removed from the generated kernels, a
    needed memory head pruned on the LI class -- each must make the comparison fail"""
    out = G9M.controls(G10, G2, G10._P8, G10._opc[2], spec, net, todo, chunk, RR, C, dev) if G10._opc is not None else {}
    if G10._p10 is None:
        return out
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.gpu_frames10 import V10Runner
    from c4_min.minparam_frames.proofs import check_roles as CR
    imm = next(m for m in G10._cls10 if m["name"] == "IMM")        # (IMM: in every corpus program)
    cells = {c.name: c for L in spec.sub for c in L if not isinstance(c, Head)}
    # the IMM dispatch cell (new AX low half = the immediate, gated by OPC_1): wrong on every IMM step with a
    # non-zero immediate, and in range (no run-time premise sees it)
    cell = next(n for n in imm["computed"] if n in G10._p10.e_needed and "AXN_lo" in CR.writes(cells[n])
                and "OPC_1" in CR.reads(cells[n]))
    # a program with an LI step (memory read): the corpus programs with a variable
    prog = [(n, c) for n, c in todo if not n.startswith("c88:")] + [(n, c) for n, c in todo if n.startswith("c88:")]
    for key, val, tag in (("NS10_CTL_DROPCELL", cell, "v10_imm_cell_removed"), ("NS10_CTL_DROPHEAD", "memory#196", "v10_li_head_pruned")):
        caught, used = False, []
        os.environ[key] = val
        try:
            Gx = V10Runner(net, dev=dev, evict=True, check=False)
            for name, code in prog:          # battery first (IMM immediates), then corpus (LI memory reads)
                ref, want = RR.reference_tokens(code)
                if ref["status"] != "halted":
                    continue
                want = [t - C.VBASE for t in want]
                prompt = [t - C.VBASE for t in C.build_prompt(code, fetch24=True)]
                seq = prompt + want[:-1]
                r0 = G10.stats.get("safe_retries", 0)
                gpu_run10(G10, seq, chunk, len(prompt))
                r_ok = G10.stats.get("safe_retries", 0) - r0          # retries of the unmutated runner (prompt chunks)
                r0 = Gx.stats.get("safe_retries", 0)
                p, ok, info = run_one(Gx, G2, spec, seq, chunk, first=len(prompt))
                r_x = Gx.stats.get("safe_retries", 0) - r0
                used.append(name)
                if not ok or not np.array_equal(p[len(prompt) - 1:], np.array(want)):
                    caught, how = True, "gate comparison"
                    break
                if r_x > r_ok:      # a run-time premise rejected the mutated chunk (-> safe mode, exact): also caught
                    caught, how = True, f"run-time premise ({r_x - r_ok} extra safe retries)"
                    break
        finally:
            os.environ.pop(key, None)
        out[tag] = dict(what=val, programs=used, caught=caught, by=how if caught else None)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
