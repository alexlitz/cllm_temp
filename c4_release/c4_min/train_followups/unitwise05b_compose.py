#!/usr/bin/env python3
r"""unitwise05b_compose.py — compose the unit-wise trained FFN units into one 0.5B model
and gate it (literal greedy AR loop, token input only, the lean CSR runner).

*[draft — AI-written, pending review]*

Variants (written as sparse npz files in the package format under ~/c4_runs; the
canonical package is never touched):
  trained   every FFN unit that reached its local exact check carries its TRAINED values;
            every other FFN unit (local check failed, or UNCONSTRAINED: zero on the whole
            observed domain) is REMOVED (all its entries 0).  Attention, embeddings and
            norms are the canonical v4 values (not trained here).
  diag      same, but the non-exact / unconstrained units keep their canonical values
            (diagnostic only: separates "the trained units compose" from "local data
            covered the gate").
Gates: divmod34 + nodiv28 (= the full62 gate of sgd_v4.py), corpus-88.  None of these
programs is a domain program.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import unitwise05b as U  # noqa: E402


def compose(variant, layers=range(U.NL), out=None):
    z, info = U.load_npz()
    arrays = {k: z[k] for k in z.files if k != "meta"}
    meta = json.loads(bytes(z["meta"]).decode())
    stats = {}
    for L in layers:
        units, W = U.layer_units(z, info, L)
        tf = U.OUT / f"trained_L{L}.npz"
        tr = np.load(tf) if tf.exists() else None
        trained = {}
        if tr is not None:
            for k, i in enumerate(tr["ids"].tolist()):
                trained[int(units[i])] = (tr["g"][k], tr["u"][k], tr["d"][k], i)
        n_tr = n_rm = 0
        unit_set = set(units.tolist())
        for name, key in (("g", "gate_proj"), ("u", "up_proj"), ("d", "down_proj")):
            m = info["tensors"][f"model.layers.{L}.mlp.{key}.weight"]
            idx = arrays[f"i{m['slot']}"]; val = arrays[f"v{m['slot']}"].copy()
            ncol = m["shape"][1]
            unit_of = (idx // ncol) if name != "d" else (idx % ncol)
            keep = np.ones(len(idx), bool)
            for uid in np.unique(unit_of):
                sel = np.nonzero(unit_of == uid)[0]
                if int(uid) in trained:
                    g, u, d, i = trained[int(uid)]
                    vec = {"g": g, "u": u, "d": d}[name]
                    # trained vector is in layer_units order: map by column (g/u) / row (d)
                    ref = W[name][i][0]
                    pos = (idx[sel] // ncol) if name == "d" else (idx[sel] % ncol)
                    lookup = {int(c): k for k, c in enumerate(ref.tolist())}
                    val[sel] = np.array([vec[lookup[int(c)]] for c in pos], np.float32)
                    if name == "g":
                        n_tr += 1
                elif variant == "trained" and int(uid) in unit_set:
                    keep[sel] = False
                    if name == "g":
                        n_rm += 1
            arrays[f"i{m['slot']}"] = idx[keep]
            arrays[f"v{m['slot']}"] = val[keep]
            meta["tensors"][f"model.layers.{L}.mlp.{key}.weight"]["nnz"] = int(keep.sum())
        stats[L] = dict(trained=n_tr, removed=n_rm, units=len(units))
    meta["state_dict_sha256"] = f"unitwise05b-{variant}-unhashed"
    meta["nonzero"] = int(sum(len(arrays[k]) for k in arrays if k.startswith("v")))
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    out = out or (U.OUT / f"composed_{variant}.sparse.npz")
    np.savez_compressed(out, **arrays)
    return out, stats


def gate(npz, sets=("full62", "corpus88"), threads=3, limit=0):
    from c4_min import fast_qwen05b as FQ
    torch.set_num_threads(threads)
    A, V = FQ.load_A()
    vm = FQ.LeanVM(npz=npz, device="cpu", linear="csr")
    res = {}
    for st in sets:
        work = []
        if st == "full62":
            from c4_min import validate_divmod_integrated as VD
            from c4_min import _agent_05b_sgd_stable as S
            cases = dict(VD.cases()); cases.update(S.nodiv_cases())
            for name, (code, _w) in cases.items():
                prompt, expected, ref = FQ.draft(A, V, code, 4000)
                work.append((name, prompt, expected))
        else:
            for e in FQ.entries_for(V, st, A):
                prompt, expected, ref = FQ.draft(A, V, e["code"], 10000)
                if ref["status"] != "halted":
                    continue
                work.append((str(e["id"]), prompt, expected))
        work.sort(key=lambda w: len(w[1]) + len(w[2]))
        if limit:
            work = work[:limit]
        rows = []
        t0 = time.time()
        for name, prompt, expected in work:
            # literal greedy AR loop (token input only); the run stops at the first token that
            # differs from the reference (the verdict is then final), or after HALT
            vm.reset(1, cap=max(1024, len(prompt) + len(expected) + 80))
            nxt = vm.forward([prompt])[0]
            s, bad = [], None
            while True:
                s.append(nxt)
                k = len(s) - 1
                if k >= len(expected) or nxt != expected[k]:
                    bad = k
                    break
                if nxt == A.T_HALT or len(s) >= len(expected):
                    break
                nxt = vm.forward([[nxt]])[0]
            if bad is None and len(s) != len(expected):
                bad = len(s)
            rows.append(dict(id=name, exact=bad is None, tokens=len(expected), first_bad=bad,
                             emitted=len(s)))
        res[st] = dict(programs=len(rows), exact=sum(r["exact"] for r in rows),
                       tokens=sum(r["tokens"] for r in rows), seconds=time.time() - t0,
                       not_exact=[r for r in rows if not r["exact"]][:40])
        print(st, res[st]["exact"], "/", res[st]["programs"], flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["trained", "diag", "canonical"], required=True)
    ap.add_argument("--sets", nargs="+", default=["full62", "corpus88"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.variant == "canonical":
        npz, stats = U.V4_NPZ, {}
    else:
        npz, stats = compose(a.variant)
    r = gate(npz, a.sets, a.threads, a.limit)
    U.RES.mkdir(parents=True, exist_ok=True)
    json.dump(dict(variant=a.variant, npz=str(npz), compose=stats, gate=r),
              open(U.RES / f"gate_{a.variant}.json", "w"), indent=1, default=str)
