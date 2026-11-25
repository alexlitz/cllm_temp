"""Run the certified interval forward (cif05b.py) on token streams of real programs.

  python3 cif_run.py --set smoke                    # 3 tiny programs (p05b_spec reference)
  python3 cif_run.py --set corpus88 --shard 0/8     # the 88-program corpus, shard i of n
  python3 cif_run.py --set battery                  # package battery programs
  python3 cif_run.py --set corpus1096 --shard i/n --max-tokens N

For each program: the reference token stream (prompt + reference-VM trace, built by the
canonical validator's reference, independent of the model) is fed to the interval forward;
PROVEN for the shard iff every prediction position of every selected program is certified
(target lower bound > every other upper bound).  Programs are never sampled inside a shard:
the shard's program list is fixed by --set/--shard/--max-tokens and printed in the claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
os.environ.setdefault("PYTHONHASHSEED", "0")


def programs(which, A=None, V=None):
    if which == "smoke":
        sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
        import p05b_harness as H
        from c4_min import isa
        P = isa.assemble
        progs = {
            "psh_add": P([("IMM", 5), ("PSH", 0), ("IMM", 7), ("ADD", 0), ("HALT", 0)]),
            "si_li": P([("IMM", 0x30), ("PSH", 0), ("IMM", 0x41), ("SI", 0), ("IMM", 0x30), ("LI", 0), ("HALT", 0)]),
            "func": P([("JSR", 4), ("HALT", 0), ("IMM", 77), ("HALT", 0), ("ENT", 0), ("LEV", 0)]),
        }
        out = []
        for nm, code in progs.items():
            toks, npr, _ = H.program_stream(code)
            out.append(dict(id=nm, desc=nm, ids=toks, npr=npr))
        return out
    sys.path.insert(0, str(REPO / "c4_release"))
    import importlib
    M = importlib.import_module("c4_min.fast_qwen05b")
    A, V = M.load_A()
    out = []
    if which == "divgate":
        from c4_min import validate_divmod_integrated as VD
        ents = [dict(id=n, desc=n, code=c) for n, (c, _) in sorted(VD.cases().items())]
    elif which == "divmod":
        # fixed edge grid (no sampling): a, b over 8 edge values each, DIV and MOD
        vals = [0, 1, 7, 0xFF, 0x100, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
        ents = []
        for a_ in vals:
            for b_ in vals:
                for op in ("DIV", "MOD"):
                    code = A.isa.assemble([("IMM", a_), ("PSH", 0), ("IMM", b_), (op, 0), ("HALT", 0)])
                    ents.append(dict(id=f"{op}:{a_:#x}:{b_:#x}", desc=op, code=code))
    else:
        ents = M.entries_for(V, which, A)
    for e in ents:
        prompt, expected, ref = M.draft(A, V, e["code"], 100000)
        if ref["status"] != "halted":
            continue
        out.append(dict(id=str(e["id"]), desc=e["desc"], ids=list(prompt) + list(expected), npr=len(prompt)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="smoke")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-tokens", type=int, default=0, help="only programs with prompt+trace <= N")
    ap.add_argument("--min-tokens", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--weights-ref", default="", help="git commit whose package weights to certify instead "
                    "(negative control: 33b9847f = v1, whose COO order flips DIV/MOD bytes)")
    ap.add_argument("--expect-fail", default="", help="program:pos,pos,... that MUST fail certification "
                    "(soundness control); PROVEN iff all of them fail")
    a = ap.parse_args()
    import numpy as np
    import cif05b as C
    sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
    import p05b_model as PM
    if a.weights_ref:
        import subprocess, tempfile
        d = Path(tempfile.mkdtemp(prefix="cif_w_"))
        (d / "weights").mkdir()
        for rel in ("weights/llmvm_qwen05b.sparse.npz", "build_manifest.json"):
            blob = subprocess.check_output(["git", "show", f"{a.weights_ref}:hf_release/llmvm-qwen2.5-0.5b/{rel}"], cwd=REPO)
            (d / rel).write_bytes(blob)
        man = json.loads((d / "build_manifest.json").read_text())
        PM.NPZ, PM.SHA, PM.NONZERO = d / "weights/llmvm_qwen05b.sparse.npz", man["state_dict_sha256"], man["nonzero"]
    npz_sha = hashlib.sha256(PM.NPZ.read_bytes()).hexdigest()
    t0 = time.time()
    cif = C.CIF()
    progs = programs(a.set)
    progs.sort(key=lambda p: (len(p["ids"]), p["id"]))
    if a.ids:
        progs = [p for p in progs if p["id"] in set(a.ids)]
    if a.max_tokens:
        progs = [p for p in progs if len(p["ids"]) <= a.max_tokens]
    if a.min_tokens:
        progs = [p for p in progs if len(p["ids"]) > a.min_tokens]
    i, n = map(int, a.shard.split("/"))
    progs = progs[i::n]
    print(f"[cif] weights sha256 {PM.SHA} (manifest), npz sha256 {npz_sha[:16]}, set {a.set} shard {a.shard}: "
          f"{len(progs)} programs, {sum(len(p['ids']) for p in progs)} tokens", flush=True)
    rows, bad = [], []
    for p in progs:
        t = time.time()
        log = (lambda m: print("   ", m, flush=True)) if a.verbose else None
        r = C.certify(cif, p["ids"], p["npr"], log=log)
        row = dict(id=p["id"], desc=p["desc"], tokens=len(p["ids"]), prompt=p["npr"], positions=r["positions"],
                   n_bad=r["n_bad"], bad=r["bad"], min_margin=r["min_margin"],
                   max_head_radius=r["max_head_radius"], seconds=round(time.time() - t, 1),
                   attn={k: v for k, v in r["stats"].items() if k.startswith("attn")},
                   snap=r["stats"].get("snap"), gen=r["stats"].get("gen"))
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "attn"}), flush=True)
        if r["n_bad"]:
            bad.append(row)
    res = dict(weights_sha256=PM.SHA, npz_sha256=npz_sha, set=a.set, shard=a.shard, max_tokens=a.max_tokens,
               min_tokens=a.min_tokens, ids=[p["id"] for p in progs], rows=rows, seconds=round(time.time() - t0, 1),
               eps=dict(EPS_RS=C.EPS_RS, EPS_EXP=C.EPS_EXP, EPS_SILU=C.EPS_SILU, EPS_TRIG=C.EPS_TRIG,
                        HARD_TINY=C.HARD_TINY))
    out = a.out or str(HERE / "results" / f"cif_{a.set}_{a.shard.replace('/', 'of')}_{a.max_tokens}_{a.min_tokens}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    pos = sum(r["positions"] for r in rows)
    if a.expect_fail:
        prog, ps = a.expect_fail.split(":")
        want = [int(x) for x in ps.split(",")]
        row = [r for r in rows if r["id"] == prog][0]
        res_bad = set(json.loads(Path(out).read_text())["rows"][[r["id"] for r in rows].index(prog)]["bad"])
        missed = [p for p in want if p not in res_bad]
        if missed:
            print(f"PROOF_RESULT: REFUTED soundness control: weights {PM.SHA[:8]} program {prog} positions {missed} "
                  f"are known order-flips but were certified")
            sys.exit(1)
        print(f"PROOF_RESULT: PROVEN soundness control: every known order-flip position {want} of {prog} on weights "
              f"{PM.SHA[:8]} is rejected by the certifier ({row['n_bad']} positions rejected in total)")
        return
    if bad:
        b = bad[0]
        print(f"PROOF_RESULT: INCONCLUSIVE certification fails at {sum(r['n_bad'] for r in bad)} of {pos} positions "
              f"in {len(bad)} programs (first: {b['id']} {b['desc']} positions {b['bad'][:5]}, min margin {b['min_margin']}); "
              f"interval bound too weak or real order-sensitivity there (not a counterexample)")
        sys.exit(2)
    print(f"PROOF_RESULT: PROVEN set {a.set} shard {a.shard} (max_tokens {a.max_tokens}, min_tokens {a.min_tokens}): "
          f"{len(progs)} programs, {pos} emitted tokens, every token certified for every execution in F(A1-A8) "
          f"on weights {PM.SHA[:8]}; min logit margin {min(r['min_margin'] for r in rows) if rows else None:.4g}")


if __name__ == "__main__":
    main()
