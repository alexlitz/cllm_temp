"""Mis-evicting mutants must be caught by the token gate (TEST).

Runs the long_run churn program (small ITERS) on the unbounded builds with three wrong
eviction policies patched into the runner, and the correct policy as control:
  keep_old    when a same-key row dominates, drop the NEW row and keep the old one
  age_memory  drop memory-head entries older than 4,096 rows (an age-based policy)
  zero_any    drop every zero-valued memory entry even when an older same-key entry
              remains (the (Z) side condition removed) -- equivalent here, because (D)
              always removes the older entry first; reported, not required to fail
Pass = every non-equivalent mutant diverges from the reference stream and the correct
policy does not.

    python -m c4_min.minparam_frames.mutant_check --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.mutant_check", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402


def make_runner(comp, policy):
    from c4_min.minparam_frames.core import Runner

    class R(Runner):
        def _insert(self, li, hi, h, c, r, k, v):
            if policy == "correct":
                return super()._insert(li, hi, h, c, r, k, v)
            key, bucket = self._bucket(h, c, k)
            kb = k.tobytes()
            if policy == "keep_old" and h.rho > 0:
                if any(r - e[0] >= self.gmin[(li, hi)] and e[1].tobytes() == kb for e in bucket):
                    return                                   # wrong: keeps the dominated row
            if policy == "age_memory" and h.role == "memory":
                bucket[:] = [e for e in bucket if r - e[0] <= 4096]
                for kk in [kk for kk, b in c["cam"].items() if kk != key]:
                    b = c["cam"][kk]
                    b[:] = [e for e in b if r - e[0] <= 4096]
                    if not b:
                        del c["cam"][kk]
                bucket.append((r, k, v))
                return
            if policy == "zero_any" and h.role == "memory" and not np.any(v):
                bucket[:] = [e for e in bucket if not (r - e[0] >= self.gmin[(li, hi)]
                                                       and e[1].tobytes() == kb)]
                if key is not None and not bucket:
                    del c["cam"][key]
                return
            return super()._insert(li, hi, h, c, r, k, v)

    return R(comp, mode="fast", step_lane="ROLE_END_0", evict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from c4_min import run_corpus1096 as RC
    from c4_min.minparam_frames import codec as C, long_run as L, run as R
    code, mp, dl = RC.compile_case(L.SRC.replace("ITERS", str(args.iters)))
    ref, want = R.reference_tokens(code, 10 ** 7)
    rows = []
    for kind in ("fp64", "fp32"):
        spec, comp = R.get_net(kind, unbounded=True)
        for policy in ("correct", "keep_old", "age_memory", "zero_any"):
            run = make_runner(comp, policy)
            nxt = None
            for t in C.build_prompt(code):
                nxt = run.feed(t - C.VBASE)
            bad = None
            for i, w in enumerate(want):
                tok = C.VBASE + nxt
                if tok != w:
                    bad = i
                    break
                if tok == C.T(C.L_HALT):
                    break
                nxt = run.feed(nxt)
            rows.append(dict(kind=kind, policy=policy, exact=bad is None, first_bad=bad,
                             tokens=len(want)))
            print(json.dumps(rows[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    ok = all(r["exact"] == (r["policy"] in ("correct", "zero_any")) for r in rows
             if r["policy"] != "zero_any") and all(r["exact"] for r in rows if r["policy"] == "correct")
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") +
          "mutants caught: " + ", ".join(f"{r['kind']}/{r['policy']}={'exact' if r['exact'] else 'diverges@' + str(r['first_bad'])}"
                                         for r in rows))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
