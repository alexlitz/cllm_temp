"""Speculation rollback with KV eviction: run.speculate (greedy draft -> verify, cache
truncate + eviction-log restore) on the unbounded builds must equal plain decoding token
for token for ANY draft.  Drafts: the honest reference stream, empty, every 97th token
flipped, shifted by one.  Prints PROOF_RESULT (TEST).

    python -m c4_min.minparam_frames.spec_evict_check --out x.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, "-m", "c4_min.minparam_frames.spec_evict_check", *sys.argv[1:]],
              {**os.environ, "PYTHONHASHSEED": "0"})
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pids", type=int, nargs="*", default=[575, 900])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from c4_min.minparam_frames import codec as C, run as R, validate_corpus as VC
    rows = []
    for kind in ("fp64", "fp32"):
        net = R.get_net(kind, unbounded=True)
        for pid, desc, exp, code, reasons in VC.programs("88"):
            if pid not in args.pids:
                continue
            ref, want = R.reference_tokens(code)
            plain = R.generate(code, kind, "fast", max_tokens=len(want) + 35, net=net, evict=True)
            # every 97th byte token with its low bit flipped (a wrong but well-formed draft;
            # the fast evaluator asserts support flags are 0/1, so drafts stay in-vocabulary
            # for the position they occupy)
            flipped = [C.T((t - C.VBASE) ^ 1) if (i % 97 == 0 and t - C.VBASE < 256) else t
                       for i, t in enumerate(want)]
            for name, draft in (("honest", want), ("empty", []), ("flip97", flipped),
                                ("shift1", want[1:])):
                sp = R.speculate(code, draft, kind, max_tokens=len(want) + 35, net=net, evict=True)
                ok = sp["emitted"] == plain["emitted"] == want
                rows.append(dict(kind=kind, id=pid, draft=name, equal=ok, rounds=sp["rounds"],
                                 accepted=sp["accepted_draft"], tokens=len(sp["emitted"])))
                print(json.dumps(rows[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    n = sum(r["equal"] for r in rows)
    print(("PROOF_RESULT: PROVEN " if n == len(rows) else "PROOF_RESULT: REFUTED ") +
          f"speculation with eviction == plain decoding == reference: {n}/{len(rows)} runs")
    return 0 if n == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
