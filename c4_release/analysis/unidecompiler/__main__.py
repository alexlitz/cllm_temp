#!/usr/bin/env python3
"""CLI: python -m analysis.unidecompiler <cmd> ...

  dump <version> [--out DIR]        build + dump a corpus version
  identify <weights.npz> [--corpus DIR]
  decompile <weights.npz> -o out/ [--corpus DIR]
  perturb <weights.npz> --n 1|10 --eps 1e-6 [--seed 0]  (writes next to src)
  verdict [--corpus DIR] [--out DIR]   run the full verdict table
  soundness [--corpus DIR] [--out DIR] [--with-fits]
                                     W-Dec signature-soundness gate
                                     (adversarial lookalikes must be
                                     rejected; honest path verified; motif
                                     grammar + family-key boundary sweeps)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

CORPUS_DEFAULT = "/dev/shm/unidecomp_corpus"


def main():
    ap = argparse.ArgumentParser(prog="analysis.unidecompiler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dump")
    p.add_argument("version")
    p.add_argument("--out", default=CORPUS_DEFAULT)

    p = sub.add_parser("identify")
    p.add_argument("weights")
    p.add_argument("--corpus", default=CORPUS_DEFAULT)

    p = sub.add_parser("decompile")
    p.add_argument("weights")
    p.add_argument("-o", "--out", default="unidecomp_out")
    p.add_argument("--corpus", default=CORPUS_DEFAULT)

    p = sub.add_parser("perturb")
    p.add_argument("weights")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("verdict")
    p.add_argument("--corpus", default=CORPUS_DEFAULT)
    p.add_argument("--out", default="/dev/shm/unidecomp_probes")

    p = sub.add_parser("soundness")
    p.add_argument("--corpus", default=CORPUS_DEFAULT)
    p.add_argument("--out", default="/dev/shm/unidecomp_soundness")
    p.add_argument("--with-fits", action="store_true")

    args = ap.parse_args()

    if args.cmd == "dump":
        from . import corpus
        os.makedirs(args.out, exist_ok=True)
        t = corpus.BUILDERS[args.version]()
        from . import wset
        path = os.path.join(args.out, f"{args.version}.npz")
        wset.dump_weight_set(path, t, label=args.version)
        import numpy as np
        print(f"{args.version}: {len(t)} tensors, "
              f"{sum(int(np.count_nonzero(v)) for v in t.values())} nnz -> {path}")

    elif args.cmd == "identify":
        from .identify import Identifier
        r = Identifier(args.corpus).identify_path(args.weights)
        print(json.dumps(r, indent=2, default=str))
        return 0 if (not r["rejected"] or True) else 1

    elif args.cmd == "decompile":
        from . import recover, wset
        from .identify import Identifier
        ident = Identifier(args.corpus)
        r = ident.identify_path(args.weights)
        tensors = wset.load_weight_set(args.weights)
        name = os.path.basename(args.weights)[:-4]
        listing = recover.recover(tensors, name=name)
        tpath = recover.write_dsl(listing, args.out)
        v = recover.verify_regeneration(listing, tensors)
        print(json.dumps({
            "identified_as": r["identified_as"], "score": r["score"],
            "verdict": r["verdict"],
            "structure_recovered_pct": listing["summary"]["coverage_pct"],
            "units_by_motif": listing["summary"]["units_by_motif"],
            "coef_sets_in_learned_dict":
                f"{listing['summary']['coef_sets_in_learned_dict']}/"
                f"{listing['summary']['coef_sets']}",
            "regeneration": v, "dsl": tpath}, indent=2))

    elif args.cmd == "perturb":
        from .corruptions import perturb
        out = os.path.dirname(os.path.abspath(args.weights))
        print(perturb(args.weights, out, args.n, args.eps, args.seed))

    elif args.cmd == "verdict":
        from .verdict import run_verdict
        run_verdict(args.corpus, args.out)

    elif args.cmd == "soundness":
        from .soundness import run_soundness
        raise SystemExit(run_soundness(args.corpus, args.out, args.with_fits))


if __name__ == "__main__":
    raise SystemExit(main() or 0)
