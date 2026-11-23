"""Locate the teacher-forced positions that change when the SAME canonical 0.5B weights
are applied in a different summation order (A5_CANONICAL_05B_BASIN.md: COO sparse-mm got
37/6,089 positions wrong on the 34-program divmod gate; positions were not recorded).

For every gate program (c4_min/validate_divmod_integrated.cases) the reference stream
(p05b_spec, checked against byte_ref_steps) is teacher-forced through the sparse
evaluator in each requested order; for every wrong position we record program, step,
opcode executed in that step, frame offset (0..34; 35 = HALT stop token), field name,
wanted / got token and margin.

  python p05b_coo_locate.py [--orders csr,coo,coo_rev] [--limit N]

This is a measurement (not a proof): it prints PROOF_RESULT: INCONCLUSIVE with the
located positions summarised; results/coo_locate.json holds the full list.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import p05b_model as PM  # noqa: E402
import p05b_spec as S  # noqa: E402
import p05b_harness as H  # noqa: E402
from c4_min import isa  # noqa: E402

FIELDS = (["PC"] + [f"PC{j}" for j in range(4)] + ["AX"] + [f"AX{j}" for j in range(4)] +
          ["SP"] + [f"SP{j}" for j in range(4)] + ["BP"] + [f"BP{j}" for j in range(4)] +
          ["STK"] + [f"STK{j}" for j in range(4)] + ["MFLAG"] + [f"MADDR{j}" for j in range(4)] +
          [f"MVAL{j}" for j in range(4)] + ["END"])


def gate_cases():
    from c4_min import validate_divmod_integrated as V
    return {n: c for n, (c, _) in V.cases().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="csr,coo")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    progs = gate_cases()
    names = sorted(progs)[: a.limit or None]
    # reference self-check against the repository oracle on exactly these programs
    from c4_min.byte_memory_oracle_divmod import byte_ref_steps
    for n in names:
        r, _ = S.run(progs[n])
        b = byte_ref_steps(progs[n])
        assert [S.frame_tokens(x) for x in r] == [S.frame_tokens(x) for x in b], n
    out = dict(programs=len(names), orders={})
    for order in a.orders.split(","):
        t0 = time.time()
        m = PM.Sparse05B(order=order)
        wrong, npos, minm = [], 0, float("inf")
        for n in names:
            code = progs[n]
            r = H.check_program(m, code)
            npos += r["positions"]
            minm = min(minm, float(r["margins"].min()))
            toks, npr, steps = H.program_stream(code)
            pcs = [0] + [s["pc"] for s in steps]
            for i in r["wrong"]:
                st, off = divmod(i, S.FRAME)
                op = code[pcs[st]].op if st < len(steps) else None
                wrong.append(dict(program=n, position=i, step=st,
                                  op=isa.NAMES[op] if op is not None else "HALT-stop",
                                  offset=off, field=FIELDS[off] if st < len(steps) else "HALT",
                                  want=toks[npr + i] - PM.VBASE,
                                  margin=float(r["margins"][i])))
        out["orders"][order] = dict(positions=npos, wrong=len(wrong), min_margin=minm,
                                    by_op=Counter(w["op"] for w in wrong),
                                    by_field=Counter(w["field"] for w in wrong),
                                    list=wrong, seconds=round(time.time() - t0, 1))
        print(order, "positions", npos, "wrong", len(wrong), "min margin %.4g" % minm,
              dict(Counter(w["op"] for w in wrong)), flush=True)
    res = Path(__file__).resolve().parent / "results"
    res.mkdir(exist_ok=True)
    tag = "_smoke" if a.limit else ""
    (res / f"coo_locate{tag}.json").write_text(json.dumps(out, indent=1))
    summ = {o: (v["wrong"], dict(v["by_op"])) for o, v in out["orders"].items()}
    print("PROOF_RESULT: INCONCLUSIVE measurement (not a proof): wrong positions by order "
          + json.dumps(summ))
    sys.exit(1)


if __name__ == "__main__":
    main()
