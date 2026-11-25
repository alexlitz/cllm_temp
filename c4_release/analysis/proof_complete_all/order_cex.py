"""Concrete summation-order counterexample search for llmvm-qwen2.5-0.5b (v2 weights).

Every linear map is evaluated as a SEQUENTIAL fp32 sum per output (each product rounded,
then added in the chosen order) -- a legal execution in family F (A1).  Orders, per output row:
  csr       increasing input index (the reference CPU kernel's order)
  rev       decreasing input index
  posfirst  all positive-weight terms first (input order), then the negative ones
  negfirst  negative-weight terms first
Everything else is the stock forward (p05b_model.Sparse05B, CSR, fp32).  Which matrices use
the adversarial order is selected with --where (e.g. 'L3.down_proj' or 'down_proj' or 'all').

  python3 order_cex.py --set divgate --ids div_below --order posfirst --where all

Prints PROOF_RESULT: REFUTED <program, position, token got vs reference, order, matrices> if
some emitted token differs from the reference trace under that order (a real counterexample
to order invariance), else INCONCLUSIVE (finite search).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "proof_05b_step"))
import p05b_model as PM  # noqa: E402


def seq_matrix(idx, val, shape, order):
    out_f, in_f = shape
    rows, cols = idx // in_f, idx % in_f
    w = val.astype(np.float32)
    lists = [[] for _ in range(out_f)]
    for r, c, v in zip(rows.tolist(), cols.tolist(), w.tolist()):
        lists[r].append((c, v))
    for r in range(out_f):
        L = sorted(lists[r])
        if order == "rev":
            L = L[::-1]
        elif order == "posfirst":
            L = [t for t in L if t[1] > 0] + [t for t in L if t[1] <= 0]
        elif order == "negfirst":
            L = [t for t in L if t[1] < 0] + [t for t in L if t[1] >= 0]
        lists[r] = L
    m = max((len(L) for L in lists), default=0)
    C = np.zeros((m, out_f), np.int64)
    W = np.zeros((m, out_f), np.float32)
    for r, L in enumerate(lists):
        for k, (c, v) in enumerate(L):
            C[k, r] = c
            W[k, r] = v
    return torch.from_numpy(C), torch.from_numpy(W)


class SeqModel(PM.Sparse05B):
    def __init__(self, order, where):
        super().__init__(order="csr_torch")
        self.seq = {}
        for L in range(PM.NL):
            p = f"model.layers.{L}."
            for nm in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                       "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                tag = f"L{L}.{nm.split('.')[1]}"
                if where == "all" or where == tag or (where in tag and "." not in where):
                    i, v, sh = self.raw[p + nm + ".weight"]
                    if len(i):
                        key = id(self.layers[L][nm.split(".")[1]])
                        self.seq[key] = seq_matrix(i, v, sh, order)
        self.n_seq = len(self.seq)

    def _apply(self, m, x):          # instance method shadows the static one
        s = self.seq.get(id(m))
        if s is None:
            return PM.Sparse05B._apply(m, x)
        C, W = s
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).float()
        acc = torch.zeros(x2.shape[0], C.shape[1], dtype=torch.float32)
        for k in range(C.shape[0]):
            acc = acc + W[k][None, :] * x2[:, C[k]]          # one product rounding, one add rounding
        return acc.reshape(*sh[:-1], C.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="divgate")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--order", default="posfirst")
    ap.add_argument("--where", default="all")
    a = ap.parse_args()
    torch.set_num_threads(2)
    import cif_run
    progs = cif_run.programs(a.set)
    if a.ids:
        progs = [p for p in progs if p["id"] in set(a.ids)]
    m = SeqModel(a.order, a.where)
    # bind the instance method used by forward (forward calls self._apply)
    found = []
    for p in progs:
        ids = torch.tensor([p["ids"]])
        npr = p["npr"]
        lg = m.forward(ids, keep=list(range(npr - 1, len(p["ids"]) - 1)))[0]
        got = lg.argmax(-1).numpy()
        want = np.array([PM.to_reduced(t) for t in p["ids"][npr:]])
        bad = np.nonzero(got != want)[0]
        print(json.dumps(dict(id=p["id"], positions=len(want), wrong=bad[:10].tolist(), n_wrong=int(len(bad)))), flush=True)
        if len(bad):
            i = int(bad[0])
            found.append(dict(id=p["id"], position=i, step=i // 35, slot=i % 35, got=int(got[i]), want=int(want[i])))
    res = dict(order=a.order, where=a.where, matrices=m.n_seq, weights=PM.SHA, found=found)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"order_cex_{a.set}_{a.order}_{a.where}.json").write_text(json.dumps(res, indent=1))
    if found:
        f = found[0]
        print(f"PROOF_RESULT: REFUTED order invariance on weights {PM.SHA[:8]}: program {f['id']} trace position "
              f"{f['position']} (step {f['step']} slot {f['slot']}) emits reduced token {f['got']} instead of {f['want']} "
              f"when the {m.n_seq} matrices '{a.where}' are summed sequentially in '{a.order}' order (fp32, each product rounded)")
        sys.exit(1)
    print(f"PROOF_RESULT: INCONCLUSIVE no token changed under order '{a.order}' on '{a.where}' (a finite search)")
    sys.exit(2)


if __name__ == "__main__":
    main()
