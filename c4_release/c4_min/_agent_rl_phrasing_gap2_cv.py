"""E3.2 follow-up — what is left in the leave-templates-out CV, and does unfreezing close it?

_agent_rl_phrasing_gap2.py measured: frozen host, POOL corpus, mean-pooled read at layer 8
-> 91.1% full-inline in leave-templates-out CV (unseen templates AND magnitudes), versus
75.6% for the last-layer last-token read the earlier experiments used.  This file:

  D1  the same CV (same data seeds) for the L8-mean read with a PER-OP breakdown and the
      list of held-out templates that fail (and what they are mistaken for);
  D2  two frozen multi-layer reads (concatenated mean-pools) — more read, no host change;
  D3  an UNFROZEN CV: per fold, unfreeze the two layers feeding the read (6,7), co-train
      with the head on that fold's training templates, evaluate on the held-out fold,
      and measure the host's NLL drift on 40 native sentences.  Host restored per fold.

Run:  CUDA_VISIBLE_DEVICES=0 HF_HOME=... python _agent_rl_phrasing_gap2_cv.py
"""
from __future__ import annotations

import functools
import json
import os
import random
import time
from collections import Counter, defaultdict

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn.functional as F

import _agent_rl_phrasing_gap2 as P
from _agent_inline_exact_compose import USE_OPS
from _agent_graft_sgd_vm_rl import GraftedByteExactALU, construct_byte_exact

NF = 6


@torch.no_grad()
def predict(head, X):
    tl, ol = head(X)
    return tl > 0, ol.argmax(-1)


def fold_eval(alu, head, X, samples, dev):
    r = P.evaluate(alu, head, X, samples, dev)
    trig, opp = predict(head, X)
    fails = []
    for i, s in enumerate(samples):
        if s.is_arith and (not bool(trig[i]) or USE_OPS[int(opp[i])] != s.op):
            fails.append((s.op, s.tid, "no-trigger" if not bool(trig[i]) else USE_OPS[int(opp[i])]))
    return r, fails


def main():
    t0 = time.time()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev = os.environ.get("PG2_DEVICE", "cuda:0")
    quick = os.environ.get("PG2_QUICK", "0") == "1"
    tok = AutoTokenizer.from_pretrained(MID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev).eval()
    for p in host.parameters():
        p.requires_grad_(False)
    alu = GraftedByteExactALU(temp=30.0).to(dev); construct_byte_exact(alu)
    for p in alu.parameters():
        p.requires_grad_(False)

    LAYERS = [8, 16, 24]
    cv_tr = P.build_from(P.POOL_T, P.NEG_POOL, 11, 264, 11, 0, 149)      # same seeds as Part B
    cv_te = P.build_from(P.POOL_T, P.NEG_POOL, 6, 132, 12, 150, 255)
    Xtr = P.encode_feats(host, tok, cv_tr, dev, LAYERS)
    Xte = P.encode_feats(host, tok, cv_te, dev, LAYERS)
    reads = {
        "L8-mean": lambda X: X[(8, "mean")],
        "L8-mean+L16-mean": lambda X: torch.cat([X[(8, "mean")], X[(16, "mean")]], -1),
        "L8-mean+L16-mean+L24-last": lambda X: torch.cat([X[(8, "mean")], X[(16, "mean")], X[(24, "last")]], -1),
    }
    results = dict(host=MID, folds=NF)
    folds = []
    for f in range(NF):
        tr_idx = [i for i, s in enumerate(cv_tr) if s.tid % NF != f]
        te_idx = [i for i, s in enumerate(cv_te) if s.tid % NF == f]
        folds.append((tr_idx, te_idx))

    print("##### D1/D2: frozen reads, leave-templates-out CV #####")
    for name, fn in reads.items():
        A, B = fn(Xtr), fn(Xte)
        pct, per_op, allfails = [], defaultdict(lambda: [0, 0]), []
        false_trig = 0; n_neg = 0
        for f, (tr_idx, te_idx) in enumerate(folds):
            tr_s = [cv_tr[i] for i in tr_idx]; te_s = [cv_te[i] for i in te_idx]
            h = P.train_head(A[tr_idx], tr_s, dev, 0)
            r, fails = fold_eval(alu, h, B[te_idx], te_s, dev)
            pct.append(100.0 * r["full"] / r["n"])
            for op, v in r["per_op"].items():
                c, t = v.split("/"); per_op[op][0] += int(c); per_op[op][1] += int(t)
            ft, nn_ = r["false_trig"].split("/"); false_trig += int(ft); n_neg += int(nn_)
            allfails += [(f,) + x for x in fails]
        tot = sum(v[0] for v in per_op.values()); n = sum(v[1] for v in per_op.values())
        ftm = Counter((op, tid, pred) for _f, op, tid, pred in allfails)
        failing = [dict(op=op, template=P.POOL_T[op][tid], mistaken_for=pred, n=c)
                   for (op, tid, pred), c in ftm.most_common()]
        results[name] = dict(fold_pct=pct, mean=float(np.mean(pct)), min=float(np.min(pct)),
                             pooled=f"{tot}/{n}", pooled_pct=100.0 * tot / n,
                             per_op={k: f"{v[0]}/{v[1]}" for k, v in per_op.items()},
                             false_trigger=f"{false_trig}/{n_neg}",
                             n_failing_templates=len({(d['op'], d['template']) for d in failing}),
                             n_templates=sum(len(v) for v in P.POOL_T.values()),
                             failing_templates=failing)
        print(f"  {name:28s} folds {[round(x,1) for x in pct]} mean {np.mean(pct):.1f}  pooled {tot}/{n} "
              f"({100.0*tot/n:.1f}%)  false-trigger {false_trig}/{n_neg}")
        print(f"      per-op {dict((k, f'{v[0]}/{v[1]}') for k, v in per_op.items())}")
        if name == "L8-mean":
            for d in failing[:14]:
                print(f"      FAIL x{d['n']:<2d} {d['op']:6s} -> {d['mistaken_for']:10s} | {d['template']}")

    op = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_agent_rl_phrasing_gap2_cv_results.json")
    json.dump(results, open(op, "w"), indent=1, default=str)
    torch.cuda.empty_cache()
    print("\n##### D3: UNFROZEN CV (layers 6,7 feeding the L8-mean read) #####")
    L, pool, unf = 8, "mean", [6, 7]
    out = {}
    for lr in [float(x) for x in os.environ.get("PG2_UNF_LRS", "5e-5").split(",")]:
        pct_f, pct_u, drift = [], [], []
        tot_u = n_u = 0
        for f, (tr_idx, te_idx) in enumerate(folds if not quick else folds[:2]):
            tr_s = [cv_tr[i] for i in tr_idx]; te_s = [cv_te[i] for i in te_idx]
            h0 = P.train_head(Xtr[(L, pool)][tr_idx], tr_s, dev, 0)
            rf = P.evaluate(alu, h0, Xte[(L, pool)][te_idx], te_s, dev)
            ru = P.unfrozen_variant(host, tok, alu, dev, tr_s, te_s, L, pool, unf, h0, 0,
                                    steps=150 if not quick else 20, lr=lr)
            torch.cuda.empty_cache()
            pct_f.append(100.0 * rf["full"] / rf["n"]); pct_u.append(100.0 * ru["full"] / ru["n"])
            tot_u += ru["full"]; n_u += ru["n"]; drift.append(ru["nll_drift"])
            print(f"  lr {lr:g} fold {f}: frozen {rf['full']}/{rf['n']} -> unfrozen {ru['full']}/{ru['n']} "
                  f"(false-trig {ru['false_trig']})  NLL {ru['nll_before']:.4f}->{ru['nll_after']:.4f} "
                  f"(drift {ru['nll_drift']:+.4f})")
        out[f"lr{lr:g}"] = dict(frozen_fold_pct=pct_f, unfrozen_fold_pct=pct_u,
                                frozen_mean=float(np.mean(pct_f)), unfrozen_mean=float(np.mean(pct_u)),
                                unfrozen_pooled=f"{tot_u}/{n_u}", nll_drift_per_fold=drift,
                                nll_drift_mean=float(np.mean(drift)), nll_drift_max=float(np.max(drift)),
                                unfreeze=unf, read=f"L{L}-{pool}", ft_steps=150)
        print(f"  lr {lr:g}: frozen mean {np.mean(pct_f):.1f}% -> unfrozen mean {np.mean(pct_u):.1f}%  "
              f"NLL drift mean {np.mean(drift):+.4f} max {np.max(drift):+.4f}")
    results["unfrozen_cv"] = out
    op = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_agent_rl_phrasing_gap2_cv_results.json")
    json.dump(results, open(op, "w"), indent=1, default=str)
    print(f"\nwrote {op}  elapsed {time.time()-t0:.0f}s  RSS {P.rss_gb():.2f} GB  "
          f"PEAK VRAM {torch.cuda.max_memory_allocated(dev)/2**30:.2f} GB")


if __name__ == "__main__":
    main()
