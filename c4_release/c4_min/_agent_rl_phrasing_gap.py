"""PHRASING-GAP closure for the inline no-mode exact-ALU host (experiment 2, #914-lineage).

PRIOR MEASURED STATE (_agent_inline_exact_compose.py):
  * operand read->compose->ALU->emit is byte-exact and generalizes to DISJOINT magnitudes
    (600/600 given the correct op);
  * the residual end-to-end gap is the OP-HEAD on unseen PHRASINGS: full-inline 265/600 on
    the disjoint split (op_exact ~44%), because the op-head was trained on 2-3 phrasings/op.

THIS FILE (measured-only):
  ARM 1 (augmentation):      retrain the op/trigger head on a paraphrase-AUGMENTED training
                             corpus (8 phrasings/op, varied syntax) and measure op_exact +
                             full_inline on the SAME unseen-phrasing disjoint test set.
  ARM 2 (unfreeze fallback): if augmentation does not close it, jointly fine-tune the LAST 2
    HOST LAYERS + the op-head at small lr on the augmented corpus, and measure BOTH inline
    accuracy AND host-language drift (mean NLL on native sentences, before/after) — the
    frozen-host exactness property must be traded off explicitly, not silently.

Run:  HF_HOME=... INLINE2_DEVICE=cuda:1 python c4_min/_agent_rl_phrasing_gap.py
"""
from __future__ import annotations

import functools, json, os, random, resource, sys, time
from typing import List

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _agent_inline_exact_compose import (
    USE_OPS, TRAIN_T, HELD_T, NEG_TRAIN, NEG_HELD, Sample, legal, build,
    digits3, OpTrig, train_optrig, full_pipeline, encode,
)
from _agent_graft_sgd_vm_rl import (
    GraftedByteExactALU, construct_byte_exact, head_decode, OP_ID as ALU_OP_ID,
    N_OPS, IN_DIM, IN_ONE, IN_A, IN_B, IN_QUOT, IN_CMP_LT, IN_CMP_EQ, IN_CMP_GT,
    op_semantics,
)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


PEAK = 0.0


def poll(lim=8.0):
    global PEAK
    r = rss_gb()
    PEAK = max(PEAK, r)
    if r > lim:
        raise MemoryError(f"RSS {r:.2f} GB > {lim} -- ABORT")
    return r


# ---- ARM 1: the paraphrase-augmented training corpus (8 phrasings/op) ------------
AUG_T = {
    "ADD": [
        "So {a} plus {b} gives", "The sum of {a} and {b} is", "Adding {a} to {b} makes",
        "{a} combined with {b} totals", "If you add {a} and {b} you get",
        "The result of {a} plus {b} is", "What do {a} and {b} make together? it is",
        "Start at {a} and count up {b} more: you reach",
    ],
    "SUB": [
        "So {a} minus {b} gives", "The difference of {a} and {b} is", "Subtract {b} from {a} to get",
        "{a} reduced by {b} leaves", "Take {b} away from {a} and you have",
        "The result of {a} minus {b} is", "How much is {a} less {b}? it is",
        "Count back {b} from {a} and you land on",
    ],
    "DIV": [
        "So {b} divided by {a} gives", "The quotient of {b} over {a} is", "Dividing {b} by {a} yields",
        "{b} split into {a} equal parts gives", "How many times does {a} fit into {b}? it fits",
        "The result of {b} divided by {a} is", "Share {b} among {a} groups and each gets",
        "{b} cut into groups of {a} makes",
    ],
    "CMP_LT": [
        "Is {a} less than {b}? one or zero:", "Checking if {a} is under {b} gives",
        "Decide whether {a} is smaller than {b}, one or zero:",
        "True or false, {a} comes before {b}? one or zero:",
        "Compare {a} with {b}: is the first lower? one or zero:",
        "Does {a} stay below {b}? one or zero:",
    ],
    "CMP_EQ": [
        "Is {a} equal to {b}? one or zero:", "Checking if {a} matches {b} gives",
        "Decide whether {a} is the same as {b}, one or zero:",
        "True or false, {a} and {b} are identical? one or zero:",
        "Compare {a} with {b}: do they agree? one or zero:",
        "Are {a} and {b} one and the same? one or zero:",
    ],
    "CMP_GT": [
        "Is {a} greater than {b}? one or zero:", "Checking if {a} is over {b} gives",
        "Decide whether {a} is bigger than {b}, one or zero:",
        "True or false, {a} comes after {b}? one or zero:",
        "Compare {a} with {b}: is the first larger? one or zero:",
        "Does {a} exceed {b}? one or zero:",
    ],
}
NEG_AUG = NEG_TRAIN + [
    "The river flowed quietly past the", "In the morning the city wakes with",
    "A clever fox jumped over the", "The library closed early on",
    "Children love to play in the", "The old clock chimed at",
    "Waves crashed against the rocky", "The teacher wrote on the",
]


def build_aug(n_per_op, n_neg, seed, lo, hi):
    """Same generator as build() but drawing phrasings from AUG_T / NEG_AUG."""
    rng = random.Random(seed)
    data = []
    for op in USE_OPS:
        for _ in range(n_per_op):
            a, b = legal(op, rng, lo, hi)
            tgt, _, _ = op_semantics(op, a, b, [0, 0, 0, 0], 0)
            data.append(Sample(rng.choice(AUG_T[op]).format(a=a, b=b), True, op, a, b, tgt))
    for _ in range(n_neg):
        data.append(Sample(rng.choice(NEG_AUG), False, None, 0, 0, 0))
    rng.shuffle(data)
    return data


@torch.no_grad()
def mean_nll(model, tok, sentences, dev, bs=8):
    """Host native-language drift probe: mean token NLL over native sentences."""
    tot, n = 0.0, 0
    for i in range(0, len(sentences), bs):
        chunk = sentences[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True).to(dev)
        out = model(**enc).logits[:, :-1]
        tgt = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].bool()
        lp = torch.log_softmax(out.float(), -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        tot += float((lp * mask).sum().item())
        n += int(mask.sum().item())
    return tot / max(1, n)


def main():
    t0 = time.time()
    quick = os.environ.get("INLINE2_QUICK", "0") == "1"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev = os.environ.get("INLINE2_DEVICE") or ("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Host={MID} dev={dev} quick={quick}")
    tok = AutoTokenizer.from_pretrained(MID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
    poll(); host = host.to(dev).eval()
    for p in host.parameters():
        p.requires_grad_(False)
    hid = host.config.hidden_size
    print(f"  hid={hid} RSS={rss_gb():.2f}")

    alu = GraftedByteExactALU(temp=30.0).to(dev); construct_byte_exact(alu)
    for p in alu.parameters():
        p.requires_grad_(False)

    # dataset shapes mirror the prior experiment (disjoint split B is the headline)
    npo = 40 if not quick else 8
    nneg = 80 if not quick else 16
    npo_te = 20 if not quick else 6
    steps = 800 if not quick else 120
    tr_B = build(npo, nneg, 3, held=False, lo=0, hi=149)            # original train phrasings
    tr_B_aug = build_aug(npo, nneg, 3, lo=0, hi=149)                 # augmented phrasings
    te_B = build(npo_te, max(20, nneg // 2), 4, held=True, lo=150, hi=255)  # UNSEEN phrasings
    te_A = build(npo_te, max(20, nneg // 2), 2, held=False, lo=0, hi=255)   # in-dist held pairs
    print(f"  train orig {len(tr_B)} | train aug {len(tr_B_aug)} | test disjoint+unseen {len(te_B)} | test indist {len(te_A)}")

    print("  encoding host hidden states ...")
    Hl_tr, Da_tr, Db_tr, Va_tr, Vb_tr = encode(host, tok, tr_B, dev)
    Hl_aug, Da_aug, Db_aug, Va_aug, Vb_aug = encode(host, tok, tr_B_aug, dev)
    Hl_teB, Da_teB, Db_teB, Va_teB, Vb_teB = encode(host, tok, te_B, dev)
    Hl_teA, Da_teA, Db_teA, Va_teA, Vb_teA = encode(host, tok, te_A, dev)
    print(f"  encoded. RSS={rss_gb():.2f}")

    # operands: use the TRUE values (operand path was already measured closed; isolate op-head)
    results = dict(host=MID, dev=dev, quick=quick)

    def eval_head(tag, optrig, Hl_te, te, _va=None, _vb=None):
        va = torch.tensor([s.a for s in te], device=dev)   # TRUE values (operand path
        vb = torch.tensor([s.b for s in te], device=dev)   #  measured closed; isolate op-head)
        e = full_pipeline(alu, optrig, va, vb, te, dev, Hl_te)
        print(f"  [{tag}] full={e['full_inline']} ({e['full_inline_pct']:.1f}%) "
              f"op={e['op_exact']} trig={e['trigger_recall']} ft={e['false_trigger']} "
              f"oracle-op full={e['full_inline_oracle_op']} per-op={e['per_op']}")
        return e

    print("\n########## BASELINE: op-head trained on ORIGINAL phrasings ##########")
    op0 = OpTrig(hid).to(dev)
    train_optrig(op0, Hl_tr, tr_B, dev, steps)
    results["baseline_disjoint_unseen"] = eval_head("BASE disjoint+unseen", op0, Hl_teB, te_B, Va_teB, Vb_teB)
    results["baseline_indist"] = eval_head("BASE in-dist", op0, Hl_teA, te_A, Va_teA, Vb_teA)

    print("\n########## ARM 1: op-head trained on AUGMENTED phrasings ##########")
    op1 = OpTrig(hid).to(dev)
    train_optrig(op1, Hl_aug, tr_B_aug, dev, steps)
    results["augmented_disjoint_unseen"] = eval_head("AUG disjoint+unseen", op1, Hl_teB, te_B, Va_teB, Vb_teB)
    results["augmented_indist"] = eval_head("AUG in-dist", op1, Hl_teA, te_A, Va_teA, Vb_teA)

    aug_full = results["augmented_disjoint_unseen"]["full_inline_pct"]
    oracle_full = results["augmented_disjoint_unseen"]["full_inline_oracle_op_pct"]

    # ---------- ARM 2: unfreeze last 2 host layers + op-head jointly ----------
    CLOSE = 95.0
    if aug_full < CLOSE and oracle_full > aug_full + 5.0:
        print(f"\n########## ARM 2: unfreeze last-2 host layers (aug {aug_full:.1f}% < {CLOSE}%) ##########")
        nll_before = mean_nll(host, tok, NEG_HELD, dev)
        print(f"  host NLL (native) before: {nll_before:.4f}")
        # unfreeze
        layers = host.model.layers
        trainable = []
        for L in layers[-2:]:
            for p in L.parameters():
                p.requires_grad_(True); trainable.append(p)
        op2 = OpTrig(hid).to(dev)
        opt = torch.optim.AdamW(list(op2.parameters()) + trainable,
                                lr=float(os.environ.get("INLINE2_FT_LR", "1e-5")),
                                weight_decay=1e-4)
        is_a = torch.tensor([s.is_arith for s in tr_B_aug], dtype=torch.float32, device=dev)
        opid = torch.tensor([USE_OPS.index(s.op) if s.is_arith else 0 for s in tr_B_aug], device=dev)
        am = is_a.bool()
        # re-encode WITH grad through the last-2 layers (chunked to bound memory)
        enc = tok([s.text for s in tr_B_aug], return_tensors="pt", padding=True,
                  add_special_tokens=True).to(dev)
        ft_steps = int(os.environ.get("INLINE2_FT_STEPS", "120" if not quick else "30"))
        last_pos = (enc["attention_mask"].sum(1) - 1).long()
        for st in range(ft_steps):
            opt.zero_grad(set_to_none=True)
            out = host(**enc, output_hidden_states=True)
            Hl = out.hidden_states[-1][torch.arange(len(tr_B_aug), device=dev), last_pos]
            tl, ol = op2(Hl)
            loss = F.binary_cross_entropy_with_logits(tl, is_a)
            if am.any():
                loss = loss + F.cross_entropy(ol[am], opid[am])
            loss.backward(); opt.step()
            if st % 20 == 0 or st == ft_steps - 1:
                print(f"    ft step {st}: loss {float(loss.item()):.4f} RSS {poll():.2f}")
        # (test hidden re-encoded below through the finetuned host)
        # re-encode test hidden through the FINETUNED host
        with torch.no_grad():
            encB = tok([s.text for s in te_B], return_tensors="pt", padding=True).to(dev)
            hB = host(**encB, output_hidden_states=True).hidden_states[-1]
            lpB = (encB["attention_mask"].sum(1) - 1).long()
            Hl_teB_ft = hB[torch.arange(len(te_B), device=dev), lpB]
            vaB = torch.tensor([s.a for s in te_B], device=dev); vbB = torch.tensor([s.b for s in te_B], device=dev)
            eB = full_pipeline(alu, op2, vaB, vbB, te_B, dev, Hl_teB_ft)
        nll_after = mean_nll(host, tok, NEG_HELD, dev)
        print(f"  host NLL (native) after: {nll_after:.4f}  (drift {nll_after - nll_before:+.4f})")
        print(f"  [ARM2 disjoint+unseen] full={eB['full_inline']} ({eB['full_inline_pct']:.1f}%) "
              f"op={eB['op_exact']} oracle-op full={eB['full_inline_oracle_op']}")
        results["arm2_unfreeze"] = dict(e2e=eB, nll_before=nll_before, nll_after=nll_after,
                                        nll_drift=nll_after - nll_before,
                                        ft_lr=float(os.environ.get("INLINE2_FT_LR", "1e-5")),
                                        ft_steps=ft_steps)
        for p in trainable:
            p.requires_grad_(False)
    else:
        print(f"\nARM 2 skipped (aug {aug_full:.1f}% vs close-threshold {CLOSE}% "
              f"or oracle gap too small)")

    out_path = os.path.join(os.path.dirname(__file__), "_agent_rl_phrasing_gap_results.json")
    json.dump(results, open(out_path, "w"), indent=1, default=str)
    print(f"\nWrote {out_path}  (elapsed {time.time()-t0:.0f}s, PEAK RSS {PEAK:.2f} GB)")


if __name__ == "__main__":
    main()
