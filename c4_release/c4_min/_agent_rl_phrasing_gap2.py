"""E3.2 — push the phrasing gap: more paraphrase diversity + a MID-LAYER read for the op head.

Prior measured state (_agent_rl_phrasing_gap.py): op head on the LAST layer's last-token
state; original 2-3 phrasings/op -> 58/120 full-inline on the disjoint-magnitude,
unseen-phrasing test; 6-8 phrasings/op -> 77/120 (64.2%); + last-2 layers unfrozen ->
83/120 at a host NLL drift of +0.146.  With the correct op supplied it is 120/120, so the
whole residual is op-from-phrasing.

Two things were wrong or untested there, and are handled here:
  * the 6-8/op augmentation set (AUG1 below) shares content words with the held-out
    templates ("take ... away", "combined", "totals", "the same as", "exceed", "below").
    The new POOL is a STRICT LEXICAL HOLD-OUT: none of the held-out templates' content
    words (combine, total, reduce, take/away, split, go into, below, same, exceed,
    determine, tell) appears in any POOL template.  AUG1 is kept and labelled.
  * the op head only ever read the last layer.  The digit CAM needed a mid layer
    (digit identity is clean at layers 0-16 and degrades at the top), so the op read is
    swept over layers x {last-token, mean-pool}.

Evaluations (operands are fed TRUE values everywhere, to isolate the op head):
  HELD   the original held-out test: HELD_T phrasings, magnitudes 150..255, 120 arith +
         40 native negatives (identical construction to the prior experiment).
  CV     leave-templates-out cross-validation over POOL (6 folds; test templates and
         test magnitudes both unseen), which does not depend on which templates I
         happened to call "held".
  UNFROZEN  on the best frozen read: unfreeze the 2 layers feeding the read at lr 1e-5,
         report HELD + host NLL drift on 40 native sentences (and the prior last-2 /
         last-layer variant for continuity).

Run:  HF_HOME=... PG2_DEVICE=cuda:0 python _agent_rl_phrasing_gap2.py
"""
from __future__ import annotations

import functools
import json
import os
import random
import resource
import time

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _agent_inline_exact_compose import (USE_OPS, TRAIN_T, HELD_T, NEG_TRAIN, NEG_HELD,
                                          Sample, legal, build, full_pipeline)
from _agent_rl_phrasing_gap import AUG_T as AUG1_T, NEG_AUG
from _agent_graft_sgd_vm_rl import GraftedByteExactALU, construct_byte_exact, op_semantics


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


PEAK = 0.0


def poll(lim=8.0):
    global PEAK
    r = rss_gb()
    PEAK = max(PEAK, r)
    if r > lim:
        raise MemoryError(f"RSS {r:.2f} GB > {lim}")
    return r


# --------------------------------------------------------------------------------------
# POOL: strict lexical hold-out w.r.t. HELD_T (see module docstring).  20-24 per op.
# --------------------------------------------------------------------------------------
POOL_T = {
    "ADD": [
        "So {a} plus {b} gives", "The sum of {a} and {b} is", "Adding {a} to {b} makes",
        "{a} added to {b} comes to", "If you add {a} and {b} you get",
        "The result of {a} plus {b} is", "What do {a} and {b} make together? it is",
        "Start at {a} and count up {b} more: you reach", "{a} and {b} put together make",
        "Increase {a} by {b} and you have", "Put {a} and {b} together and the amount is",
        "{a} more than {b} is", "Summing {a} with {b} yields",
        "I had {a} apples and got {b} more, so now I have",
        "The addition of {a} and {b} produces", "Tally {a} and {b}: altogether that is",
        "{a} + {b} =", "Raise {a} by {b} to obtain",
        "Joining {a} items with {b} items gives a pile of",
        "When {b} is added onto {a} the answer is", "Count {a} then {b} more, ending at",
        "Altogether, {a} and {b} amount to", "Add up {a} and {b}:",
        "Plus: {a} and {b} become",
    ],
    "SUB": [
        "So {a} minus {b} gives", "The difference of {a} and {b} is",
        "Subtract {b} from {a} to get", "{a} decreased by {b} is",
        "Removing {b} from {a} leaves", "The result of {a} minus {b} is",
        "How much is {a} less {b}? it is", "Count back {b} from {a} and you land on",
        "{a} with {b} knocked off is", "Deduct {b} from {a} and you have",
        "I had {a} coins and spent {b}, so I have", "{a} - {b} =",
        "Lower {a} by {b} to obtain", "After losing {b} out of {a}, what remains is",
        "Subtracting {b} from {a} yields", "The gap between {a} and {b} is",
        "Start at {a} and go down {b}: you reach", "{b} fewer than {a} is",
        "Knock {b} off {a} and it becomes", "From {a} remove {b}; the remainder is",
        "{a} shrinks by {b} to", "Minus: {a} less {b} becomes",
        "If {b} is subtracted from {a} the answer is", "Cut {a} down by {b} giving",
    ],
    "DIV": [
        "So {b} divided by {a} gives", "The quotient of {b} over {a} is",
        "Dividing {b} by {a} yields", "{b} shared equally among {a} gives each",
        "How many times does {a} fit inside {b}? it fits",
        "The result of {b} divided by {a} is", "Share {b} among {a} groups and each gets",
        "{b} cut into groups of {a} makes", "{b} / {a} =", "Divide {b} by {a} to get",
        "Partition {b} into {a} equal piles, each holding",
        "The whole-number ratio of {b} to {a} is", "{b} over {a}, rounded down, is",
        "Distribute {b} sweets to {a} kids, each receives",
        "Integer division of {b} by {a} produces",
        "Breaking {b} into {a} even shares gives",
        "Per group, {b} divided across {a} groups is",
        "How many groups of {a} are in {b}? there are", "Quotient: {b} by {a} becomes",
        "If {b} is divided by {a} the answer is",
        "{b} portioned out {a} ways leaves each with",
        "Deal {b} cards to {a} players, each gets",
    ],
    "CMP_LT": [
        "Is {a} less than {b}? one or zero:", "Checking if {a} is under {b} gives",
        "Decide whether {a} is smaller than {b}, one or zero:",
        "True or false, {a} comes before {b}? one or zero:",
        "Compare {a} with {b}: is the first lower? one or zero:",
        "Does {a} fall short of {b}? one or zero:", "{a} < {b}? one or zero:",
        "Is {a} beneath {b}? one or zero:", "Check: {a} is lesser than {b}, one or zero:",
        "Would {a} rank lower than {b}? one or zero:",
        "Answer one if {a} is smaller than {b}, else zero:",
        "Test whether {a} is strictly less than {b}, one or zero:",
        "Does {a} come in under {b}? one or zero:",
        "Smaller check: {a} versus {b}, one or zero:",
        "Flag whether {a} is lower than {b}, one or zero:",
        "{a} is tinier than {b}, true is one, false is zero:",
        "Report one when {a} undercuts {b}, otherwise zero:",
        "Judge if {a} sits under {b}, one or zero:",
        "Less-than test on {a} and {b} gives",
        "Evaluate {a} less than {b} as one or zero:",
    ],
    "CMP_EQ": [
        "Is {a} equal to {b}? one or zero:", "Checking if {a} matches {b} gives",
        "Decide whether {a} is identical to {b}, one or zero:",
        "True or false, {a} and {b} are identical? one or zero:",
        "Compare {a} with {b}: do they agree? one or zero:",
        "Are {a} and {b} equal? one or zero:", "{a} == {b}? one or zero:",
        "Does {a} equal {b}? one or zero:",
        "Answer one if {a} is exactly {b}, else zero:",
        "Test whether {a} and {b} coincide, one or zero:",
        "Is {a} precisely {b}? one or zero:",
        "Equality check: {a} versus {b}, one or zero:",
        "Flag whether {a} equals {b}, one or zero:",
        "{a} is {b}, true is one, false is zero:",
        "Report one when {a} and {b} are alike, otherwise zero:",
        "Do {a} and {b} have equal value? one or zero:",
        "Judge if {a} is no different from {b}, one or zero:",
        "Equals test on {a} and {b} gives",
        "Evaluate {a} equal to {b} as one or zero:",
        "Is there no difference between {a} and {b}? one or zero:",
    ],
    "CMP_GT": [
        "Is {a} greater than {b}? one or zero:", "Checking if {a} is over {b} gives",
        "Decide whether {a} is bigger than {b}, one or zero:",
        "True or false, {a} comes after {b}? one or zero:",
        "Compare {a} with {b}: is the first larger? one or zero:",
        "Does {a} surpass {b}? one or zero:", "{a} > {b}? one or zero:",
        "Is {a} above {b}? one or zero:", "Check: {a} is larger than {b}, one or zero:",
        "Would {a} rank higher than {b}? one or zero:",
        "Answer one if {a} is bigger than {b}, else zero:",
        "Test whether {a} is strictly more than {b}, one or zero:",
        "Does {a} top {b}? one or zero:",
        "Bigger check: {a} versus {b}, one or zero:",
        "Flag whether {a} is higher than {b}, one or zero:",
        "{a} is larger than {b}, true is one, false is zero:",
        "Report one when {a} outranks {b}, otherwise zero:",
        "Judge if {a} sits over {b}, one or zero:",
        "Greater-than test on {a} and {b} gives",
        "Evaluate {a} greater than {b} as one or zero:",
    ],
}
HELD_WORDS = ["combine", "total", "reduce", "take", "away", "split", "go into", "goes into",
              "below", "same", "exceed", "determine", "tell"]

NEG_POOL = NEG_AUG + [
    "There were 14 ducks on the", "He paid 30 dollars for the", "My flight leaves at 9 from",
    "The bridge is 200 years old and", "Chapter 7 begins with a", "Room 12 is down the",
    "The baker sold 40 loaves before", "A dozen eggs sat on the", "In 1990 the town built a",
    "The trail runs 5 miles through the", "Snow covered the quiet", "Her voice echoed across the",
    "The engine hummed as the", "Tall grass swayed in the", "He whistled while walking to the",
    "The lantern cast a warm", "Rain tapped softly on the", "The cat stretched out on the",
    "Lanterns floated down the", "The market smelled of fresh",
    "Is the weather nice today? I think", "Compare the two paintings and you will see",
    "Decide what to cook for", "True or false, the earth orbits the",
]
NATIVE_NLL = [
    "The capital of France is Paris, a city known for its museums.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the window to let in the cool evening air.",
    "The library closes at nine, so we should leave soon.",
    "Photosynthesis lets plants turn sunlight into chemical energy.",
    "He forgot his umbrella and got soaked on the way home.",
    "The committee will announce its decision next Tuesday.",
    "A good night's sleep improves memory and concentration.",
    "The train to the coast leaves from platform four.",
    "They planted tomatoes and basil in the back garden.",
    "The novel follows three generations of a farming family.",
    "Please remember to lock the door when you leave.",
    "The mountain pass is closed during the winter months.",
    "Her presentation covered the history of the printing press.",
    "The recipe calls for butter, flour, sugar and two eggs.",
    "Engineers inspected the bridge after the earthquake.",
    "The children built a sandcastle near the water's edge.",
    "Most birds migrate south before the first frost.",
    "He tuned the guitar and began to play a quiet song.",
    "The museum's new wing opens to the public in spring.",
    "Honey never spoils if it is stored in a sealed jar.",
    "The lawyer reviewed the contract line by line.",
    "A thin layer of ice covered the pond this morning.",
    "The orchestra rehearsed the symphony until midnight.",
    "Volcanic soil is often rich in minerals and very fertile.",
    "She wrote a letter to her grandmother every month.",
    "The bakery on the corner sells fresh bread at dawn.",
    "Astronomers discovered a new comet last week.",
    "The river floods the lower fields almost every spring.",
    "He repaired the old clock using parts from a watch.",
    "The festival attracts visitors from all over the region.",
    "Bees communicate the location of flowers by dancing.",
    "The ferry crosses the bay in about twenty minutes.",
    "Winter mornings here are dark, cold and very quiet.",
    "The students debated the question for over an hour.",
    "A sudden gust of wind scattered the papers everywhere.",
    "The chef tasted the soup and added a pinch of salt.",
    "Old maps of the coast show islands that no longer exist.",
    "The dog waited patiently by the door for its owner.",
    "Glass is made by melting sand at very high temperatures.",
]


def build_from(T, negs, n_per_tmpl, n_neg, seed, lo, hi, tmpl_filter=None):
    """Samples with a template id; n_per_tmpl draws per (op, template)."""
    rng = random.Random(seed)
    data = []
    for op in USE_OPS:
        for ti, t in enumerate(T[op]):
            if tmpl_filter is not None and not tmpl_filter(op, ti):
                continue
            for _ in range(n_per_tmpl):
                a, b = legal(op, rng, lo, hi)
                tgt, _, _ = op_semantics(op, a, b, [0, 0, 0, 0], 0)
                s = Sample(t.format(a=a, b=b), True, op, a, b, tgt)
                s.tid = ti
                data.append(s)
    for k in range(n_neg):
        s = Sample(negs[k % len(negs)], False, None, 0, 0, 0)
        s.tid = k % len(negs)
        data.append(s)
    rng.shuffle(data)
    return data


@torch.no_grad()
def encode_feats(host, tok, samples, dev, layers, bs=64):
    """{(L,'last')|(L,'mean'): [N,hid]} from the FROZEN host (no special tokens, as before)."""
    out = {(L, p): [] for L in layers for p in ("last", "mean")}
    for i in range(0, len(samples), bs):
        texts = [s.text for s in samples[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hs = host.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                        output_hidden_states=True).hidden_states
        m = enc["attention_mask"].float()
        last = (m.sum(1) - 1).long()
        ar = torch.arange(len(texts), device=dev)
        for L in layers:
            h = hs[L].float()
            out[(L, "last")].append(h[ar, last].cpu())
            out[(L, "mean")].append(((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)).cpu())
    return {k: torch.cat(v).to(dev) for k, v in out.items()}


class Head(nn.Module):
    """Same trigger+op MLP as OpTrig, with train-set standardisation baked in."""

    def __init__(self, hid, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.trig = nn.Sequential(nn.Linear(hid, 256), nn.GELU(), nn.Linear(256, 1))
        self.op = nn.Sequential(nn.Linear(hid, 256), nn.GELU(), nn.Linear(256, len(USE_OPS)))

    def forward(self, Hx):
        z = (Hx - self.mu) / self.sd
        return self.trig(z).squeeze(-1), self.op(z)


def train_head(X, samples, dev, seed, steps=800, lr=1e-3):
    torch.manual_seed(seed)
    mu = X.mean(0, keepdim=True)
    sd = X.std(0, keepdim=True).clamp_min(1e-4)
    h = Head(X.shape[1], mu, sd).to(dev)
    is_a = torch.tensor([s.is_arith for s in samples], dtype=torch.float32, device=dev)
    opid = torch.tensor([USE_OPS.index(s.op) if s.is_arith else 0 for s in samples], device=dev)
    am = is_a.bool()
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        tl, ol = h(X)
        loss = F.binary_cross_entropy_with_logits(tl, is_a) + F.cross_entropy(ol[am], opid[am])
        loss.backward()
        opt.step()
    return h


def evaluate(alu, head, X, samples, dev):
    va = torch.tensor([s.a for s in samples], device=dev)
    vb = torch.tensor([s.b for s in samples], device=dev)
    e = full_pipeline(alu, head, va, vb, samples, dev, X)
    n = e["n_arith"]
    f = lambda k: int(e[k].split("/")[0])
    return dict(n=n, full=f("full_inline"), op=f("op_exact"), trig=f("trigger_recall"),
                false_trig=e["false_trigger"], oracle=f("full_inline_oracle_op"),
                per_op=e["per_op"])


@torch.no_grad()
def host_nll(host, tok, dev, bs=20):
    tot, n = 0.0, 0
    for i in range(0, len(NATIVE_NLL), bs):
        enc = tok(NATIVE_NLL[i:i + bs], return_tensors="pt", padding=True).to(dev)
        lg = host(**enc).logits[:, :-1].float()
        tg = enc["input_ids"][:, 1:]
        mk = enc["attention_mask"][:, 1:].bool()
        lp = torch.log_softmax(lg, -1).gather(-1, tg.unsqueeze(-1)).squeeze(-1)
        tot += float(-(lp * mk).sum())
        n += int(mk.sum())
    return tot / n


def pooled(hs_L, mask, pool):
    m = mask.float()
    if pool == "last":
        return hs_L[torch.arange(hs_L.shape[0], device=hs_L.device), (m.sum(1) - 1).long()]
    return (hs_L * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)


def unfrozen_variant(host, tok, alu, dev, train, test, L, pool, unfreeze, head0, seed,
                     steps=150, lr=1e-5, bs=128):
    """Unfreeze `unfreeze` (layer indices) and co-train with the head read at layer L."""
    torch.manual_seed(seed)
    saved = {i: {k: v.detach().clone() for k, v in host.model.layers[i].state_dict().items()}
             for i in unfreeze}
    nll0 = host_nll(host, tok, dev)
    tr_params = []
    for i in unfreeze:
        for p in host.model.layers[i].parameters():
            p.requires_grad_(True)
            tr_params.append(p)
    head = Head(head0.mu.shape[1], head0.mu.clone(), head0.sd.clone()).to(dev)
    head.load_state_dict(head0.state_dict())
    opt = torch.optim.AdamW([dict(params=tr_params, lr=lr),
                             dict(params=list(head.parameters()), lr=1e-4)], weight_decay=1e-4)
    is_a = torch.tensor([s.is_arith for s in train], dtype=torch.float32, device=dev)
    opid = torch.tensor([USE_OPS.index(s.op) if s.is_arith else 0 for s in train], device=dev)
    texts = [s.text for s in train]
    g = torch.Generator().manual_seed(seed)
    class _Stop(Exception):
        pass

    grab = {}

    def _hook(_m, _i, out):
        # hidden state after layer L-1 == hidden_states[L]; stop the forward here so no
        # graph is built through the layers above the read (memory).
        grab["h"] = out[0] if isinstance(out, tuple) else out
        raise _Stop()

    for st in range(steps):
        idx = torch.randperm(len(train), generator=g)[:bs]
        enc = tok([texts[i] for i in idx.tolist()], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        if L < len(host.model.layers):
            hk = host.model.layers[L - 1].register_forward_hook(_hook)
            try:
                host.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            except _Stop:
                pass
            finally:
                hk.remove()
            hs = grab.pop("h").float()
        else:
            hs = host.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                            output_hidden_states=True).hidden_states[L].float()
        tl, ol = head(pooled(hs, enc["attention_mask"], pool))
        ia, oi = is_a[idx.to(dev)], opid[idx.to(dev)]
        am = ia.bool()
        loss = F.binary_cross_entropy_with_logits(tl, ia) + F.cross_entropy(ol[am], oi[am])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for p in tr_params:
        p.requires_grad_(False)
    with torch.no_grad():
        Xte = encode_feats(host, tok, test, dev, [L])[(L, pool)]
        res = evaluate(alu, head, Xte, test, dev)
    nll1 = host_nll(host, tok, dev)
    for i in unfreeze:                       # restore the host for the next variant
        host.model.layers[i].load_state_dict(saved[i])
    res.update(nll_before=nll0, nll_after=nll1, nll_drift=nll1 - nll0, unfreeze=list(unfreeze),
               read_layer=L, pool=pool, ft_lr=lr, ft_steps=steps, final_loss=float(loss.detach()))
    return res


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
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
    poll(); host = host.to(dev).eval()
    for p in host.parameters():
        p.requires_grad_(False)
    hid = host.config.hidden_size
    alu = GraftedByteExactALU(temp=30.0).to(dev); construct_byte_exact(alu)
    for p in alu.parameters():
        p.requires_grad_(False)

    # lexical hold-out audit (asserted, not assumed)
    leaks = [(op, t, w) for op in USE_OPS for t in POOL_T[op] for w in HELD_WORDS if w in t.lower()]
    assert not leaks, f"POOL shares held-out content words: {leaks[:5]}"
    assert not (set(sum(POOL_T.values(), [])) & set(sum(HELD_T.values(), [])))

    LAYERS = [4, 8, 12, 16, 20, 24] if not quick else [12, 24]
    SEEDS = [0, 1, 2] if not quick else [0]
    FEATS = [(L, p) for L in LAYERS for p in ("last", "mean")]
    results = dict(host=MID, dev=dev, layers=LAYERS, seeds=SEEDS,
                   pool_sizes={op: len(POOL_T[op]) for op in USE_OPS},
                   aug1_sizes={op: len(AUG1_T[op]) for op in USE_OPS},
                   held_words_excluded_from_pool=HELD_WORDS)

    # ---- the SAME held-out test as the prior experiment (te_B) ----
    te_held = build(20, 40, 4, held=True, lo=150, hi=255)
    # ---- training corpora (magnitudes 0..149), ~equal arith volume ----
    corp = {
        "ORIG(2-3/op)": build(240, 240, 3, held=False, lo=0, hi=149),
        "AUG1(6-8/op,lexical-overlap)": build_from(AUG1_T, NEG_AUG, 36, 240, 3, 0, 149),
        "POOL(20-24/op,strict-holdout)": build_from(POOL_T, NEG_POOL, 11, 240, 3, 0, 149),
    }
    if quick:
        corp = {k: v[:400] for k, v in corp.items()}
    print("encoding ...")
    Xte = encode_feats(host, tok, te_held, dev, LAYERS)
    Xtr = {k: encode_feats(host, tok, v, dev, LAYERS) for k, v in corp.items()}
    print(f"  encoded; sizes { {k: len(v) for k, v in corp.items()} } test {len(te_held)}  RSS {poll():.2f}")

    # ---- baseline reproduction (raw last_hidden_state head, original corpus) ----
    print("\n##### PART A: HELD test, corpus x read-layer x pooling (frozen host) #####")
    partA = {}
    best = None
    for cname, tr in corp.items():
        for (L, p) in FEATS:
            runs = []
            for sd in SEEDS:
                h = train_head(Xtr[cname][(L, p)], tr, dev, sd)
                runs.append(evaluate(alu, h, Xte[(L, p)], te_held, dev))
            fulls = [r["full"] for r in runs]
            ops = [r["op"] for r in runs]
            key = f"{cname}|L{L}|{p}"
            partA[key] = dict(full=fulls, op=ops, n=runs[0]["n"], trig=[r["trig"] for r in runs],
                              false_trig=[r["false_trig"] for r in runs],
                              oracle=[r["oracle"] for r in runs], per_op_seed0=runs[0]["per_op"],
                              mean_full=float(np.mean(fulls)))
            print(f"  {cname:32s} L{L:<2d} {p:4s} full={fulls} /{runs[0]['n']} "
                  f"(mean {np.mean(fulls):.1f} = {100*np.mean(fulls)/runs[0]['n']:.1f}%) "
                  f"trig={runs[0]['trig']} ft={runs[0]['false_trig']} per-op(s0)={runs[0]['per_op']}")
            if cname.startswith("POOL") and (best is None or np.mean(fulls) > best[0]):
                best = (float(np.mean(fulls)), L, p)
    results["partA_held"] = partA
    results["best_frozen_pool_read"] = dict(mean_full=best[0], layer=best[1], pool=best[2])
    print(f"  best frozen POOL read on HELD: L{best[1]} {best[2]}  mean full {best[0]:.1f}/120")

    # ---- PART B: leave-templates-out CV over POOL ----
    print("\n##### PART B: leave-templates-out CV over POOL (6 folds; unseen templates AND magnitudes) #####")
    NF = 6
    cv_tr = build_from(POOL_T, NEG_POOL, 11, 264, 11, 0, 149)
    cv_te = build_from(POOL_T, NEG_POOL, 6, 132, 12, 150, 255)
    if quick:
        cv_tr, cv_te = cv_tr[:600], cv_te[:300]
    Xcv_tr = encode_feats(host, tok, cv_tr, dev, LAYERS)
    Xcv_te = encode_feats(host, tok, cv_te, dev, LAYERS)
    partB = {}
    for (L, p) in FEATS:
        fold_pct = []
        for f in range(NF):
            tr_idx = [i for i, s in enumerate(cv_tr) if s.tid % NF != f]
            te_idx = [i for i, s in enumerate(cv_te) if s.tid % NF == f]
            tr_s = [cv_tr[i] for i in tr_idx]
            te_s = [cv_te[i] for i in te_idx]
            h = train_head(Xcv_tr[(L, p)][tr_idx], tr_s, dev, 0)
            r = evaluate(alu, h, Xcv_te[(L, p)][te_idx], te_s, dev)
            fold_pct.append(100.0 * r["full"] / r["n"])
        partB[f"L{L}|{p}"] = dict(fold_full_pct=fold_pct, mean=float(np.mean(fold_pct)),
                                  min=float(np.min(fold_pct)))
        print(f"  L{L:<2d} {p:4s} CV full-inline % per fold = {[round(x,1) for x in fold_pct]} "
              f"mean {np.mean(fold_pct):.1f}  min {np.min(fold_pct):.1f}")
    results["partB_cv"] = partB

    # ---- PART C: unfrozen variants (report HELD number AND host NLL drift) ----
    print("\n##### PART C: unfrozen variants (POOL corpus) #####")
    partC = {}
    tr = corp["POOL(20-24/op,strict-holdout)"]
    Lb, pb = best[1], best[2]
    variants = [("best-read: unfreeze 2 layers feeding it", Lb, pb, [Lb - 2, Lb - 1]),
                ("prior-style: last-layer read, unfreeze last 2", 24, "last", [22, 23])]
    for name, L, p, unf in variants:
        runs = []
        for sd in SEEDS:
            h0 = train_head(Xtr["POOL(20-24/op,strict-holdout)"][(L, p)], tr, dev, sd)
            frozen = evaluate(alu, h0, Xte[(L, p)], te_held, dev)
            r = unfrozen_variant(host, tok, alu, dev, tr, te_held, L, p, unf, h0, sd,
                                 steps=150 if not quick else 20)
            r["frozen_full_same_seed"] = frozen["full"]
            runs.append(r)
            print(f"  [{name}] seed {sd}: frozen {frozen['full']}/120 -> unfrozen {r['full']}/120 "
                  f"(op {r['op']}, trig {r['trig']}, ft {r['false_trig']}) "
                  f"NLL {r['nll_before']:.4f} -> {r['nll_after']:.4f} (drift {r['nll_drift']:+.4f})")
        partC[name] = runs
    results["partC_unfrozen"] = partC

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_agent_rl_phrasing_gap2_results.json")
    json.dump(results, open(out, "w"), indent=1, default=str)
    print(f"\nwrote {out}  elapsed {time.time()-t0:.0f}s  PEAK RSS {PEAK:.2f} GB")


if __name__ == "__main__":
    main()
