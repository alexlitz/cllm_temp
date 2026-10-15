#!/usr/bin/env python3
"""Interpretability battery on the trained adder transformer.
Run: python battery.py  (expects adder.pt in same dir)
Writes results JSON + prints report.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, json, os, sys
from train_addition import TinyAdder, encode, TOK, ND, SEQ, DEV, VOCAB

HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(1); np.random.seed(1)
model = TinyAdder().to(DEV)
model.load_state_dict(torch.load(os.path.join(HERE, "adder.pt"), map_location=DEV))
model.eval()
ANS = ND * 2 + 2  # index of first answer token in full seq


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 10 ** ND, size=n)
    b = rng.integers(0, 10 ** ND, size=n)
    hi = rng.random(n) < 0.5
    b[hi] = 10 ** ND - 1 - rng.integers(0, 10 ** 7, size=hi.sum())
    return a, b


def full_seq(a, b):
    toks, out = encode(int(a), int(b))
    return toks + out


def cache_acts(seqs):
    """Return residual-stream cache [layer][B,T,d] with layer 0 = post-embed.
    Also attention weights per layer/head."""
    xs = torch.tensor(seqs, device=DEV)
    B, T = xs.shape
    h = model.emb(xs) + model.pos(torch.arange(T, device=DEV))
    caches = [h.detach()]
    attns = []
    for blk in model.blocks:
        a_in = blk["ln1"](h)
        attn_out, w = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=True, average_attn_weights=False)
        attns.append(w.detach())
        h = h + attn_out
        h = h + blk["mlp"](blk["ln2"](h))
        caches.append(h.detach())
    return caches, attns, xs


# ---------------- 1. PROBING ----------------
def probe_acc(X_train, y_train, X_test, y_test, kind="linear"):
    if kind == "linear":
        net = nn.Linear(X_train.shape[1], int(y_train.max()) + 1).to(DEV)
    else:
        net = nn.Sequential(nn.Linear(X_train.shape[1], 64), nn.GELU(), nn.Linear(64, int(y_train.max()) + 1)).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        i = torch.randperm(len(X_train))[:1024]
        loss = F.cross_entropy(net(X_train[i].to(DEV)), y_train[i].to(DEV))
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(X_test.to(DEV)).argmax(-1).cpu()
    return (pred == y_test).float().mean().item()


def run_probing():
    print("\n=== 1. PROBING (train on digit-positions 0-4, eval on 5-10) ===")
    a, b = make_data(12000, 7)
    seqs = [full_seq(ai, bi) for ai, bi in zip(a, b)]
    caches, _, xs = cache_acts(seqs)
    labels = {}
    for k in range(ND + 1):
        ci = 0
        for j in range(k):
            ci += (int(str(ai := 0)) if False else 0)
    # compute carry-in c_k per sample
    A = np.array([[int(c) for c in str(x).zfill(ND)[::-1]] for x in a])
    Bm = np.array([[int(c) for c in str(x).zfill(ND)[::-1]] for x in b])
    carry = np.zeros((len(a), ND + 1), dtype=np.int64)
    c = np.zeros(len(a), dtype=np.int64)
    for k in range(ND):
        tot = A[:, k] + Bm[:, k] + c
        c = (tot // 10)
        carry[:, k + 1] = c
    res = {}
    # split: probe position tokens k in 0..4 train, 5..10 eval
    train_ks = list(range(0, 5)); test_ks = list(range(5, ND + 1))
    for li, cache in enumerate(caches):
        for name, labelfn in [
            ("carry_in_k", lambda k: carry[:, k]),
            ("digit_a_k", lambda k: A[:, k]),
            ("digit_b_k", lambda k: Bm[:, k]),
        ]:
            for kind in ["linear", "mlp"]:
                Xtr, ytr, Xte, yte = [], [], [], []
                shuf = torch.randperm(len(a))
                tr_idx = shuf[:8000]; te_idx = shuf[8000:]
                for k in train_ks:
                    if name != "carry_in_k" and k >= ND: continue  # no operand digit at pos 10
                    pos = ANS - 1 + k  # token predicting r_k
                    Xtr.append(cache[tr_idx, pos]); ytr.append(torch.tensor(labelfn(k)[tr_idx.cpu().numpy()]))
                for k in test_ks:
                    if name != "carry_in_k" and k >= ND: continue
                    pos = ANS - 1 + k
                    Xte.append(cache[te_idx, pos]); yte.append(torch.tensor(labelfn(k)[te_idx.cpu().numpy()]))
                Xtr = torch.cat(Xtr).float().cpu(); ytr = torch.cat(ytr)
                Xte = torch.cat(Xte).float().cpu(); yte = torch.cat(yte)
                acc = probe_acc(Xtr, ytr, Xte, yte, kind)
                # shuffled-label control
                ytr_s = ytr[torch.randperm(len(ytr))]
                acc_c = probe_acc(Xtr, ytr_s, Xte, yte, kind)
                res[f"L{li}_{name}_{kind}"] = round(acc, 4)
                res[f"L{li}_{name}_{kind}_ctrl"] = round(acc_c, 4)
                print(f"L{li} {name:11s} {kind:6s}: {acc:.3f} (shuffled-ctrl {acc_c:.3f})")
    return res


# ---------------- 2. ACTIVATION PATCHING ----------------
def run_patching():
    print("\n=== 2. ACTIVATION PATCHING (swap operand digit, measure output-digit changes) ===")
    rng = np.random.default_rng(11)
    n = 300
    results = {"natural": [], "layer_pos": {}}
    agree_total = 0; pred_total = 0
    for _ in range(n):
        a = int(rng.integers(1, 10 ** ND)); b = int(rng.integers(1, 10 ** ND))
        k = int(rng.integers(0, ND))
        A = str(a).zfill(ND)[::-1]; Bs = str(b).zfill(ND)[::-1]
        old = int(A[k]); new = (old + 1 + int(rng.integers(0, 8))) % 10
        A2 = A[:k] + str(new) + A[k + 1:]
        a2 = int(A2[::-1])
        s1, s2 = full_seq(a, b), full_seq(a2, b)
        r1 = str(a + b).zfill(ND + 1)[::-1]; r2 = str(a2 + b).zfill(ND + 1)[::-1]
        changed = [j for j in range(ND + 1) if r1[j] != r2[j]]
        # carry prediction: j=k always; j>k iff carry chain through 9s from k
        pred = {k}
        cc = (int(A[k]) + int(Bs[k])) // 10  # orig carry out of k (ignore carry-in diff: both may differ; use full)
        # exact: recompute
        def carryout(x, y, k):
            c = 0
            for i in range(k + 1):
                c = (int(x[i]) + int(y[i]) + c) // 10
            return c
        c1 = carryout(A, Bs, k); c2 = carryout(A2, Bs, k)
        j = k + 1
        while j < ND and ((int(A[j]) + int(Bs[j]) + c1) % 10 == 9 or (int(A2[j]) + int(Bs[j]) + c2) % 10 == 9) and c1 != c2:
            # digit j changes if sums+carry differ mod 10
            pred.add(j)
            c1 = (int(A[j]) + int(Bs[j]) + c1) // 10
            c2 = (int(A2[j]) + int(Bs[j]) + c2) // 10
            j += 1
        if c1 != c2: pred.add(j)
        agree = set(changed) == pred
        agree_total += agree; pred_total += 1
        results["natural"].append({"k": k, "changed": changed, "predicted": sorted(pred), "agree": agree})
    print(f"carry-model prediction of output-change sets: {agree_total}/{pred_total} exact agreements")
    # layer/position patching on the residual stream
    a, b = make_data(200, 21)
    layer_stats = {}
    for _ in range(60):
        idx = int(rng.integers(0, 200))
        ai, bi = int(a[idx]), int(b[idx])
        k = int(rng.integers(0, ND))
        A = str(ai).zfill(ND)[::-1]; Bs = str(bi).zfill(ND)[::-1]
        new = (int(A[k]) + 3) % 10
        ai2 = int((A[:k] + str(new) + A[k + 1:])[::-1])
        s1, s2 = full_seq(ai, bi), full_seq(ai2, bi)
        r2 = str(ai2 + bi).zfill(ND + 1)[::-1]
        r1 = str(ai + bi).zfill(ND + 1)[::-1]
        for li in range(len(model.blocks) + 1):
            # patch single position k (the changed operand token) into run of s2
            x1 = torch.tensor([s1], device=DEV); x2 = torch.tensor([s2], device=DEV)
            def run_with_patch(patch=None):
                with torch.no_grad():
                    h = model.emb(x2) + model.pos(torch.arange(x2.shape[1], device=DEV))
                    cur = 0
                    hs = []
                    for blk in model.blocks:
                        a_in = blk["ln1"](h)
                        ao, _ = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=False)
                        h = h + ao; h = h + blk["mlp"](blk["ln2"](h))
                        hs.append(h)
                    # now redo properly with caching from x1
                return hs
            # manual: caches from s1
            with torch.no_grad():
                def get_caches(x):
                    h = model.emb(x) + model.pos(torch.arange(x.shape[1], device=DEV))
                    cs = [h]
                    for blk in model.blocks:
                        a_in = blk["ln1"](h)
                        ao, _ = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=False)
                        h = h + ao + 0 * blk["mlp"](blk["ln2"](h))
                        # NOTE need mlp added
                    return cs
            # full correct implementation
            with torch.no_grad():
                def forward_cached(x):
                    h = model.emb(x) + model.pos(torch.arange(x.shape[1], device=DEV))
                    outs = [h]
                    for blk in model.blocks:
                        a_in = blk["ln1"](h)
                        ao, _ = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=False)
                        h = h + ao
                        h = h + blk["mlp"](blk["ln2"](h))
                        outs.append(h)
                    return outs
                c1 = forward_cached(x1); c2 = forward_cached(x2)
                for li in range(len(model.blocks) + 1):
                    h = c2[0].clone()
                    for bi_, blk in enumerate(model.blocks):
                        if bi_ == li:  # patch at entry of layer li (li=0 => embeddings)
                            pass
                        a_in = blk["ln1"](h)
                        if bi_ == li:
                            a_in[:, k] = blk["ln1"](c1[li])[:, k]
                        ao, _ = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=False)
                        h = h + ao
                        h = h + blk["mlp"](blk["ln2"](h))
                    logits = model.unemb(model.lnf(h))
                    gen = []
                    cur = x2
                    # regenerate answer with patched prompt-context: simpler — teacher-forced argmax on answer positions
                    g = logits[:, ANS - 1:SEQ - 1].argmax(-1)[0].cpu().numpy()
                    gstr = "".join(str(t) for t in g)
                    match = (gstr == r2)
                    key = f"L{li}"
                    layer_stats.setdefault(key, {"toward_patched": 0, "n": 0})
                    layer_stats[key]["n"] += 1
                    layer_stats[key]["toward_patched"] += int(match)
    for k2, v in sorted(layer_stats.items()):
        print(f"patch operand-digit token at {k2}: answer matches patched-prompt truth {v['toward_patched']}/{v['n']}")
    return {"natural_agree": agree_total / pred_total, "layer_patch": {k: v["toward_patched"] / v["n"] for k, v in layer_stats.items()}}


# ---------------- 3. ATTENTION ROLES ----------------
def run_attention():
    print("\n=== 3. ATTENTION ROLE ANALYSIS ===")
    a, b = make_data(200, 33)
    seqs = [full_seq(ai, bi) for ai, bi in zip(a, b)]
    _, attns, xs = cache_acts(seqs)
    roles = []
    for li, w in enumerate(attns):  # w: [B, H, T, T]
        for hd in range(w.shape[1]):
            # for each answer-predicting position p=ANS-1+k, where does this head attend?
            tgt_classes = {"a_operand": 0, "b_operand": 0, "prev_answer": 0, "local": 0, "other": 0}
            for k in range(ND + 1):
                p = ANS - 1 + k
                aw = w[:, hd, p, :].mean(0).cpu().numpy()  # avg over inputs
                am = int(aw[:p + 1].argmax())
                if am < ND: tgt_classes["a_operand"] += 1
                elif am == ND: tgt_classes["other"] += 1
                elif ND + 1 <= am < ND * 2 + 1: tgt_classes["b_operand"] += 1
                elif am == ND * 2 + 1: tgt_classes["other"] += 1
                elif am == p: tgt_classes["local"] += 1
                else: tgt_classes["prev_answer"] += 1
            # stability: does argmax class agree per-input?
            agree = 0; tot = 0
            for k in range(0, ND + 1, 3):
                p = ANS - 1 + k
                per = w[:, hd, p, :].argmax(-1).cpu().numpy()
                for am in per:
                    tot += 1
                    if am < ND or ND + 1 <= am < ND * 2 + 1: agree += 1
            roles.append({"layer": li, "head": hd, "target_counts": tgt_classes,
                          "operand_argmax_frac": round(agree / max(tot, 1), 3)})
            print(f"L{li}H{hd}: avg-argmax targets {tgt_classes}, per-input operand-argmax frac {agree/max(tot,1):.2f}")
    return roles


# ---------------- 4. LOGIT LENS ----------------
def run_logit_lens():
    print("\n=== 4. LOGIT LENS DEPTH SCAN ===")
    a, b = make_data(1000, 44)
    seqs = [full_seq(ai, bi) for ai, bi in zip(a, b)]
    caches, _, xs = cache_acts(seqs)
    out = {}
    for li, cache in enumerate(caches):
        with torch.no_grad():
            h = model.lnf(cache)
            logits = model.unemb(h)  # B,T,V
            digit_slice = slice(0, 10)
            accs = []
            for k in range(ND + 1):
                p = ANS - 1 + k
                pred = logits[:, p, digit_slice].argmax(-1).cpu().numpy()
                truth = xs[:, ANS + k].cpu().numpy()
                accs.append((pred == truth).mean())
            out[f"L{li}"] = [round(x, 3) for x in accs]
            print(f"L{li}: per-digit acc {['%.2f' % x for x in accs]}")
    return out


if __name__ == "__main__":
    results = {}
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "probe"): results["probing"] = run_probing()
    if which in ("all", "patch"): results["patching"] = run_patching()
    if which in ("all", "attn"): results["attention"] = run_attention()
    if which in ("all", "lens"): results["logit_lens"] = run_logit_lens()
    with open(os.path.join(HERE, f"battery_{which}.json"), "w") as f:
        json.dump(results, f, indent=1, default=str)
    print("\nsaved", f"battery_{which}.json")
