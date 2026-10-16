# census.py — EXPERIMENT 2: per-neuron legibility census at each width.
#
# For each MLP neuron (post-GELU, 4d per layer) and each attention head:
#  (a) SELECTIVITY: variance explained (eta^2) of the neuron's activation by
#      each ground-truth algorithm factor at each answer position k:
#      a_k (10-level), b_k (10-level), s_k=a_k+b_k (19-level), carry_in c_k
#      (2-level). Dominant factor = max; margin = top1-top2. Chance baseline
#      = eta^2 under label-shuffle (measured, per width/layer).
#  (b) CAUSAL: zero the neuron's post-GELU activation at ALL answer-region
#      positions, autoregressively regenerate, record per-digit error-rate
#      increases. Fingerprint = which digits it matters for.
#  (c) VERDICT per neuron: mono (one dominant factor, clean margin) / mixed
#      (several factors comparable) / inert (low selectivity AND ~no causal
#      effect). Head verdicts from carry-AUC of a linear probe on the head's
#      own output vector + causal ablation.
#
# Strictness: selectivity on a FRESH eval RNG (20k samples); causal effects
# measured per-digit with a 4k-sample ablation rerun (batched); shuffled-label
# chance baselines reported alongside.
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Adder, make_batch, encode, features, greedy_eval, DEV, ND, ANS_START

HERE = os.path.dirname(os.path.abspath(__file__))
K = ND + 1
N_EVAL = 20000
N_ABL = 2000
ETA_MONO = 0.30     # dominant factor must explain >=30% of neuron variance
MARGIN_MONO = 0.15  # and beat runner-up by >=15 points
INERT_ETA = 0.10    # below this on all factors and no causal effect -> inert
FACTORS = ["a", "b", "s", "carry"]


def eta2(x, g):
    """Variance explained of x by group labels g (1-D, int)."""
    g = np.asarray(g); x = np.asarray(x, dtype=np.float64)
    mu = x.mean()
    tot = ((x - mu) ** 2).sum()
    if tot <= 1e-12:
        return 0.0
    between = 0.0
    for lvl in np.unique(g):
        m = g == lvl
        between += m.sum() * (x[m].mean() - mu) ** 2
    return float(between / tot)


def collect(model, rng, n, cache_keys=("mlp_act",)):
    """Teacher-forced forward on n fresh samples; return activations + feats + tokens."""
    a, b = make_batch(rng, n)
    feats = features(a, b)
    acts = {f"L{l}_mlp_act": [] for l in range(model.n_layers)}
    resid = {f"L{l}_resid": [] for l in range(model.n_layers)}
    B = 1024
    model.eval()
    with torch.no_grad():
        for i in range(0, n, B):
            xs = torch.tensor([encode(int(ai), int(bi)) for ai, bi in zip(a[i:i + B], b[i:i + B])], device=DEV)
            c = {}
            model(xs, c)
            for k in acts: acts[k].append(c[k][0].cpu())
            for k in resid: resid[k].append(c[k][0].cpu())
    acts = {k: torch.cat(v) for k, v in acts.items()}   # (n, T, 4d)
    resid = {k: torch.cat(v) for k, v in resid.items()} # (n, T, d)
    return a, b, feats, acts, resid


def selectivity_census(model, rng):
    a, b, feats, acts, resid = collect(model, rng, N_EVAL)
    n_l = model.n_layers
    all_units = []
    for l in range(n_l):
        A = acts[f"L{l}_mlp_act"].numpy()          # (n, T, 4d)
        nU = A.shape[2]
        for u in range(nU):
            etas = {f: [] for f in FACTORS}
            for k in range(K):
                # activation of neuron u when predicting digit k = input pos 21+k
                x = A[:, ANS_START - 1 + k, u]
                for f in FACTORS:
                    etas[f].append(eta2(x, feats[("c" if f=="carry" else f)][:, k]))
            mean_eta = {f: float(np.mean(v)) for f, v in etas.items()}
            best_k = {f: int(np.argmax(v)) for f, v in etas.items()}
            ranked = sorted(mean_eta.items(), key=lambda t: -t[1])
            top1, top2 = ranked[0], ranked[1]
            all_units.append(dict(layer=l, unit=u, mean_eta=mean_eta,
                                  dominant=top1[0], eta1=top1[1], eta2nd=top2[1],
                                  margin=top1[1] - top2[1], best_k=best_k))
    # chance baseline: same neuron stats but shuffled labels
    rng2 = np.random.default_rng(999)
    chance = {f: [] for f in FACTORS}
    for l in range(n_l):
        A = acts[f"L{l}_mlp_act"].numpy()
        for u in range(0, A.shape[2], max(1, A.shape[2] // 64)):  # subsample neurons
            for f in FACTORS:
                k = 3
                x = A[:, ANS_START - 1 + k, u]
                g = feats[("c" if f=="carry" else f)][:, k].copy(); rng2.shuffle(g)
                chance[f].append(eta2(x, g))
    chance = {f: float(np.mean(v)) for f, v in chance.items()}
    return all_units, chance, acts, feats


def manual_forward(model, cur, zero_mlp=None, zero_head=None):
    """Replay of Adder.forward with optional (layer,unit) MLP-neuron zeroing at
    answer-region positions and (layer,head) head zeroing. Verify: matches
    model() logits exactly (asserted on first use in tests)."""
    import torch.nn.functional as Fn
    with torch.no_grad():
        Bc, Tc = cur.shape
        h = model.emb(cur) + model.pos(torch.arange(Tc, device=cur.device))
        mask = torch.where(torch.ones(Tc, Tc, device=cur.device).tril().bool(), 0.0, float("-inf"))
        for bi_, blk in enumerate(model.blocks):
            a_in = blk["ln1"](h)
            attn = blk["attn"]
            E = a_in @ attn.in_proj_weight.T + attn.in_proj_bias
            d = model.d; H = model.n_heads; hd = d // H
            q, k_, v = E.chunk(3, dim=-1)
            def split(z): return z.view(Bc, Tc, H, hd).transpose(1, 2)
            q, k_, v = split(q), split(k_), split(v)
            att = torch.softmax(q @ k_.transpose(-2, -1) / hd ** 0.5 + mask, dim=-1)
            ho = att @ v
            per_head = [ho[:, j] @ attn.out_proj.weight.detach()[:, j * hd:(j + 1) * hd].T for j in range(H)]
            if zero_head is not None and bi_ == zero_head[0]:
                per_head[zero_head[1]] = torch.zeros_like(per_head[zero_head[1]])
            ao = torch.stack(per_head, 0).sum(0) + attn.out_proj.bias.detach()
            h = h + ao
            m_in = blk["ln2"](h)
            pre = m_in @ blk["mlp"][0].weight.T + blk["mlp"][0].bias
            act = Fn.gelu(pre)
            if zero_mlp is not None and bi_ == zero_mlp[0]:
                act[..., ANS_START - 1:, zero_mlp[1]] = 0.0
            h = h + act @ blk["mlp"][2].weight.T + blk["mlp"][2].bias
        h = model.lnf(h)
        return h @ model.unemb.weight.T


def causal_census(model, rng, all_units, n=4000):
    """TEACHER-FORCED single-neuron ablation via manual_forward: zero the
    neuron's post-GELU activation at every answer-region position, measure
    per-digit newly-wrong rate vs the unablated pass. (Teacher-forced, not
    re-decoded — the standard causal-ablation approximation. Head ablations
    below DO re-decode.)"""
    a, b = make_batch(rng, n)
    gold = features(a, b)["r"]
    xs = torch.tensor([encode(int(ai), int(bi)) for ai, bi in zip(a, b)], device=DEV)

    def run_forward(zero=None):
        logits = manual_forward(model, xs[:, :-1], zero_mlp=zero)
        return logits[:, ANS_START - 1:ANS_START - 1 + K].argmax(-1).cpu().numpy()

    base = run_forward()
    base_ok = (base == gold)
    base_acc = base_ok.mean(0)
    for unit in all_units:
        g = run_forward(zero=(unit["layer"], unit["unit"]))
        ok = (g == gold)
        err_inc = (base_ok & ~ok).mean(0)
        unit["causal_err_inc"] = [float(x) for x in err_inc]
        unit["causal_total"] = float(err_inc.sum())
        tot = unit["causal_total"]
        unit["causal_frac_at_best_k"] = float(err_inc[unit["best_k"][unit["dominant"]]] / tot) if tot > 1e-9 else 0.0
    return base_acc


def verdict(unit):
    if unit["eta1"] < INERT_ETA and unit["causal_total"] < 0.005:
        return "inert"
    if unit["eta1"] >= ETA_MONO and unit["margin"] >= MARGIN_MONO:
        return "mono"
    if unit["eta1"] >= ETA_MONO:
        return "mixed"
    return "weak"


def per_head_outputs(model, tokens_batch):
    """Recompute per-head attention outputs manually (post value+WO slice)."""
    outs = []
    with torch.no_grad():
        x = tokens_batch
        B, T = x.shape
        h = model.emb(x) + model.pos(torch.arange(T, device=DEV))
        mask = torch.where(torch.ones(T, T, device=DEV).tril().bool(), 0.0, float("-inf"))
        for blk in model.blocks:
            a_in = blk["ln1"](h)
            attn = blk["attn"]
            E = a_in @ attn.in_proj_weight.T + attn.in_proj_bias
            d = model.d; H = model.n_heads; hd = d // H
            q, k_, v = E.chunk(3, dim=-1)
            def split(z): return z.view(B, T, H, hd).transpose(1, 2)
            q, k_, v = split(q), split(k_), split(v)
            att = torch.softmax(q @ k_.transpose(-2, -1) / hd ** 0.5 + mask, dim=-1)
            ho = att @ v                                     # (B,H,T,hd)
            W = attn.out_proj.weight.detach()                # (d, d)
            per_head = []
            for hh in range(H):
                cols = slice(hh * hd, (hh + 1) * hd)
                po = ho[:, hh] @ W[:, cols].T                # (B,T,d) head's residual write
                per_head.append(po)
            outs.append(torch.stack(per_head, dim=1))        # (B,H,T,d)
            ao = sum(per_head) + attn.out_proj.bias.detach()
            h = h + ao
            m = blk["mlp"](blk["ln2"](h))
            h = h + m
    return outs  # list over layers of (B,H,T,d)


def head_census2(model, rng, n=8000, n_abl=2000):
    """Per attention head: (a) CAUSAL — greedy re-decode with the head's
    residual write zeroed everywhere, per-digit error increase; (b) SELECTIVITY
    — best carry AUC of a linear probe on the head's own output vector."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    a, b = make_batch(rng, n_abl)
    gold = features(a, b)["r"]
    prompts = torch.tensor([encode(int(ai), int(bi))[:ANS_START] for ai, bi in zip(a, b)], device=DEV)

    def decode(zero_head=None):
        cur = prompts; gen = []
        for _ in range(K):
            logits = manual_forward(model, cur, zero_head=zero_head)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            gen.append(nxt); cur = torch.cat([cur, nxt], dim=1)
        return torch.cat(gen, 1).cpu().numpy()

    base = decode()
    base_ok = (base == gold)
    heads = []
    for l in range(model.n_layers):
        for hh in range(model.n_heads):
            g = decode(zero_head=(l, hh))
            ok = (g == gold)
            err = (base_ok & ~ok).mean(0)
            heads.append(dict(layer=l, head=hh, causal_err_inc=[float(x) for x in err], causal_total=float(err.sum())))

    # selectivity: carry probe on the head's own output vector
    rng2 = np.random.default_rng(777)
    a2, b2 = make_batch(rng2, n)
    f2 = features(a2, b2)
    B = 1024
    slices = {l: [] for l in range(model.n_layers)}
    for i in range(0, n, B):
        xs = torch.tensor([encode(int(ai), int(bi)) for ai, bi in zip(a2[i:i + B], b2[i:i + B])], device=DEV)
        outs = per_head_outputs(model, xs)
        for l in range(model.n_layers):
            slices[l].append(outs[l].cpu())
    for l in range(model.n_layers):
        slices[l] = torch.cat(slices[l])
    tr = np.arange(n) < n // 2
    for hd_ in heads:
        l, hh = hd_["layer"], hd_["head"]
        best_auc, best_k = 0.5, -1
        for k in [1, 2, 3, 4, 6, 8]:
            X = slices[l][torch.arange(n), hh, ANS_START - 1 + k].numpy()
            y = f2["c"][:, k]
            if y.min() == y.max(): continue
            m = LogisticRegression(max_iter=500).fit(X[tr], y[tr])
            auc = roc_auc_score(y[~tr], m.decision_function(X[~tr]))
            auc = max(auc, 1 - auc)
            if auc > best_auc: best_auc, best_k = auc, k
        hd_["carry_auc"] = float(best_auc) if best_k >= 0 else None
        hd_["carry_auc_k"] = best_k
    return heads


def main():
    ck_dir = os.path.join(HERE, "ckpts")
    results = {}
    for fn in sorted(os.listdir(ck_dir)):
        if not fn.endswith(".pt"): continue
        d = int(fn.split("_d")[1].split("_")[0]); L = int(fn.split("_L")[1].split(".")[0])
        key = f"d{d}_L{L}"
        if os.path.exists(os.path.join(HERE, f"census_{key}.json")):
            print("skip", key); continue
        print(f"=== census {key}", flush=True)
        model = Adder(d, L, 4).to(DEV)
        model.load_state_dict(torch.load(os.path.join(ck_dir, fn), weights_only=True))
        model.eval()
        units, chance, acts, feats = selectivity_census(model, np.random.default_rng(4242))
        print(f"  chance eta2: {chance}", flush=True)
        base_acc = causal_census(model, np.random.default_rng(555), units)
        print(f"  base per-digit acc: {np.round(base_acc,3)}", flush=True)
        heads = head_census2(model, np.random.default_rng(888))
        for u in units: u["verdict"] = verdict(u)
        from collections import Counter
        cnt = Counter(u["verdict"] for u in units)
        results[key] = dict(d=d, n_layers=L, n_neurons=len(units),
                            verdicts=dict(cnt), chance_eta2=chance,
                            base_digit_acc=[float(x) for x in base_acc],
                            units=units, heads=heads)
        json.dump(results[key], open(os.path.join(HERE, f"census_{key}.json"), "w"))
        print(f"  {key}: {dict(cnt)}", flush=True)
        del model
        torch.cuda.empty_cache()
    print(json.dumps({k: v["verdicts"] for k, v in results.items()}, indent=1))


if __name__ == "__main__":
    main()
