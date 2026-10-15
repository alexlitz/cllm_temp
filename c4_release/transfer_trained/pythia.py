#!/usr/bin/env python3
"""Secondary: Pythia-14M on 2-3 digit addition — probing + behavioral check.
Uses its own tokenizer, natural (non-reversed) format 'A+B=' answers digit-by-digit.
Honest framing: Pythia-14M is not trained for this; we measure what transfers
when the model has NOT grokked the algorithm.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, os, json
from transformers import GPTNeoXForCausalLM, AutoTokenizer, AutoModelForCausalLM

DEV = "cuda:0"
NAME = os.environ.get("MODEL", "EleutherAI/pythia-14m")
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME).to(DEV).eval()

def prompt(a, b):
    return f"{a}+{b}="

def digit_tokens(n):
    return [tok.encode(str(d))[0] for d in str(n)]

def behavioral(n=500, maxd=3):
    """Few-shot then zero-shot accuracy on 1-3 digit addition."""
    rng = np.random.default_rng(0)
    res = {}
    for nd in (1, 2, 3):
        correct = 0; total = 0; digits_correct = 0; digits_total = 0
        for _ in range(n // 10 * 10):
            a = int(rng.integers(10 ** (nd - 1), 10 ** nd)); b = int(rng.integers(10 ** (nd - 1), 10 ** nd))
            s = str(a + b)
            ids = tok(prompt(a, b), return_tensors="pt").to(DEV)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=len(s), do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:]).strip()
            total += 1
            correct += (gen == s)
            digits_total += len(s)
            digits_correct += sum(x == y for x, y in zip(gen, s))
        res[f"{nd}digit_exact"] = correct / total
        res[f"{nd}digit_digitacc"] = digits_correct / digits_total
        print(f"{nd}-digit: exact {correct}/{total} = {correct/total:.3f}, digit-acc {digits_correct/digits_total:.3f}")
    return res

def probing(nd=3, n=4000):
    """Linear probes at each layer for carry / operand digits, at the '=' position."""
    rng = np.random.default_rng(1)
    a = rng.integers(10 ** (nd - 1), 10 ** nd, size=n); b = rng.integers(10 ** (nd - 1), 10 ** nd, size=n)
    a = a.astype(int); b = b.astype(int)
    acts = {L: [] for L in range(model.config.num_hidden_layers + 1)}
    labels = {"carry_out_ones": [], "a_ones": [], "b_ones": []}
    seqs = []
    for ai, bi in zip(a, b):
        ids = tok(prompt(ai, bi), return_tensors="pt").to(DEV)
        seqs.append(ids["input_ids"][0])
        labels["carry_out_ones"].append(int((ai % 10 + bi % 10) >= 10))
        labels["a_ones"].append(ai % 10)
        labels["b_ones"].append(bi % 10)
    maxlen = max(len(s) for s in seqs)
    pad = tok.pad_token_id or tok.eos_token_id
    # capture hooks
    hs = [[] for _ in range(model.config.num_hidden_layers + 1)]
    hooks = []
    def mk(i):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            hs[i].append(o.detach())
        return h
    hooks.append(model.gpt_neox.embed_in.register_forward_hook(mk(0)))
    for i, lyr in enumerate(model.gpt_neox.layers):
        hooks.append(lyr.register_forward_hook(mk(i + 1)))
    with torch.no_grad():
        for s in seqs:
            hs[:] = [[] for _ in hs]
            model(s.unsqueeze(0))
            for i in range(len(hs)): acts[i].append(hs[i][-1][0, -1].cpu())  # last pos ('=')
    for h in hooks: h.remove()
    out = {}
    tr = np.arange(0, n // 2); te = np.arange(n // 2, n)
    for L in range(model.config.num_hidden_layers + 1):
        X = torch.stack(acts[L]).float()
        for name, y in labels.items():
            y = torch.tensor(y)
            nc = 2 if "carry" in name else 10
            net = nn.Linear(X.shape[1], nc).to(DEV)
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            Xtr, ytr = X[torch.tensor(tr)].to(DEV), y[torch.tensor(tr)].to(DEV)
            Xte, yte = X[torch.tensor(te)].to(DEV), y[torch.tensor(te)].to(DEV)
            for _ in range(300):
                i = torch.randperm(len(Xtr))[:1024]
                loss = F.cross_entropy(net(Xtr[i]), ytr[i])
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                acc = (net(Xte).argmax(-1) == yte).float().mean().item()
            # shuffled control
            net2 = nn.Linear(X.shape[1], nc).to(DEV); opt2 = torch.optim.Adam(net2.parameters(), lr=1e-2)
            ytr_s = ytr[torch.randperm(len(ytr))]
            for _ in range(300):
                i = torch.randperm(len(Xtr))[:1024]
                loss = F.cross_entropy(net2(Xtr[i]), ytr_s[i])
                opt2.zero_grad(); loss.backward(); opt2.step()
            with torch.no_grad():
                acc_c = (net2(Xte).argmax(-1) == yte).float().mean().item()
            out[f"L{L}_{name}"] = round(acc, 4); out[f"L{L}_{name}_ctrl"] = round(acc_c, 4)
            print(f"Pythia L{L} {name}: {acc:.3f} (ctrl {acc_c:.3f})")
    return out

if __name__ == "__main__":
    import sys
    res = {}
    if sys.argv[1] in ("all", "behav"): res["behavioral"] = behavioral()
    if sys.argv[1] in ("all", "probe"): res["probing"] = probing()
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pythia_results.json"), "w"), indent=1)
