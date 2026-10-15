#!/usr/bin/env python3
"""Train a small causal transformer on 10-digit addition (digit-tokenized).

Format (LSB-first, standard for carry learnability):
  a_0..a_9 + b_0..b_9 = r_0..r_10
where digits are least-significant-first, r has 11 digits.
Vocab: 0-9, '+', '='  (12 tokens).
Model: 2-layer, d_model=128, 4 heads, causal, learned pos-emb.
"""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, os, sys

torch.manual_seed(0); np.random.seed(0)
DEV = "cuda:0"
ND = 10  # digits
VOCAB = 12
PAD = None  # no padding needed: fixed length
SEQ = ND + 1 + ND + 1 + ND + 1  # 10 + '+' + 10 + '=' + 11 = 33

TOK = {c: i for i, c in enumerate("0123456789+=")}
TOK_DIG = {i: int(c) for c, i in TOK.items() if c.isdigit()}


def encode(a, b):
    s = str(a).zfill(ND)[::-1]
    t = str(b).zfill(ND)[::-1]
    r = str(a + b).zfill(ND + 1)[::-1]
    toks = [TOK[c] for c in s] + [TOK["+"]] + [TOK[c] for c in t] + [TOK["="]]
    out = [TOK[c] for c in r]
    return toks, out


class TinyAdder(nn.Module):
    def __init__(self, d=128, n_layers=2, n_heads=4):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(SEQ, d)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln1=nn.LayerNorm(d), attn=nn.MultiheadAttention(d, n_heads, batch_first=True),
                ln2=nn.LayerNorm(d), mlp=nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)))))
        self.lnf = nn.LayerNorm(d)
        self.unemb = nn.Linear(d, VOCAB, bias=False)
        self.d = d

    def forward(self, x, return_cache=False):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))
        caches = []
        for blk in self.blocks:
            a_in = blk["ln1"](h)
            attn_out, _ = blk["attn"](a_in, a_in, a_in, attn_mask=torch.where(torch.ones(a_in.shape[1], a_in.shape[1], device=DEV).tril().bool(), 0.0, float('-inf')), need_weights=False)
            h = h + attn_out
            m = blk["mlp"](blk["ln2"](h))
            h = h + m
            if return_cache:
                caches.append(h.detach())
        h = self.lnf(h)
        logits = self.unemb(h)
        if return_cache:
            return logits, caches
        return logits


def batch(bs, rng):
    a = rng.integers(0, 10 ** ND, size=bs)
    b = rng.integers(0, 10 ** ND, size=bs)
    # ensure ~half have a+b >= 10^10 to learn the 11th digit
    hi = rng.random(bs) < 0.5
    b[hi] = 10 ** ND - 1 - rng.integers(0, 10 ** 7, size=hi.sum())
    xs, ys = [], []
    for ai, bi in zip(a, b):
        toks, out = encode(int(ai), int(bi))
        xs.append(toks + out)  # full sequence; loss only on out positions
    xs = torch.tensor(xs, device=DEV)
    ans_start = ND * 2 + 2
    logits = model(xs[:, :-1])
    tgt = xs[:, 1:]
    # mask: only answer positions (first out token predicted at pos ans_start-1)
    mask = torch.zeros_like(tgt, dtype=torch.bool)
    mask[:, ans_start - 1:] = True
    loss = F.cross_entropy(logits[mask], tgt[mask])
    return loss


def evaluate(n=2000, seed=123):
    rng = np.random.default_rng(seed)
    model.eval()
    correct = 0
    with torch.no_grad():
        remaining = n
        while remaining > 0:
            bs = min(256, remaining)
            a = rng.integers(0, 10 ** ND, size=bs)
            b = rng.integers(0, 10 ** ND, size=bs)
            hi = rng.random(bs) < 0.5
            b[hi] = 10 ** ND - 1 - rng.integers(0, 10 ** 7, size=hi.sum())
            prompts = []
            for ai, bi in zip(a, b):
                toks, _ = encode(int(ai), int(bi))
                prompts.append(toks)
            xs = torch.tensor(prompts, device=DEV)
            ans_start = ND * 2 + 2
            cur = xs
            gen = []
            for _ in range(ND + 1):
                logits = model(cur)
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                gen.append(nxt)
                cur = torch.cat([cur, nxt], dim=1)
            gen = torch.cat(gen, 1).cpu().numpy()
            for ai, bi, g in zip(a, b, gen):
                r = str(int(ai) + int(bi)).zfill(ND + 1)[::-1]
                if "".join(str(x) for x in g) == r:
                    correct += 1
            remaining -= bs
    model.train()
    return correct


model = TinyAdder().to(DEV)
if __name__ != "__main__":
    pass


def main():
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    rng = np.random.default_rng(0)
    t0 = time.time()
    step = 0
    while time.time() - t0 < 600:  # up to 10 min
        for _ in range(100):
            loss = batch(256, rng)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); step += 1
        acc = evaluate(512)
        print(f"step {step} loss {loss.item():.4f} heldout-512 acc {acc}/512 = {acc/512:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc == 512:
            acc2 = evaluate(2000)
            print(f"full heldout-2000 acc {acc2}/2000 = {acc2/2000:.4f}", flush=True)
            if acc2 / 2000 >= 0.99:
                break

    acc_final = evaluate(5000)
    print(f"FINAL heldout-5000 exact-match acc: {acc_final}/5000 = {acc_final/5000:.4f}")
    torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), "adder.pt"))
    print("saved adder.pt; params:", sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    main()
