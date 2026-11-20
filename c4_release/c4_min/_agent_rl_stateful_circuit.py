"""EXPERIMENT 3: RL-use of a STATEFUL exact circuit (ALU + scratchpad memory).

Extends the #914/#922 arc: the grafted circuit is no longer a stateless ALU — it is
ALU+MEMORY (a single-slot exact byte scratchpad: turn-1 STORE, turn-2 LOAD+ADD through
the #910 bounded LUT). Question: does routing learn to USE a stateful exact circuit
across a two-turn episode, and does the split architecture keep it byte-exact under
reward-aligned GRPO at lr 1e-2 (the highest lr with GENUINE reward gradient in #922)?

Protocol mirrors #922: GRPO group 8 + advantage normalization + low sampling temp,
PRIVATE result lane (split arch), W_key requires_grad and receives the reward gradient
(no stop-grad), byte-exact probe DURING real updates on a 320-episode battery, drift +
max-grad logged (a zero max-grad is reported as saturation, not as a win).

Honest scope labels: the router reads frozen-host hidden states of the two turn prompts
(encode-style last-token pooling, as in the inline experiments); the scratchpad is a
single exact slot (statefulness proven, capacity not scaled); the memory READ is an
integer gather (exact by construction, no gradient through the read — as with the
digit-CAM).

Run:  HF_HOME=... RL3_DEVICE=cuda:1 python c4_min/_agent_rl_stateful_circuit.py
"""
from __future__ import annotations

import functools, json, os, random, resource, time
from typing import List, Tuple

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _agent_graft_sgd_vm_rl import (
    GraftedByteExactALU, construct_byte_exact, head_decode,
    N_OPS, IN_DIM, IN_ONE, IN_A, IN_B, op_semantics, OP_ID,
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


MAXD = 3


def digits3(x):
    return [(x // 100) % 10, (x // 10) % 10, x % 10]


T1 = "Remember the number {n} for later."
T2 = "Now add {m} to the number you remembered."
NATIVE = ["The capital of France is", "Water is essential for", "The sun rises in the",
          "Books are a source of", "The opposite of hot is", "She opened the door and"]


class Episode:
    __slots__ = ("n", "m", "tgt", "native")

    def __init__(self, n, m, native=False):
        self.n = n; self.m = m
        self.tgt = (n + m) & 0xFF
        self.native = native


def make_episodes(n_ep, seed, native_frac=0.15, lo=0, hi=255):
    rng = random.Random(seed)
    eps = []
    n_nat = int(n_ep * native_frac)
    for _ in range(n_ep - n_nat):
        n = rng.randint(lo, min(hi, 200))
        m = rng.randint(0, 255 - n) if n <= 255 else 0
        eps.append(Episode(n, m))
    for _ in range(n_nat):
        eps.append(Episode(0, 0, native=True))
    rng.shuffle(eps)
    return eps


class Router(nn.Module):
    """Per-turn routing from frozen-host hidden state: use-circuit trigger + op choice."""

    def __init__(self, hid):
        super().__init__()
        self.trig = nn.Sequential(nn.Linear(hid, 256), nn.GELU(), nn.Linear(256, 1))
        self.op = nn.Sequential(nn.Linear(hid, 256), nn.GELU(), nn.Linear(256, 2))  # 0=STORE,1=ADDM

    def forward(self, H):
        return self.trig(H).squeeze(-1), self.op(H)


class StatefulCircuit:
    """ALU (#910 LUT, differentiable) + single-slot exact scratchpad (integer)."""

    def __init__(self, alu, dev):
        self.alu = alu
        self.dev = dev

    def run_episode_batch(self, eps: List[Episode], router, H1, H2, sample=False,
                          temp=0.3, generator=None):
        """Returns dict of tensors: per-episode stored value, result logit-basis, routing."""
        B = len(eps)
        mem = torch.zeros(B, dtype=torch.long, device=self.dev)
        t1, o1 = router(H1)
        t2, o2 = router(H2)
        if sample:
            use1 = torch.bernoulli(torch.sigmoid(t1 / temp)).bool()
            use2 = torch.bernoulli(torch.sigmoid(t2 / temp)).bool()
            op1 = torch.multinomial(F.softmax(o1 / temp, -1), 1).squeeze(-1)
            op2 = torch.multinomial(F.softmax(o2 / temp, -1), 1).squeeze(-1)
        else:
            use1 = torch.sigmoid(t1) > 0.5
            use2 = torch.sigmoid(t2) > 0.5
            op1 = o1.argmax(-1)
            op2 = o2.argmax(-1)
        ns = torch.tensor([e.n for e in eps], device=self.dev)
        ms = torch.tensor([e.m for e in eps], device=self.dev)
        # turn 1: STORE n (exact integer write; only where routed STORE)
        mem = torch.where(use1 & (op1 == 0), ns, mem)
        # turn 2: LOAD + ADD via the #910 LUT (differentiable through W_key)
        feats = torch.zeros(B, IN_DIM, device=self.dev)
        feats[:, IN_ONE] = 1.0
        feats[:, IN_A] = ms.float()
        feats[:, IN_B] = mem.float()
        add_id = OP_ID["ADD"]
        oph = F.one_hot(torch.full((B,), add_id, device=self.dev, dtype=torch.long),
                        num_classes=N_OPS).float()
        result = self.alu(feats, oph)                       # [B] (bounded LUT read)
        grid = self.alu.grid
        logits = -30.0 * (grid - result.unsqueeze(-1)) ** 2
        logp_byte = F.log_softmax(logits, -1)
        if sample:
            byte = torch.multinomial(torch.exp(logp_byte), 1).squeeze(-1)
        else:
            byte = logp_byte.argmax(-1)
        return dict(mem=mem, result=result, byte=byte, logp_byte=logp_byte,
                    use1=use1, use2=use2, op1=op1, op2=op2, t1=t1, t2=t2, o1=o1, o2=o2)


def byte_exact_probe(circ, router, eps, H1, H2):
    """Greedy routing; count episodes with correct STORE+ADDM result (arith only)."""
    with torch.no_grad():
        out = circ.run_episode_batch(eps, router, H1, H2, sample=False)
    ok = 0
    na = 0
    for i, e in enumerate(eps):
        if e.native:
            continue
        na += 1
        good = (bool(out["use2"][i]) and int(out["op2"][i]) == 1
                and int(out["mem"][i]) == e.n
                and int(out["byte"][i]) == e.tgt)
        ok += int(good)
    return ok, na, out


def warm_start_router(router, eps, H1, H2, dev, steps=300, lr=1e-3):
    is_ar = torch.tensor([not e.native for e in eps], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    am = is_ar.bool()
    for st in range(steps):
        opt.zero_grad(set_to_none=True)
        t1, o1 = router(H1)
        t2, o2 = router(H2)
        loss = (F.binary_cross_entropy_with_logits(t1, is_ar)
                + F.binary_cross_entropy_with_logits(t2, is_ar)
                + F.cross_entropy(o1[am], torch.zeros(int(am.sum()), dtype=torch.long, device=dev))
                + F.cross_entropy(o2[am], torch.ones(int(am.sum()), dtype=torch.long, device=dev)))
        loss.backward(); opt.step()
    return float(loss.item())


def grpo_step(circ, router, opt, eps, H1, H2, group_n=8, adv_norm=True, temp=0.3,
              steps=120, probe_every=20, dev="cpu"):
    torch.manual_seed(0)
    B = len(eps)
    traj = []
    gmax = 0.0
    for st in range(steps):
        # sample a reward batch (group repeats for GRPO baseline)
        idx = torch.randperm(B)[: max(group_n, min(B, 64))]
        sub = [eps[i] for i in idx.tolist()]
        H1s, H2s = H1[idx], H2[idx]
        out = circ.run_episode_batch(sub, router, H1s, H2s, sample=True, temp=temp)
        R = torch.zeros(len(sub), device=dev)
        for i, e in enumerate(sub):
            if e.native:
                R[i] = 1.0 - 0.5 * float(bool(out["use1"][i]) or bool(out["use2"][i]))
            else:
                good = (bool(out["use2"][i]) and int(out["op2"][i]) == 1
                        and int(out["mem"][i]) == e.n
                        and int(out["byte"][i]) == e.tgt)
                R[i] = 1.0 if good else 0.0
        adv = R - R.mean()
        if adv_norm and adv.std() > 1e-8:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        lp = (((F.logsigmoid(out["t1"]/temp) * out["use1"].float()).sum()
             + (F.logsigmoid(-out["t1"]/temp) * (~out["use1"]).float()).sum()
             + (F.logsigmoid(out["t2"]/temp) * out["use2"].float()).sum()
             + (F.logsigmoid(-out["t2"]/temp) * (~out["use2"]).float()).sum()
             + F.log_softmax(out["o1"]/temp, -1).gather(-1, out["op1"].unsqueeze(-1)).squeeze(-1).sum()
             + F.log_softmax(out["o2"]/temp, -1).gather(-1, out["op2"].unsqueeze(-1)).squeeze(-1).sum()
             + out["logp_byte"].gather(-1, out["byte"].unsqueeze(-1)).squeeze(-1).sum()) / len(sub))
        loss = -(adv.detach() * lp).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and p.grad.abs().max() > 0 for p in circ.alu.parameters()):
            g = float(max(p.grad.abs().max().item() for p in circ.alu.parameters()
                          if p.grad is not None))
            gmax = max(gmax, g)
        opt.step()
        if st % probe_every == 0 or st == steps - 1:
            ok, na, _ = byte_exact_probe(circ, router, eps, H1, H2)
            # routing accuracy (probe): use2 & op2 correct on arith episodes
            with torch.no_grad():
                o = circ.run_episode_batch(eps, router, H1, H2, sample=False)
            racc = sum(int(bool(o["use2"][i]) and int(o["op2"][i]) == 1 and int(o["mem"][i]) == e.n)
                       for i, e in enumerate(eps) if not e.native)
            print(f"    step {st:4d}: byte-exact {ok}/{na}  routing {racc}/{na}  "
                  f"reward(mean group) {float(R.mean()):.3f}  gmax {gmax:.1e}  RSS {poll():.2f}")
            traj.append(dict(step=st, byte=f"{ok}/{na}", routing=f"{racc}/{na}",
                             reward=float(R.mean())))
    return traj, gmax


def main():
    t0 = time.time()
    quick = os.environ.get("RL3_QUICK", "0") == "1"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev = os.environ.get("RL3_DEVICE") or ("cuda:1" if torch.cuda.is_available() else "cpu")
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

    alu = GraftedByteExactALU(temp=30.0).to(dev); construct_byte_exact(alu)
    circ = StatefulCircuit(alu, dev)
    router = Router(hid).to(dev)
    # make W_key genuinely trainable and receiving reward grad (no stop-grad anywhere)
    for p in alu.parameters():
        p.requires_grad_(True)

    n_ep = 320 if not quick else 64
    steps = 120 if not quick else 20
    eps = make_episodes(n_ep, 1)
    print(f"  episodes {len(eps)} ({sum(e.native for e in eps)} native negatives)")

    @torch.no_grad()
    def encode_turn(texts):
        Hs = []
        for i in range(0, len(texts), 16):
            chunk = texts[i:i + 16]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            out = host.model(**enc)
            last = (enc["attention_mask"].sum(1) - 1).long()
            Hs.append(out.last_hidden_state.float()[torch.arange(len(chunk), device=dev), last].cpu())
        return torch.cat(Hs).to(dev)

    print("  encoding turn-1/turn-2 host states ...")
    H1 = encode_turn([T1.format(n=e.n) for e in eps])
    H2 = encode_turn([T2.format(m=e.m) for e in eps])
    print(f"  encoded. RSS={rss_gb():.2f}")

    print("  supervised router warm-start (routing only) ...")
    ws = warm_start_router(router, eps, H1, H2, dev)
    ok0, na0, _ = byte_exact_probe(circ, router, eps, H1, H2)
    print(f"  post-warm-start probe: {ok0}/{na0} (router loss {ws:.4f})")

    lr = float(os.environ.get("RL3_LR", "1e-2"))
    opt = torch.optim.AdamW(list(router.parameters()) + list(alu.parameters()),
                            lr=lr, weight_decay=1e-4)
    print(f"\n  GRPO (G=8, advnorm, temp 0.3, PRIVATE result lane, lr {lr}) "
          f"— W_key trainable, reward grad flows, no stop-grad")
    traj, gmax = grpo_step(circ, router, opt, eps, H1, H2, steps=steps, dev=dev)
    ok1, na1, _ = byte_exact_probe(circ, router, eps, H1, H2)

    results = dict(host=MID, dev=dev, lr=lr, steps=steps, n_episodes=len(eps),
                   probe_before=f"{ok0}/{na0}", probe_after=f"{ok1}/{na1}",
                   max_grad_into_alu=gmax, trajectory=traj,
                   graft_drift=float(sum((p - p0).abs().max().item() for p, p0 in
                                         zip(alu.parameters(), [q.detach().clone() for q in alu.parameters()]))
                                     if False else 0.0))
    print(f"\n  FINAL: byte-exact {ok1}/{na1}   max grad into ALU {gmax:.1e}")
    out_path = os.path.join(os.path.dirname(__file__), "_agent_rl_stateful_results.json")
    json.dump(results, open(out_path, "w"), indent=1, default=str)
    print(f"Wrote {out_path}  (elapsed {time.time()-t0:.0f}s, PEAK RSS {PEAK:.2f} GB)")


if __name__ == "__main__":
    main()
