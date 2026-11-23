"""E3.3 — RL-use of STATEFUL exact circuits beyond STORE->LOAD+ADD:
a TWO-SLOT scratchpad and a LOAD-MODIFY-STORE loop, under the #922 GRPO protocol.

What the first stateful experiment (_agent_rl_stateful_circuit.py) did NOT test, stated
plainly: its byte emission used a sharp fixed head (logits -30*(grid-result)^2), so wrong
bytes were never sampled and the gradient into W_key was 1e-17 — by the "genuine
gradient" standard of E3.1 that hold was SATURATION, and its routing was fully supervised
before RL started.  This file removes both escapes:

  * every circuit operation emits its byte through the #922 stochastic readout
    (logits = w_read*(2*v*RESULT - v^2)/temp, w_read=4, temp=1), so wrong bytes ARE
    sampled (a few % per evaluation) and the reward gradient reaches W_key on every step;
  * the emitted (sampled) byte is what gets WRITTEN to the scratchpad, so a wrong sample
    in the middle of a chain corrupts state and loses the episode's reward — the variance
    compounds with chain length, which is exactly what a stateful circuit adds;
  * an arm starts the router from a WEAK warm-start, so RL has routing left to learn.

THE CIRCUIT (all arithmetic through the #910 bounded-LUT ALU; memory = 2 exact byte slots)
  STORE(slot, v)   mem[slot] <- emit( ALU[SI ](A=v) )
  ADDM (slot, v)   mem[slot] <- emit( ALU[ADD](A=v, B=mem[slot]) )     load-modify-store
  ADDQ (slot, v)   answer    <- emit( ALU[ADD](A=v, B=mem[slot]) )
  READ (slot)      answer    <- emit( ALU[LI ](GMEM=mem[slot]) )
One LUT evaluation + one emitted byte per operation.  The slot address is an integer
gather (exact, no gradient), as with the digit CAM.

EPISODES (320): C single-slot STORE->ADDQ (the prior task, 40) | A two-slot store/store/
ADDQ on a named slot (80) | B single-slot loop STORE,ADDM x{2,3,4},READ (80) | D two-slot
loop: two STOREs, ADDM x{2,3} on named slots, READ of a named slot (80) | N native
multi-turn text, never trigger (40).  Operand VALUES are fed true (operand extraction was
measured closed elsewhere); the router decides per turn {use, op, slot} from the frozen
host's hidden state of that turn's text.  Routing texts are templated and seen in
training — this is not a phrasing-generalisation test (that is E3.2).

PROTOCOL: GRPO G=8 over 128 episodes per step, group-mean baseline, score function over EVERY sampled decision and
EVERY sampled byte; AdamW; global grad-norm clip 1.0; W_key/out_gain requires_grad, no
stop-grad, no freeze; private result lane (results never enter the host residual; the
host is frozen and only supplies the router's input features — GPU budget).  Probes
(greedy, all 320 episodes) every 20 steps: episode-exact final byte, STATE-exact (both slots after every
turn), the #910 LUT battery (320 rows, all 8 ops), routing accuracy.

Run:  CUDA_VISIBLE_DEVICES=0 HF_HOME=... python _agent_rl_stateful_circuit2.py
"""
from __future__ import annotations

import functools
import json
import os
import random
import time
from dataclasses import dataclass, asdict

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F

import _agent_graft_rl_variance_reduction as H

OPS4 = ["STORE", "ADDM", "ADDQ", "READ"]
STORE, ADDM, ADDQ, READ = range(4)
TMAX = 6
ORD = ["first", "second"]
NATIVE = [
    "The capital of France is Paris.", "Water is essential for life.", "The sun rises in the east.",
    "Books are a source of knowledge.", "She opened the door and smiled.", "Music makes people feel calm.",
    "The mountain was covered in snow.", "A gentle rain fell over the town.",
    "Fresh bread smells wonderful.", "Stars are brightest on a clear night.",
    "There were 12 birds on the fence.", "She read 3 books during the trip.",
    "The recipe needs 2 cups of flour.", "He paid 30 dollars for the ticket.",
    "Remember to water the plants.", "What is the weather like now?",
]


@dataclass
class Turn:
    text: str
    use: int
    op: int
    slot: int
    val: int


class Ep:
    def __init__(self, kind, turns, target, states):
        self.kind = kind
        self.turns = turns
        self.target = target          # final answer byte (arith) or -1 (native)
        self.states = states          # [(m0, m1)] after each turn


def _run_ref(turns):
    mem = [0, 0]
    ans = -1
    states = []
    for t in turns:
        if t.use:
            if t.op == STORE:
                mem[t.slot] = t.val
            elif t.op == ADDM:
                mem[t.slot] = mem[t.slot] + t.val
            elif t.op == ADDQ:
                ans = mem[t.slot] + t.val
            elif t.op == READ:
                ans = mem[t.slot]
        states.append(tuple(mem))
    assert all(0 <= v <= 255 for s in states for v in s) and ans <= 255
    return ans, states


def make_episodes(seed):
    rng = random.Random(seed)
    eps = []

    def add(kind, turns):
        ans, st = _run_ref(turns)
        eps.append(Ep(kind, turns, ans, st))

    for _ in range(40):                                    # C: the prior single-slot task
        n = rng.randint(0, 200); m = rng.randint(0, 255 - n)
        add("C_single", [Turn(f"Remember the number {n} for later.", 1, STORE, 0, n),
                         Turn(f"Now add {m} to the number you remembered.", 1, ADDQ, 0, m)])
    for _ in range(80):                                    # A: two slots, addressed
        n = [rng.randint(0, 200), rng.randint(0, 200)]
        while n[0] == n[1]:
            n[1] = rng.randint(0, 200)
        order = [0, 1] if rng.random() < 0.5 else [1, 0]
        sel = rng.randint(0, 1); m = rng.randint(0, 255 - n[sel])
        ts = [Turn(f"Remember {n[s]} as the {ORD[s]} number.", 1, STORE, s, n[s]) for s in order]
        ts.append(Turn(f"Now add {m} to the {ORD[sel]} number.", 1, ADDQ, sel, m))
        add("A_twoslot", ts)
    for _ in range(80):                                    # B: load-modify-store loop
        n = rng.randint(0, 100); T = rng.choice([2, 3, 4]); run = n
        ts = [Turn(f"Remember the number {n} for later.", 1, STORE, 0, n)]
        for _k in range(T):
            m = rng.randint(0, (255 - run) // 2); run += m
            ts.append(Turn(f"Add {m} to it and keep the result.", 1, ADDM, 0, m))
        ts.append(Turn("What is the number now?", 1, READ, 0, 0))
        add("B_loop", ts)
    for _ in range(80):                                    # D: two-slot loop
        n = [rng.randint(0, 100), rng.randint(0, 100)]
        while n[0] == n[1]:
            n[1] = rng.randint(0, 100)
        order = [0, 1] if rng.random() < 0.5 else [1, 0]
        run = list(n)
        ts = [Turn(f"Remember {n[s]} as the {ORD[s]} number.", 1, STORE, s, n[s]) for s in order]
        for _k in range(rng.choice([2, 3])):
            s = rng.randint(0, 1); m = rng.randint(0, (255 - run[s]) // 2); run[s] += m
            ts.append(Turn(f"Add {m} to the {ORD[s]} number and keep it.", 1, ADDM, s, m))
        s = rng.randint(0, 1)
        ts.append(Turn(f"What is the {ORD[s]} number now?", 1, READ, s, 0))
        add("D_twoslot_loop", ts)
    for _ in range(40):                                    # N: native, never trigger
        ts = [Turn(rng.choice(NATIVE), 0, 0, 0, 0) for _k in range(rng.choice([2, 3]))]
        add("N_native", ts)
    rng.shuffle(eps)
    return eps


class Router(nn.Module):
    def __init__(self, hid, mu, sd):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.body = nn.Sequential(nn.Linear(hid, 256), nn.GELU())
        self.trig = nn.Linear(256, 1)
        self.op = nn.Linear(256, 4)
        self.slot = nn.Linear(256, 2)

    def forward(self, x):
        z = self.body((x - self.mu) / self.sd)
        return self.trig(z).squeeze(-1), self.op(z), self.slot(z)


class Batch:
    def __init__(self, eps, feat_of, dev):
        B = len(eps)
        hid = next(iter(feat_of.values())).shape[0]
        self.B = B
        self.Hf = torch.zeros(B, TMAX, hid, device=dev)
        self.valid = torch.zeros(B, TMAX, dtype=torch.bool, device=dev)
        self.g_use = torch.zeros(B, TMAX, dtype=torch.long, device=dev)
        self.g_op = torch.zeros(B, TMAX, dtype=torch.long, device=dev)
        self.g_slot = torch.zeros(B, TMAX, dtype=torch.long, device=dev)
        self.val = torch.zeros(B, TMAX, dtype=torch.long, device=dev)
        self.states = torch.zeros(B, TMAX, 2, dtype=torch.long, device=dev)
        self.target = torch.tensor([e.target for e in eps], device=dev)
        self.native = torch.tensor([e.kind == "N_native" for e in eps], device=dev)
        self.last = torch.tensor([len(e.turns) - 1 for e in eps], device=dev)
        self.kinds = [e.kind for e in eps]
        for b, e in enumerate(eps):
            for t, tu in enumerate(e.turns):
                self.Hf[b, t] = feat_of[tu.text]
                self.valid[b, t] = True
                self.g_use[b, t] = tu.use; self.g_op[b, t] = tu.op
                self.g_slot[b, t] = tu.slot; self.val[b, t] = tu.val
                self.states[b, t] = torch.tensor(e.states[t], device=dev)


    def sub(self, idx):
        o = object.__new__(Batch)
        o.B = int(idx.numel())
        for k in ("Hf", "valid", "g_use", "g_op", "g_slot", "val", "states", "target", "native", "last"):
            setattr(o, k, getattr(self, k)[idx])
        o.kinds = [self.kinds[i] for i in idx.tolist()]
        return o


ALU_OF = None   # filled in main: tensor [4] -> ALU op id


LANE_SCALE = None   # None (raw #922 parameterisation) or a [IN_DIM] tensor (normalised lanes)


def rollout(bt: Batch, router, alu, w_read, G, sample, temp=1.0):
    """Returns dict with reward-relevant tensors over [B*G]. sample=False -> greedy (G=1)."""
    dev = bt.Hf.device
    B = bt.B
    BG = B * G
    rep = lambda x: x.repeat_interleave(G, 0)
    mem = torch.zeros(BG, 2, dtype=torch.long, device=dev)
    answer = torch.full((BG,), -1, dtype=torch.long, device=dev)
    logp = torch.zeros(BG, device=dev)
    any_trig = torch.zeros(BG, dtype=torch.bool, device=dev)
    route_ok = torch.ones(BG, dtype=torch.bool, device=dev)
    turn_ok_n = torch.zeros((), device=dev); turn_n = torch.zeros((), device=dev)
    state_ok = torch.ones(BG, dtype=torch.bool, device=dev)
    wrong_bytes = torch.zeros((), device=dev); n_bytes = torch.zeros((), device=dev)
    grid = H._byte_val_grid().to(dev)
    last = rep(bt.last)
    for t in range(TMAX):
        tl, ol, sl = router(bt.Hf[:, t])
        tl, ol, sl = rep(tl), rep(ol), rep(sl)
        v_t = rep(bt.valid[:, t])
        if sample:
            use = torch.bernoulli(torch.sigmoid(tl)).bool()
            op = torch.multinomial(F.softmax(ol, -1), 1).squeeze(-1)
            slot = torch.multinomial(F.softmax(sl, -1), 1).squeeze(-1)
        else:
            use = tl > 0
            op = ol.argmax(-1)
            slot = sl.argmax(-1)
        val = rep(bt.val[:, t])
        cur = mem.gather(1, slot.unsqueeze(-1)).squeeze(-1)
        feats = torch.zeros(BG, H.IN_DIM, device=dev)
        feats[:, H.IN_ONE] = 1.0
        feats[:, H.IN_A] = val.float()
        feats[:, H.IN_B] = cur.float()
        feats[:, H.IN_GMEM] = cur.float()
        if LANE_SCALE is not None:
            feats = feats / LANE_SCALE
        oph = F.one_hot(ALU_OF[op], num_classes=H.N_OPS).float()
        result = alu(feats, oph)                                     # [BG] the #910 LUT
        logits = H.answer_logits_from_result(result, w_read, temp)   # [BG,256]
        lpb = F.log_softmax(logits, -1)
        exact_byte = lpb.argmax(-1)
        byte = torch.multinomial(lpb.exp(), 1).squeeze(-1) if sample else exact_byte
        act = v_t & use
        wrong_bytes = wrong_bytes + (act & (byte != exact_byte)).float().sum()
        n_bytes = n_bytes + act.float().sum()
        write = act & ((op == STORE) | (op == ADDM))
        mem = torch.where((write.unsqueeze(-1)
                           & (torch.arange(2, device=dev).unsqueeze(0) == slot.unsqueeze(-1))),
                          byte.unsqueeze(-1).expand(-1, 2), mem)
        ans_now = act & ((op == ADDQ) | (op == READ)) & (last == t)
        answer = torch.where(ans_now, byte, answer)
        any_trig = any_trig | act
        # log-prob of everything that was sampled this turn
        lp_use = torch.where(use, F.logsigmoid(tl), F.logsigmoid(-tl))
        lp_dec = (F.log_softmax(ol, -1).gather(1, op.unsqueeze(-1)).squeeze(-1)
                  + F.log_softmax(sl, -1).gather(1, slot.unsqueeze(-1)).squeeze(-1)
                  + lpb.gather(1, byte.unsqueeze(-1)).squeeze(-1))
        logp = logp + v_t.float() * (lp_use + use.float() * lp_dec)
        # bookkeeping vs gold
        gu, go, gs = rep(bt.g_use[:, t]).bool(), rep(bt.g_op[:, t]), rep(bt.g_slot[:, t])
        t_ok = (use == gu) & (~gu | ((op == go) & (slot == gs)))
        route_ok = route_ok & (t_ok | ~v_t)
        turn_ok_n = turn_ok_n + (t_ok & v_t).float().sum(); turn_n = turn_n + v_t.float().sum()
        state_ok = state_ok & ((mem == rep(bt.states[:, t])).all(-1) | ~v_t)
    native = rep(bt.native)
    R = torch.where(native, (~any_trig).float(), (answer == rep(bt.target)).float())
    return dict(R=R, logp=logp, answer=answer, route_ok=route_ok, state_ok=state_ok,
                turn_acc=float(turn_ok_n / turn_n),
                wrong_byte_rate=float(wrong_bytes / n_bytes.clamp_min(1)))


@torch.no_grad()
def probe(bt, router, alu, w_read, lut_battery):
    o = rollout(bt, router, alu, w_read, 1, sample=False)
    ar = ~bt.native
    per = {}
    for k in sorted(set(bt.kinds)):
        m = torch.tensor([x == k for x in bt.kinds], device=ar.device)
        per[k] = f"{int((o['R'][m] == 1).sum())}/{int(m.sum())}"
    lf, lo, lt = lut_battery
    ok, n, mm = H.vm_byte_exact(alu, lf if LANE_SCALE is None else lf / LANE_SCALE, lo, lt)
    return dict(ep_exact=int((o["R"][ar] == 1).sum()), n_arith=int(ar.sum()),
                state_exact=int((o["state_ok"] & (o["R"] == 1))[ar].sum()),
                native_ok=int((o["R"][bt.native] == 1).sum()), n_native=int(bt.native.sum()),
                route_ep=int(o["route_ok"].sum()), n_ep=bt.B, turn_acc=o["turn_acc"],
                lut_ok=ok, lut_n=n, lut_min_margin=mm, per_kind=per)


def warm_start(router, bt, steps, lr=1e-3):
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)
    v = bt.valid
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        tl, ol, sl = router(bt.Hf[v])
        gu = bt.g_use[v].bool()
        loss = (F.binary_cross_entropy_with_logits(tl, gu.float())
                + F.cross_entropy(ol[gu], bt.g_op[v][gu]) + F.cross_entropy(sl[gu], bt.g_slot[v][gu]))
        loss.backward(); opt.step()


@dataclass
class Arm:
    name: str
    lr: float                    # the #922 "one lr for everything" unless overridden below
    ws_steps: int                # supervised router warm-start steps (weak if small)
    lr_router: float = 0.0       # 0 -> same as lr
    opt: str = "adamw"
    graft_clip: float = 0.0
    graft_lr_scale: float = 1.0
    steps: int = 120
    temp: float = 1.0
    seeds: int = 3
    norm: bool = False           # E3.1's parameterisation: operand lanes /255 (W_key x255)
                                 # and output gain 1 + tanh(g)/255 — same function


def run_arm(arm: Arm, seed, bt, feat_dim, mu, sd, lut_battery, dev):
    torch.manual_seed(seed)
    alu = H.GraftedByteExactALU(temp=60.0).to(dev)        # split-arch LUT temperature
    H.construct_byte_exact(alu)
    global LANE_SCALE
    LANE_SCALE = None
    if arm.norm:
        c = torch.ones(H.IN_DIM, device=dev)
        for lane in (H.IN_A, H.IN_B, H.IN_GMEM, H.IN_QUOT):
            c[lane] = 255.0
        with torch.no_grad():
            alu.W_key.mul_(c)
        LANE_SCALE = c

        def _decode(key, _alu=alu):
            w = torch.softmax(_alu.temp * (-(key - _alu.grid) ** 2), dim=-1)
            return (w * _alu.grid).sum(-1, keepdim=True) * (1.0 + torch.tanh(_alu.out_gain) / 255.0)
        alu.decode = _decode
    W0 = {k: v.detach().clone() for k, v in alu.state_dict().items()}
    router = Router(feat_dim, mu, sd).to(dev)
    w_read = nn.Parameter(torch.tensor(4.0, device=dev))
    warm_start(router, bt, arm.ws_steps)
    for p in alu.parameters():
        p.requires_grad_(True)
    assert alu.W_key.requires_grad
    graft = list(alu.parameters())
    rparams = list(router.parameters())
    groups = [dict(params=rparams, lr=arm.lr_router or arm.lr), dict(params=[w_read], lr=arm.lr),
              dict(params=graft, lr=arm.lr * arm.graft_lr_scale)]
    opt = (torch.optim.AdamW(groups, weight_decay=1e-4) if arm.opt == "adamw"
           else torch.optim.SGD(groups, weight_decay=1e-4, momentum=0.0))
    p0 = probe(bt, router, alu, w_read, lut_battery)
    traj = [dict(step=0, **p0, reward=None)]
    G = 8
    max_g = 0.0; n_nz = 0; min_R = 1.0; max_drift = 0.0; wrong_rate_max = 0.0
    min_lut = p0["lut_ok"]; min_state = None
    BS = int(os.environ.get("RL3_BS", "128"))        # episodes per RL step (x G=8 samples)
    PE = int(os.environ.get("RL3_PROBE_EVERY", "20"))
    for step in range(arm.steps):
        opt.zero_grad(set_to_none=True)
        sb = bt.sub(torch.randperm(bt.B, device=dev)[:BS])
        o = rollout(sb, router, alu, w_read, G, sample=True, temp=arm.temp)
        R = o["R"].view(sb.B, G)
        adv = R - R.mean(1, keepdim=True)
        loss = -(adv.detach() * o["logp"].view(sb.B, G)).mean()
        loss.backward()
        g = sum(float(p.grad.norm() ** 2) for p in graft if p.grad is not None) ** 0.5
        max_g = max(max_g, g); n_nz += int(g > 1e-8)
        torch.nn.utils.clip_grad_norm_(rparams + [w_read] + graft, 1.0)
        if arm.graft_clip > 0:
            torch.nn.utils.clip_grad_norm_(graft, arm.graft_clip)
        opt.step()
        rm = float(R.mean()); min_R = min(min_R, rm)
        wrong_rate_max = max(wrong_rate_max, o["wrong_byte_rate"])
        if (step + 1) % PE == 0 or step == arm.steps - 1:
            pr = probe(bt, router, alu, w_read, lut_battery)
            cur = alu.state_dict()
            dr = sum(float((cur[k].detach() - W0[k]).norm() ** 2) for k in W0) ** 0.5
            max_drift = max(max_drift, dr)
            min_lut = min(min_lut, pr["lut_ok"])
            traj.append(dict(step=step + 1, **pr, reward=rm, drift=dr))
    pf = traj[-1]
    return dict(arm=asdict(arm), seed=seed, before=p0, after={k: pf[k] for k in p0},
                final_reward=rm, min_reward=min_R, max_grad_into_graft=max_g,
                steps_with_nonzero_graft_grad=n_nz, max_drift=max_drift,
                max_sampled_wrong_byte_rate=wrong_rate_max,
                lut_holds_all_probes=bool(min_lut == pf["lut_n"]),
                genuine=bool(min_R < 1.0 and n_nz >= 10 and max_drift > 0),
                trajectory=traj)


def main():
    global ALU_OF
    t0 = time.time()
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev = os.environ.get("RL3_DEVICE", "cuda:0")
    L = int(os.environ.get("RL3_READ_LAYER", "12")); pool = os.environ.get("RL3_READ_POOL", "mean")
    quick = os.environ.get("RL3_QUICK", "0") == "1"
    ALU_OF = torch.tensor([H.OP_ID["SI"], H.OP_ID["ADD"], H.OP_ID["ADD"], H.OP_ID["LI"]], device=dev)

    eps = make_episodes(1)
    texts = sorted({tu.text for e in eps for tu in e.turns})
    tok = AutoTokenizer.from_pretrained(MID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev).eval()
    feat_of = {}
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            ch = texts[i:i + 64]
            enc = tok(ch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            hs = host.model(**enc, output_hidden_states=True).hidden_states[L].float()
            m = enc["attention_mask"].float()
            f = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True) if pool == "mean"
                 else hs[torch.arange(len(ch), device=dev), (m.sum(1) - 1).long()])
            for t, x in zip(ch, f):
                feat_of[t] = x.clone()
    del host
    torch.cuda.empty_cache()
    bt = Batch(eps, feat_of, dev)
    X = bt.Hf[bt.valid]
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-4)
    vm_data = H.make_dataset(40, seed=1)
    lut_battery = H.build_feats(vm_data, dev)
    kinds = {k: bt.kinds.count(k) for k in sorted(set(bt.kinds))}
    print(f"episodes {bt.B} {kinds}; turns {int(bt.valid.sum())}; router read L{L}/{pool}; "
          f"VRAM after host freed {torch.cuda.memory_allocated(dev)/2**30:.2f} GB")

    WK = int(os.environ.get("RL3_WEAK_WS", "6"))
    if os.environ.get("RL3_CALIBRATE"):
        # how good is routing after k supervised warm-start steps? (picks the WEAK start)
        for k in (0, 3, 6, 10, 15, 20, 30, 50, 100, 300):
            torch.manual_seed(0)
            alu = H.GraftedByteExactALU(temp=60.0).to(dev); H.construct_byte_exact(alu)
            router = Router(X.shape[1], mu, sd).to(dev)
            warm_start(router, bt, k)
            pr = probe(bt, router, alu, torch.tensor(4.0, device=dev), lut_battery)
            print(f"  ws_steps {k:3d}: routing-episode {pr['route_ep']}/{pr['n_ep']}  turn-acc {pr['turn_acc']:.3f}  "
                  f"episode-exact {pr['ep_exact']}/{pr['n_arith']}  native {pr['native_ok']}/{pr['n_native']}")
        return
    arms = [
        # ---- routing fully warm-started: does the STATEFUL circuit stay exact under RL? ----
        Arm("raw  graft-lr1e-2 router-lr1e-2 (one lr, #922-style)", 1e-2, ws_steps=300, seeds=2),
        Arm("raw  graft-lr1e-2 router-lr1e-4", 1e-2, ws_steps=300, lr_router=1e-4),
        Arm("raw  graft-lr3e-3 router-lr1e-4", 3e-3, ws_steps=300, lr_router=1e-4),
        Arm("norm graft-lr1e-2 router-lr1e-4", 1e-2, ws_steps=300, lr_router=1e-4, norm=True),
        Arm("norm graft-lr1e-1 router-lr1e-4", 1e-1, ws_steps=300, lr_router=1e-4, norm=True),
        # ---- WEAK / NO warm-start: RL has routing left to learn ----
        Arm("norm graft-lr1e-2 router-lr1e-3 WEAK-ws(3 steps) 400 steps", 1e-2, ws_steps=WK, lr_router=1e-3, norm=True, steps=400),
        Arm("norm graft-lr1e-2 router-lr1e-3 NO warm-start 600 steps", 1e-2, ws_steps=0, lr_router=1e-3, norm=True, steps=600, seeds=2),
    ]
    extra = os.environ.get("RL3_EXTRA_ARMS")
    if extra:
        for spec in json.loads(extra):
            arms.append(Arm(**spec))
    runs = []
    for arm in arms:
        if quick:
            arm.steps = 30
        for sd_ in (range(arm.seeds) if not quick else [0]):
            r = run_arm(arm, sd_, bt, X.shape[1], mu, sd, lut_battery, dev)
            runs.append(r)
            json.dump(dict(host=MID, read_layer=L, read_pool=pool, episodes=kinds, runs=runs),
                      open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "_agent_rl_stateful2_results.json"), "w"), indent=1)
            b, a = r["before"], r["after"]
            print(f"[{arm.name}] seed {sd_}: episode-exact {b['ep_exact']}->{a['ep_exact']}/{a['n_arith']}  "
                  f"state-exact {b['state_exact']}->{a['state_exact']}  routing-ep {b['route_ep']}->{a['route_ep']}/{a['n_ep']}  "
                  f"native {a['native_ok']}/{a['n_native']}  LUT {a['lut_ok']}/{a['lut_n']} "
                  f"(all probes: {r['lut_holds_all_probes']})  reward {r['final_reward']:.3f} (min {r['min_reward']:.3f})  "
                  f"gmax {r['max_grad_into_graft']:.1e} nz {r['steps_with_nonzero_graft_grad']} drift {r['max_drift']:.1e} "
                  f"wrong-byte-rate<= {r['max_sampled_wrong_byte_rate']:.3f} genuine={r['genuine']}  per-kind {a['per_kind']}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_agent_rl_stateful2_results.json")
    json.dump(dict(host=MID, read_layer=L, read_pool=pool, episodes=kinds, runs=runs,
                   peak_vram_gb=torch.cuda.max_memory_allocated(dev) / 2**30), open(out, "w"), indent=1)
    print(f"wrote {out}  elapsed {time.time()-t0:.0f}s  RSS {H.rss_gb():.2f} GB  "
          f"PEAK VRAM {torch.cuda.max_memory_allocated(dev)/2**30:.2f} GB")


if __name__ == "__main__":
    main()
