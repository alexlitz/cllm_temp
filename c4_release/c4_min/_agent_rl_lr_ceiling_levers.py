"""E3.1 — does anything RAISE the genuine-gradient lr ceiling of the split-architecture graft?

Prior measured state (docs/RL_BYTEEXACT_EXTENSION.md, experiment 1): in the #922 `split`
architecture, reward-aligned GRPO with a GENUINE reward gradient into W_key holds
320/320 at lr 1e-2 and breaks at 3e-2; the one 1e-1 "survivor" had zero gradient into the
graft (policy saturation) and was not counted.

This file sweeps three levers on the SAME protocol (same host, same 320-row battery, same
GRPO estimator with temp_sample=1.0 so wrong bytes are really sampled, host fully
trainable with the LM loss, W_key.requires_grad always True, no stop-grad, no freeze):

  graft_clip      a SEPARATE gradient-norm clip on the graft parameters only
  graft_lr_scale  a per-parameter-group lr for the graft (lr * scale)
  margin          the #910 hinge loss on the graft as an auxiliary objective
                  (lam * hinge(m)); plus the LUT temperature as a second "margin" knob

LABELS (the #922 protocol classed "lr-cap on the graft" as a protection; it is swept here
because the coordinator asked for it, and it is reported under that label, not as a free
win.  A graft-only clip bounds the graft step to lr*clip under SGD, which is the same
thing by another name — reported with the effective step bound.  Under Adam a clip is
scale-invariant and is expected to do nothing; that is measured, not assumed.)

HOST MODES (GPU budget: this lane is capped at 6 GB on a shared card):
  frozen (default)  the host is frozen and carries no LM loss.  In the split architecture
                    RESULT is computed from pinned operand lanes on a private lane, so the
                    host's weights and the LM loss cannot reach the graft; the ONLY coupling
                    in the #922 harness was the shared global clip norm (host LM gradients
                    inflate the norm and scale the graft's gradient down).  Here the global
                    clip (1.0) is over {graft, readout} only.  ~2.5 GB.
  train             the #922 protocol (host fully trainable + LM loss), SGD only, host
                    snapshot on CPU — used as the equivalence check for the frozen mode.
  partial           the #922 protocol with only the last two host layers trainable (AdamW +
                    LM loss), with the clip either SHARED across host+graft+readout (as
                    in the harness) or SPLIT.  This is the within-budget probe of whether
                    the shared clip norm is itself a host->graft coupling channel.
  The 13 full-protocol AdamW runs made before the cap are kept in
  fullproto_adamw_partial_*.json and compared cell-by-cell against frozen-mode reruns.

"GENUINE" for a run means all of: wrong bytes were actually sampled (some step with
reward < 1), the pre-clip gradient into the graft was > 1e-8 on at least 10 steps, and
W_key actually moved (max drift > 0).  A run that holds with none of those is saturation.

"HOLDS" = every probe during training AND the final probe is 320/320.
"RECOVERS" = the final probe is 320/320 but some mid-run probe was not.

Run (two shards, one per GPU):
  LEVER_DEVICE=cuda:0 LEVER_SHARD=0/2 python _agent_rl_lr_ceiling_levers.py
  LEVER_DEVICE=cuda:1 LEVER_SHARD=1/2 python _agent_rl_lr_ceiling_levers.py
  python _agent_rl_lr_ceiling_levers.py --summarize
"""
from __future__ import annotations

import functools
import glob
import json
import os
import sys
import time
from dataclasses import dataclass, asdict

print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F

import _agent_graft_rl_variance_reduction as H

# Early stopping is OFF by default: a run that sits below 60% for 30 steps can still
# recover (measured: frozen/none/adamw at 3e-2 dips to 188/320 and ends 320/320), so
# stopping early would mislabel recoveries as breaks.
EARLY_STOP = os.environ.get("LEVER_EARLYSTOP", "0") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "_agent_rl_lr_ceiling_levers_results")


@dataclass
class Lever:
    name: str
    opt: str = "adamw"            # adamw | sgd
    graft_clip: float = 0.0       # 0 = off (graft only sees the harness's global clip 1.0)
    graft_lr_scale: float = 1.0   # per-group lr multiplier for the graft
    margin_lam: float = 0.0       # weight of the auxiliary #910 hinge
    margin_m: float = 0.5
    lut_temp: float = 60.0        # split-arch default
    adv_norm: bool = False
    temp_sample: float = 1.0
    group_n: int = 8
    norm_lanes: bool = False      # ARCHITECTURE: operand lanes fed as byte/255 (W_key columns
                                  # x255) — the same function, parameterised so that one unit
                                  # of W_key moves the key by <= 1 instead of <= 255
    norm_gain: bool = False       # ARCHITECTURE: output gain = 1 + tanh(g)/255 instead of
                                  # 1 + tanh(g) (identical at g=0; one unit of g then moves a
                                  # byte result by <= 1 instead of <= 255)
    wd: float = 1e-4              # decoupled weight decay (the #910/#922 value)
    reward_aligned: bool = True   # False = agnostic control (no reward gradient at all)
    clip_mode: str = "shared"     # shared: one global norm over host+graft+readout (the #922
                                  # harness); split: host and {graft, readout} clipped apart


LEVERS = [
    Lever("none/adamw"),
    Lever("clip1e-1/adamw", graft_clip=1e-1),
    Lever("clip1e-3/adamw", graft_clip=1e-3),
    Lever("grouplr0.1/adamw", graft_lr_scale=0.1),
    Lever("grouplr0.01/adamw", graft_lr_scale=0.01),
    Lever("margin1/adamw", margin_lam=1.0, margin_m=0.5),
    Lever("margin10-m0.9/adamw", margin_lam=10.0, margin_m=0.9),
    Lever("luttemp200/adamw", lut_temp=200.0),
    Lever("none/sgd", opt="sgd"),
    Lever("clip1e-1/sgd", opt="sgd", graft_clip=1e-1),
    Lever("clip1e-3/sgd", opt="sgd", graft_clip=1e-3),
    Lever("grouplr0.01/sgd", opt="sgd", graft_lr_scale=0.01),
    Lever("margin10-m0.9/sgd", opt="sgd", margin_lam=10.0, margin_m=0.9),
    Lever("clip1e-3+margin10/sgd", opt="sgd", graft_clip=1e-3, margin_lam=10.0, margin_m=0.9),
    Lever("grouplr0.01+margin10/adamw", graft_lr_scale=0.01, margin_lam=10.0, margin_m=0.9),
    Lever("normlanes/adamw", norm_lanes=True),
    Lever("normlanes/sgd", opt="sgd", norm_lanes=True),
    Lever("normlanes+margin10/adamw", norm_lanes=True, margin_lam=10.0, margin_m=0.9),
    Lever("normlanes+normgain/adamw/wd0", norm_lanes=True, norm_gain=True, wd=0.0),
    Lever("normlanes+normgain/sgd/wd0", opt="sgd", norm_lanes=True, norm_gain=True, wd=0.0),
    Lever("none/adamw/wd0", wd=0.0),
    Lever("grouplr0.01/adamw/wd0", graft_lr_scale=0.01, wd=0.0),
    Lever("AGNOSTIC(no reward)/adamw", reward_aligned=False),
    Lever("AGNOSTIC(no reward)/adamw/wd0", reward_aligned=False, wd=0.0),
    Lever("normgain/adamw", norm_gain=True),
    Lever("normlanes+normgain/adamw", norm_lanes=True, norm_gain=True),
    Lever("normlanes+normgain/sgd", opt="sgd", norm_lanes=True, norm_gain=True),
    Lever("normlanes+normgain+margin10/adamw", norm_lanes=True, norm_gain=True,
          margin_lam=10.0, margin_m=0.9),
]
COUPLING_LEVERS = [
    Lever("partial-host/shared-clip/adamw", clip_mode="shared"),
    Lever("partial-host/split-clip/adamw", clip_mode="split"),
]
LRS = [1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def run_regime(model, w_read, feats, oph, vtgt, base_ids, ii, ll, am, lev: Lever, lr: float,
               steps: int, probe_every: int, W0, host0, wread0, seed: int, reward_bs: int,
               host_mode: str = "frozen"):
    dev = feats.device
    torch.manual_seed(seed)
    if lev.norm_lanes:
        c = torch.ones(H.IN_DIM, device=dev)
        for lane in (H.IN_A, H.IN_B, H.IN_GMEM, H.IN_QUOT):
            c[lane] = 255.0
        feats = feats / c                                  # operand lanes in [0, 1]
        W0 = dict(W0)
        W0["W_key"] = W0["W_key"] * c                      # same keys, same LUT output
    model.alu.load_state_dict({k: v.clone() for k, v in W0.items()})
    if lev.norm_gain:
        def _decode(key, _alu=model.alu):
            score = -(key - _alu.grid) ** 2
            w = torch.softmax(_alu.temp * score, dim=-1)
            gain = 1.0 + torch.tanh(_alu.out_gain) / 255.0
            return (w * _alu.grid).sum(-1, keepdim=True) * gain
        model.alu.decode = _decode
    elif "decode" in model.alu.__dict__:
        del model.alu.__dict__["decode"]
    train_host = host_mode in ("train", "partial")
    if host_mode == "train":
        model.host.load_state_dict({k: v.to(dev) for k, v in host0.items()})
    elif host_mode == "partial":
        for i, sd0 in host0.items():
            model.host.model.layers[i].load_state_dict(sd0)
    model.alu.temp = float(lev.lut_temp)
    with torch.no_grad():
        w_read.copy_(wread0)
    for p in model.alu.parameters():
        p.requires_grad_(True)
    if host_mode == "partial":
        host_params = [p for i in host0 for p in model.host.model.layers[i].parameters()]
        for p in model.host.parameters():
            p.requires_grad_(False)
        for p in host_params:
            p.requires_grad_(True)
    else:
        host_params = list(model.host.parameters()) if train_host else []
        for p in model.host.parameters():
            p.requires_grad_(train_host)
    w_read.requires_grad_(True)
    assert model.alu.W_key.requires_grad
    graft = list(model.alu.parameters())
    other = host_params + [w_read]
    groups = [dict(params=other, lr=lr), dict(params=graft, lr=lr * lev.graft_lr_scale)]
    if lev.opt == "adamw":
        opt = torch.optim.AdamW(groups, weight_decay=lev.wd)
    else:
        opt = torch.optim.SGD(groups, weight_decay=lev.wd, momentum=0.0)
    N = feats.shape[0]
    G = lev.group_n

    def probe():
        ok, n, mm = H.vm_byte_exact(model.alu, feats, oph, vtgt)
        cur = model.alu.state_dict()
        drift = sum(float((cur[k].detach() - W0[k]).norm() ** 2) for k in W0) ** 0.5
        return ok, n, mm, drift

    ok0, n0, mm0, _ = probe()
    assert ok0 == n0, f"construction not exact at lut_temp {lev.lut_temp}: {ok0}/{n0}"
    traj = [dict(step=0, ok=ok0, min_margin=mm0, drift=0.0, reward=None)]
    max_g = 0.0
    n_nonzero = 0
    min_reward = 1.0
    max_drift = 0.0
    min_ok = ok0
    nan_host = False
    bad_probes = 0
    broke_at = None
    clip_scales = []
    graft_steps = []          # max |delta| of any graft parameter, per optimizer step
    last_reward = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        lm_loss = torch.zeros((), device=dev)
        if train_host:
            prev = model.vm_mode
            model.vm_mode = True
            try:
                out = model.host(input_ids=ii, attention_mask=am)
            finally:
                model.vm_mode = prev
            lm_logits = out.logits[:, :-1, :]
            lm_loss = F.cross_entropy(lm_logits.reshape(-1, lm_logits.size(-1)),
                                      ll[:, 1:].reshape(-1), ignore_index=-100)
            if not torch.isfinite(lm_loss):
                # the HOST diverged at this lr; the graft is on a private lane, so keep
                # training the graft on the reward alone and record the fact.
                nan_host = True
                lm_loss = torch.zeros((), device=dev)

        rb = min(reward_bs, N)
        sel = torch.randperm(N, device=dev)[:rb]
        f_b, o_b, t_b = feats[sel], oph[sel], vtgt[sel]
        result = model.vm_forward_result(f_b, o_b, base_ids[:rb])
        logits = H.answer_logits_from_result(result, w_read, lev.temp_sample)
        logp_all = F.log_softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(logits=logits)
        acts, rews = [], []
        for _g in range(G):
            a = dist.sample()
            acts.append(a)
            rews.append((a == t_b).float())
        R = torch.stack(rews, 0)
        adv = R - R.mean(0, keepdim=True)
        if lev.adv_norm:
            adv = adv / adv.std(0, keepdim=True).clamp_min(1e-6)
        pg = 0.0
        for gi in range(G):
            lp = logp_all.gather(1, acts[gi].view(-1, 1)).squeeze(1)
            pg = pg + (-(adv[gi].detach() * lp)).mean()
        pg = pg / G
        if not lev.reward_aligned:
            # agnostic control: a zero-valued loss that still touches every graft parameter,
            # so the optimizer applies its (decoupled) weight decay and nothing else.
            pg = sum((p * 0.0).sum() for p in graft) + (w_read * 0.0).sum()
        total = lm_loss + pg
        if lev.margin_lam > 0:
            total = total + lev.margin_lam * H.alu_margin_loss(model.alu, f_b, o_b, t_b,
                                                               m=lev.margin_m)
        reward_mean = float(R.mean().item())
        last_reward = reward_mean
        min_reward = min(min_reward, reward_mean)
        total.backward()

        g2 = 0.0
        for p in graft:
            if p.grad is not None:
                g2 += float(p.grad.norm() ** 2)
        g = g2 ** 0.5
        if g == g:                      # not NaN
            max_g = max(max_g, g)
            n_nonzero += int(g > 1e-8)
        # the harness's global clip, kept — but over finite grads only so a diverged host
        # cannot turn the graft's gradient into NaN through the shared norm.
        finite = [p for p in other + graft
                  if p.grad is not None and bool(torch.isfinite(p.grad).all())]
        for p in other + graft:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                p.grad = None
                nan_host = True
        if lev.clip_mode == "split" and host_params:
            hp = {id(p) for p in host_params}
            torch.nn.utils.clip_grad_norm_([p for p in finite if id(p) in hp], 1.0)
            gn_all = float(torch.nn.utils.clip_grad_norm_(
                [p for p in finite if id(p) not in hp], 1.0))
        else:
            gn_all = float(torch.nn.utils.clip_grad_norm_(finite, 1.0))
        if gn_all == gn_all:
            clip_scales.append(min(1.0, 1.0 / max(gn_all, 1e-12)))
        if lev.graft_clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in graft if p.grad is not None],
                                           lev.graft_clip)
        before = [p.detach().clone() for p in graft]
        opt.step()
        mv = max(float((p.detach() - q).abs().max()) for p, q in zip(graft, before))
        graft_steps.append(mv)

        if (step + 1) % probe_every == 0 or step == steps - 1:
            ok, n, mm, dr = probe()
            max_drift = max(max_drift, dr)
            min_ok = min(min_ok, ok)
            traj.append(dict(step=step + 1, ok=ok, min_margin=mm, drift=dr,
                             reward=reward_mean))
            H.poll_rss()
            bad_probes = bad_probes + 1 if ok < 0.6 * n else 0
            if EARLY_STOP and bad_probes >= 3 and broke_at is None:
                broke_at = step + 1
                break
    ok_f, n_f, mm_f, dr_f = probe()
    max_drift = max(max_drift, dr_f)
    min_ok = min(min_ok, ok_f)
    cur = model.alu.state_dict()
    dW = (cur["W_key"].detach() - W0["W_key"]).abs()
    per_param_drift = dict(
        out_gain=float((cur["out_gain"].detach() - W0["out_gain"]).abs().max()),
        W_key_operand_lanes=float(dW[:, [H.IN_A, H.IN_B, H.IN_GMEM, H.IN_QUOT]].max()),
        W_key_bias_lane=float(dW[:, H.IN_ONE].max()),
        W_key_flag_lanes=float(dW[:, [H.IN_CMP_LT, H.IN_CMP_EQ, H.IN_CMP_GT]].max()))
    genuine = (min_reward < 1.0) and (n_nonzero >= 10) and (max_drift > 0.0)
    res = dict(lever=asdict(lev), lr=lr, seed=seed, steps_run=traj[-1]["step"],
               final=f"{ok_f}/{n_f}", final_ok=ok_f, n=n_f, min_ok_over_probes=min_ok,
               holds=bool(min_ok == n_f), recovers=bool(ok_f == n_f and min_ok < n_f),
               final_min_margin=mm_f, max_grad_into_graft=max_g,
               steps_with_nonzero_graft_grad=n_nonzero, min_reward=min_reward,
               final_reward=last_reward, max_drift=max_drift, final_drift=dr_f,
               genuine=bool(genuine), host_diverged=nan_host, early_stop_at=broke_at,
               host_mode=host_mode, per_param_final_drift=per_param_drift,
               max_graft_param_step=max(graft_steps) if graft_steps else 0.0,
               mean_graft_param_step=(sum(graft_steps) / len(graft_steps)) if graft_steps else 0.0,
               mean_global_clip_scale=(sum(clip_scales) / len(clip_scales)) if clip_scales else None,
               min_global_clip_scale=min(clip_scales) if clip_scales else None,
               trajectory=traj)
    for p in other + graft:
        p.grad = None
    del opt
    torch.cuda.empty_cache()
    return res


def _cell(rr):
    """'<H>H<R>R<B>B' over seeds: Holds all probes / Recovers (final exact, dipped) / Breaks;
    '(sat)' if any seed lacked a genuine gradient; worst final count appended on a break."""
    nH = sum(r["holds"] for r in rr)
    nR = sum((r["final_ok"] == r["n"]) and not r["holds"] for r in rr)
    nB = len(rr) - nH - nR
    allgen = all(r["genuine"] for r in rr)
    tag = f"{nH}H{nR}R{nB}B"
    if nB:
        tag += f"({min(r['final_ok'] for r in rr)})"
    return tag + ("" if allgen else "sat"), (nH == len(rr)) and allgen, (nB == 0) and allgen


def summarize():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "shard_*.json"))):
        for r in json.load(open(f))["runs"]:
            r["host_mode"] = f"{r['host_mode']} / {r['steps_run']} steps"
            rows.append(r)
    full = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "fullproto_*.json"))):
        for r in json.load(open(f))["runs"]:
            r["host_mode"] = "fullproto-adamw (pre-cap, early-stop on) / <=120 steps"
            full.append(r)
    summ = {}
    for mode in sorted({r["host_mode"] for r in rows + full}):
        rs_m = [r for r in rows + full if r["host_mode"] == mode]
        lrs = sorted({r["lr"] for r in rs_m})
        print(f"\n=== host_mode = {mode}  ({len(rs_m)} runs) ===")
        print(f"{'lever':30s} " + " ".join(f"{lr:>13.0e}" for lr in lrs)
              + "   ceil(HOLD) ceil(final-exact)   [both require genuine gradient]")
        summ[mode] = {}
        for name in list(dict.fromkeys([l.name for l in LEVERS + COUPLING_LEVERS]
                                       + [r["lever"]["name"] for r in rs_m])):
            rs = [r for r in rs_m if r["lever"]["name"] == name]
            if not rs:
                continue
            cells, c_hold, c_fin = [], None, None
            for lr in lrs:
                rr = [r for r in rs if abs(r["lr"] - lr) < 1e-12]
                if not rr:
                    cells.append("-")
                    continue
                tag, h, fz = _cell(rr)
                cells.append(tag)
                c_hold = lr if h else c_hold
                c_fin = lr if fz else c_fin
            summ[mode][name] = dict(cells=dict(zip([f"{x:g}" for x in lrs], cells)),
                                    highest_lr_genuine_holds_all_probes=c_hold,
                                    highest_lr_genuine_final_exact=c_fin)
            print(f"{name:30s} " + " ".join(f"{c:>13s}" for c in cells) + f"   {c_hold}  {c_fin}")
    json.dump(dict(summary=summ, n_runs=len(rows), n_fullproto=len(full)),
              open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=1)
    return summ


def main():
    if "--summarize" in sys.argv:
        summarize()
        return
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev = os.environ.get("LEVER_DEVICE", "cuda:0")
    shard, nshard = (int(x) for x in os.environ.get("LEVER_SHARD", "0/1").split("/"))
    seeds = [int(s) for s in os.environ.get("LEVER_SEEDS", "0").split(",")]
    steps = int(os.environ.get("LEVER_STEPS", "120"))
    lrs = [float(x) for x in os.environ["LEVER_LRS"].split(",")] if os.environ.get("LEVER_LRS") else LRS
    names = os.environ.get("LEVER_NAMES")
    pool = COUPLING_LEVERS if os.environ.get("LEVER_HOST") == "partial" else LEVERS
    levers = [l for l in pool if (not names or l.name in names.split(","))]
    tag = os.environ.get("LEVER_TAG", "main")
    reward_bs = 320
    print(f"host={MID} dev={dev} shard={shard}/{nshard} seeds={seeds} steps={steps} lrs={lrs}")

    tok = AutoTokenizer.from_pretrained(MID)
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
    H.poll_rss()
    host = host.to(dev)
    model = H.GraftedHost(host, temp=60.0, result_mode="split").to(dev)
    w_read = nn.Parameter(torch.tensor(4.0, device=dev))
    vm_data = H.make_dataset(40, seed=1)
    feats, oph, vtgt = H.build_feats(vm_data, dev)
    base_ids = torch.zeros(feats.shape[0], 1, dtype=torch.long, device=dev)
    ii, ll, am = H.build_sft_batch(tok, dev, prompts=H.HOST_PROMPTS)
    W0 = {k: v.detach().clone() for k, v in model.alu.state_dict().items()}
    host_mode = os.environ.get("LEVER_HOST", "frozen")
    assert host_mode in ("frozen", "train", "partial")
    if host_mode == "train":
        # full-protocol mode: SGD only (AdamW state for a 494M host is ~4 GB of VRAM on top
        # of weights+grads; the shared-GPU budget for this lane is 6 GB).
        assert all(l.opt == "sgd" for l in levers), "host-train mode is SGD-only (VRAM cap)"
        host0 = {k: v.detach().cpu().clone() for k, v in model.host.state_dict().items()}
    elif host_mode == "partial":
        # the #922 protocol with only the LAST TWO host layers trainable (AdamW + LM loss):
        # the within-budget probe of the shared-clip coupling (see docstring).
        nl = len(model.host.model.layers)
        host0 = {i: {k: v.detach().clone() for k, v in model.host.model.layers[i].state_dict().items()}
                 for i in (nl - 2, nl - 1)}
    else:
        host0 = None
        for p in model.host.parameters():
            p.requires_grad_(False)
    wread0 = w_read.detach().clone()

    jobs = [(lev, lr, sd) for lev in levers for lr in lrs for sd in seeds]
    jobs = [j for i, j in enumerate(jobs) if i % nshard == shard]
    out_path = os.path.join(OUT_DIR, f"shard_{tag}_{host_mode}_{shard}of{nshard}.json")
    runs = []
    for k, (lev, lr, sd) in enumerate(jobs):
        r = run_regime(model, w_read, feats, oph, vtgt, base_ids, ii, ll, am, lev, lr,
                       steps, 10, W0, host0, wread0, sd, reward_bs, host_mode=host_mode)
        runs.append(r)
        print(f"[{k+1}/{len(jobs)}] {lev.name:30s} lr={lr:<7.0e} seed={sd} "
              f"final={r['final']} min={r['min_ok_over_probes']} "
              f"{'HOLDS' if r['holds'] else 'RECOVERS' if r['recovers'] else 'BREAKS'} "
              f"genuine={r['genuine']} gmax={r['max_grad_into_graft']:.1e} "
              f"nz={r['steps_with_nonzero_graft_grad']} minR={r['min_reward']:.3f} "
              f"drift={r['max_drift']:.1e} step~{r['mean_graft_param_step']:.1e} hostNaN={r['host_diverged']} "
              f"RSS={H.rss_gb():.2f} t={time.time()-t0:.0f}s")
        json.dump(dict(host=MID, dev=dev, steps=steps, host_mode=host_mode,
                       peak_vram_gb=torch.cuda.max_memory_allocated(dev) / 2**30, runs=runs),
                  open(out_path, "w"), indent=1)
    print(f"wrote {out_path}  elapsed {time.time()-t0:.0f}s  PEAK RSS {H.PEAK_RSS:.2f} GB  "
          f"PEAK VRAM {torch.cuda.max_memory_allocated(dev)/2**30:.2f} GB")


if __name__ == "__main__":
    main()
