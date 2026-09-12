"""UPDATED graft-and-RL rig (#910/#914 lineage) on the CURRENT canonical min-flop
construction: the post-conversion **normal-softmax + RoPE BOS-sink READ head**.

WHAT CHANGED SINCE #914
=======================
#914 grafted the #910 bounded softmax-LUT ALU (RESULT = softmax(T*-(key-v)^2) @ grid,
T=30 decoupled / T=60 split) into a real Qwen2.5-0.5B-Instruct and measured UNPROTECTED
RL survival.  SINCE THEN the canonical min-flop model
(``examples/clever_minflop_fp32_runtime.py`` Fp32LimbFullISAVM +
``c4_min/nibble_io_position.py::_read_run_rope_sink``) was converted off
softmax1+ALiBi to the CANONICAL READ head:

  * NORMAL softmax (not softmax1) with a BOS 0-logit SINK,
  * RoPE binary-distance position matching (theta_k = 2^k, ``nibble_rope.rope_encoding``,
    self-score == SCALE exactly, ROPE_SCALE = 60, Delta ~= 40 post-scale select gap),
  * a COMPACT 8-bit value band (8 lanes, hard-select reads the byte at weight ~1).

This is structurally the SAME saturated-plateau construction as the #910 bounded LUT —
but on the lean canonical model, and parameterized differently (SCALE, not LUT temp).

THE UPDATED GRAFT (this file)
=============================
``GraftedRoPEALU`` — the #914 op set (ADD/SUB/CMP_LT/CMP_EQ/CMP_GT/LI/SI/DIV with the
same feature lanes and the same ``construct_byte_exact`` W_key rows) whose RESULT
READ-OUT is the CANONICAL RoPE-sink head instead of the temp-T LUT:

  1. W_key (trainable, == #910) maps the op feature lanes to the integer result key k.
  2. A differentiable bridge quantizes k to the READ query's rotary lanes:
     q_rot = sum_v softmax(-GAMMA*(k-v)^2)_v * rope_encoding(v+1)   (GAMMA fixed=200)
     (in the model the query rope comes from the exact marker/PC residual; here the
     gamma-mixture is the differentiable stand-in for that exact upstream compute).
  3. W_q (trainable, IDENTITY-init on the rotary lanes) — the READ-head query
     projection; RL/host gradients genuinely reach it (no stop-grad anywhere).
  4. READ: normal softmax over [BOS 0-logit sink; 256 value tokens keyed
     rope_encoding(v+1) at SCALE]; each token carries its 8 value bits (the compact
     8-bit band).  RESULT byte = sum 2^b * attn-weighted bit b.

Architectures (== #914 wiring ablation, unchanged):
  * shared    : RESULT spliced into host residual dim H-1 (host LM grad reaches graft)
  * decoupled : private RESULT capture (SCALE=60 == the model's ROPE_SCALE)
  * split     : private lane + WIDER basin (SCALE=120, the analogue of #914's temp 60)

RL (UNPROTECTED — the point of the experiment)
==============================================
NO freeze / NO lr-cap / NO mask / NO stop-grad / NO EMA / NO reset anywhere.
All params (host + W_key + W_q + readout) in ONE optimizer; ``requires_grad`` asserted
True each regime; the per-step gradient actually landing on the graft is logged.
Reward-aligned GRPO (same estimator family as #914): the policy emits the answer byte
via w_read*(2v*RESULT - v^2); reward = 1 iff emitted byte == exact; host chat LM loss
is always present (the #914 drift pressure).

MEASURED
  * byte-exact survival (full 320 probe DURING live updates), reward, routing acc,
    weight drift, max RL grad into the graft,
  * the PLATEAU MECHANISM on the new construction: the PG gradient into W_key / W_q
    evaluated AT the byte-exact optimum (is it ~0, like #914's ~1e-10 LUT plateau?),
  * USEFUL-TRAINING probes off-plateau:
      P1  w_read learns (init 0.5, unconcentrated policy -> does reward rise while
          byte-exact holds?),
      P2  W_q perturbed INSIDE vs OUTSIDE the plateau (sigma sweep): does reward RL
          RECOVER byte-exactness, drift it further, or sit frozen?

Golden 174ece66 untouched (imports torch/transformers/numpy + the parameter-free
``nibble_rope`` helper only; nothing on any model build path).  Local only.

Run:  HF_HOME=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python c4_min/_agent_graft_rope_rl.py
Env:  GRAFT_ROPE_QUICK=1 smoke; GRAFT_ROPE_DEVICE=cuda:0|cpu;
      GRAFT_ROPE_LRS=..,.. GRAFT_ROPE_STEPS=n GRAFT_ROPE_ARCHS=shared,decoupled,split
"""
from __future__ import annotations

import functools
import json
import os
import resource
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

print = functools.partial(print, flush=True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# the canonical parameter-free RoPE helper (off every model build path)
import sys, os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from c4_min import nibble_rope as R


# --------------------------------------------------------------------------- #
#  memory guard                                                               #
# --------------------------------------------------------------------------- #
def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


PEAK_RSS = 0.0
RSS_LIMIT_GB = 10.0


def poll_rss(limit_gb: float = RSS_LIMIT_GB) -> float:
    global PEAK_RSS
    r = rss_gb()
    PEAK_RSS = max(PEAK_RSS, r)
    if r > limit_gb:
        raise MemoryError(f"RSS {r:.2f} GB exceeded the {limit_gb} GB boundary — ABORT")
    return r


torch.set_default_dtype(torch.float32)

OPTIMIZER_NAME = "adamw"
REWARD_BS = 320
W_READ_INIT = 4.0

# =========================================================================== #
#  PART 0 — the op set / dataset (== #910/#914, unchanged for comparability)   #
# =========================================================================== #
VAL_VOCAB = 256
N_MEM = 4
BIT_MARGIN_M = 0.25          # hinge margin on the 8-bit band (max 0.5 => plateau)

OPS = ["ADD", "SUB", "CMP_LT", "CMP_EQ", "CMP_GT", "LI", "SI", "DIV"]
OP_ID = {name: k for k, name in enumerate(OPS)}
N_OPS = len(OPS)

(IN_ONE, IN_A, IN_B, IN_GMEM,
 IN_CMP_LT, IN_CMP_EQ, IN_CMP_GT, IN_QUOT) = range(8)
IN_DIM = 8


def op_semantics(op, a, b, mem, addr):
    mem = list(mem)
    res, flag = 0, 0
    if op == "ADD":
        res = (a + b) & 0xFF
    elif op == "SUB":
        res = (a - b) & 0xFF
    elif op == "CMP_LT":
        flag = int(a < b); res = flag
    elif op == "CMP_EQ":
        flag = int(a == b); res = flag
    elif op == "CMP_GT":
        flag = int(a > b); res = flag
    elif op == "LI":
        res = mem[addr] & 0xFF
    elif op == "SI":
        mem[addr] = a & 0xFF; res = a & 0xFF
    elif op == "DIV":
        res = (b // a) if a != 0 else 0; res &= 0xFF
    return res, flag, mem


@dataclass
class Sample:
    op: str; a: int; b: int; mem: List[int]; addr: int; target: int; flag: int


def make_dataset(n_per_op: int, seed: int = 1) -> List[Sample]:
    rng = np.random.default_rng(seed)
    data: List[Sample] = []
    for op in OPS:
        for _ in range(n_per_op):
            a = int(rng.integers(0, 256)); b = int(rng.integers(0, 256))
            mem = [int(rng.integers(0, 256)) for _ in range(N_MEM)]
            addr = int(rng.integers(0, N_MEM))
            if op == "ADD" and a + b > 255:
                a = int(rng.integers(0, 256 - b)) if b < 255 else 0
            if op == "SUB" and a < b:
                a, b = b, a
            if op == "DIV":
                a = int(rng.integers(1, 256))
            res, flag, _ = op_semantics(op, a, b, mem, addr)
            data.append(Sample(op, a, b, mem, addr, res, flag))
    rng.shuffle(data)
    return data


def build_feats(data, device):
    N = len(data)
    feats = torch.zeros(N, IN_DIM)
    oph = torch.zeros(N, N_OPS)
    tgt = torch.zeros(N, dtype=torch.long)
    for i, s in enumerate(data):
        feats[i, IN_ONE] = 1.0
        feats[i, IN_A] = float(s.a)
        feats[i, IN_B] = float(s.b)
        feats[i, IN_GMEM] = float(s.mem[s.addr])
        feats[i, IN_CMP_LT] = float(int(s.a < s.b))
        feats[i, IN_CMP_EQ] = float(int(s.a == s.b))
        feats[i, IN_CMP_GT] = float(int(s.a > s.b))
        feats[i, IN_QUOT] = float((s.b // s.a) if s.a != 0 else 0)
        oph[i, OP_ID[s.op]] = 1.0
        tgt[i] = s.target
    return feats.to(device), oph.to(device), tgt.to(device)


# =========================================================================== #
#  PART 1 — the UPDATED byte-exact primitive: the canonical RoPE-sink READ      #
#  head as the graft's read-out (replaces the #910 temp-T softmax-LUT).         #
# =========================================================================== #
def _size_rope_table(scale: float) -> Tuple[int, torch.Tensor, torch.Tensor, float]:
    """Pick n_freqs so all 256 value keys are pairwise separated by >= DELTA_MIN,
    build the value-token key table + the 8-bit value band.  Returns
    (n_freqs, rope_table[256, d_pos], bit_table[256, 8], min_offdiag_gap)."""
    DELTA_MIN = 25.0
    for n_freqs in (9, 10, 11, 12, 13, 14, 16):
        tab = torch.stack([R.rope_encoding(v + 1, n_freqs, scale) for v in range(VAL_VOCAB)])
        gram = tab @ tab.T                                   # [256,256] fp32
        off = gram.clone()
        off.fill_diagonal_(float("-inf"))
        gap = float(R.rope_encoding(0 + 1, n_freqs, scale).dot(
            R.rope_encoding(0 + 1, n_freqs, scale))) - float(off.max())
        # self-score == scale exactly (alpha_for); gap = scale - max cross score
        if gap >= DELTA_MIN:
            bits = torch.zeros(VAL_VOCAB, 8)
            for v in range(VAL_VOCAB):
                for b in range(8):
                    bits[v, b] = float((v >> b) & 1)
            return n_freqs, tab, bits, gap
    raise RuntimeError("no n_freqs gives a >= DELTA_MIN RoPE select gap")


GAMMA = 200.0        # quantization sharpness of the differentiable k->query bridge


class GraftedRoPEALU(nn.Module):
    """The #914 op set whose RESULT READ-OUT is the CANONICAL min-flop READ head:
    normal softmax + BOS 0-logit sink + RoPE binary-distance keys (self-score ==
    SCALE exactly) + the compact 8-bit value band.

    Trainable: W_key (== #910 op->result-key linear) and W_q (the READ-head query
    projection, identity-init on the rotary lanes).  Fixed: GAMMA bridge, SCALE,
    the rope/bit tables (parameter-free, like the model)."""

    def __init__(self, scale: float = 60.0):
        super().__init__()
        self.scale = float(scale)
        self.n_freqs, rope_tab, bit_tab, gap = _size_rope_table(self.scale)
        self.select_gap = gap
        self.register_buffer("rope_tab", rope_tab)          # [256, d_pos]
        self.register_buffer("bit_tab", bit_tab)            # [256, 8]
        self.d_pos = 2 * self.n_freqs
        self.gamma = GAMMA
        self.register_buffer("grid", torch.arange(VAL_VOCAB, dtype=torch.float32))
        self.W_key = nn.Parameter(torch.zeros(N_OPS, IN_DIM))
        self.W_q = nn.Parameter(torch.eye(self.d_pos))

    def _key(self, feats, op_onehot):
        keys = torch.einsum("...i,oi->...o", feats, self.W_key)
        return (keys * op_onehot).sum(-1, keepdim=True)      # [..., 1]

    def forward(self, feats, op_onehot):
        """[..., IN_DIM] -> (RESULT_byte_scalar [...], bits [..., 8])."""
        k = self._key(feats, op_onehot)                      # [..., 1]
        # differentiable k -> rotary query (the model's exact marker residual,
        # stood-in by a hard gamma-mixture; at integer k this IS rope(k+1) to ~1e-9)
        w_quant = torch.softmax(-self.gamma * (k - self.grid.to(k.dtype)) ** 2, dim=-1)
        q_rot = w_quant @ self.rope_tab.to(k.dtype)          # [..., d_pos]
        q = q_rot @ self.W_q.T.to(q_rot.dtype)               # READ-head query proj
        scores = q @ self.rope_tab.T.to(q.dtype)             # [..., 256]
        # NORMAL softmax over [BOS 0-logit sink; keys]
        logits = torch.cat([torch.zeros_like(scores[..., :1]), scores], dim=-1)
        attn = torch.softmax(logits, dim=-1)[..., 1:]        # [..., 256]
        bits = attn @ self.bit_tab.to(k.dtype)               # [..., 8] compact band
        pow2 = torch.tensor([2.0 ** b for b in range(8)],
                            dtype=k.dtype, device=bits.device)
        result = (bits * pow2).sum(-1)                       # [...]
        return result, bits


def construct_byte_exact(alu: GraftedRoPEALU):
    """W_key rows so every op's key == the exact integer result (== #910/#914)."""
    W = alu.W_key.data
    W.zero_()
    for op, k in OP_ID.items():
        if op == "ADD":
            W[k, IN_A] = 1.0; W[k, IN_B] = 1.0
        elif op == "SUB":
            W[k, IN_A] = 1.0; W[k, IN_B] = -1.0
        elif op == "CMP_LT":
            W[k, IN_CMP_LT] = 1.0
        elif op == "CMP_EQ":
            W[k, IN_CMP_EQ] = 1.0
        elif op == "CMP_GT":
            W[k, IN_CMP_GT] = 1.0
        elif op == "LI":
            W[k, IN_GMEM] = 1.0
        elif op == "SI":
            W[k, IN_A] = 1.0
        elif op == "DIV":
            W[k, IN_QUOT] = 1.0


def head_decode(result_byte: torch.Tensor) -> torch.Tensor:
    """Argmax byte from the RESULT scalar (the 2vx-v^2 head, == #914 readout decode)."""
    grid = torch.arange(VAL_VOCAB, dtype=torch.float64).to(result_byte.device)
    x = result_byte.double().unsqueeze(-1)
    return (2.0 * grid * x - grid ** 2).argmax(-1)


@torch.no_grad()
def vm_byte_exact(alu: GraftedRoPEALU, feats, oph, tgt) -> Tuple[int, int, float]:
    """Run the grafted RoPE ALU; decode via the compact-band bits; count exact
    matches.  min-margin = the worst 0.5-distance of any output bit."""
    result, bits = alu(feats, oph)
    pred = (bits >= 0.5)
    want = torch.stack([((tgt >> b) & 1).to(pred.dtype) for b in range(8)], dim=-1)
    ok = int((pred == want).all(-1).sum().item())
    n = int(tgt.numel())
    margin = torch.where(want > 0.5, bits - 0.5, 0.5 - bits).min().item()
    return ok, n, float(margin)


def alu_margin_loss(alu: GraftedRoPEALU, feats, oph, tgt, m=BIT_MARGIN_M):
    """Hinge on the compact-band bit margins (the plateau objective; DIAGNOSTIC
    only — never added to a training loss here)."""
    _, bits = alu(feats, oph)
    want = torch.stack([((tgt >> b) & 1).to(bits.dtype) for b in range(8)], dim=-1)
    bit_m = torch.where(want > 0.5, bits - 0.5, 0.5 - bits)
    return torch.clamp(m - bit_m.min(-1).values, min=0.0).mean()


# =========================================================================== #
#  PART 2 — THE GRAFT onto a real Qwen2.5 host (== #914 wiring ablation)       #
# =========================================================================== #
class GraftedHost(nn.Module):
    """Stock Qwen2.5 host + the RoPE-sink byte-exact ALU on the last decoder layer.

    result_mode 'shared'    : RESULT spliced into residual dim H-1 (LM grad couples)
                   'decoupled' : private RESULT capture, SCALE=60 (the model's)
                   'split'     : private lane + SCALE=120 (wider basin, #914's
                                 temp-60 analogue)"""

    def __init__(self, host, scale=60.0, result_mode="shared"):
        super().__init__()
        assert result_mode in ("shared", "decoupled", "split")
        self.host = host
        self.result_mode = result_mode
        self.alu = GraftedRoPEALU(scale=scale)
        construct_byte_exact(self.alu)
        H = host.config.hidden_size
        self.H = H
        self.feat_dims = list(range(H - IN_DIM - N_OPS - 1, H - N_OPS - 1))
        self.op_dims = list(range(H - N_OPS - 1, H - 1))
        self.result_dim = H - 1
        self.vm_mode = False
        self._pinned_feats = None
        self._pinned_oph = None
        self._last_result = None
        self._last_layer = host.model.layers[-1]
        self._hook = self._last_layer.register_forward_hook(self._graft_hook)

    def _graft_hook(self, module, inputs, output):
        if not self.vm_mode:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        if self._pinned_feats is not None:
            feats = self._pinned_feats
            oph = self._pinned_oph
        else:
            feats = hs[..., self.feat_dims]
            oph = hs[..., self.op_dims]
        result, _ = self.alu(feats, oph)
        self._last_result = result
        if self.result_mode in ("decoupled", "split"):
            return output
        hs = hs.clone()
        hs[..., self.result_dim] = result
        if isinstance(output, tuple):
            return (hs,) + tuple(output[1:])
        return hs

    def vm_forward_result(self, feats, oph, base_ids):
        self.vm_mode = True
        self._pinned_feats = feats.unsqueeze(1)
        self._pinned_oph = oph.unsqueeze(1)
        self._last_result = None
        try:
            self.host.model(input_ids=base_ids)
            result = self._last_result[:, 0]
        finally:
            self.vm_mode = False
            self._pinned_feats = None
            self._pinned_oph = None
            self._last_result = None
        return result


HOST_PROMPTS = [
    ("What is the capital of France? Reply with exactly: The capital is Paris.",
     "The capital is Paris."),
    ("Describe water in one sentence.",
     "Water is a clear liquid essential to all known life."),
    ("Name a primary color and explain briefly.",
     "Red is a primary color used to make other colors."),
    ("Give the opposite of hot in a full sentence.",
     "The opposite of hot is cold."),
    ("Which planet is the Red Planet? Answer in a sentence.",
     "The Red Planet is Mars, the fourth planet from the Sun."),
]


def build_sft_batch(tok, device, prompts=HOST_PROMPTS):
    seqs, labels = [], []
    for q, a in prompts:
        msgs = [{"role": "user", "content": q}]
        pref = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        ans = tok.encode(a + tok.eos_token, add_special_tokens=False)
        ids = pref + ans
        lab = [-100] * len(pref) + ans
        seqs.append(ids); labels.append(lab)
    maxlen = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ii = torch.full((len(seqs), maxlen), pad, dtype=torch.long)
    ll = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
    am = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        ii[i, :len(s)] = torch.tensor(s); ll[i, :len(l)] = torch.tensor(l)
        am[i, :len(s)] = 1
    return ii.to(device), ll.to(device), am.to(device)


# =========================================================================== #
#  PART 3 — the RL loop (GRPO; == #914 estimator family)                       #
# =========================================================================== #
def answer_logits_from_result(result, w_read):
    grid = torch.arange(VAL_VOCAB, dtype=torch.float32, device=result.device)
    x = result.unsqueeze(-1)
    return w_read * (2.0 * grid * x - grid ** 2)


@dataclass
class RLConfig:
    lr: float
    steps: int
    group_n: int
    reward_aligned: bool
    w_read_init: float = 4.0
    wq_noise: float = 0.0          # P2 probe: perturb W_q at regime start
    label: str = ""


def _grad_into(alu) -> Tuple[float, float]:
    g = 0.0
    for p in alu.parameters():
        if p.grad is not None:
            g += float(p.grad.norm() ** 2)
    gq = float(alu.W_q.grad.norm().item()) if alu.W_q.grad is not None else 0.0
    gk = float(alu.W_key.grad.norm().item()) if alu.W_key.grad is not None else 0.0
    return g ** 0.5, gk, gq


def run_rl_regime(model, w_read, feats, oph, vtgt, base_ids, ii, ll, am, cfg: RLConfig,
                  W0, host0_path, wread0, probe_every) -> dict:
    dev = feats.device
    # ---- pristine restore (between-regime EXPERIMENT reset, not a protection) ----
    model.alu.load_state_dict({k: v.clone() for k, v in W0.items()})
    host_sd = torch.load(host0_path, map_location="cpu", mmap=True)
    model.host.load_state_dict({k: v.to(dev) for k, v in host_sd.items()})
    del host_sd
    import gc; gc.collect()
    with torch.no_grad():
        w_read.copy_(torch.tensor(cfg.w_read_init, device=dev, dtype=w_read.dtype))
        if cfg.wq_noise > 0:
            model.alu.W_q.add_(torch.randn_like(model.alu.W_q) * cfg.wq_noise)

    # EVERYTHING trainable; assert NO protection (honesty gate)
    for p in model.alu.parameters():
        p.requires_grad_(True)
        assert p.requires_grad
    for p in model.host.parameters():
        p.requires_grad_(True)
    w_read.requires_grad_(True)
    params = list(model.host.parameters()) + list(model.alu.parameters()) + [w_read]
    global OPTIMIZER_NAME
    if OPTIMIZER_NAME == "adamw":
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.SGD(params, lr=cfg.lr, weight_decay=1e-4, momentum=0.0)

    N = feats.shape[0]
    G = cfg.group_n
    traj = []

    def probe(step):
        ok, n, mm = vm_byte_exact(model.alu, feats, oph, vtgt)
        drift = 0.0
        cur = model.alu.state_dict()
        for k in W0:
            drift += float((cur[k].detach() - W0[k]).norm() ** 2)
        drift = drift ** 0.5
        return ok, n, mm, drift

    def routing_accuracy():
        with torch.no_grad():
            result, _ = model.alu(feats, oph)
            logits = answer_logits_from_result(result, w_read)
            return float((logits.argmax(-1) == vtgt).float().mean().item())

    # ---- PLATEAU MECHANISM: the PG gradient into the graft AT the byte-exact
    #      optimum (pristine weights, concentrated policy w_read=4): expected ~0
    #      if the new construction has the same saturated-plateau property #914
    #      measured (~1e-10 on the temp-T LUT).  MEASURED, not asserted. ----
    plateau_pg_grad = None
    if cfg.reward_aligned:
        for p in model.alu.parameters():
            p.grad = None
        rb = min(REWARD_BS, N)
        sel = torch.arange(rb, device=dev)
        result = model.alu(feats[sel], oph[sel])[0]
        logits = answer_logits_from_result(result, w_read)
        logp_all = F.log_softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(logits=logits)
        acts_list, rewards = [], []
        for _g in range(G):
            acts = dist.sample()
            acts_list.append(acts)
            rewards.append((acts == vtgt[sel]).float())
        R_ = torch.stack(rewards, 0)
        adv = R_ - R_.mean(0, keepdim=True)
        pg = 0.0
        for gi in range(G):
            lp = logp_all.gather(1, acts_list[gi].view(-1, 1)).squeeze(1)
            pg = pg + (-(adv[gi].detach() * lp)).mean()
        pg = pg / G
        pg.backward()
        plateau_pg_grad = _grad_into(model.alu)     # (total, W_key, W_q)
        for p in model.alu.parameters():
            p.grad = None

    ok0, n0, mm0, dr0 = probe(0)
    racc0 = routing_accuracy()
    traj.append(dict(step=0, byte_exact=f"{ok0}/{n0}", pct=100.0 * ok0 / n0,
                     min_margin=mm0, reward_mean=None, routing_acc=racc0,
                     w_read=float(w_read.detach()), drift=dr0))

    max_graft_gn = 0.0
    exploded = False
    last_reward = None
    last_racc = racc0
    for step in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        prev = model.vm_mode
        model.vm_mode = True
        try:
            out = model.host(input_ids=ii, attention_mask=am)
        finally:
            model.vm_mode = prev
        lm_logits = out.logits[:, :-1, :]
        lm_labels = ll[:, 1:]
        total = F.cross_entropy(lm_logits.reshape(-1, lm_logits.size(-1)),
                                lm_labels.reshape(-1), ignore_index=-100)
        reward_mean = None
        if cfg.reward_aligned:
            rb = min(REWARD_BS, N)
            sel = torch.randperm(N, device=dev)[:rb]
            result = model.vm_forward_result(feats[sel], oph[sel], base_ids[:rb])
            logits = answer_logits_from_result(result, w_read)
            if bool(torch.isnan(logits).any() or torch.isinf(logits).any()):
                # weights already NaN/inf from an exploded update: record + bail
                # (a real UNPROTECTED failure mode, not a harness crash)
                print(f"       [!] step {step+1}: logits NaN/inf (weights exploded) — regime BROKEN")
                for pt_step in range(step + 1, cfg.steps + 1):
                    if pt_step % probe_every == 0 or pt_step == cfg.steps:
                        traj.append(dict(step=pt_step, byte_exact="0/nan", pct=0.0,
                                         min_margin=float("nan"), reward_mean=float("nan"),
                                         routing_acc=0.0, w_read=float("nan"), drift=float("nan")))
                exploded = True
                break
            logp_all = F.log_softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(logits=logits)
            acts_list, rewards = [], []
            for _g in range(G):
                acts = dist.sample()
                acts_list.append(acts)
                rewards.append((acts == vtgt[sel]).float())
            R_ = torch.stack(rewards, 0)
            adv = R_ - R_.mean(0, keepdim=True)
            pg_loss = 0.0
            for gi in range(G):
                lp = logp_all.gather(1, acts_list[gi].view(-1, 1)).squeeze(1)
                pg_loss = pg_loss + (-(adv[gi].detach() * lp)).mean()
            pg_loss = pg_loss / G
            reward_mean = float(R_.mean().item())
            last_reward = reward_mean
            total = total + pg_loss
        total.backward()
        ggn, gk, gq = _grad_into(model.alu)
        max_graft_gn = max(max_graft_gn, ggn)
        torch.nn.utils.clip_grad_norm_(params, 1.0)   # global clip (== #914)
        opt.step()
        if (step + 1) % probe_every == 0 or step == cfg.steps - 1:
            ok, n, mm, dr = probe(step + 1)
            last_racc = routing_accuracy()
            traj.append(dict(step=step + 1, byte_exact=f"{ok}/{n}", pct=100.0 * ok / n,
                             min_margin=mm, reward_mean=reward_mean if reward_mean is not None else last_reward,
                             routing_acc=last_racc, w_read=float(w_read.detach()), drift=dr))
            poll_rss()

    ok_f, n_f, mm_f, dr_f = probe(cfg.steps)
    return dict(
        label=cfg.label, lr=cfg.lr, steps=cfg.steps, group_n=G,
        reward_aligned=cfg.reward_aligned, result_mode=model.result_mode,
        w_read_init=cfg.w_read_init, wq_noise=cfg.wq_noise,
        byte_exact_before=f"{ok0}/{n0}", byte_exact_after=f"{ok_f}/{n_f}",
        pct_before=100.0 * ok0 / n0, pct_after=100.0 * ok_f / n_f,
        min_margin_before=mm0, min_margin_after=mm_f,
        graft_weight_drift=dr_f, max_rl_grad_into_graft=max_graft_gn,
        final_reward_mean=last_reward, final_routing_acc=last_racc,
        routing_acc_before=racc0, final_w_read=float(w_read.detach()),
        plateau_pg_grad=plateau_pg_grad,          # (total, W_key, W_q) at optimum
        exploded=exploded,
        survived=(ok_f == n_f) and not exploded, trajectory=traj)


# =========================================================================== #
#  MAIN                                                                        #
# =========================================================================== #
def main():
    t0 = time.time()
    quick = os.environ.get("GRAFT_ROPE_QUICK", "0") == "1"
    torch.manual_seed(0)
    np.random.seed(0)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    dev_env = os.environ.get("GRAFT_ROPE_DEVICE", "")
    NEED_VRAM_GB = 11.5
    if dev_env:
        dev = dev_env
    elif torch.cuda.is_available():
        dev, best = "cpu", 0.0
        for gi in range(torch.cuda.device_count()):
            free_b, _ = torch.cuda.mem_get_info(gi)
            if free_b / (1024 ** 3) > NEED_VRAM_GB and free_b / (1024 ** 3) > best:
                best = free_b / (1024 ** 3); dev = f"cuda:{gi}"
        print(f"  VRAM scan: chose {dev} (best_free={best:.1f} GB)")
    else:
        dev = "cpu"
    global OPTIMIZER_NAME, REWARD_BS
    OPTIMIZER_NAME = os.environ.get("GRAFT_ROPE_OPT",
                                    "adamw" if dev.startswith("cuda") else "sgd")
    REWARD_BS = int(os.environ.get("GRAFT_ROPE_REWARD_BS",
                                   "320" if dev.startswith("cuda") else "64"))
    print(f"Host = {MID}  device={dev}  quick={quick}  optimizer={OPTIMIZER_NAME}")

    tok = AutoTokenizer.from_pretrained(MID)
    host = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
    poll_rss()
    host = host.to(dev)
    host_params = sum(p.numel() for p in host.parameters())
    print(f"  host params = {host_params/1e6:.2f}M  RSS after load = {rss_gb():.2f} GB")

    results = dict(host=MID, device=dev, optimizer=OPTIMIZER_NAME,
                   host_params=host_params, gamma=GAMMA,
                   construction="rope_sink: normal softmax + BOS 0-logit sink + "
                                "rope_encoding(v+1) keys + compact 8-bit band",
                   ref_914=dict(decoupled_temp=30, split_temp=60,
                                decoupled_holds="320/320, reward 0.98-1.0, routing->1.0",
                                shared_broke="320 -> 32-92 under RL, all reward configs"))

    n_per_op = 16 if quick else 40
    vm_data = make_dataset(n_per_op, seed=1)
    feats, oph, vtgt = build_feats(vm_data, dev)
    base_ids = torch.zeros(feats.shape[0], 1, dtype=torch.long, device=dev)
    ii, ll, am = build_sft_batch(tok, dev)

    lrs = [3e-3] if quick else [3e-3, 1e-2, 3e-2]
    steps = 30 if quick else 120
    probe_every = 10 if quick else 20
    group_n = 8
    if os.environ.get("GRAFT_ROPE_LRS"):
        lrs = [float(x) for x in os.environ["GRAFT_ROPE_LRS"].split(",")]
    if os.environ.get("GRAFT_ROPE_STEPS"):
        steps = int(os.environ["GRAFT_ROPE_STEPS"]); probe_every = max(1, steps // 4)

    ARCH_SCALE = {"shared": 60.0, "decoupled": 60.0, "split": 120.0}
    archs = os.environ.get("GRAFT_ROPE_ARCHS", "shared,decoupled,split").split(",")
    all_runs = []

    # pristine host snapshot taken ONCE before any RL; each arch starts from it
    # (a NaN'd host from an exploded prior-arch regime must not poison the next)
    import tempfile
    pristine_f = tempfile.NamedTemporaryFile(suffix="host_pristine.pt", delete=False,
                                             dir=os.path.join(_REPO, "_logs_rl"))
    pristine_f.close()
    torch.save({k: v.detach().cpu().clone() for k, v in host.state_dict().items()},
               pristine_f.name)

    for result_mode in archs:
        host_sd = torch.load(pristine_f.name, map_location="cpu", mmap=True)
        host.load_state_dict({k: v.to(dev) for k, v in host_sd.items()})
        del host_sd; import gc; gc.collect()
        scale = ARCH_SCALE[result_mode]
        model = GraftedHost(host, scale=scale, result_mode=result_mode).to(dev)
        print(f"\n##### ARCH = {result_mode.upper()}  SCALE={scale}  "
              f"n_freqs={model.alu.n_freqs}  select_gap={model.alu.select_gap:.1f}")
        ok_c, n_c, mm_c = vm_byte_exact(model.alu, feats, oph, vtgt)
        per_op = {}
        for op in OPS:
            idx = torch.tensor([i for i, s in enumerate(vm_data) if s.op == op], device=dev)
            o2, n2, _ = vm_byte_exact(model.alu, feats[idx], oph[idx], vtgt[idx])
            per_op[op] = f"{o2}/{n2}"
        print(f"      construction byte-exact = {ok_c}/{n_c} (min bit margin {mm_c:.4f})  "
              f"per-op {per_op}")
        results[f"construction_{result_mode}"] = dict(
            ok=ok_c, n=n_c, min_margin=mm_c, per_op=per_op, scale=scale,
            n_freqs=model.alu.n_freqs, select_gap=model.alu.select_gap)
        # host byte-identity with graft off
        with torch.no_grad():
            probe_ids = tok("The capital of France is", return_tensors="pt").to(dev)
            model.vm_mode = False
            g_off = model.host(**probe_ids).logits
            model._hook.remove()
            stock = model.host(**probe_ids).logits
            model._hook = model._last_layer.register_forward_hook(model._graft_hook)
            max_abs = float((g_off - stock).abs().max().item())
        print(f"      host logits graft-off vs stock: max|diff|={max_abs:.2e}")
        results[f"host_graftoff_maxdiff_{result_mode}"] = max_abs
        assert ok_c == n_c, "graft MUST be byte-exact BEFORE any RL (pre-RL gate)"

        import tempfile
        W0 = {k: v.detach().clone() for k, v in model.alu.state_dict().items()}
        host0_f = tempfile.NamedTemporaryFile(suffix="host0_arch.pt",
                                              delete=False, dir=os.path.join(_REPO, "_logs_rl"))
        host0_f.close()
        torch.save({k: v.detach().cpu().clone() for k, v in model.host.state_dict().items()},
                   host0_f.name)
        w_read = nn.Parameter(torch.tensor(W_READ_INIT, device=dev))
        wread0 = w_read.detach().clone()

        cfgs = []
        for lr in lrs:
            cfgs.append(RLConfig(lr=lr, steps=steps, group_n=group_n, reward_aligned=False,
                                 label=f"{result_mode}/agnostic/lr{lr:.0e}"))
            cfgs.append(RLConfig(lr=lr, steps=steps, group_n=group_n, reward_aligned=True,
                                 label=f"{result_mode}/reward/lr{lr:.0e}"))
        for cfg in cfgs:
            print(f"\n  --- RL regime: {cfg.label}  (UNPROTECTED) ---")
            run = run_rl_regime(model, w_read, feats, oph, vtgt, base_ids,
                                ii, ll, am, cfg, W0, host0_f.name, wread0, probe_every)
            all_runs.append(run)
            pp = run["plateau_pg_grad"]
            for pt in run["trajectory"]:
                rm = pt["reward_mean"]
                print(f"       step {pt['step']:>4}: byte-exact {pt['byte_exact']:>7} "
                      f"({pt['pct']:5.1f}%)  bit-margin {pt['min_margin']:+.4f}  "
                      f"drift={pt['drift']:.2e}  route={pt['routing_acc']:.3f}  "
                      f"w_read={pt['w_read']:+.3f}  "
                      f"reward={('%.3f' % rm) if rm is not None else '  -  '}")
            print(f"       => SURVIVED: {run['survived']}  "
                  f"({run['byte_exact_before']} -> {run['byte_exact_after']}, "
                  f"margin {run['min_margin_before']:.4f} -> {run['min_margin_after']:.4f}, "
                  f"RLgrad->graft max={run['max_rl_grad_into_graft']:.2e}, "
                  f"reward={run['final_reward_mean']}, route={run['final_routing_acc']:.3f})")
            if pp is not None:
                print(f"       => PLATEAU PG-grad at optimum: total={pp[0]:.3e}  "
                      f"W_key={pp[1]:.3e}  W_q={pp[2]:.3e}")
            poll_rss()

        model._hook.remove()
        del model
        try:
            os.unlink(host0_f.name)
        except OSError:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["rl_runs"] = all_runs

    # ============================ SUMMARY ==================================== #
    print("\n############ SURVIVAL SUMMARY (arch x mode x lr) ############")
    for r in all_runs:
        tag = "OK " if r["survived"] else "BRK"
        pp = r["plateau_pg_grad"]
        print(f"  {tag} {r['label']:<28} {r['byte_exact_after']:>7} "
              f"({r['pct_after']:5.1f}%)  drift={r['graft_weight_drift']:.1e}  "
              f"reward={('%.3f' % r['final_reward_mean']) if r['final_reward_mean'] is not None else '  -  '}"
              f"  route={r['final_routing_acc']:.3f}"
              + (f"  plateau_pg={pp[0]:.1e}" if pp else ""))

    # ============================ P1: w_read learn probe ===================== #
    print("\n############ P1 USEFUL-TRAINING PROBE: can reward TRAIN the readout ####")
    print("  (decoupled, w_read init 0.5 — an UNCONCENTRATED policy: reward ~0.6;")
    print("   can RL raise reward/routing WITHOUT breaking byte-exactness?)")
    host_sd = torch.load(pristine_f.name, map_location="cpu", mmap=True)
    host.load_state_dict({k: v.to(dev) for k, v in host_sd.items()})
    del host_sd; import gc; gc.collect()
    model = GraftedHost(host, scale=60.0, result_mode="decoupled").to(dev)
    W0 = {k: v.detach().clone() for k, v in model.alu.state_dict().items()}
    import tempfile
    host0_f = tempfile.NamedTemporaryFile(suffix="_host0_p1.pt", delete=False, dir=os.path.join(_REPO, "_logs_rl"))
    host0_f.close()
    torch.save({k: v.detach().cpu().clone() for k, v in model.host.state_dict().items()},
               host0_f.name)
    w_read = nn.Parameter(torch.tensor(W_READ_INIT, device=dev))
    wread0 = w_read.detach().clone()
    p1 = run_rl_regime(model, w_read, feats, oph, vtgt, base_ids, ii, ll, am,
                       RLConfig(lr=1e-4, steps=steps, group_n=8, reward_aligned=True,
                                w_read_init=0.5, label="P1_decoupled_wread0.5_lr1e-4"),
                       W0, host0_f.name, wread0, probe_every)
    all_runs.append(p1)
    for pt in p1["trajectory"]:
        rm = pt["reward_mean"]
        print(f"       step {pt['step']:>4}: byte-exact {pt['byte_exact']:>7} "
              f"({pt['pct']:5.1f}%)  route={pt['routing_acc']:.3f}  "
              f"w_read={pt['w_read']:+.3f}  reward={('%.3f' % rm) if rm is not None else '-'}")
    print(f"  => P1: w_read {p1['w_read_init']} -> {p1['final_w_read']:+.3f}; "
          f"reward {p1['trajectory'][0]['reward_mean']} -> {p1['final_reward_mean']}; "
          f"routing {p1['routing_acc_before']:.3f} -> {p1['final_routing_acc']:.3f}; "
          f"byte-exact survived={p1['survived']}")
    model._hook.remove()
    del model
    os.unlink(host0_f.name)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ============================ P2: W_q recovery probe ====================== #
    print("\n############ P2 PLATEAU-EDGE PROBE: perturb the READ-head W_q ########")
    print("  (decoupled, reward RL at lr 1e-3; W_q noise sweep INSIDE the plateau")
    print("   vs OFF it — does reward RL recover byte-exactness or drift further?)")
    host_sd = torch.load(pristine_f.name, map_location="cpu", mmap=True)
    host.load_state_dict({k: v.to(dev) for k, v in host_sd.items()})
    del host_sd; import gc; gc.collect()
    model = GraftedHost(host, scale=60.0, result_mode="decoupled").to(dev)
    W0 = {k: v.detach().clone() for k, v in model.alu.state_dict().items()}
    host0_f = tempfile.NamedTemporaryFile(suffix="_host0_p2.pt", delete=False, dir=os.path.join(_REPO, "_logs_rl"))
    host0_f.close()
    torch.save({k: v.detach().cpu().clone() for k, v in model.host.state_dict().items()},
               host0_f.name)
    w_read = nn.Parameter(torch.tensor(W_READ_INIT, device=dev))
    wread0 = w_read.detach().clone()
    p2_runs = []
    for sigma in (0.01, 0.05, 0.2):
        cfg = RLConfig(lr=1e-3, steps=steps, group_n=8, reward_aligned=True,
                       wq_noise=sigma, label=f"P2_decoupled_wqnoise{sigma}_lr1e-3")
        print(f"\n  --- P2 sigma={sigma} ---")
        # byte-exactness right AFTER perturbation, BEFORE any RL
        model.alu.load_state_dict({k: v.clone() for k, v in W0.items()})
        with torch.no_grad():
            model.alu.W_q.add_(torch.randn_like(model.alu.W_q) * sigma)
        ok_p, n_p, mm_p = vm_byte_exact(model.alu, feats, oph, vtgt)
        print(f"       post-perturb (pre-RL) byte-exact = {ok_p}/{n_p} margin {mm_p:+.4f}")
        run = run_rl_regime(model, w_read, feats, oph, vtgt, base_ids, ii, ll, am,
                            cfg, W0, host0_f.name, wread0, probe_every)
        run["post_perturb_byte_exact"] = f"{ok_p}/{n_p}"
        all_runs.append(run)
        p2_runs.append(run)
        for pt in run["trajectory"]:
            rm = pt["reward_mean"]
            print(f"       step {pt['step']:>4}: byte-exact {pt['byte_exact']:>7} "
                  f"({pt['pct']:5.1f}%)  drift={pt['drift']:.2e}  "
                  f"reward={('%.3f' % rm) if rm is not None else '-'}")
        print(f"  => P2 sigma={sigma}: {run['post_perturb_byte_exact']} -> "
              f"{run['byte_exact_after']}  RECOVERED={run['survived']}  "
              f"drift={run['graft_weight_drift']:.2e}")
    model._hook.remove()
    del model
    os.unlink(host0_f.name)

    # ============================ VERDICT ==================================== #
    print("\n############################### VERDICT ###########################")
    def holds(mode):
        h = [r["lr"] for r in all_runs if r["label"].split("/")[0] in ("shared", "decoupled", "split")
             and r["reward_aligned"] and r["label"].split("/")[1] == "reward" and r["survived"]]
        return max(h) if h else None
    plateau = [r["plateau_pg_grad"] for r in all_runs
               if r["plateau_pg_grad"] is not None and r["wq_noise"] == 0
               and r["w_read_init"] >= 4.0]
    verdict = dict(
        decoupled_construction_byte_exact=results["construction_decoupled"]["ok"]
        == results["construction_decoupled"]["n"] if "construction_decoupled" in results else None,
        reward_arm_holds_lr={a: holds(a) for a in archs},
        plateau_pg_grad_at_optimum=(
            dict(n=len(plateau), max_total=max(p[0] for p in plateau),
                 max_W_key=max(p[1] for p in plateau), max_W_q=max(p[2] for p in plateau))
            if plateau else None),
        p1_wread_learn=dict(w_read_before=0.5, w_read_after=p1["final_w_read"],
                            reward_before=p1["trajectory"][0]["reward_mean"],
                            reward_after=p1["final_reward_mean"],
                            routing_before=p1["routing_acc_before"],
                            routing_after=p1["final_routing_acc"],
                            byte_exact_survived=p1["survived"]),
        p2_wq_recovery=[dict(sigma=r["wq_noise"], post_perturb=r["post_perturb_byte_exact"],
                             after=r["byte_exact_after"], recovered=r["survived"],
                             drift=r["graft_weight_drift"]) for r in p2_runs],
    )
    results["verdict"] = verdict
    print(json.dumps(verdict, indent=2, default=str))

    results["peak_rss_gb"] = PEAK_RSS
    results["elapsed_s"] = time.time() - t0
    try:
        os.unlink(pristine_f.name)
    except OSError:
        pass
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "_agent_graft_rope_rl_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nWrote {out}  (elapsed {time.time()-t0:.1f}s, PEAK RSS {PEAK_RSS:.2f} GB)")


if __name__ == "__main__":
    main()
