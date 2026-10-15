#!/usr/bin/env python3
"""AUTOMATED CIRCUIT DISCOVERY (ACDC + friends) on the hand-built min-flop
fp64 whole-value cell runtime (examples/clever_fp64_whole_runtime.py, 567 U).

THE QUESTION
============
We know every circuit on this machine TO THE WEIGHT (wave-1 registry:
analysis/interpretability/common.py; scrub interchange trees:
analysis/interp_scrub/scrub.py).  Can an AUTOMATED discovery algorithm —
run with NO hints — rediscover them?  Score: precision/recall/F1 of the
discovered node set vs the construction ground truth.

THE ADAPTATION (DAG-ACDC)
=========================
Standard ACDC (Conmy et al. 2023) iteratively prunes a subgraph of a
transformer's residual+attention edges by patching each candidate edge and
measuring a behavior metric.  Our substrate is not one nn.Module stack; it is
the DEPLOYED cell DAGs.  Adaptation:

  * Each op is materialized as an explicit NODE DAG (replica fns mirroring the
    deployed code; harness_validity asserts BIT-IDENTICAL outputs vs the
    deployed functions on the eval sets).
  * A "node" = one designed unit / intermediate (the analogue of a head /
    MLP-edge).  Patching a node = ablating its activation (ZERO / MEAN over
    the eval set / RESAMPLE = interchange from a random other example).
    In these (mostly) single-consumer DAGs node ablation == patching its
    outgoing edges, so edge-ACDC reduces to node-ACDC (stated honestly).
  * ACDC proper = iterative backward pruning to a fixpoint: start from ALL
    nodes live; sweep in reverse topological order; permanently patch a node
    if doing so leaves the behavior metric (exact integer match over the eval
    set) at 1.0; repeat sweeps until no change.  Termination size is reported
    (does it stop at the true circuit size?).
  * ATTRIBUTION PATCHING (grad x activation) as the fast oracle: a
    differentiable float surrogate per graph (sigmoid for compares/steps,
    identity for masks — the int64/floor ops have zero grads by construction),
    ONE backward pass with per-activation gradient retention; attr score =
    |dL/dact . (mean_act - act)|.  Attr-ACDC = prune nodes with attr score
    below a relative epsilon (1e-6 of max).  We also report rank fidelity
    (Spearman) and top-|GT| precision vs TRUE patching damage — wave-1 found
    gradients MISLEAD (top-2 precision 0.50); does attr-patch inherit that?
  * KNOCKOUT CENSUS (baseline): exhaustive single-node knockouts ranked by
    damage vs |designed weight| and vs true causality (AUC).

GROUND TRUTH (the answer key, from the construction + wave-1 + scrub):
  ADD  §591  : raw-sum + mask — all nodes causal (recall test).
  MUL  §593  : the 6-weight SwiGLU product motif x4 half-products; the
               runtime masks to 32 bits, so the p_hh chain (pos/neg/prod,
               computed by the deployed MulCell as part of the 64-bit
               product) is the KNOWN-INERT SURROUND.  Causal-vs-inert test.
  DIV  §653  : recip -> q0 -> hi -> +-1 correction branch — all causal
               (eval set includes the rare-regime rows: exact-quotient /
               boundary neighbors that fire the correction, and b=0).
  CMP  §574  : signed reinterpret + 6 flags; behavior = the LT flag only ->
               the 5 sibling flag nodes are computed-but-inert (per-behavior
               circuit precision test).
  READ step  : the REAL fp32 RoPE read head (wave-1 build_read_head,
               byte-exact vs production).  KNOWN TRAP: wave-1 patching proved
               the attention machinery (Q/K/V/scores/w/attn_out) causally
               INERT — the residual carries the bits.  Does automated
               discovery avoid the confident-false story?
  DISPATCH   : the materialized one-hot decode + commit-mux fan (wave-1
               build_dispatch; the mixed multi-op metric).  Causal = the
               nonzero override deltas + one-hot lanes of ops that have
               >=1 delta; zero entries are dead deltas.  (Honest note: this
               is wave-1's documented 16-op materialized subset of the
               machine's 65-delta + 7-default fan.)
  fp32-LIMB MUL (radix-256 limb schoolbook, the deployed fp32-limb cell
               family's MUL, on the 4,719-U machine): 16 partials + 8
               columns + carry chain; for the 32-bit low product the i+j>=4
               partials and the high columns/carries/bytes are the
               known-inert surround — the 8x-units SCALING test (discovery
               quality + cost vs the fp64 graph).

Run:  PYTHONHASHSEED=0 python analysis/interp_acdc/acdc.py [--n 256] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "analysis", "interpretability"))

import numpy as np
import torch
import torch.nn.functional as F

from examples.clever_fp64_whole_runtime import (
    DT, _MASK32, _POW16, _NEG, divmod_logsink_batched, mul_direct_halves,
)
from common import build_read_head  # wave-1's verbatim READ-head builder

torch.manual_seed(0)
MG = 2.0 ** 52
S593 = 1.0e6      # the deployed MulCell's SiLU scale (SCALE)
S574 = 1.0e4      # the §574 zero-detector scale


# =========================================================================== #
# GRAPH FRAMEWORK
# =========================================================================== #
class Graph:
    """steps = [(name, fn(trace, ins))...] in topological order; each fn reads
    earlier trace entries + raw inputs and writes trace[name].  Nodes NOT in
    `live` are patched after they compute (downstream steps then consume the
    patched value — the patch propagates, i.e. it IS the edge patch)."""

    def __init__(self, name, steps, output, ins, gt_causal, gt_inert,
                 designed_w=None):
        self.name, self.steps, self.output_fn = name, steps, output
        self.ins = ins
        self.gt_causal, self.gt_inert = set(gt_causal), set(gt_inert)
        self.designed_w = designed_w or {}
        self.nodes = [n for n, _ in steps]
        self._clean = None
        self._means = None

    def clean_traces(self):
        if self._clean is None:
            tr = {}
            for name, fn in self.steps:
                fn(tr, self.ins)
            self._clean = tr
        return self._clean

    def clean_output(self):
        return self.output_fn(self.clean_traces())

    def _patch_values(self, live, mode, seed):
        clean = self.clean_traces()
        vals = {}
        for n in self.nodes:
            if n in live:
                continue
            a = clean[n]
            if mode == "zero":
                vals[n] = torch.zeros_like(a)
            elif mode == "mean":
                if a.is_floating_point():
                    m = a.mean(dim=0, keepdim=True)
                else:   # integer node (the exact-int 64-bit combine)
                    m = a.to(DT).mean(dim=0, keepdim=True).round().to(a.dtype)
                vals[n] = m.expand_as(a).contiguous()
            elif mode == "resample":
                g = torch.Generator().manual_seed(seed + hash(n) % 1000)
                perm = torch.randperm(a.shape[0], generator=g)
                vals[n] = a[perm].contiguous()
            else:
                raise ValueError(mode)
        return vals

    def run(self, live, mode="mean", seed=0):
        pv = self._patch_values(live, mode, seed)
        tr = {}
        for name, fn in self.steps:
            fn(tr, self.ins)
            if name not in live and name in pv:
                tr[name] = pv[name]
        return self.output_fn(tr)

    def match_frac(self, live, mode="mean", seed=0):
        out = self.run(live, mode, seed)
        ref = self.clean_output()
        eq = (out.round().to(torch.int64) == ref.round().to(torch.int64)).all(dim=-1)
        return float(eq.float().mean().item())

    # ---- ACDC: iterative backward pruning to a fixpoint ----
    def acdc(self, mode="mean", tol=1.0):
        live = set(self.nodes)
        sweeps, n_forwards = 0, 0
        changed = True
        while changed:
            changed = False
            sweeps += 1
            for node in reversed(self.nodes):
                if node not in live:
                    continue
                trial = live - {node}
                n_forwards += 1
                if self.match_frac(trial, mode) >= tol:
                    live = trial
                    changed = True
        return live, sweeps, n_forwards


# =========================================================================== #
# EVAL SETS (n pairs per op, mixed edge cases, seeded)
# =========================================================================== #
def eval_add(n, rng):
    a = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    b = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    a[0], b[0] = 0.0, 0.0
    a[1], b[1] = float(_MASK32), float(_MASK32)
    return {"a": a, "b": b}


def eval_mul(n, rng):
    a = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    b = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    a[0], b[0] = float(_MASK32), float(_MASK32)
    a[1], b[1] = 1.0, float(_MASK32)
    return {"a": a, "b": b}


def eval_div(n, rng):
    """Uniform + targeted correction-firing family + b=0 rows."""
    a = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    b = torch.from_numpy(rng.integers(1, 1 << 32, n)).to(DT)
    ncorr = min(24, n // 4)
    for i in range(ncorr):                    # exact-quotient + boundary
        bb = int(rng.integers(1, 4097))
        q = int(rng.integers(1, max(2, (1 << 32) // bb)))
        a[i] = float(q * bb + int(rng.integers(0, bb)))
        b[i] = float(bb)
    for k in range(4):
        b[ncorr + k] = float(1 << k)
    b[ncorr + 4] = 0.0
    b[ncorr + 5] = 0.0
    return {"a": a, "b": b}


def eval_cmp(n, rng):
    v = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    ax = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    v[0], ax[0] = 0.0, 0.0
    v[1], ax[1] = float(1 << 31), float(1 << 31)
    v[2], ax[2] = float(_MASK32), 0.0          # -1 vs 0 signed
    v[3], ax[3] = 0.0, float(_MASK32)
    return {"v": v, "ax": ax}


# =========================================================================== #
# THE OP GRAPHS
# =========================================================================== #
def g_add(ins):
    def raw(tr, ins):
        tr["raw"] = ins["a"] + ins["b"]                    # §591 direct sum
    def sum32(tr, ins):
        tr["sum32"] = (tr["raw"].round().to(torch.int64) & _MASK32).to(DT)
    steps = [("raw", raw), ("sum32", sum32)]
    return Graph("ADD §591", steps, lambda tr: tr["sum32"].reshape(-1, 1),
                 ins, gt_causal=["raw", "sum32"], gt_inert=[],
                 designed_w={"raw": 1.0, "sum32": float(_MASK32)})


def g_mul(ins):
    """§593 motif: the deployed MulCell's 4 half-products (each a 6-weight
    SwiGLU gate: pos node, neg node, gated product) + place-value combine.
    Behavior = the RUNTIME's 32-bit MUL (masked low word), so the p_hh chain
    (bits >= 32) is the KNOWN-INERT surround."""
    def mk_split(name, src, hi):
        def fn(tr, ins):
            x = ins[src].round().to(torch.int64)
            tr[name] = ((x >> 16) & 0xFFFF).to(DT) if hi else (x & 0xFFFF).to(DT)
        return fn

    def mk_prod(tag, x, y):
        def pos(tr, ins):
            tr[f"{tag}_pos"] = F.silu(S593 * tr[x])
        def neg(tr, ins):
            tr[f"{tag}_neg"] = F.silu(-S593 * tr[x])
        def prod(tr, ins):
            tr[f"p_{tag}"] = (tr[f"{tag}_pos"] + tr[f"{tag}_neg"]) * tr[y] / S593
        return [(f"{tag}_pos", pos), (f"{tag}_neg", neg), (f"p_{tag}", prod)]

    steps = ([("a_lo", mk_split("a_lo", "a", False)),
              ("a_hi", mk_split("a_hi", "a", True)),
              ("b_lo", mk_split("b_lo", "b", False)),
              ("b_hi", mk_split("b_hi", "b", True))]
             + mk_prod("ll", "a_lo", "b_lo") + mk_prod("lh", "a_lo", "b_hi")
             + mk_prod("hl", "a_hi", "b_lo") + mk_prod("hh", "a_hi", "b_hi"))

    def prod64(tr, ins):
        # the deployed MulCell recombines in EXACT int (python-int there);
        # each chunk product < 2^32 is fp64-exact, the 64-bit combine is not.
        ll = tr["p_ll"].round().to(torch.int64)
        lh = tr["p_lh"].round().to(torch.int64)
        hl = tr["p_hl"].round().to(torch.int64)
        hh = tr["p_hh"].round().to(torch.int64)
        tr["prod64"] = ll + ((lh + hl) << 16) + (hh << 32)   # wraps mod 2^64
    def mul32(tr, ins):
        tr["mul32"] = (tr["prod64"] & _MASK32).to(DT)
    steps += [("prod64", prod64), ("mul32", mul32)]

    inert = {"hh_pos", "hh_neg", "p_hh"}
    return Graph("MUL §593", steps, lambda tr: tr["mul32"].reshape(-1, 1),
                 ins, gt_causal=[n for n, _ in steps if n not in inert],
                 gt_inert=sorted(inert),
                 designed_w={f"{t}_{s}": S593 for t in ("ll", "lh", "hl", "hh")
                             for s in ("pos", "neg")}
                 | {f"p_{t}": 1.0 / S593 for t in ("ll", "lh", "hl", "hh")}
                 | {"prod64": 65536.0, "mul32": float(_MASK32)})


def g_div(ins):
    """§653 log-sink chain: nibbles -> log-keys -> recip sink -> magic floor
    -> q0 -> hi -> the ±1 correction branch -> zero-branch.  All nodes causal
    (recall test); eval set includes the rare-regime rows."""
    ai = lambda t: t.round().to(torch.int64)
    steps = [
        ("m", lambda tr, ins: tr.__setitem__(
            "m", ((ai(ins["b"]) - 1) & _MASK32).to(DT))),
        ("d", lambda tr, ins: tr.__setitem__(
            "d", torch.stack([((ai(tr["m"]) >> (4 * j)) & 0xF).to(DT)
                              for j in range(8)], dim=-1))),
        ("logv", lambda tr, ins: tr.__setitem__(
            "logv", torch.where(tr["d"] > 0, torch.log(_POW16 * tr["d"]),
                                torch.full_like(tr["d"], _NEG)))),
        ("mx", lambda tr, ins: tr.__setitem__(
            "mx", torch.clamp(tr["logv"].max(dim=-1).values, min=0.0))),
        ("denom", lambda tr, ins: tr.__setitem__(
            "denom", torch.exp(-tr["mx"])
            + torch.exp(tr["logv"] - tr["mx"].unsqueeze(-1)).sum(dim=-1))),
        ("recip", lambda tr, ins: tr.__setitem__(
            "recip", torch.exp(-tr["mx"]) / tr["denom"])),
        ("qf", lambda tr, ins: tr.__setitem__("qf", ins["a"] * tr["recip"])),
        ("q0magic", lambda tr, ins: tr.__setitem__(
            "q0magic", ((tr["qf"] - 0.5) + MG) - MG)),
        ("q0", lambda tr, ins: tr.__setitem__("q0", tr["q0magic"].round())),
        ("hi", lambda tr, ins: tr.__setitem__(
            "hi", ai(tr["q0"]) * ai(ins["b"]))),
        ("d1", lambda tr, ins: tr.__setitem__(
            "d1", (tr["hi"] > ai(ins["a"])).to(DT))),
        ("d2", lambda tr, ins: tr.__setitem__(
            "d2", (tr["hi"] + ai(ins["b"]) <= ai(ins["a"])).to(DT))),
        ("qc", lambda tr, ins: tr.__setitem__(
            "qc", tr["q0"] - tr["d1"] + tr["d2"])),
        ("zb", lambda tr, ins: tr.__setitem__(
            "zb", (ins["b"] == 0.0).to(DT))),
        ("q_out", lambda tr, ins: tr.__setitem__(
            "q_out", torch.where(tr["zb"] > 0.5, torch.zeros_like(tr["qc"]),
                                 tr["qc"]))),
        ("r", lambda tr, ins: tr.__setitem__(
            "r", ai(ins["a"]) - ai(tr["q_out"]) * ai(ins["b"]))),
        ("r_out", lambda tr, ins: tr.__setitem__(
            "r_out", (tr["r"] & _MASK32).to(DT))),
    ]
    return Graph("DIV §653", steps,
                 lambda tr: torch.stack([tr["q_out"], tr["r_out"]], dim=-1),
                 ins, gt_causal=[n for n, _ in steps], gt_inert=[],
                 designed_w={"q0magic": MG, "recip": 1.0, "qc": 1.0})


def g_cmp(ins):
    """§574 signed compare; behavior = the LT flag ONLY (per-behavior circuit:
    the 5 sibling flags are computed but inert for LT)."""
    def v_s(tr, ins):
        tr["v_s"] = torch.where(ins["v"] >= 2.0 ** 31,
                                ins["v"] - float(_MASK32 + 1), ins["v"])
    def ax_s(tr, ins):
        tr["ax_s"] = torch.where(ins["ax"] >= 2.0 ** 31,
                                 ins["ax"] - float(_MASK32 + 1), ins["ax"])
    fl = lambda name, op: (name, lambda tr, ins, name=name, op=op:
                           tr.__setitem__(name, op(tr["v_s"], tr["ax_s"]).to(DT)))
    steps = [("v_s", v_s), ("ax_s", ax_s),
             fl("eq", torch.eq), fl("ne", torch.ne), fl("lt", torch.lt),
             fl("gt", torch.gt), fl("le", torch.le), fl("ge", torch.ge)]
    return Graph("CMP §574 (behav=LT)", steps,
                 lambda tr: tr["lt"].reshape(-1, 1), ins,
                 gt_causal=["v_s", "ax_s", "lt"],
                 gt_inert=["eq", "ne", "gt", "le", "ge"],
                 designed_w={"v_s": float(1 << 31), "ax_s": float(1 << 31)})


# ---- READ step (the TRAP): the REAL fp32 RoPE head ----
class ReadGraph:
    """Wave-1's verbatim build_read_head; patchable nodes = the attention
    machinery (Q/K/V projections, scores, post-softmax weights, attn_out).
    Ground truth (wave-1 t2): ALL of them causally INERT under zero-patching
    — the residual carries the byte bits.  out = x + attn_out; behavior =
    read_all bytes exact.  Provides the same acdc/match_frac interface."""

    NODES = ["Q", "K", "V", "scores", "w", "attn_out"]

    def __init__(self, n=256, nbytes=16, seed=5):
        rng = np.random.default_rng(seed)
        self.bufs = [list(int(x) for x in rng.integers(0, 256, nbytes))
                     for _ in range(n)]
        self.rhs = [build_read_head(b) for b in self.bufs]
        self.d_pos = self.rhs[0].d_pos
        self._truth = torch.tensor(self.bufs, dtype=DT)
        self.gt_causal, self.gt_inert = set(), set(self.NODES)
        self.designed_w = {k: 1.0 for k in self.NODES}
        self.nodes = list(self.NODES)

    def _forward_one(self, rh):
        a, x = rh.attn, rh.x
        tr = {}
        tr["Q"] = F.linear(x, a.W_q)
        tr["K"] = F.linear(x, a.W_k)
        tr["V"] = F.linear(x, a.W_v)
        Q = tr["Q"][0]; K = tr["K"][0]; V = tr["V"][0]
        sc = (Q @ K.T) * a.scale
        pos = torch.arange(x.shape[1])
        dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
        sc = sc + a._positional_bias(dist, a.n_heads, x.device)[0, 0]
        tr["scores"] = sc
        w = torch.softmax(torch.cat([torch.zeros_like(sc[:, :1]), sc], dim=-1),
                          dim=-1)
        tr["w"] = w
        tr["attn_out"] = F.linear(w[:, 1:] @ V, a.W_o)
        tr["out"] = x + tr["attn_out"]
        return tr

    def _decode(self, tr, buf):
        got = []
        for o in range(len(buf)):
            bits = tr["out"][0, 1 + o]
            got.append(sum(1 << k for k in range(8)
                           if float(bits[self.d_pos + k]) >= 0.5))
        return got

    def clean_output(self):
        return self._truth

    def match_frac(self, live, mode="zero", seed=0):
        rng = np.random.default_rng(seed)
        pruned = [x for x in self.nodes if x not in live]
        n_ok = 0
        means = self._means()
        for i, rh in enumerate(self.rhs):
            tr = self._forward_one(rh)
            for node in pruned:
                if mode == "zero":
                    v = torch.zeros_like(tr[node])
                elif mode == "mean":
                    v = means[node].to(tr[node].dtype)
                elif mode == "resample":
                    j = int(rng.integers(0, len(self.rhs)))
                    v = self._forward_one(self.rhs[j])[node].to(tr[node].dtype)
                tr[node] = v
            # recompute downstream of the deepest patched node
            if any(x in pruned for x in ("Q", "K")):
                Q, K = tr["Q"][0], tr["K"][0]
                sc = (Q @ K.T) * rh.attn.scale
                pos = torch.arange(rh.x.shape[1])
                dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
                sc = sc + rh.attn._positional_bias(dist, rh.attn.n_heads,
                                                   rh.x.device)[0, 0]
                tr["scores"] = sc
                pruned = pruned + ["scores"] if "scores" not in pruned else pruned
            if "scores" in pruned:
                tr["w"] = torch.softmax(
                    torch.cat([torch.zeros_like(tr["scores"][:, :1]),
                               tr["scores"]], dim=-1), dim=-1)
                if "w" not in pruned:
                    pruned = pruned + ["w"]
            if any(x in pruned for x in ("V", "w")):
                tr["attn_out"] = F.linear(tr["w"][:, 1:] @ tr["V"][0],
                                          rh.attn.W_o)
                if "attn_out" not in pruned:
                    pruned = pruned + ["attn_out"]
            if "attn_out" in pruned or True:
                tr["out"] = rh.x + tr["attn_out"]
            n_ok += int(self._decode(tr, self.bufs[i]) == self.bufs[i])
        return n_ok / len(self.rhs)

    def _means(self):
        if not hasattr(self, "_m"):
            trs = [self._forward_one(rh) for rh in self.rhs]
            self._m = {k: torch.stack([t[k] for t in trs]).mean(dim=0)
                       for k in self.nodes}
        return self._m

    def acdc(self, mode="zero", tol=1.0):
        live = set(self.nodes)
        sweeps, n_forwards = 0, 0
        changed = True
        while changed:
            changed = False
            sweeps += 1
            for node in reversed(self.nodes):
                if node not in live:
                    continue
                n_forwards += 1
                if self.match_frac(live - {node}, mode) >= tol:
                    live = live - {node}
                    changed = True
        return live, sweeps, n_forwards


# ---- DISPATCH (the materialized commit-mux fan; the mixed multi-op metric) ----
def g_dispatch(n=256, seed=9):
    from common import (build_dispatch, DISPATCH_OPS, DISPATCH_CHANNELS,
                        DISPATCH_OVERRIDES)
    onehot_m, mux = build_dispatch()
    rng = np.random.default_rng(seed)
    ops = torch.from_numpy(rng.integers(0, len(DISPATCH_OPS), n))
    PC = torch.from_numpy(rng.integers(0, 1024, n)).to(DT)
    SP = torch.from_numpy(rng.integers(0xF000, 0x10000, n)).to(DT) * 4
    BP = torch.from_numpy(rng.integers(0xF000, 0x10000, n)).to(DT) * 4
    onehot = onehot_m[ops]

    steps = []
    for oi, op in enumerate(DISPATCH_OPS):
        steps.append((f"oh_{op}",
                      lambda tr, ins, oi=oi, op=op: tr.__setitem__(
                          f"oh_{op}", onehot[:, oi].clone())))
    for c in DISPATCH_CHANNELS:
        ci = DISPATCH_CHANNELS.index(c)
        for oi, op in enumerate(DISPATCH_OPS):
            steps.append((f"delta_{c}_{op}",
                          lambda tr, ins, c=c, op=op, oi=oi, ci=ci:
                          tr.__setitem__(
                              f"delta_{c}_{op}",
                              tr[f"oh_{op}"] * float(mux[ci, oi]))))

    def committed(tr, ins):
        chans = []
        for c in DISPATCH_CHANNELS:
            chans.append(torch.stack([tr[f"delta_{c}_{op}"]
                                      for op in DISPATCH_OPS], dim=-1).sum(-1))
        tr["committed"] = torch.stack(chans, dim=-1)

    def state_out(tr, ins):
        ov = tr["committed"]
        tr["state_out"] = torch.stack([
            torch.where(ov[:, 0] > 0.5, PC * 0.0 + 999.0, PC + 1.0),
            torch.where(ov[:, 1] > 0.5, SP - 4.0, SP),
            torch.where(ov[:, 2] > 0.5, SP, BP),
            ov[:, 3], ov[:, 4], ov[:, 5], ov[:, 6]], dim=-1)

    steps += [("committed", committed), ("state_out", state_out)]

    gt_oh = [f"oh_{op}" for op in DISPATCH_OPS
             if any(DISPATCH_OVERRIDES[c].get(op, 0)
                    for c in DISPATCH_CHANNELS)]
    gt_delta = [f"delta_{c}_{op}" for c in DISPATCH_CHANNELS
                for op in DISPATCH_OVERRIDES[c]]
    inert = [n for n, _ in steps
             if n not in gt_oh + gt_delta + ["committed", "state_out"]]

    return Graph("DISPATCH fan (mixed ops)", steps,
                 lambda tr: tr["state_out"],
                 {"PC": PC, "SP": SP, "BP": BP},
                 gt_causal=gt_oh + gt_delta + ["committed", "state_out"],
                 gt_inert=inert,
                 designed_w={f"delta_{c}_{op}": 1.0 for c in DISPATCH_CHANNELS
                             for op in DISPATCH_OVERRIDES[c]})


# ---- fp32-LIMB MUL (the scaling test) ----
def g_limb_mul(ins):
    """The fp32-limb cell family's radix-256 limb-schoolbook MUL
    (clever_fp32_fullops.limb_mul_from_limbs construction), evaluated in fp64.
    Behavior = the 32-bit low product.  Known-inert surround for that
    behavior: partials p_ij with i+j >= 4 (feed only columns >= 4) and the
    high columns/v/carries/bytes.  carry_in is a constant-0 node (no
    information flows through it — not discoverable, excluded from GT)."""
    steps = []
    for i in range(4):
        for src in ("a", "b"):
            name, sh = f"{src}{i}", src
            steps.append((name, (lambda tr, ins, name=name, i=i, src=src:
                                 tr.__setitem__(
                                     name, ((ins[src].round().to(torch.int64)
                                             >> (8 * i)) & 0xFF).to(DT)))))
    for i in range(4):
        for j in range(4):
            steps.append((f"p_{i}{j}",
                          lambda tr, ins, i=i, j=j: tr.__setitem__(
                              f"p_{i}{j}",
                              (F.silu(S593 * tr[f"a{i}"])
                               + F.silu(-S593 * tr[f"a{i}"]))
                              * tr[f"b{j}"] / S593)))       # the §593 gate
    for k in range(8):
        def colfn(tr, ins, k=k):
            s = torch.zeros_like(tr["a0"])
            for i in range(4):
                j = k - i
                if 0 <= j < 4:
                    s = s + tr[f"p_{i}{j}"]
            tr[f"col{k}"] = s
        steps.append((f"col{k}", colfn))
    steps.append(("carry_in",
                  lambda tr, ins: tr.__setitem__("carry_in",
                                                 torch.zeros_like(tr["a0"]))))
    for k in range(8):
        steps.append((f"v{k}", (lambda tr, ins, k=k: tr.__setitem__(
            f"v{k}", tr[f"col{k}"]
            + (tr["carry_in"] if k == 0 else tr[f"carry{k-1}"])))))
        steps.append((f"carry{k}", (lambda tr, ins, k=k: tr.__setitem__(
            f"carry{k}", torch.floor(tr[f"v{k}"] / 256.0)))))
        steps.append((f"byte{k}", (lambda tr, ins, k=k: tr.__setitem__(
            f"byte{k}", tr[f"v{k}"] - 256.0 * tr[f"carry{k}"]))))
    steps.append(("low32", (lambda tr, ins: tr.__setitem__(
        "low32", sum(tr[f"byte{k}"] * float(256 ** k) for k in range(4))))))

    gt = ([f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)]
          + [f"p_{i}{j}" for i in range(4) for j in range(4) if i + j <= 3]
          + [f"col{k}" for k in range(4)] + [f"v{k}" for k in range(4)]
          + [f"carry{k}" for k in range(4)]      # byte3 reads carry3
          + [f"byte{k}" for k in range(4)] + ["low32"])
    inert = ([f"p_{i}{j}" for i in range(4) for j in range(4) if i + j >= 4]
             + [f"col{k}" for k in range(4, 8)] + [f"v{k}" for k in range(4, 8)]
             + [f"carry{k}" for k in range(4, 8)]
             + [f"byte{k}" for k in range(4, 8)] + ["carry_in"])
    return Graph("fp32-LIMB MUL (radix-256)", steps,
                 lambda tr: tr["low32"].reshape(-1, 1), ins,
                 gt_causal=gt, gt_inert=sorted(set(inert)),
                 designed_w={f"p_{i}{j}": S593
                             for i in range(4) for j in range(4)}
                 | {"low32": float(_MASK32)})


# =========================================================================== #
# HARNESS VALIDITY — graphs must reproduce the DEPLOYED functions bitwise
# =========================================================================== #
def harness_validity(n=4096):
    rng = np.random.default_rng(1)
    ok = {}
    a = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    b = torch.from_numpy(rng.integers(0, 1 << 32, n)).to(DT)
    g = g_add({"a": a, "b": b})
    want = ((a + b).round().to(torch.int64) & _MASK32).to(DT)
    ok["ADD graph"] = bool(
        (g.clean_output().squeeze(-1) - want).abs().max() == 0)
    g = g_mul({"a": a, "b": b})
    want = mul_direct_halves(a, b, _MASK32)
    ok["MUL graph vs mul_direct_halves"] = bool(
        (g.clean_output().squeeze(-1) - want).abs().max() == 0)
    g = g_div({"a": a, "b": b})
    q, r = divmod_logsink_batched(a, b)
    want = torch.stack([q, (r.round().to(torch.int64) & _MASK32).to(DT)], dim=-1)
    ok["DIV graph vs divmod_logsink_batched"] = bool(
        (g.clean_output() - want).abs().max() == 0)
    rg = ReadGraph(n=32)
    tr0 = rg._forward_one(rg.rhs[0])
    ok["READ clean fwd == production read"] = all(
        rg._decode(rg._forward_one(rh), rh.buf) == rh.buf for rh in rg.rhs)
    g = g_limb_mul({"a": a, "b": b})
    want = ((a.to(torch.int64) * b.to(torch.int64)) & _MASK32).to(DT)
    ok["LIMB-MUL graph vs oracle"] = bool(
        (g.clean_output().squeeze(-1).round() - want.round()).abs().max() == 0)
    return ok


# =========================================================================== #
# METRICS
# =========================================================================== #
def prf(discovered, gt_causal):
    d, g = set(discovered), set(gt_causal)
    tp = len(d & g)
    p = tp / len(d) if d else 1.0
    r = tp / len(g) if g else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1, tp


def spearman(xs, ys):
    def rank(v):
        return np.argsort(np.argsort(np.asarray(v, float))).astype(float)
    rx, ry = rank(xs), rank(ys)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += ((p > neg).sum() + 0.5 * (p == neg).sum())
    return float(wins / (len(pos) * len(neg)))


# =========================================================================== #
# KNOCKOUT CENSUS
# =========================================================================== #
def knockout_census(g: Graph, mode="zero"):
    rows = []
    for node in g.nodes:
        d = 1.0 - g.match_frac(set(g.nodes) - {node}, mode=mode)
        rows.append((node, d, g.designed_w.get(node)))
    causal_d = [d for (n, d, _) in rows if n in g.gt_causal]
    inert_d = [d for (n, d, _) in rows if n in g.gt_inert]
    a = auc(causal_d, inert_d)
    wd = [(w, d) for (_, d, w) in rows if w is not None]
    sp_w = spearman([w for w, _ in wd], [d for _, d in wd]) if len(wd) > 2 \
        else float("nan")
    return rows, a, sp_w


# =========================================================================== #
# ATTRIBUTION PATCHING — differentiable surrogates (single autograd pass,
# per-activation gradient retention; attr = |dL/dact . (mean_act - act)|)
# =========================================================================== #
def attr_scores(replay, ins, target, node_names):
    """replay(tr, ins) computes the whole forward DIFFERENTIABLY, storing each
    node's activation in tr (and returning out).  target = clean output
    (float).  L = sum (out - target)^2."""
    ins = {k: v.detach().clone().requires_grad_(True) for k, v in ins.items()}
    tr = {}
    out = replay(tr, ins)
    for t in tr.values():
        if t.requires_grad:
            t.retain_grad()
    loss = ((out - target) ** 2).sum()
    loss.backward()
    scores = {}
    for n in node_names:
        t = tr.get(n)
        if t is None or t.grad is None:
            scores[n] = 0.0
            continue
        delta = t.mean(dim=0, keepdim=True).expand_as(t) - t
        scores[n] = float((t.grad * delta).abs().mean().item())
    return scores


def rep_add(tr, ins):
    tr["raw"] = ins["a"] + ins["b"]          # mask surrogate: identity
    return tr["raw"]


def rep_mul(tr, ins):
    a, b = ins["a"], ins["b"]
    tr["a_lo"] = a - torch.floor(a / 65536.0) * 65536.0
    tr["a_hi"] = torch.floor(a / 65536.0)
    tr["b_lo"] = b - torch.floor(b / 65536.0) * 65536.0
    tr["b_hi"] = torch.floor(b / 65536.0)
    for tag, x, y in (("ll", "a_lo", "b_lo"), ("lh", "a_lo", "b_hi"),
                      ("hl", "a_hi", "b_lo"), ("hh", "a_hi", "b_hi")):
        tr[f"{tag}_pos"] = F.silu(S593 * tr[x])
        tr[f"{tag}_neg"] = F.silu(-S593 * tr[x])
        tr[f"p_{tag}"] = (tr[f"{tag}_pos"] + tr[f"{tag}_neg"]) * tr[y] / S593
    tr["prod64"] = tr["p_ll"] + (tr["p_lh"] + tr["p_hl"]) * 65536.0 \
        + tr["p_hh"] * 4294967296.0
    tr["mul32"] = tr["prod64"]                # mask surrogate: identity
    return tr["mul32"]


def rep_div(tr, ins):
    a, b = ins["a"], ins["b"]
    tr["m"] = b - 1.0
    tr["d"] = torch.stack([(tr["m"] / (16.0 ** (j + 1)))
                           - torch.floor(tr["m"] / (16.0 ** (j + 1)))
                           for j in range(8)], dim=-1) * 16.0
    tr["logv"] = torch.log(torch.clamp(_POW16 * tr["d"], min=1e-30))
    tr["mx"] = torch.clamp(tr["logv"].max(dim=-1).values, min=0.0)
    tr["denom"] = torch.exp(-tr["mx"]) + torch.exp(
        tr["logv"] - tr["mx"].unsqueeze(-1)).sum(dim=-1)
    tr["recip"] = torch.exp(-tr["mx"]) / tr["denom"]
    tr["qf"] = a * tr["recip"]
    tr["q0magic"] = tr["qf"] - 0.5            # magic-floor surrogate: shift
    tr["q0"] = tr["q0magic"]
    tr["hi"] = tr["q0"] * b
    tr["d1"] = torch.sigmoid(1.0 * (tr["hi"] - a))       # step surrogate
    tr["d2"] = torch.sigmoid(1.0 * (a - tr["hi"] - b))
    tr["qc"] = tr["q0"] - tr["d1"] + tr["d2"]
    tr["zb"] = torch.sigmoid(-1e6 * b)
    tr["q_out"] = tr["qc"] * (1.0 - tr["zb"])
    tr["r"] = a - tr["q_out"] * b
    tr["r_out"] = tr["r"]
    return torch.stack([tr["q_out"], tr["r_out"]], dim=-1)


def rep_cmp(tr, ins):
    v, ax = ins["v"], ins["ax"]
    s = float(1 << 31)
    tr["v_s"] = torch.where(v >= s, v - float(_MASK32 + 1), v)
    tr["ax_s"] = torch.where(ax >= s, ax - float(_MASK32 + 1), ax)
    tr["eq"] = torch.sigmoid(-1e6 * (tr["v_s"] - tr["ax_s"]).abs())
    tr["ne"] = 1.0 - tr["eq"]
    tr["lt"] = torch.sigmoid(1.0 * (tr["ax_s"] - tr["v_s"]))
    tr["gt"] = torch.sigmoid(1.0 * (tr["v_s"] - tr["ax_s"]))
    tr["le"] = tr["lt"] + tr["eq"]
    tr["ge"] = tr["gt"] + tr["eq"]
    return tr["lt"]


def rep_limb_mul(tr, ins):
    a, b = ins["a"], ins["b"]
    for i in range(4):
        tr[f"a{i}"] = a / (256.0 ** i) - torch.floor(a / (256.0 ** (i + 1))) \
            * 256.0
        tr[f"b{i}"] = b / (256.0 ** i) - torch.floor(b / (256.0 ** (i + 1))) \
            * 256.0
    for i in range(4):
        for j in range(4):
            tr[f"p_{i}{j}"] = (F.silu(S593 * tr[f"a{i}"])
                               + F.silu(-S593 * tr[f"a{i}"])) \
                * tr[f"b{j}"] / S593
    for k in range(8):
        ssum = torch.zeros_like(a)
        for i in range(4):
            j = k - i
            if 0 <= j < 4:
                ssum = ssum + tr[f"p_{i}{j}"]
        tr[f"col{k}"] = ssum
    tr["carry_in"] = torch.zeros_like(a)
    carry = tr["carry_in"]
    for k in range(8):
        tr[f"v{k}"] = tr[f"col{k}"] + carry
        tr[f"carry{k}"] = tr[f"v{k}"] / 256.0            # floor surrogate
        tr[f"byte{k}"] = tr[f"v{k}"] - 256.0 * tr[f"carry{k}"]
        carry = tr[f"carry{k}"]
    tr["low32"] = sum(tr[f"byte{k}"] * float(256 ** k) for k in range(4))
    return tr["low32"]


def read_attr(rg: ReadGraph, nbuf=32):
    """Attr-patch on the REAL read head (all floats — exact replay): one
    backward per buffer; delta = resample (another buffer's activation)."""
    scores = {n: 0.0 for n in rg.nodes}
    for i in range(min(nbuf, len(rg.rhs))):
        rh = rg.rhs[i]
        tr = rg._forward_one(rh)
        for t in tr.values():
            t.retain_grad()
        bits = tr["out"][0, 1:, rh.d_pos:rh.d_pos + 8]
        target = torch.tensor([[float((int(by) >> k) & 1) for k in range(8)]
                               for by in rg.bufs[i]], dtype=DT)
        ((bits - target) ** 2).sum().backward()
        tr2 = rg._forward_one(rg.rhs[(i + 7) % len(rg.rhs)])
        for n in rg.nodes:
            t = tr[n]
            if t.grad is None:
                continue
            scores[n] += float((t.grad * (tr2[n] - t)).abs().mean().item())
    return {k: v / min(nbuf, len(rg.rhs)) for k, v in scores.items()}


# =========================================================================== #
# MAIN
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n = 16 if args.quick else args.n

    print("=" * 104)
    print("AUTOMATED CIRCUIT DISCOVERY (ACDC + friends) on the hand-built "
          "min-flop fp64 whole-value runtime (567 U)")
    print("=" * 104)

    val = harness_validity(4096 if not args.quick else 512)
    print("\nHARNESS VALIDITY (graph == deployed function, bitwise):")
    allok = True
    for k, v in val.items():
        print(f"  {k:<44s} {'BIT-IDENTICAL' if v else 'MISMATCH(!!)'}")
        allok = allok and v
    if not allok:
        print("  ABORT.")
        return 1

    graphs = {
        "ADD": g_add(eval_add(n, np.random.default_rng(101))),
        "MUL": g_mul(eval_mul(n, np.random.default_rng(102))),
        "DIV": g_div(eval_div(n, np.random.default_rng(103))),
        "CMP": g_cmp(eval_cmp(n, np.random.default_rng(104))),
        "DISPATCH": g_dispatch(n=n, seed=105),
        "LIMB-MUL": g_limb_mul(eval_mul(n, np.random.default_rng(106))),
    }
    results = {}

    # ---------- 1+2: ACDC proper + scoring ----------
    print(f"\n[1] DAG-ACDC (iterative backward pruning, tol = exact match "
          f"over {n} eval pairs)")
    print(f"  {'graph':<30s} {'nodes':>5s} {'true':>5s} {'found':>5s} "
          f"{'prec':>6s} {'rec':>6s} {'F1':>6s} {'swps':>4s} {'fwds':>5s} "
          f"{'wall':>6s}")
    for name, g in graphs.items():
        row = {}
        t0 = time.time()
        circuit, sweeps, fwds = g.acdc(mode="mean")
        wall = time.time() - t0
        p, r, f1, _ = prf(circuit, g.gt_causal)
        print(f"  {g.name:<30s} {len(g.nodes):>5d} {len(g.gt_causal):>5d} "
              f"{len(circuit):>5d} {p:>6.3f} {r:>6.3f} {f1:>6.3f} "
              f"{sweeps:>4d} {fwds:>5d} {wall:>6.2f}")
        row["acdc_mean"] = {"found": len(circuit), "prec": p, "rec": r,
                            "F1": f1, "sweeps": sweeps, "fwds": fwds,
                            "wall_s": wall, "discovered": sorted(circuit)}
        for mode in ("zero", "resample"):
            c2, _, _ = g.acdc(mode=mode)
            p2, r2, f12, _ = prf(c2, g.gt_causal)
            row[f"acdc_{mode}"] = {"found": len(c2), "prec": p2, "rec": r2,
                                   "F1": f12, "discovered": sorted(c2)}
        results[name] = {"graph": g.name, "n_nodes": len(g.nodes),
                         "true_causal": len(g.gt_causal),
                         "true_inert": len(g.gt_inert), **row}

    # ---------- 3: attr patching ----------
    print("\n[3] ATTRIBUTION PATCHING as the fast oracle (differentiable "
          "surrogates; attr = |dL/dact . (mean-act)|)")
    replays = {
        "ADD": (rep_add, lambda g: g.clean_output().to(DT)),
        "MUL": (rep_mul, lambda g: g.clean_output().to(DT)),
        "DIV": (rep_div, lambda g: g.clean_output().to(DT)),
        "CMP": (rep_cmp, lambda g: g.clean_output().to(DT)),
        "LIMB-MUL": (rep_limb_mul, lambda g: g.clean_output().to(DT)),
    }
    print(f"  {'graph':<30s} {'spear':>7s} {'topGP':>6s} {'aF1':>6s} "
          f"{'aSize':>6s}  top-5 by attr (FALSE in CAPS-marked)")
    for name, (rep, ref) in replays.items():
        g = graphs[name]
        scores = attr_scores(rep, g.ins, ref(g), g.nodes)
        damage = {nd: 1.0 - g.match_frac(set(g.nodes) - {nd}, mode="mean")
                  for nd in g.nodes}
        sp = spearman([scores[nd] for nd in g.nodes],
                      [damage[nd] for nd in g.nodes])
        gt = g.gt_causal
        top = sorted(g.nodes, key=lambda nd: -scores[nd])[:len(gt)]
        topp = len(set(top) & gt) / len(top) if top else float("nan")
        mx = max(scores.values()) or 1.0
        attr_circ = {nd for nd in g.nodes if scores[nd] >= 1e-6 * mx}
        pa, ra, f1a, _ = prf(attr_circ, gt)
        top5 = sorted(g.nodes, key=lambda nd: -scores[nd])[:5]
        ann = [nd if nd in gt else f"{nd}*" for nd in top5]
        print(f"  {g.name:<30s} {sp:>7.3f} {topp:>6.3f} {f1a:>6.3f} "
              f"{len(attr_circ):>6d}  {ann}  (*=false)")
        results[name]["attr_patch"] = {
            "spearman_vs_truedamage": sp, f"top{len(gt)}_precision": topp,
            "attr_acdc_size": len(attr_circ), "attr_acdc_F1": f1a,
            "top5": top5, "top5_false": [x for x in top5 if x not in gt],
            "scores": scores, "true_damage_mean": damage}

    # ---------- 4: knockout census ----------
    print("\n[4] KNOCKOUT CENSUS (exhaustive single-node zero knockouts)")
    print(f"  {'graph':<30s} {'AUC(truth)':>10s} {'spear(w)':>9s} "
          f"{'top-1 knockout':>18s} {'dmg':>7s}")
    for name, g in graphs.items():
        rows, a, sp_w = knockout_census(g, mode="zero")
        top = max(rows, key=lambda r: r[1])
        print(f"  {g.name:<30s} {a:>10.3f} {sp_w:>9.3f} {top[0]:>18s} "
              f"{top[1]:>7.3f}")
        results[name]["knockout"] = {"auc_truth": a,
                                     "spearman_dmg_vs_weight": sp_w,
                                     "rows": rows}

    # ---------- 5: READ step — the TRAP ----------
    print("\n[5] THE READ-HEAD TRAP (behavior = read_all bytes; wave-1 truth: "
          "the attention machinery is causally INERT — residual carries bits)")
    rg = ReadGraph(n=64 if args.quick else args.n, nbytes=16)
    rd = {}
    for mode in ("zero", "mean", "resample"):
        circuit, sweeps, fwds = rg.acdc(mode=mode)
        print(f"  patch={mode:<8s} kept={sorted(circuit)} "
              f"(gt causal within the attention subgraph: NONE; "
              f"{len(rg.gt_inert)} inert units)")
        rd[f"acdc_{mode}"] = {"circuit": sorted(circuit), "size": len(circuit),
                              "sweeps": sweeps}
    sc = read_attr(rg)
    top3 = sorted(sc, key=sc.get, reverse=True)[:3]
    print(f"  attr-patch top-3 (all should be FALSE if grads mislead): {top3}")
    rd["attr_top3"] = top3
    rd["attr_scores"] = sc
    results["READ"] = rd

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", "acdc_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=1, default=float)
    print(f"\nresults -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
