#!/usr/bin/env python3
r"""_agent_d3200_full_forward_gate — is the FULL d3200 Qwen forward correct on real
Doom operand values?  (follow-up to checklist D2)

Runs the build's genuine per-step driver, ``qwen_vanilla_vm.run_program_vanilla``
(real Qwen2Attention + RMSNorm + lm_head, token-by-token with a KV cache), on
  * mini-programs that reproduce sampled REAL Doom operand states, and
  * the 19-op synthetic battery of the September decode-exact gate,
and scores every executed step's AX / SP / BP / PC against a 32-bit oracle that mirrors
the driver's own reference (``nibble_pure_forward_complete.ref_interpret`` at
mask=0xFFFFFFFF), per opcode.

LEAN BUILD (never dense): the genuine dense d3200 model is ~45 GB.  ``lean_build`` calls
the unmodified ``qwen_vanilla_vm.build`` with two substitutions that do not change the
math: (1) the HF model is constructed with a 8-wide placeholder MLP and each layer's MLP
is replaced by ``CompactMLP`` holding exactly the gate/up/down weights ``_bake_ffn``
would have written, with all-zero hidden rows / input columns removed; (2) after the
build's own attention bakes run, each q/k/v/o ``nn.Linear`` is replaced by
``CompactLinear`` (all-zero rows/cols removed).  Module forward semantics are those of
``Qwen2MLP`` / ``nn.Linear``; only exact-zero terms are dropped.  ``--fidelity`` checks
the substitution against the genuine dense build on the BASE subset (which fits).

How a real Doom operand state is delivered: the driver has no state-injection entry (it
seeds PC=0, AX=0, SP=BP=SP_INIT, STACK0=0), so each sampled state is rebuilt by genuine
ops in front of the target op, e.g. for a binary op  IMM stack0 ; PSH ; IMM ax ; OP ;
HALT.  The REAL values are the op, its immediate, AX and STACK0.  SP/BP are the model's
own (0x10000-based), and branch/call targets are relocated into the mini-program.

    python -m c4_min._agent_d3200_full_forward_gate --fidelity
    python -m c4_min._agent_d3200_full_forward_gate --per-op 6 --shard 0/3
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import resource
import sys
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "doom_minparam"))
MASK = 0xFFFFFFFF


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


class ZParam(nn.Parameter):
    """A calloc-backed all-zero weight whose ``zero_()`` is a no-op (the build zeroes
    every attention projection before baking; touching the pages would commit ~3.9 GB)."""

    def zero_(self):
        return self


class CompactLinear(nn.Module):
    """``nn.Linear`` with all-zero rows / columns removed (same output)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        W = lin.weight.detach()
        self.out_features, self.in_features = W.shape
        nz = W != 0
        rows = nz.any(dim=1).nonzero().flatten()
        cols = nz.any(dim=0).nonzero().flatten()
        self.register_buffer("rows", rows)
        self.register_buffer("cols", cols)
        self.register_buffer("Wc", W[rows][:, cols].clone().contiguous())
        b = lin.bias.detach().clone() if lin.bias is not None else None
        self.register_buffer("bias", b if (b is not None and bool((b != 0).any())) else None)
        self.nnz = int(nz.sum())

    def forward(self, x):
        out = x.new_zeros(*x.shape[:-1], self.out_features)
        if self.rows.numel():
            out[..., self.rows] = x[..., self.cols] @ self.Wc.t()
        if self.bias is not None:
            out = out + self.bias
        return out


class CompactMLP(nn.Module):
    """``Qwen2MLP`` (down(silu(gate(x)) * up(x))) holding exactly the weights
    ``qwen_full_vm._bake_ffn`` writes, minus all-zero hidden rows / input columns."""

    def __init__(self, spec, one_idx: int, hidden_size: int):
        super().__init__()
        G = spec["W_up"].to(torch.float32).clone()        # -> gate_proj (silu side)
        U = spec["W_gate"].to(torch.float32).clone()      # -> up_proj   (linear side)
        D = spec["W_down"].to(torch.float32)              # [Dg, nH]
        bd = spec.get("b_down")
        if bd is not None and float(bd.abs().max()) != 0.0:
            raise AssertionError("nonzero b_down not supported")
        G[:, one_idx] += spec["b_up"].to(torch.float32)
        U[:, one_idx] += spec["b_gate"].to(torch.float32)
        hid = ((G != 0).any(dim=1) & (U != 0).any(dim=1) & (D != 0).any(dim=0))
        hid = hid.nonzero().flatten()
        G, U, D = G[hid], U[hid], D[:, hid]
        cols = ((G != 0).any(dim=0) | (U != 0).any(dim=0)).nonzero().flatten()
        rows = (D != 0).any(dim=1).nonzero().flatten()
        self.hidden_size = hidden_size
        self.register_buffer("hid", hid)
        self.register_buffer("cols", cols)
        self.register_buffer("rows", rows)
        self.register_buffer("G", G[:, cols].contiguous())
        self.register_buffer("U", U[:, cols].contiguous())
        self.register_buffer("D", D[rows].contiguous())
        self.nnz = int((G != 0).sum() + (U != 0).sum() + (D != 0).sum())
        self.n_hidden = int(hid.numel())

    def forward(self, x):
        out = torch.zeros_like(x)
        if self.rows.numel():
            xc = x[..., self.cols]
            h = F.silu(xc @ self.G.t()) * (xc @ self.U.t())
            out[..., self.rows] = h @ self.D.t()
        return out


def lean_build(code_size, subset):
    """qwen_vanilla_vm.build with compact (never dense) MLP/attention storage."""
    import transformers.models.qwen2 as TQ
    from transformers.modeling_utils import no_init_weights
    import c4_min.qwen_vanilla_vm as VV

    orig_cls = TQ.Qwen2ForCausalLM
    orig_bake = VV._bake_ffn
    installed = {}
    info = {}

    def factory(cfg):
        c2 = copy.deepcopy(cfg)
        info.update(hidden=cfg.hidden_size, inter=cfg.intermediate_size,
                    n_layers=cfg.num_hidden_layers, heads=cfg.num_attention_heads,
                    kv=cfg.num_key_value_heads, vocab=cfg.vocab_size)
        c2.intermediate_size = 8
        orig_reset = nn.Linear.reset_parameters
        nn.Linear.reset_parameters = lambda self: None
        try:
            with no_init_weights():
                m = orig_cls(c2)
        finally:
            nn.Linear.reset_parameters = orig_reset
        for layer in m.model.layers:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                lin = getattr(layer.self_attn, nm)
                z = torch.from_numpy(np.zeros(tuple(lin.weight.shape), dtype=np.float32))
                lin.weight = ZParam(z, requires_grad=False)
                if lin.bias is not None:
                    lin.bias.data.zero_()
            for nm in ("gate_proj", "up_proj", "down_proj"):
                getattr(layer.mlp, nm).weight.data.zero_()
        m.lm_head.weight.data.zero_()
        return m

    def bake(mlp, spec, L, comp):
        installed[id(mlp)] = CompactMLP(spec, L.ONE, mlp.gate_proj.weight.shape[1])

    TQ.Qwen2ForCausalLM = factory
    VV._bake_ffn = bake
    try:
        vm = VV.build(code_size, subset, device="cpu")
    finally:
        TQ.Qwen2ForCausalLM = orig_cls
        VV._bake_ffn = orig_bake
    ffn_nnz = attn_nnz = 0
    live_attn_layers = []
    for i, layer in enumerate(vm.model.model.layers):
        layer.mlp = installed[id(layer.mlp)]
        ffn_nnz += layer.mlp.nnz
        lay = 0
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            cl = CompactLinear(getattr(layer.self_attn, nm))
            setattr(layer.self_attn, nm, cl)
            lay += cl.nnz
        attn_nnz += lay
        if layer.self_attn.o_proj.nnz:
            live_attn_layers.append(i)
    info.update(ffn_nnz=ffn_nnz, attn_nnz=attn_nnz, live_attn_layers=live_attn_layers,
                lm_nnz=int((vm.model.lm_head.weight != 0).sum()))
    vm.model.eval()
    return vm, info


# ----------------------------------------------------------------------------------
# 32-bit state oracle: nibble_pure_forward_complete.ref_interpret(mask=0xFFFFFFFF),
# extended to return (pc, ax, sp, bp) after every step.
# ----------------------------------------------------------------------------------
def oracle_states(code, max_steps=64):
    from c4_min import isa
    import c4_min.qwen_vanilla_vm as VV
    mem = {}
    sp = bp = VV.SP_INIT
    ax = pc = 0
    out = []
    m = MASK
    while 0 <= pc < len(code) and len(out) < max_steps:
        ins = code[pc]
        op, imm = ins.op, ins.imm
        i = pc
        pc += 1
        if op == isa.IMM:
            ax = imm & m
        elif op == isa.LEA:
            ax = (bp + 4 * imm) & m
        elif op == isa.PSH:
            sp -= 4; mem[sp] = ax & m
        elif op in (isa.ADD, isa.SUB, isa.MUL, isa.DIV, isa.MOD, isa.OR, isa.XOR, isa.AND,
                    isa.SHL, isa.SHR, isa.EQ, isa.NE, isa.LT, isa.GT, isa.LE, isa.GE):
            v = mem.get(sp, 0) & m
            a = ax & m
            sv = v - (1 << 32) if v & (1 << 31) else v
            sa = a - (1 << 32) if a & (1 << 31) else a
            if op == isa.ADD: ax = (v + a) & m
            elif op == isa.SUB: ax = (v - a) & m
            elif op == isa.MUL: ax = (v * a) & m
            elif op == isa.DIV: ax = ((v // a) if a else 0) & m
            elif op == isa.MOD: ax = ((v % a) if a else 0) & m
            elif op == isa.OR: ax = v | a
            elif op == isa.XOR: ax = v ^ a
            elif op == isa.AND: ax = v & a
            elif op == isa.SHL: ax = (v << a) & m if a < 64 else 0
            elif op == isa.SHR: ax = (sv >> min(a, 63)) & m
            elif op == isa.EQ: ax = int(v == a)
            elif op == isa.NE: ax = int(v != a)
            elif op == isa.LT: ax = int(sv < sa)
            elif op == isa.GT: ax = int(sv > sa)
            elif op == isa.LE: ax = int(sv <= sa)
            elif op == isa.GE: ax = int(sv >= sa)
            sp += 4      # c4 semantics: every binary op pops.  (ref_interpret, which
            #              only traces AX, leaves SP untouched on the six compares.)
        elif op == isa.LI:
            ax = mem.get(ax, 0) & 0xFF
        elif op == isa.LC:
            b = mem.get(ax, 0) & 0xFF
            ax = (b - 0x100 if b & 0x80 else b) & m
        elif op in (isa.SI, isa.SC):
            addr = mem.get(sp, 0); sp += 4
            mem[addr] = ax & 0xFF
        elif op == isa.JMP:
            pc = imm
        elif op == isa.BZ:
            pc = imm if ax == 0 else pc
        elif op == isa.BNZ:
            pc = imm if ax != 0 else pc
        elif op == isa.JSR:
            sp -= 4; mem[sp] = (i + 1) & m; pc = imm
        elif op == isa.ENT:
            mem[sp - 4] = bp & m; sp -= 4; bp = sp; sp -= 4 * imm
        elif op == isa.ADJ:
            sp += 4 * imm
        elif op == isa.LEV:
            sp = bp; bp = mem.get(sp, 0); pc = mem.get(sp + 4, 0); sp += 8
        elif op in (isa.NOP, isa.HALT):
            pass
        else:
            raise NotImplementedError(op)
        out.append(dict(op=op, pc=pc, ax=ax & m, sp=sp & m, bp=bp & m))
        if op == isa.HALT:
            break
    return out


def run_case(vm, code, max_steps=12):
    """Genuine driver run; returns the decoded register frame of every executed step."""
    import c4_min.qwen_vanilla_vm as VV
    frames = []
    orig = VV._decode_frame

    def rec(frame, W=VV.REG_WIDTH):
        r = orig(frame, W)
        frames.append(dict(r))
        return r

    VV._decode_frame = rec
    try:
        res = VV.run_program_vanilla(vm, code, max_steps=max_steps, mask=MASK,
                                     use_kv_cache=True)
    finally:
        VV._decode_frame = orig
    return frames, res


def synthetic_cases():
    from c4_min import isa
    I = isa.Instr
    S, A = 0x1234, 7
    cases = []

    def binop(name, op, s=S, a=A):
        cases.append((name, [I(isa.IMM, s), I(isa.PSH, 0), I(isa.IMM, a), I(op, 0),
                             I(isa.HALT, 0)], 3))
    cases.append(("PSH", [I(isa.IMM, A), I(isa.PSH, 0), I(isa.HALT, 0)], 1))
    cases.append(("IMM", [I(isa.IMM, 42), I(isa.HALT, 0)], 0))
    cases.append(("LEA", [I(isa.IMM, A), I(isa.LEA, -2), I(isa.HALT, 0)], 1))
    binop("ADD", isa.ADD); binop("SUB", isa.SUB); binop("MUL", isa.MUL)
    binop("DIV", isa.DIV, a=3); binop("MOD", isa.MOD, a=3)
    binop("AND", isa.AND); binop("OR", isa.OR)
    binop("EQ", isa.EQ); binop("LT", isa.LT)
    cases.append(("SI", [I(isa.IMM, 4), I(isa.PSH, 0), I(isa.IMM, A), I(isa.SI, 0),
                         I(isa.HALT, 0)], 3))
    cases.append(("LI", [I(isa.IMM, 4), I(isa.PSH, 0), I(isa.IMM, 0x5A), I(isa.SI, 0),
                         I(isa.IMM, 4), I(isa.LI, 0), I(isa.HALT, 0)], 5))
    cases.append(("JMP", [I(isa.IMM, A), I(isa.JMP, 3), I(isa.IMM, 99), I(isa.HALT, 0)], 1))
    cases.append(("BZ", [I(isa.IMM, 0), I(isa.BZ, 3), I(isa.IMM, 99), I(isa.HALT, 0)], 1))
    cases.append(("BNZ", [I(isa.IMM, A), I(isa.BNZ, 3), I(isa.IMM, 99), I(isa.HALT, 0)], 1))
    cases.append(("ENT", [I(isa.IMM, A), I(isa.ENT, 2), I(isa.HALT, 0)], 1))
    cases.append(("LEV", [I(isa.JSR, 2), I(isa.HALT, 0), I(isa.ENT, 0), I(isa.IMM, A),
                          I(isa.LEV, 0)], 4))
    return [dict(src="synthetic", name=n, code=c, target=t) for n, c, t in cases]


def doom_cases(pkl, steps, per_op):
    from c4_min import isa
    from c4_min._agent_d3200_doom_spotgate import sample_real_doom
    I = isa.Instr
    keep, _hist, _n, _min_sp = sample_real_doom(pkl, steps, per_op, 0x10000)
    BIN = set(range(14, 30))
    out = []
    for op in sorted(keep):
        for s in keep[op]:
            name = isa.NAMES.get(op, str(op))
            ax, s0, imm = s["ax"] & MASK, s["stack0"] & MASK, s["imm"]
            reloc = False
            if op in BIN or op in (isa.SI, isa.SC):
                code, t = [I(isa.IMM, s0), I(isa.PSH, 0), I(isa.IMM, ax), I(op, 0),
                           I(isa.HALT, 0)], 3
            elif op == isa.IMM:
                code, t = [I(isa.IMM, imm), I(isa.HALT, 0)], 0
            elif op == isa.PSH:
                code, t = [I(isa.IMM, ax), I(isa.PSH, 0), I(isa.HALT, 0)], 1
            elif op in (isa.LEA, isa.ADJ, isa.ENT):
                code, t = [I(isa.IMM, ax), I(op, imm), I(isa.HALT, 0)], 1
            elif op in (isa.JMP, isa.BZ, isa.BNZ, isa.JSR):
                code, t = [I(isa.IMM, ax), I(op, 3), I(isa.HALT, 0), I(isa.HALT, 0)], 1
                reloc = True
            elif op in (isa.LI, isa.LC):
                code, t = [I(isa.IMM, ax), I(op, 0), I(isa.HALT, 0)], 1
            else:
                continue                      # LEV: needs a frame; synthetic battery only
            out.append(dict(src="doom", name=name, code=code, target=t, relocated=reloc,
                            doom=dict(ax=ax, stack0=s0, imm=imm, pc=s["pc"])))
    return out


def dense_check(inter_override=None):
    """Per-layer check of the compact MLP against the DENSE Qwen2MLP form that
    ``_bake_ffn`` writes (gate/up [inter, H], down [H, inter], zeros included), on the
    actual residual inputs of one genuine d3200 step.  One layer is dense at a time."""
    import c4_min.qwen_vanilla_vm as VV
    from c4_min import isa
    I = isa.Instr
    vm, info = lean_build(24, VV.SUBSET_FULL)
    inter = inter_override or info["inter"]
    H = info["hidden"]
    cap = {}
    hooks = []
    for li, layer in enumerate(vm.model.model.layers):
        def mk(li):
            def hook(mod, inp, out):
                if li not in cap:                      # first call = step-0 prefill window
                    cap[li] = (inp[0].detach().clone(), out.detach().clone())
            return hook
        hooks.append(layer.mlp.register_forward_hook(mk(li)))
    code = [I(isa.IMM, 0x1234), I(isa.HALT, 0)]
    frames, res = run_case(vm, code, max_steps=1)
    for h in hooks:
        h.remove()
    worst = dict(abs=0.0)
    n_checked = 0
    for li, layer in enumerate(vm.model.model.layers):
        m = layer.mlp
        x, y = cap[li]
        if m.hid.numel() == 0:
            continue
        G = torch.zeros(inter, H); U = torch.zeros(inter, H); D = torch.zeros(H, inter)
        G[m.hid[:, None], m.cols[None, :]] = m.G
        U[m.hid[:, None], m.cols[None, :]] = m.U
        D[m.rows[:, None], m.hid[None, :]] = m.D
        yd = F.linear(F.silu(F.linear(x, G)) * F.linear(x, U), D)
        d = float((yd - y).abs().max())
        n_checked += 1
        if d > worst["abs"]:
            worst = dict(abs=d, layer=li, out_scale=float(yd.abs().max()),
                         in_scale=float(x.abs().max()))
        del G, U, D
    print(f"[dense-check] d{H}/{info['n_layers']}L step-0 prefill window "
          f"({cap[0][0].shape[1]} rows): {n_checked} layers with FFN units; worst "
          f"|dense - compact| = {worst['abs']:.3e} at layer {worst.get('layer')} "
          f"(|out| max {worst.get('out_scale', 0):.3e}, |in| max "
          f"{worst.get('in_scale', 0):.3e}); model step-0 frame {frames[0] if frames else None}; "
          f"peak RSS {rss_gb():.2f} GB")
    return dict(worst=worst, n_layers_checked=n_checked, frame=frames[0] if frames else None)


class DenseOnDemandMLP(nn.Module):
    """Runs the DENSE ``_bake_ffn`` form (zeros included) of a CompactMLP, materialised
    per call: on every multi-row (prefill = compute) call, and on every call when
    ``always`` is set (the emit layers).  Falls back to the compact form otherwise."""

    def __init__(self, cm: CompactMLP, inter: int, always: bool):
        super().__init__()
        self.cm, self.inter, self.always = cm, inter, always
        self.dense_calls = 0

    def forward(self, x):
        m = self.cm
        if m.hid.numel() == 0 or not (self.always or x.shape[1] > 1):
            return m(x)
        H = x.shape[-1]
        G = torch.zeros(self.inter, H); U = torch.zeros(self.inter, H)
        D = torch.zeros(H, self.inter)
        G[m.hid[:, None], m.cols[None, :]] = m.G
        U[m.hid[:, None], m.cols[None, :]] = m.U
        D[m.rows[:, None], m.hid[None, :]] = m.D
        self.dense_calls += 1
        return F.linear(F.silu(F.linear(x, G)) * F.linear(x, U), D)


def dense_step():
    """One genuine d3200 step with every MLP evaluated in its DENSE form on the compute
    (prefill) window and the two emit layers dense on every token; compared with the
    compact run of the same programs."""
    import c4_min.qwen_vanilla_vm as VV
    from c4_min import isa
    I = isa.Instr
    vm, info = lean_build(24, VV.SUBSET_FULL)
    progs = {"IMM 0x1234": [I(isa.IMM, 0x1234), I(isa.HALT, 0)],
             "IMM 0x38480": [I(isa.IMM, 0x38480), I(isa.HALT, 0)]}
    compact = {k: run_case(vm, c, max_steps=1)[0][0] for k, c in progs.items()}
    layers = vm.model.model.layers
    nL = len(layers)
    for li, layer in enumerate(layers):
        layer.mlp = DenseOnDemandMLP(layer.mlp, info["inter"], always=(li >= nL - 2))
    out = {}
    for k, c in progs.items():
        t0 = time.time()
        dense = run_case(vm, c, max_steps=1)[0][0]
        want = c[0].imm
        out[k] = dict(oracle_ax=want, dense_ax=dense["AX"], compact_ax=compact[k]["AX"],
                      dense_frame=dense, compact_frame=compact[k])
        print(f"[dense-step] {k}: oracle AX={want:#x} | dense-MLP forward AX="
              f"{dense['AX']:#x} | compact forward AX={compact[k]['AX']:#x} | frames equal "
              f"{dense == compact[k]} ({time.time() - t0:.0f}s)", flush=True)
    calls = sum(l.mlp.dense_calls for l in layers)
    print(f"[dense-step] dense MLP evaluations: {calls}; peak RSS {rss_gb():.2f} GB")
    return out


def fidelity():
    """Compact substitution vs the genuine dense build, BASE subset (fits dense)."""
    import c4_min.qwen_vanilla_vm as VV
    from c4_min import isa
    I = isa.Instr
    t0 = time.time()
    dense = VV.build(24, VV.SUBSET_BASE, device="cpu")
    lean, info = lean_build(24, VV.SUBSET_BASE)
    progs = [
        [I(isa.IMM, 5), I(isa.PSH, 0), I(isa.IMM, 3), I(isa.ADD, 0), I(isa.HALT, 0)],
        [I(isa.IMM, 20), I(isa.PSH, 0), I(isa.IMM, 7), I(isa.SUB, 0), I(isa.HALT, 0)],
        [I(isa.IMM, 3), I(isa.BNZ, 3), I(isa.IMM, 99), I(isa.HALT, 0)],
    ]
    ok = True
    worst = 0.0
    for code in progs:
        fd, rd = run_case(dense, code)
        fl, rl = run_case(lean, code)
        same = fd == fl
        ok &= same
        print(f"  frames identical: {same}   dense ax {rd['ax_trace']}  lean ax "
              f"{rl['ax_trace']}  ref {rd['ref_trace'][:len(rd['ax_trace'])]}")
    # logits on one random-token window through both models
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 40, dense.hidden_size, generator=g) * 0.1
    with torch.no_grad():
        a = dense.model(inputs_embeds=x).logits
        b = lean.model(inputs_embeds=x).logits
    worst = float((a - b).abs().max())
    scale = float(a.abs().max())
    print(f"[fidelity] BASE d{info['hidden']}/{info['n_layers']}L: frames identical on "
          f"{len(progs)} programs = {ok}; random-window logits max|diff| = {worst:.3e} "
          f"(max |logit| {scale:.3e}); {time.time() - t0:.0f}s, RSS {rss_gb():.2f} GB")
    return dict(frames_identical=ok, logit_max_abs_diff=worst, logit_scale=scale, **info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fidelity", action="store_true")
    ap.add_argument("--dense-check", action="store_true")
    ap.add_argument("--dense-step", action="store_true")
    ap.add_argument("--per-op", type=int, default=6)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only", default="", help="synthetic|doom (default both)")
    ap.add_argument("--pkl", default="/home/alexlitz/Documents/misc/c4_release/c4_release/"
                                     "c4_min/doom_nameeq_work/_doom_bytecode.pkl")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results_d3200"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)

    if a.dense_step:
        r = dense_step()
        json.dump(r, open(os.path.join(a.out_dir, "full_forward_dense_step.json"), "w"),
                  indent=1, default=str)
        return
    if a.dense_check:
        r = dense_check()
        json.dump(r, open(os.path.join(a.out_dir, "full_forward_dense_check.json"), "w"),
                  indent=1, default=str)
        return
    if a.fidelity:
        r = fidelity()
        json.dump(r, open(os.path.join(a.out_dir, "full_forward_fidelity_base.json"), "w"),
                  indent=1, default=str)
        return

    import c4_min.qwen_vanilla_vm as VV
    import c4_min.qwen_full_vm as Q
    from c4_min import isa
    si, sn = (int(v) for v in a.shard.split("/"))
    cases = []
    if a.only in ("", "synthetic"):
        cases += synthetic_cases()
    if a.only in ("", "doom"):
        cases += doom_cases(a.pkl, a.steps, a.per_op)
    cases = [c for k, c in enumerate(cases) if k % sn == si]

    t0 = time.time()
    vm, info = lean_build(24, VV.SUBSET_FULL)
    info.update(code_addr_bits=Q.CODE_ADDR_BITS, reg_width=vm.VL.REG_WIDTH,
                frame_len=vm.VL.FRAME_LEN, sp_init=VV.SP_INIT)
    print(f"[build] d{info['hidden']} / {info['n_layers']}L / inter {info['inter']} lean: "
          f"FFN nnz {info['ffn_nnz']:,}, attn nnz {info['attn_nnz']:,}, live attention "
          f"layers {info['live_attn_layers']}, FL={info['frame_len']}, "
          f"{time.time() - t0:.0f}s, RSS {rss_gb():.2f} GB", flush=True)

    rows = []
    out_path = os.path.join(a.out_dir, f"full_forward_gate_shard{si}of{sn}.json")
    for ci, c in enumerate(cases):
        t1 = time.time()
        orc = oracle_states(c["code"])
        try:
            frames, res = run_case(vm, c["code"], max_steps=len(orc) + 2)
            err = None
        except Exception as e:                           # pragma: no cover
            frames, res, err = [], {}, f"{type(e).__name__}: {e}"
        steps = []
        pre_ok = True
        for k, o in enumerate(orc):
            f = frames[k] if k < len(frames) else None
            st = dict(k=k, op=isa.NAMES.get(o["op"], str(o["op"])), oracle=o, model=f,
                      is_target=(k == c["target"]), pre_state_ok=pre_ok)
            if f is not None:
                st.update(ax_ok=(f["AX"] & MASK) == o["ax"],
                          ax_lo8_ok=(f["AX"] & 0xFF) == (o["ax"] & 0xFF),
                          sp_ok=(f["SP"] & MASK) == o["sp"],
                          bp_ok=(f["BP"] & MASK) == o["bp"],
                          pc_ok=(f["PC"] & MASK) == o["pc"])
                pre_ok = pre_ok and st["ax_ok"] and st["sp_ok"] and st["bp_ok"] and st["pc_ok"]
            else:
                st.update(ax_ok=False, ax_lo8_ok=False, sp_ok=False, bp_ok=False,
                          pc_ok=False, missing=True)
                pre_ok = False
            steps.append(st)
        tgt = steps[c["target"]] if c["target"] < len(steps) else None
        rows.append(dict(src=c["src"], name=c["name"], doom=c.get("doom"),
                         relocated=c.get("relocated", False), error=err,
                         code=[(int(i.op), int(i.imm)) for i in c["code"]],
                         steps=steps, n_model_steps=len(frames),
                         driver_exact=res.get("exact"), seconds=time.time() - t1))
        if tgt:
            m = tgt["model"] or {}
            print(f"[{ci + 1}/{len(cases)}] {c['src']:9s} {c['name']:4s} "
                  f"AX {'ok ' if tgt['ax_ok'] else 'BAD'} (lo8 "
                  f"{'ok' if tgt['ax_lo8_ok'] else 'BAD'}) SP "
                  f"{'ok ' if tgt['sp_ok'] else 'BAD'} BP {'ok ' if tgt['bp_ok'] else 'BAD'} "
                  f"PC {'ok ' if tgt['pc_ok'] else 'BAD'} pre {tgt['pre_state_ok']} | model "
                  f"AX={m.get('AX', -1):#x} SP={m.get('SP', -1):#x} oracle "
                  f"AX={tgt['oracle']['ax']:#x} SP={tgt['oracle']['sp']:#x} "
                  f"({time.time() - t1:.0f}s){' ERR ' + err if err else ''}", flush=True)
        json.dump(dict(info=info, rows=rows), open(out_path, "w"), indent=1, default=str)
    print(f"[done] {len(rows)} cases, {time.time() - t0:.0f}s, peak RSS {rss_gb():.2f} GB "
          f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()
