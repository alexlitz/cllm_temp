"""PRODUCT-TABLE CAM MULTIPLY -- the nibble x nibble partial products are read from a
256-entry attention CAM (baked KV table), NOT computed by the schoolbook silu bilinear.

A nibble x nibble partial product a_i*b_j is at most 15*15 = 225, so the WHOLE product
table is 256 rows (16x16).  We bake it as a real Qwen2 attention head (the SAME hardmax
content-addressable KV mechanism div_automaton_attn._AttnCAM / fp32_recip_table_cam use):
the KEY of table row (ai, bj) is the 8-bit pair code (4 bits ai ++ 4 bits bj) in a per-bit
+-G agreement code on slow-RoPE (near-identity) lanes; the VALUE is the baked product SPLIT
into low nibble PPL = a_i*b_j mod 16 and high nibble PPH = a_i*b_j // 16.

Because the CAM value is ALREADY split (lo, hi), the downstream is a clean base-16 column
accumulate + carry -- NO schoolbook _floorkey staircase, NO silu bilinear product.  Every
stage is a REAL fp32 Qwen2ForCausalLM.forward layer.

STAGE 0 (this module, PROVE FIRST): the product-CAM head returns byte-exact (PPL, PPH) for
all 256 (ai, bj) pairs in a real single-forward attention layer.
"""
from __future__ import annotations

import argparse
import math
from typing import List

import torch
import torch.nn.functional as F

from .qwen_full_vm import QwenArch, NORM_K, rmsnorm_identity_gamma, _qwen_config, _rope_lane_pair
from . import blogspec_vocab as V

DT = torch.float32
S = 60.0
SILU_S = float(F.silu(torch.tensor(S, dtype=DT)))
CAM_G = 16.0

LEAN_ARCH = QwenArch(name="lean-2head", num_attention_heads=2, num_key_value_heads=1,
                     head_dim=64)

PAIR_BITS = 8


def _pair_bits(ai, bj):
    return [(ai >> i) & 1 for i in range(4)] + [(bj >> i) & 1 for i in range(4)]


class ProductTable:
    def __init__(self):
        self.G = CAM_G
        self.dim = PAIR_BITS + 1
        self.B = math.sqrt(PAIR_BITS - 0.5) * self.G
        keys, vals, pairs = [], [], []
        for ai in range(16):
            for bj in range(16):
                p = ai * bj
                bits = _pair_bits(ai, bj)
                keys.append([self.G * (2 * b - 1) for b in bits] + [self.B])
                vals.append([float(p & 0xF), float((p >> 4) & 0xF)])
                pairs.append((ai, bj))
        self.K = torch.tensor(keys, dtype=DT)
        self.V = torch.tensor(vals, dtype=DT)
        self.pairs = pairs
        self.n_rows = len(keys)

    def query_code(self, ai, bj):
        bits = _pair_bits(ai, bj)
        return [self.G * (2 * b - 1) for b in bits] + [-self.B]

    def worst_exact_weight(self):
        wmin = 1.0
        for ai in range(16):
            for bj in range(16):
                q = torch.tensor(self.query_code(ai, bj), dtype=DT)
                scores = (self.K @ q) / math.sqrt(self.dim)
                exps = torch.exp(scores)
                weights = exps / (1.0 + exps.sum())
                wmin = min(wmin, float(weights.max()))
        return wmin


class Flat:
    def __init__(self):
        self._off = 0

    def band(self, name, w):
        setattr(self, name, self._off)
        self._off += w
        return self._off - w

    def scalar(self, name):
        return self.band(name, 1)

    @property
    def D_used(self):
        return self._off


def _cam_layout(tab):
    L = Flat()
    L.scalar("ONE")
    L.scalar("COMP")
    L.scalar("IS_TABLE")
    L.band("TKEY", PAIR_BITS)
    L.band("QKEY", PAIR_BITS)
    L.scalar("KBIAS")
    L.band("TVAL", 2)
    L.band("POUT", 2)
    return L


def _build_cam_proof_model(tab, arch=LEAN_ARCH):
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_softmax1 import softmax1_attn_implementation
    L = _cam_layout(tab)
    hidden = arch.hidden_for(L.D_used + 1)
    cfg = _qwen_config(hidden, max(8, arch.num_attention_heads * arch.head_dim), 1, V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=False)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma)
        qm.embed_tokens.weight.zero_()
        layer = qm.layers[0]
        layer.input_layernorm.weight.copy_(gamma)
        layer.post_attention_layernorm.weight.copy_(gamma)
        _zero_layer(layer)
        _bake_product_cam(layer.self_attn, L, arch, tab)
        _bake_ffn(layer.mlp, _noop_ffn(L, hidden), L.ONE)
    return model, L, hidden


def _bake_product_cam(attn, L, arch, tab, head_idx=0):
    hd = arch.head_dim
    sq = math.sqrt(hd)
    lo, hi = _rope_lane_pair(hd, slow=True)
    qw = attn.q_proj.weight; kw = attn.k_proj.weight
    vw = attn.v_proj.weight; ow = attn.o_proj.weight
    base = head_idx * hd
    need = PAIR_BITS + 2
    assert lo - (need - 1) >= 0, "slow code lanes underflow"
    for j in range(PAIR_BITS):
        lane = lo - j
        qw[base + lane, L.QKEY + j] = 1.0
        kw[lane, L.TKEY + j] = sq
    blane = lo - PAIR_BITS
    qw[base + blane, L.KBIAS] = 1.0
    kw[blane, L.KBIAS] = sq
    PEN = 1e4
    plane = lo - PAIR_BITS - 1
    qw[base + plane, L.ONE] = 1.0
    kw[plane, L.ONE] = -PEN * sq
    kw[plane, L.IS_TABLE] = PEN * sq
    vw[0, L.TVAL + 0] = 1.0
    vw[1, L.TVAL + 1] = 1.0
    ow[L.POUT + 0, base + 0] = 1.0
    ow[L.POUT + 1, base + 1] = 1.0


def _cam_input(L, hidden, tab, ai_list, bj_list):
    from .qwen_full_vm import NORM_K as NK
    Bsz = len(ai_list)
    ntab = tab.n_rows
    P = 1 + ntab + 1
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NK)
    for r in range(ntab):
        ai, bj = tab.pairs[r]
        p = 1 + r
        x[:, p, L.IS_TABLE] = 1.0
        bits = _pair_bits(ai, bj)
        for j in range(PAIR_BITS):
            x[:, p, L.TKEY + j] = tab.G * (2 * bits[j] - 1)
        x[:, p, L.KBIAS] = tab.B
        x[:, p, L.TVAL + 0] = float((ai * bj) & 0xF)
        x[:, p, L.TVAL + 1] = float((ai * bj) >> 4)
    qp = 1 + ntab
    for i in range(Bsz):
        code = tab.query_code(int(ai_list[i]), int(bj_list[i]))
        for j in range(PAIR_BITS):
            x[i, qp, L.QKEY + j] = code[j]
        x[i, qp, L.KBIAS] = code[PAIR_BITS]
    return x, P


def _empty(dim, n):
    return {"W_up": torch.zeros(n, dim, dtype=DT), "b_up": torch.zeros(n, dtype=DT),
            "W_gate": torch.zeros(n, dim, dtype=DT), "b_gate": torch.zeros(n, dtype=DT),
            "W_down": torch.zeros(dim, n, dtype=DT)}


def _truncate(spec, u):
    u = max(1, u)
    return {k: (spec[k][:u].contiguous() if k != "W_down" else spec[k][:, :u].contiguous())
            for k in spec}


def _noop_ffn(L, dim):
    spec = _empty(dim, 1)
    spec["W_up"][0, L.ONE] = S
    return _truncate(spec, 1)


def _zero_layer(layer):
    for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj,
                layer.self_attn.v_proj, layer.self_attn.o_proj):
        lin.weight.zero_()
        if lin.bias is not None:
            lin.bias.zero_()
    for lin in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
        lin.weight.zero_()


def _bake_ffn(mlp, spec, ONE):
    hidden = spec["W_up"].shape[0]
    inter = mlp.gate_proj.weight.shape[0]
    H = mlp.gate_proj.weight.shape[1]
    Dg = spec["W_up"].shape[1]
    dt = mlp.gate_proj.weight.dtype
    gate_w = torch.zeros(inter, H, dtype=dt)
    up_w = torch.zeros(inter, H, dtype=dt)
    down_w = torch.zeros(H, inter, dtype=dt)
    gate_w[:hidden, :Dg] = spec["W_up"].to(dt)
    up_w[:hidden, :Dg] = spec["W_gate"].to(dt)
    down_w[:Dg, :hidden] = spec["W_down"].to(dt)
    gate_w[:hidden, ONE] += spec["b_up"].to(dt)
    up_w[:hidden, ONE] += spec["b_gate"].to(dt)
    mlp.gate_proj.weight.copy_(gate_w)
    mlp.up_proj.weight.copy_(up_w)
    mlp.down_proj.weight.copy_(down_w)


def prove_product_cam(chunk=256):
    tab = ProductTable()
    model, L, hidden = _build_cam_proof_model(tab)
    pairs = [(ai, bj) for ai in range(16) for bj in range(16)]
    npass = 0
    first_fail = None
    for s in range(0, len(pairs), chunk):
        e = min(len(pairs), s + chunk)
        ai_list = [p[0] for p in pairs[s:e]]
        bj_list = [p[1] for p in pairs[s:e]]
        x, P = _cam_input(L, hidden, tab, ai_list, bj_list)
        with torch.no_grad():
            out = model.model(inputs_embeds=x, use_cache=False)
        h = out.last_hidden_state
        qp = P - 1
        for k, (ai, bj) in enumerate(pairs[s:e]):
            ppl = int(round(float(h[k, qp, L.POUT + 0]))) & 0xF
            pph = int(round(float(h[k, qp, L.POUT + 1]))) & 0xF
            got = ppl | (pph << 4)
            if got == ai * bj:
                npass += 1
            elif first_fail is None:
                first_fail = (ai, bj, got, ai * bj)
    f64 = sum(1 for _, p in model.named_parameters() if p.dtype == torch.float64)
    return {"n": len(pairs), "n_pass": npass, "PASS": npass == len(pairs),
            "first_fail": first_fail, "worst_exact_weight": tab.worst_exact_weight(),
            "n_rows": tab.n_rows, "cam_dim": tab.dim, "d_model": hidden,
            "fp32_float64_count": f64}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prove", action="store_true")
    ap.parse_args()
    print("=" * 84)
    print("PRODUCT-TABLE CAM -- nibble x nibble partial products from a 256-row attention CAM")
    print("=" * 84)
    r = prove_product_cam()
    print(f"  table rows={r['n_rows']} cam_dim={r['cam_dim']} d_model={r['d_model']} float64={r['fp32_float64_count']}")
    print(f"  worst exact-match softmax1 weight = {r['worst_exact_weight']:.6f} (hardmax iff ~1.0)")
    print(f"  byte-exact (PPL,PPH): {r['n_pass']}/{r['n']} -> {'PASS' if r['PASS'] else 'FAIL ' + str(r['first_fail'])}")


if __name__ == "__main__":
    main()
