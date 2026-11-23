# fp32 FOLDED base-16 multiply: pre-split products let t(c)=RL(c)+RH(c-1) be computed
# directly, removing the schoolbook mul realign_export FFN + realign_gather ATTENTION.
# products(FFN)+split(FFN)+t_compute(FFN)+classify(FFN)+CLA(ATTN)+apply(FFN) = 6L, 1 attn.
from __future__ import annotations
import argparse, math, random
from typing import List
import torch
import torch.nn.functional as F
from .qwen_full_vm import QwenArch, NORM_K, rmsnorm_identity_gamma, _qwen_config, _rope_lane_pair
from . import blogspec_vocab as V
from . import attn_carry_ops as AC
from . import attn_carry_multiply as ACM

DT = torch.float32
S = ACM.S
SILU_S = ACM.SILU_S
RELU_S = ACM.RELU_S
LEAN_ARCH = ACM.LEAN_ARCH
_empty = ACM._empty
_grow = ACM._grow
_truncate = ACM._truncate
_ident = ACM._ident
_clear = ACM._clear
_relu = ACM._relu
_step_ge = ACM._step_ge
_floor_div_pow = ACM._floor_div_pow
_mul_gate = ACM._mul_gate
_noop_ffn = ACM._noop_ffn
_zero_layer = ACM._zero_layer
_bake_ffn = ACM._bake_ffn
Flat = ACM.Flat


def _fold_layout(na, nb, ncol):
    L = Flat()
    L.scalar("ONE"); L.scalar("COMP")
    L.band("AIN", na); L.band("BIN", nb)
    L.band("PPL", na * nb)
    L.band("PPH", na * nb)
    L.scalar("T")
    L.scalar("GEN"); L.scalar("KDEC"); L.scalar("QDEC"); L.scalar("POS")
    L.scalar("CIN"); L.scalar("RES")
    L.band("PKEY", ncol); L.band("PWANT", ncol)
    L.na = na; L.nb = nb; L.ncol = ncol
    return L


def _products_split_ffn(L, dim):
    spec = _empty(dim, 1)
    u = 0
    for i in range(L.na):
        for j in range(L.nb):
            idx = i * L.nb + j
            u = _clear(spec, u, L.ONE, L.PPL + idx)
            u = _mul_gate(spec, u, L.AIN + i, L.BIN + j, L.PPL + idx, 1.0)
    return _truncate(spec, u)


def _split_ffn(L, dim):
    spec = _empty(dim, 1)
    u = 0
    for i in range(L.na):
        for j in range(L.nb):
            idx = i * L.nb + j
            u = _clear(spec, u, L.ONE, L.PPH + idx)
            u = _floor_div_pow(spec, u, L.ONE, {L.PPL + idx: 1.0}, 16, 14, L.PPH + idx, 1.0)
    for i in range(L.na):
        for j in range(L.nb):
            idx = i * L.nb + j
            u = _floor_div_pow(spec, u, L.ONE, {L.PPL + idx: 1.0}, 16, 14, L.PPL + idx, -16.0)
    return _truncate(spec, u)


def _floor_lin_key(spec, u, L, terms, m, kmax, key, dst, scale):
    M = 1.0e4
    for k in range(1, kmax + 1):
        gterms = dict(terms)
        gterms[key] = gterms.get(key, 0.0) + M
        u = _step_ge(spec, u, L.ONE, gterms, k * m + M, dst, scale)
    return u


def _t_compute_ffn(L, dim):
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.T)
    for c in range(L.ncol):
        key = L.PKEY + c
        rc = {}
        for i in range(L.na):
            for j in range(L.nb):
                idx = i * L.nb + j
                if i + j == c:
                    rc[L.PPL + idx] = rc.get(L.PPL + idx, 0.0) + 1.0
                if i + j == c - 1:
                    rc[L.PPH + idx] = rc.get(L.PPH + idx, 0.0) + 1.0
        rcm = {}
        for i in range(L.na):
            for j in range(L.nb):
                idx = i * L.nb + j
                if i + j == c - 1:
                    rcm[L.PPL + idx] = rcm.get(L.PPL + idx, 0.0) + 1.0
                if i + j == c - 2:
                    rcm[L.PPH + idx] = rcm.get(L.PPH + idx, 0.0) + 1.0
        for band, coeff in rc.items():
            u = _mul_gate(spec, u, band, key, L.T, coeff)
        u = _floor_lin_key(spec, u, L, rc, 16, 15, key, L.T, -16.0)
        u = _floor_lin_key(spec, u, L, rcm, 16, 15, key, L.T, 1.0)
    return _truncate(spec, u)


def _classify_ffn(L, dim):
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.GEN)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 16, L.GEN, 1.0)
    u = _clear(spec, u, L.ONE, L.KDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, -AC.DEC_G)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, 2.0 * AC.DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 15, L.KDEC, -2.0 * AC.DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 16, L.KDEC, 2.0 * AC.DEC_G)
    u = _clear(spec, u, L.ONE, L.QDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.QDEC, 1.0)
    u = _clear(spec, u, L.ONE, L.POS)
    for c in range(1, L.ncol):
        u = _ident(spec, u, L.ONE, {L.PKEY + c: float(c)}, L.POS, 1.0)
    return _truncate(spec, u)


def _apply_ffn(L, dim):
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.RES)
    u = _ident(spec, u, L.ONE, {L.T: 1.0}, L.RES, 1.0)
    u = _ident(spec, u, L.ONE, {L.CIN: 1.0}, L.RES, 1.0)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0, L.CIN: 1.0}, 16, L.RES, -16.0)
    return _truncate(spec, u)


def _bake_cla(attn, L, arch, head_idx=0):
    AC.bake_carry_lookahead_attn(attn, L, arch, qdec=L.QDEC, kdec=L.KDEC, pos=L.POS,
                                 gen=L.GEN, pkey=L.PKEY, pwant=L.PWANT, ncol=L.ncol,
                                 dst=L.CIN, head_idx=head_idx, strict_below=True)


def _stage_list():
    # apply is FOLDED into the CLA layer MLP (Qwen runs attention THEN mlp within a layer, so
    # the MLP sees CIN written by that layer attention) -> 5 layers, 1 attention.
    return [("products", "ffn"), ("split", "ffn"), ("t_compute", "ffn"),
            ("classify", "ffn"), ("cla_carry", "attn:cla_apply")]


def build_mul_model(na, nb, ncol, arch=LEAN_ARCH, softmax1=False):
    from transformers.models.qwen2 import Qwen2ForCausalLM
    from .qwen_softmax1 import softmax1_attn_implementation
    L = _fold_layout(na, nb, ncol)
    hidden = arch.hidden_for(L.D_used + 1)
    stages = _stage_list()
    specs = {
        "products": _products_split_ffn(L, hidden),
        "split": _split_ffn(L, hidden),
        "t_compute": _t_compute_ffn(L, hidden),
        "classify": _classify_ffn(L, hidden),
        "apply": _apply_ffn(L, hidden),
        "noop": _noop_ffn(L, hidden),
    }
    inter_needed = max([specs[k]["W_up"].shape[0] for k in specs] +
                       [8, arch.num_attention_heads * arch.head_dim])
    cfg = _qwen_config(hidden, inter_needed, len(stages), V.VOCAB, arch)
    cfg._attn_implementation = softmax1_attn_implementation(force=softmax1)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma); qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            _zero_layer(layer)
        for li, (name, kind) in enumerate(stages):
            layer = qm.layers[li]
            if kind == "ffn":
                _bake_ffn(layer.mlp, specs[name], L.ONE)
            elif kind == "attn:cla_apply":
                _bake_cla(layer.self_attn, L, arch, head_idx=0)
                _bake_ffn(layer.mlp, specs["apply"], L.ONE)
    return model, L, hidden, stages


def _make_input(L, hidden, a_arr, b_arr):
    Bsz = len(a_arr)
    P = 1 + L.ncol
    x = torch.zeros(Bsz, P, hidden, dtype=DT)
    x[:, :, L.ONE] = 1.0
    x[:, :, L.COMP] = float(NORM_K)
    for i in range(Bsz):
        av = int(a_arr[i]); bv = int(b_arr[i])
        for c in range(L.ncol):
            p = 1 + c
            for k in range(L.na):
                x[i, p, L.AIN + k] = float((av >> (4 * k)) & 0xF)
            for k in range(L.nb):
                x[i, p, L.BIN + k] = float((bv >> (4 * k)) & 0xF)
            x[i, p, L.PKEY + c] = 1.0
            x[i, p, L.PWANT + c] = 1.0
    return x, P


def run_mul(model, L, hidden, a_arr, b_arr):
    x, P = _make_input(L, hidden, a_arr, b_arr)
    with torch.no_grad():
        out = model.model(inputs_embeds=x, use_cache=False)
    h = out.last_hidden_state
    assert h.dtype == torch.float32
    res = []
    for i in range(len(a_arr)):
        val = 0
        for c in range(L.ncol):
            nib = int(round(float(h[i, 1 + c, L.RES]))) & 0xF
            val |= nib << (4 * c)
        res.append(val & ((1 << (4 * L.ncol)) - 1))
    return res, h


def verify(na=8, nb=8, ncol=16, n_random=2000, seed=0, softmax1=False, chunk=1024):
    rng = random.Random(seed)
    amax = (1 << (4 * na)) - 1
    bmax = (1 << (4 * nb)) - 1
    mask = (1 << (4 * ncol)) - 1
    edges = [(0, 0), (1, 1), (amax, bmax), (amax, 1), (1, bmax), (amax, bmax - 1),
             (0x12345678 & amax, 0x9ABCDEF0 & bmax)]
    pairs = [(a & amax, b & bmax) for a, b in edges]
    pairs.append((amax, bmax))
    for _ in range(n_random):
        pairs.append((rng.randint(0, amax), rng.randint(0, bmax)))
    model, L, hidden, stages = build_mul_model(na, nb, ncol, softmax1=softmax1)
    npass = 0
    first_fail = None
    for s in range(0, len(pairs), chunk):
        e = min(len(pairs), s + chunk)
        got, _ = run_mul(model, L, hidden, [p[0] for p in pairs[s:e]], [p[1] for p in pairs[s:e]])
        for k, (a, b) in enumerate(pairs[s:e]):
            exp = (a * b) & mask
            if got[k] == exp:
                npass += 1
            elif first_fail is None:
                first_fail = (hex(a), hex(b), hex(got[k]), hex(exp))
    n_attn = sum(1 for _, kd in stages if kd.startswith("attn"))
    f64 = sum(1 for _, p in model.named_parameters() if p.dtype == torch.float64)
    return {"n": len(pairs), "n_pass": npass, "PASS": npass == len(pairs),
            "first_fail": first_fail, "n_layers": len(stages),
            "n_attn_layers": n_attn, "fp32_float64_count": f64, "d_model": hidden}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=8)
    ap.add_argument("--nb", type=int, default=8)
    ap.add_argument("--ncol", type=int, default=16)
    ap.add_argument("--nrandom", type=int, default=2000)
    args = ap.parse_args()
    r = verify(na=args.na, nb=args.nb, ncol=args.ncol, n_random=args.nrandom)
    print("FOLDED MUL", r)


if __name__ == "__main__":
    main()
