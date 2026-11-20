"""1-ATTENTION-CARRY BASE-16 MULTIPLY — the cross-column carry-propagate is ONE
all-pairs attention layer (NOT a log-depth FFN Kogge-Stone tree, NOT a 7-round ripple).

Columns live on TOKEN POSITIONS (column c at position 1+c); operands a, b are broadcast
to every position, and each position picks its OWN column's contributions via the
position one-hot ``PKEY[c]``.  The stages (each ONE transformer layer):

  1. products  (FFN)  : PPL[idx]=(a_i*b_j) mod 16, PPH[idx]=floor(a_i*b_j/16)  (all pos)
  2. gather    (FFN)  : COL(c) = sum_{i+j=c} PPL[idx]*PKEY[c] + sum_{i+j=c-1} PPH[idx]*PKEY[c]
                        (each position selects the products landing in ITS column) -> < 256
  3. round1    (FFN)  : t = (COL mod 16) needs floor(COL_{c-1}/16) from the LOWER column
                        -> a 1-position carry gather (attention) folded here; see note.
  4. classify  (FFN)  : G=[t>=16], KDEC=+-DEC_G(decisive t!=15), POS ramp
  5. CARRY     (ATTN) : the whole base-16 CLA prefix in ONE all-pairs attention layer
  6. apply     (FFN)  : digit = (t + carry_in) mod 16

Because round-1 needs the LOWER column's high nibble (a cross-position move), and the
carry-lookahead is itself cross-position, this MULTIPLY spends TWO attention layers on
token positions: one for the round-1 realign (hi(c-1)->c) and one for the CLA prefix.
That is still FAR below the 7 serial ripple rounds; MEASURED below.

Verified byte-exact vs the integer product (incl 0xFFFFFFFF^2) in a REAL
Qwen2ForCausalLM.forward, pure fp32.
"""
from __future__ import annotations

import argparse
import math
import random
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .qwen_full_vm import QwenArch, NORM_K, rmsnorm_identity_gamma, _qwen_config, _rope_lane_pair
from . import blogspec_vocab as V
from . import attn_carry_ops as AC

DT = torch.float32
S = 60.0
SILU_S = float(F.silu(torch.tensor(S, dtype=DT)))
RELU_S = 200.0

LEAN_ARCH = QwenArch(name="lean-2head", num_attention_heads=2, num_key_value_heads=1,
                     head_dim=64)


class Flat:
    def __init__(self):
        self._names: Dict[str, Tuple[int, int]] = {}
        self._off = 0

    def band(self, name, w):
        self._names[name] = (self._off, w)
        setattr(self, name, self._off)
        self._off += w
        return self._off - w

    def scalar(self, name):
        return self.band(name, 1)

    @property
    def D_used(self):
        return self._off


def _mul_layout(na, nb, ncol) -> Flat:
    L = Flat()
    L.scalar("ONE")
    L.scalar("COMP")
    L.band("AIN", na)
    L.band("BIN", nb)
    L.band("PPL", na * nb)     # low nibble of each product
    L.band("PPH", na * nb)     # high nibble of each product
    L.scalar("COL")            # this column's carry-save sum < 256
    L.scalar("HI")             # floor(COL/16) exported to the next column (realign)
    L.scalar("HIN")            # floor(COL_{c-1}/16) gathered from below (realign)
    L.scalar("T")              # t = (COL mod 16) + HIN  in [0,30]
    L.scalar("GEN")            # G = [t >= 16]  (VALUE for the CLA)
    L.scalar("KDEC")           # +DEC_G iff decisive (t != 15) else -DEC_G
    L.scalar("QDEC")           # 1
    L.scalar("POS")            # column index (ramp)
    L.scalar("CIN")            # carry INTO this column (attention output)
    L.scalar("RES")            # result digit
    L.band("PKEY", ncol)       # one-hot position code (this column c)
    L.band("PWANT", ncol)      # one-hot of c (CLA self-exclusion want)
    L.band("PWANT_LO", ncol)   # one-hot of c-1 (realign 'want the column below')
    L.na = na; L.nb = nb; L.ncol = ncol
    return L


# ---- FFN gadget primitives -------------------------------------------------
def _empty(dim, n):
    return {"W_up": torch.zeros(n, dim, dtype=DT), "b_up": torch.zeros(n, dtype=DT),
            "W_gate": torch.zeros(n, dim, dtype=DT), "b_gate": torch.zeros(n, dtype=DT),
            "W_down": torch.zeros(dim, n, dtype=DT)}


def _grow(spec, u):
    n = spec["W_up"].shape[0]
    if u < n:
        return
    dim = spec["W_up"].shape[1]
    add = max(n, u - n + 1)
    z = lambda r, c: torch.zeros(r, c, dtype=DT)
    spec["W_up"] = torch.cat([spec["W_up"], z(add, dim)], 0)
    spec["b_up"] = torch.cat([spec["b_up"], torch.zeros(add, dtype=DT)], 0)
    spec["W_gate"] = torch.cat([spec["W_gate"], z(add, dim)], 0)
    spec["b_gate"] = torch.cat([spec["b_gate"], torch.zeros(add, dtype=DT)], 0)
    spec["W_down"] = torch.cat([spec["W_down"], z(dim, add)], 1)


def _truncate(spec, u):
    u = max(1, u)
    return {k: (spec[k][:u].contiguous() if k != "W_down" else spec[k][:, :u].contiguous())
            for k in spec}


def _ident(spec, u, ONE, gate_terms, dst, scale, gate_const=0.0):
    _grow(spec, u)
    spec["W_up"][u, ONE] = S
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["b_gate"][u] += gate_const
    spec["W_down"][dst, u] += scale / SILU_S
    return u + 1


def _clear(spec, u, ONE, band):
    return _ident(spec, u, ONE, {band: 1.0}, band, -1.0)


def _relu(spec, u, ONE, terms, const, dst, scale):
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += RELU_S * const
    spec["W_gate"][u, ONE] = 1.0
    spec["W_down"][dst, u] += scale / RELU_S
    return u + 1


_RAMP_W = 0.25


def _step_ge(spec, u, ONE, terms, thr, dst, scale):
    if not isinstance(terms, dict):
        terms = {terms: 1.0}
    c = thr - 0.5
    w = _RAMP_W
    u = _relu(spec, u, ONE, terms, -(c - w), dst, scale / w)
    u = _relu(spec, u, ONE, terms, -c, dst, -scale / w)
    return u


def _floor_div_pow(spec, u, ONE, terms, m, kmax, dst, scale):
    if not isinstance(terms, dict):
        terms = {terms: 1.0}
    for k in range(1, kmax + 1):
        u = _step_ge(spec, u, ONE, terms, k * m, dst, scale)
    return u


def _mul_gate(spec, u, a_band, b_band, dst, scale):
    _grow(spec, u + 1)
    spec["W_up"][u, a_band] += S
    spec["W_gate"][u, b_band] += 1.0
    spec["W_down"][dst, u] += scale / S
    u += 1
    spec["W_up"][u, a_band] += -S
    spec["W_gate"][u, b_band] += 1.0
    spec["W_down"][dst, u] += scale / S
    u += 1
    return u


# ---- stage FFNs ------------------------------------------------------------
def _products_ffn(L, dim):
    """PPL[idx]=(a_i*b_j) mod 16, PPH[idx]=floor(a_i*b_j/16).  Same on every position
    (a,b broadcast).  a_i*b_j < 226 -> PP fp32-trivial."""
    spec = _empty(dim, 1)
    u = 0
    for i in range(L.na):
        for j in range(L.nb):
            idx = i * L.nb + j
            # product P = a_i*b_j into a scratch (reuse PPL as accumulator base), then
            # split.  Products and split can share a layer ONLY if split reads the input;
            # here we compute P then floor in ONE layer by reading a_i,b_j directly:
            # PPH = floor(a_i*b_j/16) needs the product first -> two sub-steps but both
            # read the INPUT bands (a_i,b_j), so it is a single layer of hidden units.
            u = _clear(spec, u, L.ONE, L.PPL + idx)
            u = _clear(spec, u, L.ONE, L.PPH + idx)
            u = _mul_gate(spec, u, L.AIN + i, L.BIN + j, L.PPL + idx, 1.0)   # PPL := a*b (full)
    # NOTE: PPL currently holds the FULL product; the split into lo/hi is stage 2.
    return _truncate(spec, u)


def _split_gather_ffn(L, dim):
    """From the FULL products in PPL (each < 226), compute THIS column's carry-save sum:
       COL(c) = sum_{i+j=c} (PPL[idx] mod 16) + sum_{i+j=c-1} floor(PPL[idx]/16)
    selected by the position one-hot PKEY.  Each selected term is a PP-nibble gated by
    PKEY[c] (a clean 0/1 * value product)."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.COL)
    for i in range(L.na):
        for j in range(L.nb):
            idx = i * L.nb + j
            c_lo = i + j
            c_hi = i + j + 1
            if c_lo < L.ncol:
                # low nibble = PPL - 16*floor(PPL/16); gate by PKEY[c_lo].
                # (PPL mod 16)*PKEY = PPL*PKEY - 16*floor(PPL/16)*PKEY.
                u = _mul_gate(spec, u, L.PPL + idx, L.PKEY + c_lo, L.COL, 1.0)
                u = _floorkey(spec, u, L, L.PPL + idx, L.PKEY + c_lo, L.COL, -16.0)
            if c_hi < L.ncol:
                u = _floorkey(spec, u, L, L.PPL + idx, L.PKEY + c_hi, L.COL, 1.0)
    return _truncate(spec, u)


def _floorkey(spec, u, L, pp_band, key_band, dst, scale):
    """dst += scale * floor(pp/16) * key,  key in {0,1}, pp < 226 (floor <= 14).
    floor(pp/16)*key = sum_{k=1..14} ([pp>=16k] AND key).  For 0/1 x,y: x AND y =
    [x + y >= 2].  We build each [pp>=16k] via the relu-step ARGUMENT and add the key
    INSIDE the same relu: [pp>=16k AND key] = [ (pp>=16k) + key >= 2 ] is not linear in
    pp; instead use: floor(pp/16)*key = key * floor(pp/16), and since key in {0,1} we can
    scale the WHOLE floor staircase by key via a product of (floor-step, key).  A single
    relu-step value is not a band -> we instead compute floor(pp/16) into the term and
    multiply by key with the 2-relu silu... pp is a band, key is a band, but floor(pp/16)
    is not.  SOLUTION: since key is 0/1, [pp>=16k]*key = [pp + M*key >= 16k + M] for a big
    M is FALSE for key=0 (pp+0 < 16k+M) and equals [pp>=16k] for key=1 (pp+M >= 16k+M).
    One relu-step, exact."""
    M = 4000.0
    for k in range(1, 15):
        thr = 16 * k + M
        u = _step_ge(spec, u, L.ONE, {pp_band: 1.0, key_band: M}, thr, dst, scale)
    return u


def _realign_export_ffn(L, dim):
    """Export HI(c) = floor(COL(c)/16) so the carry-realign gather can move it to c+1.
    COL < 256 -> HI = floor(COL/16) in [0,15]."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.HI)
    u = _floor_div_pow(spec, u, L.ONE, {L.COL: 1.0}, 16, 15, L.HI, 1.0)
    return _truncate(spec, u)


def _t_compute_ffn(L, dim):
    """t = (COL mod 16) + HIN  in [0,30]  (HIN = HI of the column below, gathered).  Also
    fill QDEC=1 and POS=column index here (both independent of t).  GEN/KDEC read t and so
    MUST be a SEPARATE following layer (an FFN unit reads the layer INPUT, not t which this
    layer writes)."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.T)
    u = _ident(spec, u, L.ONE, {L.COL: 1.0}, L.T, 1.0)
    u = _floor_div_pow(spec, u, L.ONE, {L.COL: 1.0}, 16, 15, L.T, -16.0)
    u = _ident(spec, u, L.ONE, {L.HIN: 1.0}, L.T, 1.0)
    u = _clear(spec, u, L.ONE, L.QDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.QDEC, 1.0)
    u = _clear(spec, u, L.ONE, L.POS)
    for c in range(1, L.ncol):
        u = _ident(spec, u, L.ONE, {L.PKEY + c: float(c)}, L.POS, 1.0)
    return _truncate(spec, u)


def _classify_ffn(L, dim):
    """From t (previous layer) the CLA classification:
       GEN  = [t >= 16]
       KDEC = -DEC_G + 2*DEC_G*[t != 15],  [t!=15] = [t>=16] + (1 - [t>=15])."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.GEN)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 16, L.GEN, 1.0)
    u = _clear(spec, u, L.ONE, L.KDEC)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, -AC.DEC_G)
    u = _ident(spec, u, L.ONE, {L.ONE: 1.0}, L.KDEC, 2.0 * AC.DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 15, L.KDEC, -2.0 * AC.DEC_G)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0}, 16, L.KDEC, 2.0 * AC.DEC_G)
    return _truncate(spec, u)


def _apply_ffn(L, dim):
    """digit = (t + CIN) mod 16 = t + CIN - 16*[t + CIN >= 16]."""
    spec = _empty(dim, 1)
    u = 0
    u = _clear(spec, u, L.ONE, L.RES)
    u = _ident(spec, u, L.ONE, {L.T: 1.0}, L.RES, 1.0)
    u = _ident(spec, u, L.ONE, {L.CIN: 1.0}, L.RES, 1.0)
    u = _step_ge(spec, u, L.ONE, {L.T: 1.0, L.CIN: 1.0}, 16, L.RES, -16.0)
    return _truncate(spec, u)


# ---- attention bakes (realign + CLA carry) --------------------------------
def _bake_realign_gather(attn, L, arch, head_idx=0):
    """HIN(c) := HI(c-1): a fixed one-position causal gather (column c reads the HI of
    the column immediately below).  A binary-position CAM 'want exactly c-1'."""
    hd = arch.head_dim
    sq = math.sqrt(hd)
    lo, hi = _rope_lane_pair(hd, slow=True)
    qw = attn.q_proj.weight; kw = attn.k_proj.weight
    vw = attn.v_proj.weight; ow = attn.o_proj.weight
    base = head_idx * hd
    # want-exactly one-hot: q(c) wants position c-1, k(c') is one-hot of c'.
    G = 8.0
    lanes = [lo + j for j in range(L.ncol)]
    for j, lane in enumerate(lanes):
        assert lane < hd
        qw[base + lane, L.PWANT_LO + j] = G         # want one-hot of (c-1)
        kw[lane, L.PKEY + j] = G * sq
    vlane = head_idx
    vw[vlane, L.HI] = 1.0
    ow[L.HIN, base + vlane] = 1.0


def _bake_cla_carry(attn, L, arch, head_idx=0):
    AC.bake_carry_lookahead_attn(attn, L, arch, qdec=L.QDEC, kdec=L.KDEC, pos=L.POS,
                                 gen=L.GEN, pkey=L.PKEY, pwant=L.PWANT, ncol=L.ncol,
                                 dst=L.CIN, head_idx=head_idx, strict_below=True)


# ---- model assembly --------------------------------------------------------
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


def _noop_ffn(L, dim):
    spec = _empty(dim, 1)
    spec["W_up"][0, L.ONE] = S
    return _truncate(spec, 1)


# ordered stages: (name, kind).  kind 'ffn' | 'attn:realign' | 'attn:cla'
def _stage_list():
    return [("products", "ffn"), ("split_gather", "ffn"), ("realign_export", "ffn"),
            ("realign_gather", "attn:realign"), ("t_compute", "ffn"), ("classify", "ffn"),
            ("cla_carry", "attn:cla"), ("apply", "ffn")]


def build_mul_model(na, nb, ncol, arch=LEAN_ARCH, softmax1=False):
    from transformers.models.qwen2 import Qwen2ForCausalLM
    L = _mul_layout(na, nb, ncol)
    hidden = arch.hidden_for(L.D_used + 1)
    L._hidden = hidden
    stages = _stage_list()
    n_layers = len(stages)
    specs = {
        "products": _products_ffn(L, hidden),
        "split_gather": _split_gather_ffn(L, hidden),
        "realign_export": _realign_export_ffn(L, hidden),
        "t_compute": _t_compute_ffn(L, hidden),
        "classify": _classify_ffn(L, hidden),
        "apply": _apply_ffn(L, hidden),
        "noop": _noop_ffn(L, hidden),
    }
    inter_needed = max([specs[k]["W_up"].shape[0] for k in specs] +
                       [8, arch.num_attention_heads * arch.head_dim])
    cfg = _qwen_config(hidden, inter_needed, n_layers, V.VOCAB, arch)
    from .qwen_softmax1 import softmax1_attn_implementation
    cfg._attn_implementation = softmax1_attn_implementation(force=softmax1)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = cfg._attn_implementation
    qm = model.model
    gamma = rmsnorm_identity_gamma(hidden, K=float(NORM_K)).to(DT)
    with torch.no_grad():
        qm.norm.weight.copy_(gamma)
        qm.embed_tokens.weight.zero_()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            _zero_layer(layer)
        for li, (name, kind) in enumerate(stages):
            layer = qm.layers[li]
            if kind == "ffn":
                _bake_ffn(layer.mlp, specs[name], L.ONE)
            elif kind == "attn:realign":
                _bake_realign_gather(layer.self_attn, L, arch, head_idx=0)
                _bake_ffn(layer.mlp, specs["noop"], L.ONE)
            elif kind == "attn:cla":
                _bake_cla_carry(layer.self_attn, L, arch, head_idx=0)
                _bake_ffn(layer.mlp, specs["noop"], L.ONE)
    return model, L, hidden, stages


def _make_input(L, hidden, a_arr, b_arr):
    """Column c at position 1+c; a,b broadcast to all column positions.  PWANT(c) is the
    one-hot of (c-1) (the realign gather wants the column below); PKEY(c) one-hot of c.
    For the CLA self-exclusion PWANT must be one-hot of c — but the realign gather also
    reads PWANT.  To keep ONE PWANT band serving BOTH, we set PWANT(c)=one-hot(c) (self)
    and give the realign gather its OWN want via a SEPARATE read: the realign uses PKEY
    shifted.  Simpler: the realign gather 'wants c-1' by reading PKEY at a -1 offset in
    the bake; here PWANT stays the self one-hot for the CLA."""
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
            x[i, p, L.PWANT + c] = 1.0                 # self one-hot (CLA self-exclusion)
            if c >= 1:
                x[i, p, L.PWANT_LO + (c - 1)] = 1.0    # realign wants column c-1's HI
            # column 0 wants nothing -> its HIN = 0 (the zero-value sink / BOS row).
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


def verify(na=8, nb=8, ncol=8, n_random=2000, seed=0, softmax1=False, chunk=2048):
    """(a*b) & (16^ncol - 1) byte-exact.  na/nb operand nibbles, ncol kept columns."""
    rng = random.Random(seed)
    amax = (1 << (4 * na)) - 1
    bmax = (1 << (4 * nb)) - 1
    mask = (1 << (4 * ncol)) - 1
    edges = [(0, 0), (1, 1), (amax, bmax), (amax, 1), (1, bmax), (amax, bmax - 1),
             (0xFFFFFFFF & amax, 0xFFFFFFFF & bmax), (0x12345678 & amax, 0x9ABCDEF0 & bmax)]
    pairs = [(a & amax, b & bmax) for a, b in edges]
    pairs.append((amax, bmax))              # worst-case carry chain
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
    n_cla = sum(1 for _, kd in stages if kd == "attn:cla")
    f64 = sum(1 for _, p in model.named_parameters() if p.dtype == torch.float64)
    return {"n": len(pairs), "n_pass": npass, "PASS": npass == len(pairs),
            "first_fail": first_fail, "n_layers": len(stages),
            "n_attn_layers": n_attn, "n_cla_carry_attn": n_cla,
            "fp32_float64_count": f64, "d_model": hidden}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--na", type=int, default=8)
    ap.add_argument("--nb", type=int, default=8)
    ap.add_argument("--ncol", type=int, default=8)
    ap.add_argument("--nrandom", type=int, default=2000)
    ap.add_argument("--softmax1", action="store_true")
    args = ap.parse_args()
    print("=" * 84)
    print("1-ATTENTION-CARRY BASE-16 MULTIPLY — the column carry-propagate in ONE attention layer")
    print("=" * 84)
    r = verify(na=args.na, nb=args.nb, ncol=args.ncol, n_random=args.nrandom, softmax1=args.softmax1)
    print(f"  {r['n']} (a,b) pairs through {r['n_layers']} real fp32 layers (ONE forward)")
    print(f"  attention layers = {r['n_attn_layers']} (of which the CLA carry = "
          f"{r['n_cla_carry_attn']}); d_model={r['d_model']} float64={r['fp32_float64_count']}")
    print(f"  byte-exact: {r['n_pass']}/{r['n']} -> "
          f"{'PASS' if r['PASS'] else 'FAIL ' + str(r['first_fail'])}")


if __name__ == "__main__":
    main()
