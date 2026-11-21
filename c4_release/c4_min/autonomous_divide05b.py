"""Causal token-only reciprocal prototype in stock Qwen2 modules.

The multi-iteration audit uses the consolidated 24-layer Qwen2.5-0.5B shape.
It emits b-1, an in-model log-sink seed, and two or three integer Newton
iterations. Reciprocal tokens carry both a nibble and an iteration ordinal.
The divmod audit extends this with an exact quotient estimate, remainder,
one bounded correction, and final quotient/remainder bytes. VM composition
remains unfinished.
The separate 88-layer debug builder remains available and is never reported
as a 24-layer model; reports inspect the actual constructed configuration.

No host reciprocal/table, inputs_embeds, or custom attention mask is used.
Reference arithmetic runs only after generation, and exact arithmetic,
reciprocal accuracy, ordinal encoding, and the stop token are audited.

Run (select a healthy GPU explicitly):
  PYTHONPATH=c4_release python -m c4_min.autonomous_divide05b --stage newton3 \
      --device cuda:0 --ncases 32 --report /tmp/divide-newton3.json
"""
from __future__ import annotations

import argparse
import math
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import torch
import torch.nn.functional as F

DT = torch.float32
S = 60.0                       # sigmoid steepness of the FFN units
SILU_S = float(F.silu(torch.tensor(S, dtype=DT)))
RELU_S = 200.0
NORM_K = 1e12                  # RMSNorm compensator (>> SV~2^32)
MASK32 = 0xFFFFFFFF

# ---------------------------------------------------------------- tokens ----
# Token ids (a small documented subset of Qwen2's 151,936; everything else is a
# zero row).  Families encode (segment, ordinal) so position identity is free.
T_BOS = 0
_T_FIRST_MARK = 1
MARKS = ["PC_M", "AX_M", "SP_M", "BP_M", "STK_M", "MEM_M", "STEP_END",
         "EXT", "SINKC", "M1C", "M2C", "REMK", "QFIN", "RFIN", "DIVEND"]
MARK_ID = {m: _T_FIRST_MARK + i for i, m in enumerate(MARKS)}
# byte families: (name, count) -> id blocks of 256
FAMILIES = ["AXB0", "AXB1", "AXB2", "AXB3",          # divisor b bytes (frame)
            "STKB0", "STKB1", "STKB2", "STKB3",      # dividend a bytes (frame)
            "FILL0", "FILL1", "FILL2", "FILL3",      # other frame byte slots
            "RECIP0", "RECIP1", "RECIP2", "RECIP3",  # emitted b-1 bytes
            "QHIB0", "QHIB1", "QHIB2", "QHIB3",      # emitted q_hi bytes
            "REMB0", "REMB1", "REMB2", "REMB3", "REMB4",  # emitted rem limbs
            "RQB5", "RQB4", "RQB3", "RQB2", "RQB1", "RQB0",  # emitted Rq bytes
            "CW0", "CW1", "CW2", "CW3", "CW4", "CW5", "CW6", "CW7", "CW8",
            "CW9", "CW10", "CW11", "CW12", "CW13", "CW14", "CW15", "CW16",
            "CW17",                                      # carry-chain tokens
            "Z0", "Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8", "Z9",
            "Z10", "Z11", "Z12", "Z13", "Z14", "Z15", "Z16", "Z17",
            "ZEND",                                      # product nibble emits
            "SD3", "SD2", "SD1", "SD0",                   # Newton seed bytes
            "A0M",                                        # Newton step marker
            "AC0", "AC1", "AC2", "AC3", "AC4", "AC5", "AC6", "AC7", "AC8",
            "AC9", "AC10", "AC11", "AC12", "AC13", "AC14", "AC15", "AC16",
            "AC17",                                       # b*X carry tokens
            "CN0", "CN1", "CN2", "CN3", "CN4", "CN5", "CN6", "CN7", "CN8",
            "CN9", "CN10",                                # 2^41 - b*X nibbles
            "BC0", "BC1", "BC2", "BC3", "BC4", "BC5", "BC6", "BC7", "BC8",
            "BC9", "BC10", "BC11", "BC12", "BC13", "BC14", "BC15", "BC16",
            "BC17", "BC18", "BC19",                       # X*C carry tokens
            "X2N0", "X2N1", "X2N2", "X2N3", "X2N4", "X2N5", "X2N6", "X2N7",
            "X2N8", "X2N9", "X2N10",                    # X' nibbles (= Rq)
            "QHI0", "QHI1", "QHI2", "QHI3", "QHI4", "QHI5", "QHI6", "QHI7",
            "GC0", "GC1", "GC2", "GC3", "GC4", "GC5", "GC6", "GC7", "GC8",
            "GC9", "GC10", "GC11", "GC12", "GC13", "GC14",  # q_hi*b carries
            "RN0", "RN1", "RN2", "RN3", "RN4", "RN5", "RN6", "RN7", "RN8",
            "QNY", "VRY", "GEI",
            "QB0", "QB1", "QB2", "QB3",              # final q
            "RB0", "RB1", "RB2", "RB3"]              # final r
_FAM_BASE = _T_FIRST_MARK + len(MARKS)
FAM_BASE = {f: _FAM_BASE + 256 * i for i, f in enumerate(FAMILIES)}
NEXT_ID = _FAM_BASE + 256 * len(FAMILIES)

FRAME_LEN = 35                 # the VM's fixed frame: 5*(1+4) + 1 + 8 + 1


def fam_token(fam: str, v: int) -> int:
    return FAM_BASE[fam] + (v & 0xFF)


# ---------------------------------------------------------------- layout ----
class DivLayout:
    """Residual band layout inside hidden=896 (one shared 256-lane byte band)."""

    def __init__(self, hidden: int = 896):
        self.hidden = hidden
        off = 0

        def band(name, w):
            nonlocal off
            setattr(self, name, off)
            off += w
            return off - w

        band("ONE", 1)                # 1.0 everywhere (FFN constant drive)
        band("COMP", 1)               # NORM_K compensator
        band("BOSLANE", 1)            # BOS identity (sink V)
        band("BYTE", 256)             # shared byte one-hot band (emit + source)
        band("TAG", len(FAMILIES) + len(MARKS))   # family/marker tag one-hots
        # gathered operand values (scalars 0..255) at work positions
        band("AV", 4)                 # a bytes 0..3
        band("BV", 4)                 # b bytes 0..3
        # sink / reciprocal
        band("RSCALAR", 1)            # r = 1/b (sink head output)
        # multiply scratch (per column position)
        # subtract / refine
        # emission phase drives
        band("SINKQ", 1)               # sink-head query drive (SINKC embedding)
        band("GQ", 14)                 # gather-head enable drives (embeddings)
        band("BP", 4)                  # b' scalars (b-1 decode)
        band("ZV", 4)                  # [b_k == 0] indicators (clamps)
        band("BO", 3)                  # underflow indicators
        band("BI", 3)                  # true borrow-in per byte
        band("NIBV", 16)                # nibble-token identity one-hot (clean V)
        band("NH", 16)                 # emission requant: HI nibble one-hot
        band("NL", 16)                 # emission requant: LO nibble one-hot
        band("F16", 1)                 # floor(BP/16) scratch
        band("ANIB", 8)                 # a nibbles (values 0..15, LE)
        band("RNIB", 12)                # Rq nibbles (values 0..15, LE)
        band("NTCA", 19)                # per-nibble-column sums
        band("NTOT", 1)                 # nibble column total (<= ~1920)
        band("NFT", 1)                  # floor(NTOT/16)
        band("NLIMB", 1)                # nibble limb (0..15)
        band("CIN", 1)                  # own token's carry-in (& 15)
        band("SNTOT", 1)                # product + carry-in (<= 240)
        band("SNFT", 1)                 # floor(SNTOT/16) = carry-out (<= 15)
        band("SNIB", 1)                 # SNTOT mod 16 = nibble out
        band("CVAL", 11)                 # gathered carries (CN consumers)
        band("CVALX", 11)                # gathered carries (X2 consumers)
        band("BNIB", 8)                  # b nibbles (products operand)
        band("CMPS", 1)                  # complement nibble value
        band("SDN", 10)                  # X nibbles 2..9, then low nibbles 0..1
        band("ITER2", 1)                 # phase: a X2N10 token is in the prefix
        band("SV", 1)                   # r * 2^32 (fp32 scalar)
        band("ST1", 1)                  # running remainder / 2^8 after each byte
        band("SB", 1)                   # current seed byte value
        band("SVG", 1)                  # gathered SV (r*2^32)
        band("Z01", 1)                  # [b'_0 == 0]*[b'_1 == 0]
        band("Z23", 1)                  # [b'_2 == 0]*[b'_3 == 0]
        band("EQBV1", 1)                # [b byte0 == 1]
        band("IND1", 1)                 # [b == 1]
        band("IND2", 1)                 # [b == 2]
        band("EQBV2", 1)                # [b byte0 == 2]
        band("CNV", 11)                 # C's nibbles (gathered from CN tokens)
        band("ATCA", 18)                # instance A column sums, including column 17
        band("BTCA", 20)                # instance B column sums
        band("GTCA", 15)                # q_hi*b column sums
        band("GEIND", 1)                # [rem0 >= b] snap indicator
        band("XV", 4)                   # gathered seed byte values (scratch)
        band("BRN", 1)                  # rem-chain borrow
        band("PH", len(FAMILIES) + len(MARKS))                 # next-token phase lanes (48 = 33 fam + 15 mk)
        assert off <= hidden, f"layout {off} > hidden {hidden}"
        self.D_used = off
        self.DONE = self.BO  # Unused b-1 scratch; last completed reciprocal's ordinal.
        self.ORD = self.BO + 1
        self.ORD2 = self.BO + 2
        self.QUERY_ORD2 = self.BRN
        self.QNIB = self.GTCA
        self.GCOLS = self.GTCA + 8  # Eight columns: final one reuses GEIND.
        self.ZERO = self.NTOT
        self.GE = self.NFT
        self.FINAL = self.NLIMB
        self.RDELTA = self.ST1


L = DivLayout()


# ------------------------------------------------------------ embeddings ----
NIBBLE_FAMS = (
               {f"X2N{j}" for j in range(11)} | {f"QHI{j}" for j in range(8)} |
               {"QNY", "VRY", "ZEND", "A0M"})
# SOURCE byte families (prompt: AXB*, STKB*, FILL*) carry the BYTE one-hot band;
# EMITTED families (RECIP*, QHIB*, REMB*, QB*, RB*) carry the EMIT band instead
# (both are read by different attention layers, so a position never conflicts).
# (source and emitted byte families share the BYTE one-hot band: a position's
# token is either a prompt-source family or an emitted family, never both)
WORK_FAMS = (["RECIP0", "RECIP1", "RECIP2", "RECIP3"] +
             [f"RQB{k}" for k in range(6)] + [f"CW{k}" for k in range(18)] +
             [f"Z{k}" for k in range(18)] + ["ZEND", "SD3", "SD2", "SD1",
                                              "SD0"] + [f"AC{k}" for k in range(18)] +
             [f"CN{k}" for k in range(11)] + [f"BC{k}" for k in range(20)] +
             [f"X2N{j}" for j in range(11)] + [f"QHI{j}" for j in range(8)] +
             [f"GC{k}" for k in range(15)] + [f"RN{k}" for k in range(9)] +
             ["QNY", "VRY", "GEI", "A0M"] +
             [f"QB{k}" for k in range(4)] + [f"RB{k}" for k in range(4)])


def build_embeddings(hidden: int) -> torch.Tensor:
    """Token embeddings: tag one-hots + byte one-hots + ONE/COMP drives."""
    E = torch.zeros(NEXT_ID, hidden, dtype=DT)
    E[T_BOS, L.BOSLANE] = 1.0
    E[T_BOS, L.COMP] = NORM_K
    for m, tid in MARK_ID.items():
        E[tid, L.TAG + len(FAMILIES) + MARKS.index(m)] = 1.0
        E[tid, L.ONE] = 1.0
        E[tid, L.COMP] = NORM_K
    E[MARK_ID["SINKC"], L.SINKQ] = 1.0
    for t in [MARK_ID["EXT"], MARK_ID["SINKC"]] + [FAM_BASE[f] + v for f in WORK_FAMS
                                                   for v in range(256)]:
        for h in range(14):
            E[t, L.GQ + h] = 1.0                     # enable all gather heads
    # X2N10 starts the next carry chain and therefore also reads the complete
    # preceding reciprocal. A separate ordinal head decides whether to stop.
    for fam in FAMILIES:
        base = FAM_BASE[fam]
        tag = L.TAG + FAMILIES.index(fam)

        for v in range(256):
            E[base + v, L.BYTE + v] = 1.0
            E[base + v, tag] = 1.0
            E[base + v, L.ONE] = 1.0
            E[base + v, L.COMP] = NORM_K
            if fam.startswith("X2N") and v < 48:
                E[base + v, L.ORD] = v // 16
                E[base + v, L.ORD2] = (v // 16) ** 2
            _nibfam = (fam in NIBBLE_FAMS)
            if _nibfam:
                if v < (48 if fam.startswith("X2N") else 32):
                    # X2N's high bits carry its iteration ordinal. The clean
                    # value lane always reads just the data nibble.
                    E[base + v, L.NH + (v & 15)] = 1.0
                    E[base + v, L.NIBV + (v & 15)] = 1.0
            else:
                E[base + v, L.NH + (v >> 4)] = 1.0     # requant nibbles -> logits
                E[base + v, L.NL + (v & 15)] = 1.0
                if fam.startswith(("CN", "RN", "Z")) and v < 32:
                    # Complement tokens retain the subtraction borrow in bit 4.
                    # Multiplication reads only the low nibble through clean V.
                    E[base + v, L.NIBV + (v & 15)] = 1.0
    for m, tid in MARK_ID.items():
        E[tid, L.PH + _ph_index(m)] = 1.0           # marker phase logits
    for fam in FAMILIES:
        for v in range(256):
            E[FAM_BASE[fam] + v, L.PH + _ph_index(fam)] = 1.0
    return E


def _ph_index(name):
    return FAMILIES.index(name) if name in FAMILIES else len(FAMILIES) + MARKS.index(name)




# ------------------------------------------------------- FFN unit bakers ----
# (idioms ported from fp32_composed_divide; a unit = silu(W_up x)(W_gate x) W_down;
# Qwen2 MLPs carry NO bias: biases ride the ONE lane == 1.0 everywhere)

def _empty(dim, n=1):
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


def _ident(spec, u, gate_terms, dst, scale, gate_const=0.0):
    """unit: silu(S*ONE) * (sum gate_terms + const) -> dst += scale * gate."""
    _grow(spec, u)
    spec["W_up"][u, L.ONE] = S
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["b_gate"][u] += gate_const
    spec["W_down"][dst, u] += scale / SILU_S
    return u + 1


def _step_ge(spec, u, terms, thr, dst, scale=1.0):
    """[sum(terms) >= thr] -> dst += scale  (steep step at thr)."""
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += S * coeff
        spec["W_gate"][u, band] += S * coeff
    spec["b_up"][u] += -S * thr
    spec["b_gate"][u] += -S * thr
    spec["W_down"][dst, u] += scale
    return u + 1


def _clamp_ge(spec, u, terms, thr, gate_terms, dst, scale=1.0):
    """EXACT binary [sum(terms) >= thr] for INTEGER inputs and half-integer thr:
    relu(d+0.5) - relu(d-0.5) saturates to {0,1} at every integer d (silu(RELU_S)
    approximates relu to e^-100).  Two units."""
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += RELU_S * (0.5 - thr)
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["W_down"][dst, u] += scale / RELU_S
    u += 1
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += RELU_S * (-0.5 - thr)
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["W_down"][dst, u] -= scale / RELU_S
    return u + 1


def _ind_eq(spec, u, src_band, v, gate_terms, dst, scale=1.0):
    """EXACT [src == v] for integer src: c_{v-0.5} - c_{v+0.5} (four relu units)."""
    u = _clamp_ge(spec, u, {src_band: 1.0}, v - 0.5, gate_terms, dst, scale)
    u = _clamp_ge(spec, u, {src_band: 1.0}, v + 0.5, gate_terms, dst, -scale)
    return u


def _integer_ge(spec, u, terms, thr, gate_terms, dst, scale=1.0):
    """Integer threshold with a quarter-unit margin for accumulated fp32 error."""
    return _clamp_ge(spec, u, {band: 2*value for band, value in terms.items()},
                     2*thr, gate_terms, dst, scale)


def _mul_gate(spec, u, a_band, b_band, dst, scale=1.0):
    """a_band * b_band -> dst += scale * a * b  (steep product of two bands)."""
    _grow(spec, u)
    spec["W_up"][u, a_band] = S
    spec["W_gate"][u, b_band] = S
    spec["W_down"][dst, u] += scale / SILU_S
    return u + 1


def _truncate(spec, u):
    u = max(1, u)
    return {k: (spec[k][:u].contiguous() if k != "W_down" else spec[k][:, :u].contiguous())
            for k in spec}


def _with_reset(spec, bands):
    """Clear reused residual lanes before a later attention gather writes them."""
    u = spec["W_up"].shape[0]
    for band in bands:
        u = _ident(spec, u, {band: 1.0}, band, -1.0)
    return _truncate(spec, u)


def _merge_specs(specs):
    """Concatenate unit lists: W_up/W_gate along units, W_down along columns."""
    specs = [sp for sp in specs if sp is not None]
    out = {"W_up": torch.cat([sp["W_up"] for sp in specs], 0),
           "b_up": torch.cat([sp["b_up"] for sp in specs], 0),
           "W_gate": torch.cat([sp["W_gate"] for sp in specs], 0),
           "b_gate": torch.cat([sp["b_gate"] for sp in specs], 0),
           "W_down": torch.cat([sp["W_down"] for sp in specs], 1)}
    return out


def _bake_ffn(mlp, spec):
    """Lower a spec into a stock Qwen2 MLP.  Qwen2 computes
    down(silu(gate(x)) * up(x)) so spec W_up -> gate_proj, W_gate -> up_proj."""
    n = spec["W_up"].shape[0]
    mlp._compiled_units = n
    assert n <= mlp.gate_proj.weight.shape[0], f"FFN width {n} > inter"
    H = mlp.gate_proj.weight.shape[1]
    inter = mlp.gate_proj.weight.shape[0]
    gate_w = torch.zeros(inter, H, dtype=DT)
    up_w = torch.zeros(inter, H, dtype=DT)
    down_w = torch.zeros(H, inter, dtype=DT)
    gate_w[:n, :H] = spec["W_up"]
    up_w[:n, :H] = spec["W_gate"]
    gate_w[:n, L.ONE] += spec["b_up"]
    up_w[:n, L.ONE] += spec["b_gate"]
    down_w[:H, :n] = spec["W_down"]
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(gate_w)
        mlp.up_proj.weight.copy_(up_w)
        mlp.down_proj.weight.copy_(down_w)


# ----------------------------------------------------- attention bakers ----
# Stock Qwen2 attention: q [14,64], kv [2,64] (GQA 7:1), eager, scale 1/sqrt(64).
# Content keys live SINGLE-LANE in the slowest RoPE pairs (i=28..31 -> lanes
# 28..31 + 60..63 per head dim) so the q.k dot is position-invariant to O(phi^2).

SLOW_LANES = [28, 29, 30, 31, 60, 61, 62, 63]     # per 64-dim head, i=28..31 pairs
AW = 60.0                                         # attention content weight (score ~450)
QH, KVH, HD = 14, 2, 64                           # 0.5B arch


def _kv_lane(kv, lane):
    return kv * HD + lane


def _zero_attn(attn):
    for lin in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        lin.weight.zero_()
        if lin.bias is not None:
            lin.bias.zero_()


def bake_gather_heads(attn, targets):
    """One content-CAM read per target (byte VALUE of the matched family's
    token).  Query driven by the GQ enable lanes (embeddings)."""
    _zero_attn(attn)
    _add_gather_heads(attn, targets)


REC_W = 22.0        # recency weight: 484 swing breaks equal-tag ties, cannot
                    # override the 3600 content gap

def _add_recency(attn, head0, nheads):
    """RoPE pair 9 breaks equal-tag ties in favor of the newest carry."""
    wq, wk = attn.q_proj.weight, attn.k_proj.weight
    # Qwen2 rope pairs are (i, i+32); pair 9 (dims 9/41) has freq 0.0206
    # rad/token -- monotone over 0..150 tokens.  dim 18/19 was in near-static
    # pairs (freq 7.5e-11): cos ~ 1, NO recency (measured 0.5/0.5 tie).
    for h in range(head0, head0 + nheads):
        wq[h * HD + 9, L.ONE] += REC_W
    # GQA shares one key projection among seven queries. Adding once per
    # query amplified the recency score enough to defeat the family-key gap.
    for kv in {h // 7 for h in range(head0, head0 + nheads)}:
        wk[_kv_lane(kv, 9), L.ONE] = REC_W


def _add_gather_heads(attn, targets, head0=0, recency=False):
    """Add byte-value gather heads to an ALREADY-ZEROED attention."""
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    for kv in range(KVH):
        for v in range(256):
            wv[_kv_lane(kv, 32), L.BYTE + v] = float(v)   # V[32] = byte value
    for hi, (dst, tag_lane) in enumerate(targets):
        h = head0 + hi
        kv = h // 7
        lane = SLOW_LANES[h % 8]
        wq[h * HD + lane, L.GQ + h] = AW
        wk[_kv_lane(kv, lane), tag_lane] = AW
        wo[dst, h * HD + 32] = 1.0
    if recency:
        _add_recency(attn, head0, len(targets))


def bake_nib_gather_heads(attn, targets):
    """Content-CAM read of NIBBLE-token values (V lane 33 reads the NH band)."""
    _zero_attn(attn)
    _add_nib_gather_heads(attn, targets)


def _add_nib_gather_heads(attn, targets, head0=0, recency=False):
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    for kv in range(KVH):
        for v in range(16):
            wv[_kv_lane(kv, 33), L.NIBV + v] = float(v)
    for hi, (dst, tag_lane) in enumerate(targets):
        h = head0 + hi
        kv = h // 7
        lane = SLOW_LANES[h % 8]
        wq[h * HD + lane, L.GQ + h] = AW
        wk[_kv_lane(kv, lane), tag_lane] = AW
        wo[dst, h * HD + 33] = 1.0
    if recency:
        _add_recency(attn, head0, len(targets))


def bake_val_gather(attn, targets):
    """Like bake_gather_heads but V reads an arbitrary per-position band."""
    _zero_attn(attn)
    _add_val_gather(attn, targets)


def _add_val_gather(attn, targets, head0=0):
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    for hi, (dst, tag_lane, src_band) in enumerate(targets):
        h = head0 + hi
        kv = h // 7
        lane = SLOW_LANES[h % 8]
        wq[h * HD + lane, L.GQ + h] = AW
        wk[_kv_lane(kv, lane), tag_lane] = AW
        wv[_kv_lane(kv, 32), src_band] = 1.0
        wo[dst, h * HD + 32] = 1.0


def bake_delta1_copy(attn, dst_bands, src_bands):
    """Previous-position band copy: fast-lane (i=0,1) pattern peaks at relative
    distance -1 with margin e^21 over all competitors in range 1..8."""
    _zero_attn(attn)
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    h = 0
    wq[h * HD + 0, L.ONE] = 30.0 * math.cos(1.0)
    wq[h * HD + 32, L.ONE] = 30.0 * math.sin(1.0)
    wq[h * HD + 1, L.ONE] = 30.0 * math.cos(1.5708)
    wq[h * HD + 33, L.ONE] = 30.0 * math.sin(1.5708)
    for lane in (0, 32, 1, 33):
        wk[_kv_lane(0, lane), L.ONE] = 30.0
    for j, (dst, src) in enumerate(zip(dst_bands, src_bands)):
        wv[_kv_lane(0, 40 + j), src] = 1.0
        wo[dst, h * HD + 40 + j] = 1.0


def _add_sink_head(attn):
    """Log-sink reciprocal head (assumes zeroed attn) (query position = SINKC).  ONE content lane (28,
    slowest RoPE pair): K[28] at a RECIP_k position = log(b'_k) + k*log256 -- the
    log via the BYTE one-hot column (per-POSITION value), the ladder via that
    family's TAG column.  Lane 27 suppresses non-RECIP tokens to -BIG (BOS stays
    0: it carries no ONE).  V = 1 at BOS only -> the head's output IS the sink
    softmax weight = 1/(1 + (b-1)) = 1/b."""
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    L256 = math.log(256.0)
    for v in range(1, 256):
        wk[_kv_lane(0, 28), L.BYTE + v] = math.log(float(v))
    wk[_kv_lane(0, 28), L.BYTE + 0] = -400.0         # zero byte: excluded (beats the ladder)
    for k in range(4):
        wk[_kv_lane(0, 28), L.TAG + FAMILIES.index(f"RECIP{k}")] = k * L256
    wk[_kv_lane(0, 27), L.ONE] = -1.0                # suppression: non-RECIP rows
    for k in range(4):
        wk[_kv_lane(0, 27), L.TAG + FAMILIES.index(f"RECIP{k}")] = 1.0
    wq[0 * HD + 27, L.SINKQ] = 400.0     # x8: eager attention scales q.k by 1/sqrt(64)
    wq[0 * HD + 28, L.SINKQ] = 8.0
    wv[_kv_lane(0, 32), L.BOSLANE] = 1.0             # V=1 at BOS
    wo[L.RSCALAR, 0 * HD + 32] = 1.0


# ---------------------------------------------------------- stage FFNs ----
def _noop_spec(dim):
    spec = _empty(dim, 1)
    spec["W_up"][0, L.ONE] = S
    return _truncate(spec, 1)


def _bp_a_spec(dim):
    """b-1 chain A (ONE stored layer, tag-gated): the zero-byte indicators
    Z_k = [BV_k == 0] (k = 0..3, exact clamps)."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(4):      # ungated: BV is gathered at every work position
        u = _clamp_ge(spec, u, {L.BV + k: -1.0}, -0.5, {L.ONE: 1.0},
                      L.ZV + k, 1.0)
    return _truncate(spec, u)


def _bp_b_spec(dim):
    """b-1 chain B: the true borrow-in BI = [own token == 255] * Z_k and the
    underflow indicator UF = Z_{k+1} * BI (products of prior-layer bands) +
    the b==1 / b==2 indicator precursors."""
    spec = _empty(dim, 8)
    u = 0
    bi_lane = L.BYTE + 255
    for k in range(3):
        u = _mul_gate(spec, u, bi_lane, L.ZV + k, L.BI + k, 1.0 / 60.0)
    u = _mul_gate(spec, u, L.ZV + 2, L.ZV + 3, L.Z23, 1.0 / 60.0)
    u = _clamp_ge(spec, u, {L.BV: 1.0}, 0.5, {L.ONE: 1.0}, L.EQBV1, 1.0)
    u = _clamp_ge(spec, u, {L.BV: 1.0}, 1.5, {L.ONE: 1.0}, L.EQBV1, -1.0)
    u = _clamp_ge(spec, u, {L.BV: 1.0}, 1.5, {L.ONE: 1.0}, L.EQBV2, 1.0)
    u = _clamp_ge(spec, u, {L.BV: 1.0}, 2.5, {L.ONE: 1.0}, L.EQBV2, -1.0)
    return _truncate(spec, u)


def _bp_c_spec(dim):
    """b-1 chain C (linear assembly, tag-gated):
      EXT:      BP = BV0 - 1 + 256*Z0
      RECIP_k:  BP = BV_{k+1} - BI_k + 256*UF_k"""
    spec = _empty(dim, 8)
    u = 0
    tag_ext = _tag_lane("EXT")
    u = _mul_gate(spec, u, tag_ext, L.BV, L.BP, 1.0 / 60.0)
    u = _ident(spec, u, {tag_ext: 1.0}, L.BP, -1.0)
    u = _mul_gate(spec, u, tag_ext, L.ZV, L.BP, 256.0 / 60.0)
    for k in range(3):
        tagk = _tag_lane(f"RECIP{k}")
        u = _mul_gate(spec, u, tagk, L.BV + k + 1, L.BP, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.BI + k, L.BP, -1.0 / 60.0)
        u = _clamp_ge(spec, u, {L.BI + k: 1.0, L.ZV + k + 1: 1.0},
                      1.5, {tagk: 1.0}, L.BP, 256.0)
    u = _mul_gate(spec, u, L.ZV + 1, L.Z23, L.Z01, 1.0 / 60.0)
    return _truncate(spec, u)


def _requant_s1_spec(dim, triples):
    """Requat A (ONE stored layer): per-family HI windows (NH) + F16 staircase,
    each family reading its own src band."""
    spec = _empty(dim, 8)
    u = 0
    for own, src, nxt in triples:
        if nxt in NIBBLE_FAMS:
            continue  # Nibble families read NH[value], without a byte HI stage.
        g = {_tag_lane(own): 1.0}
        for v in range(16):
            u = _clamp_ge(spec, u, {src: 1.0}, 16 * v - 0.5, g, L.NH + v, 100.0)
            u = _clamp_ge(spec, u, {src: 1.0}, 16 * v + 15.5, g, L.NH + v, -100.0)
        for k in range(1, 16):
            u = _clamp_ge(spec, u, {src: 1.0}, 16 * k - 0.5, g, L.F16, 1.0)
    return _truncate(spec, u)


def _requant_s2_spec(dim, triples, residue_srcs=()):
    """Requat B: LO windows + the next token's PH lane.  For families whose src
    is FRACTIONAL (the seed bytes), use the residue-mod-16 window set instead of
    the F16-sum subtraction: the F16 staircase is a SUM whose clamp-ramp zone
    frac(src) in (14.5, 16) poisons lo = src - 16*F16 (measured: b=2 seed byte
    120 instead of 127).  The residue windows are argmax-safe: a ramp split
    between adjacent v lanes cannot flip the argmax."""
    spec = _empty(dim, 8)
    u = 0
    for own, src, nxt in triples:
        g = {_tag_lane(own): 1.0}
        nibble = nxt in NIBBLE_FAMS
        if nibble:
            t, dst = {src: 1.0}, L.NH
            for v in range(16):
                u = _clamp_ge(spec, u, t, v - 0.5, g, dst + v, 100.0)
                u = _clamp_ge(spec, u, t, v + 0.5, g, dst + v, -100.0)
            if nxt.startswith("X2N"):
                u = _iteration_output_flags(spec, u, g)
        elif own in residue_srcs:
            # scale 1000: near-tie margins (worst ~0.8 at 100) must dominate the
            # input token's own embedding one-hot (+1.0 on its value's lane)
            for v in range(16):
                for j in range(16):
                    u = _clamp_ge(spec, u, {src: 1.0}, 16 * j + v - 0.5,
                                  g, L.NL + v, 1000.0)
                    u = _clamp_ge(spec, u, {src: 1.0}, 16 * j + v + 0.5,
                                  g, L.NL + v, -1000.0)
        else:
            t = {src: 1.0, L.F16: -16.0}
            for v in range(16):
                u = _clamp_ge(spec, u, t, v - 0.5, g, L.NL + v, 100.0)
                u = _clamp_ge(spec, u, t, v + 0.5, g, L.NL + v, -100.0)
        if nxt is not None:
            u = _ident(spec, u, g, L.PH + _ph_index(nxt), 1000.0)
    return _truncate(spec, u)


def _iteration_output_flags(spec, u, gate):
    """Emit ordinal bits above each reciprocal nibble, without new token families."""
    terms = {L.ITER2: 1.0, L.DONE: 1.0}
    for ordinal in range(3):
        begin = u
        dst = L.BYTE + 16*ordinal
        u = _integer_ge(spec, u, terms, ordinal-.5, gate, dst, 10.0)
        u = _integer_ge(spec, u, terms, ordinal+.5, gate, dst, -10.0)
        # A shared predicate boosts all 16 data nibbles in this ordinal range.
        spec["W_down"][dst+1:dst+16, begin:u] = spec["W_down"][dst:dst+1, begin:u]
    return u


def _step2_gate_spec(dim, iterations=2):
    """Continue at X2N10 or emit A0M after the statically compiled iteration count."""
    spec = _empty(dim, 8)
    u = 0
    t10 = _tag_lane("X2N10")
    u = _ident(spec, u, {t10: 1.0}, L.PH + _ph_index("AC0"), 1000.0)
    u = _integer_ge(spec, u, {L.DONE: 1.0}, iterations-1.5, {t10: 1.0},
                    L.PH + _ph_index("AC0"), -1000.0)
    u = _integer_ge(spec, u, {L.DONE: 1.0}, iterations-1.5, {t10: 1.0},
                    L.PH + _ph_index("A0M"), 2000.0)
    return _truncate(spec, u)


SEED_RESIDUE_SRCS = ("SINKC", "SD3", "SD2", "SD1")


def _bp_requant_triples():
    return [("STEP_END", L.BP, "EXT"), ("EXT", L.BP, "RECIP0")] + \
        [(f"RECIP{k}", L.BP, f"RECIP{k+1}") for k in range(3)] + \
        [("RECIP3", L.BP, "SINKC")]


def _rq_requant_triples():
    t = []                                   # SINKC's emission owned by the seed
    for k in range(5, 1, -1):
        t.append((f"RQB{k}", L.RQB + k - 1, f"RQB{k-1}"))
    t.append(("RQB1", L.RQB, None))   # RQB0's next (M1C0) is owned by the M1 chain
    return t


# ------------------------------------------------------- Rq byte chain ----
def _rq_stair_spec(dim, j):
    """Rq chain stair (odd layers, gated on SINKC): B_{5-j} = the 255-clamp
    staircase of the SCALED running remainder x = U * 256 (x in [0, 256); the
    scale-up is an exact power of 2, so no cancellation).  j = 0 extracts B_5
    directly from r."""
    spec = _empty(dim, 8)
    u = 0
    g = {_tag_lane("SINKC"): 1.0}
    src = L.RSCALAR if j == 0 else L.U
    if j == 0:
        # B5 = [r >= 0.75]: r in {1} (b=1) or <= 0.5, so the threshold is far
        # from any reachable value -- the quadratic step is exactly binary here.
        u = _step_ge(spec, u, {L.RSCALAR: 1.0}, 0.75, L.RQB + 5, 1.0 / 225.0)
        return _truncate(spec, u)
    for k in range(1, 256):
        u = _clamp_ge(spec, u, {src: 256.0}, k - 0.5, g, L.RQB + 5 - j, 1.0)
    return _truncate(spec, u)


def _rq_reduce_spec(dim, j):
    """Rq chain reduce (even layers, gated on SINKC): U = U - B_{5-j} / 256
    (magnitudes O(1); the product is an exact power-of-2 scaling).  j = 0
    computes U = r - B_5."""
    spec = _empty(dim, 8)
    u = 0
    g = {_tag_lane("SINKC"): 1.0}
    if j == 0:
        u = _mul_gate(spec, u, _tag_lane("SINKC"), L.RSCALAR, L.U, 1.0 / 60.0)
        u = _mul_gate(spec, u, _tag_lane("SINKC"), L.RQB + 5, L.U, -1.0 / 60.0)
    else:
        u = _mul_gate(spec, u, _tag_lane("SINKC"), L.U, L.U, 0.0)  # placeholder
        spec["W_down"][L.U, u - 1] = 0.0
        # U_new = U*256/256 - B/256: use two products reading prior-layer bands
        u -= 1
        u = _mul_gate(spec, u, _tag_lane("SINKC"), L.U, L.U, 1.0 / 60.0)
        u = _mul_gate(spec, u, _tag_lane("SINKC"), L.RQB + 5 - j, L.U,
                      -(1.0 / 256.0) / 60.0)
    return _truncate(spec, u)


def _relu_lin(spec, u, terms, k, gate_terms, dst, scale=1.0):
    """scale * relu(sum(terms) - k) * gate: silu(RELU_S*(x-k)) approximates the
    ramp; W_down = scale/RELU_S."""
    _grow(spec, u)
    for band, coeff in terms.items():
        spec["W_up"][u, band] += RELU_S * coeff
    spec["b_up"][u] += -RELU_S * k
    for band, coeff in gate_terms.items():
        spec["W_gate"][u, band] += coeff
    spec["W_down"][dst, u] += scale / RELU_S
    return u + 1


def _tag_lane(name):
    if name in MARKS:
        return L.TAG + len(FAMILIES) + MARKS.index(name)
    return L.TAG + FAMILIES.index(name)


# --------------------------------------------------------------- model ----
def build_model(n_layers: int = 88, seed: int = 0):
    """Stock Qwen2 modules at 0.5B widths, but an 88-layer research prototype.

    This is not the original 24-layer Qwen2.5-0.5B configuration.
    """
    if os.environ.get("C4_CONSOLIDATED"):
        return build_model_consolidated()
    if n_layers < 87:
        raise ValueError("The current stage schedule requires at least 87 layers")
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    hidden = 896
    cfg = Qwen2Config(
        hidden_size=hidden, intermediate_size=4864, num_hidden_layers=n_layers,
        num_attention_heads=14, num_key_value_heads=2, head_dim=64,
        vocab_size=151936, rope_theta=1.0e6, tie_word_embeddings=True,
        rms_norm_eps=1e-6, hidden_act="silu", max_position_embeddings=32768,
        attention_dropout=0.0, use_cache=False, use_sliding_window=False,
        attn_implementation="eager")
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = "eager"
    gamma = torch.full((hidden,), NORM_K / math.sqrt(hidden), dtype=DT)
    with torch.no_grad():
        model.model.norm.weight.copy_(gamma)
        model.model.norm.weight[L.COMP] = 0.0   # kill the COMP constant at the
        #                                           lm_head (fp32 logit resolution)
        qm = model.model
        qm.embed_tokens.weight.zero_()
        qm.embed_tokens.weight[:NEXT_ID].copy_(build_embeddings(hidden))
        assert model.lm_head.weight.data_ptr() == qm.embed_tokens.weight.data_ptr(), \
            "tie_word_embeddings must share the tensor"
        for li, layer in enumerate(qm.layers):
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            _zero_attn(layer.self_attn)
            _bake_ffn(layer.mlp, _noop_spec(hidden))
        # L0 gathers | L1-3 b-1 chain | L4-5 requat-I | L6 sink head |
        # L7-12 Rq byte chain (SINKC) | L13 RQB gather | L14-15 requat-II
        bake_gather_heads(qm.layers[0].self_attn, [
            (L.BV + j, _tag_lane(f"AXB{j}")) for j in range(4)] +
            [(L.AV + j, _tag_lane(f"STKB{j}")) for j in range(4)])
        _bake_ffn(qm.layers[1].mlp, _bp_a_spec(hidden))
        _bake_ffn(qm.layers[2].mlp, _bp_b_spec(hidden))
        _bake_ffn(qm.layers[3].mlp, _bp_c_spec(hidden))
        _bake_ffn(qm.layers[4].mlp, _requant_s1_spec(hidden, _bp_requant_triples()))
        _bake_ffn(qm.layers[5].mlp, _requant_s2_spec(hidden, _bp_requant_triples()))
        bake_sink_head(qm.layers[6].self_attn)
        for j in range(6):
            _bake_ffn(qm.layers[7 + 2 * j].mlp, _noop_spec(hidden))
            _bake_ffn(qm.layers[8 + 2 * j].mlp, _noop_spec(hidden))
        _zero_attn(qm.layers[19].self_attn)
        _bake_ffn(qm.layers[20].mlp, _noop_spec(hidden))
        _bake_ffn(qm.layers[21].mlp, _noop_spec(hidden))
        # L22 Rq gathers | L23/24 nibble decompose | L25 column products |
        # L26 SNTOT | L27/28 carry floors | L29-32 CW requat | L33/34 carry CAMs |
        # L35 Z floor | L36 Z nib | L37-40 Z requat
        bake_gather_heads(qm.layers[22].self_attn,
                          [(L.XV + 3 - i, _tag_lane(f"SD{3-i}")) for i in range(4)])
        bake_nib_gather_heads(qm.layers[23].self_attn,
                              [(L.RNIB + j, _tag_lane(f"X2N{j}")) for j in range(11)])
        _bake_ffn(qm.layers[23].mlp, _nib_decompose(hidden))
        _bake_ffn(qm.layers[24].mlp, _nib_decompose_lo(hidden))
        _bake_ffn(qm.layers[25].mlp, _nib_products_spec(hidden))
        _bake_ffn(qm.layers[26].mlp, _cw_tot_spec(hidden))
        _bake_ffn(qm.layers[27].mlp, _cw_carry_spec(hidden, range(0, 9)))
        _bake_ffn(qm.layers[28].mlp, _cw_carry_spec(hidden, range(9, 18)))
        cw_trip = _cw_requant_triples()
        _bake_ffn(qm.layers[29].mlp, _requant_s1_spec(hidden, cw_trip[:10]))
        _bake_ffn(qm.layers[30].mlp, _requant_s2_spec(hidden, cw_trip[:10]))
        _bake_ffn(qm.layers[31].mlp, _requant_s1_spec(hidden, cw_trip[10:]))
        _bake_ffn(qm.layers[32].mlp, _requant_s2_spec(hidden, cw_trip[10:]))
        bake_gather_heads(qm.layers[33].self_attn,
                          [(L.CVAL + k, _tag_lane(f"CW{k-1}")) for k in range(1, 15)])
        bake_gather_heads(qm.layers[34].self_attn,
                          [(L.CVAL + k, _tag_lane(f"CW{k-1}"))
                           for k in range(15, 18)])
        _bake_ffn(qm.layers[35].mlp, _z_tot_spec(hidden))
        _bake_ffn(qm.layers[36].mlp, _z_floor_spec(hidden))
        _bake_ffn(qm.layers[37].mlp, _z_nib_spec(hidden))
        z_trip = _z_requant_triples()
        _bake_ffn(qm.layers[38].mlp, _requant_s1_spec(hidden, z_trip[:10]))
        _bake_ffn(qm.layers[39].mlp, _requant_s2_spec(hidden, z_trip[:10]))
        _bake_ffn(qm.layers[40].mlp, _requant_s1_spec(hidden, z_trip[10:]))
        _bake_ffn(qm.layers[41].mlp, _requant_s2_spec(hidden, z_trip[10:]))
        # Seed (4 bytes): L42 SV+IND2 | L43 SB0 | L44/45 req -> SD3 |
        # L46 SVG gather | L47 XV gathers | L48 SB1 | L49/50 req -> SD2 |
        # L51 SB2 | L52/53 req -> SD1 | L54 SB3 | L55/56 req -> SD0
        _bake_ffn(qm.layers[42].mlp, _seed_sv_spec(hidden))
        _bake_ffn(qm.layers[43].mlp, _seed_scaled_spec(hidden, 0))
        sd_trip = _seed_requant_triples()
        _bake_ffn(qm.layers[44].mlp, _requant_s1_spec(hidden, sd_trip[:1]))
        _bake_ffn(qm.layers[45].mlp, _requant_s2_spec(hidden, sd_trip[:1], SEED_RESIDUE_SRCS))
        bake_val_gather(qm.layers[46].self_attn,
                        [(L.SVG, _tag_lane("SINKC"), L.SV)])
        _bake_ffn(qm.layers[48].mlp, _seed_scaled_spec(hidden, 1))
        _bake_ffn(qm.layers[49].mlp, _requant_s1_spec(hidden, sd_trip[1:2]))
        _bake_ffn(qm.layers[50].mlp, _requant_s2_spec(hidden, sd_trip[1:2], SEED_RESIDUE_SRCS))
        _bake_ffn(qm.layers[51].mlp, _seed_scaled_spec(hidden, 2))
        _bake_ffn(qm.layers[52].mlp, _requant_s1_spec(hidden, sd_trip[2:3]))
        _bake_ffn(qm.layers[53].mlp, _requant_s2_spec(hidden, sd_trip[2:3], SEED_RESIDUE_SRCS))
        _bake_ffn(qm.layers[54].mlp, _seed_scaled_spec(hidden, 3))
        _bake_ffn(qm.layers[55].mlp, _requant_s1_spec(hidden, sd_trip[3:]))
        _bake_ffn(qm.layers[56].mlp, _requant_s2_spec(hidden, sd_trip[3:], SEED_RESIDUE_SRCS))
        # Newton A (b*X0): L57 products | L58 tot | L59/60 carry | L61/62 req
        _bake_ffn(qm.layers[57].mlp, _a_products_spec(hidden))
        _bake_ffn(qm.layers[58].mlp, _a_tot_spec(hidden))
        _bake_ffn(qm.layers[59].mlp, _a_carry_spec(hidden, range(0, 9)))
        _bake_ffn(qm.layers[60].mlp, _a_carry_spec(hidden, range(9, 18)))
        ac_trip = _a_requant_triples()
        _bake_ffn(qm.layers[61].mlp, _requant_s1_spec(hidden, ac_trip[:10]))
        _bake_ffn(qm.layers[62].mlp, _requant_s2_spec(hidden, ac_trip[:10]))
        _bake_ffn(qm.layers[63].mlp, _requant_s1_spec(hidden, ac_trip[10:]))
        _bake_ffn(qm.layers[64].mlp, _with_reset(
            _requant_s2_spec(hidden, ac_trip[10:]), range(L.CVAL, L.CVAL + 18)))
        # Complement: L65 AC-consumer gathers | L66 tot | L67 floor | L68 nib |
        # L69 comp | L70/71 req
        bake_gather_heads(qm.layers[65].self_attn,
                          [(L.CVAL + k, _tag_lane(f"AC{k-1}")) for k in range(1, 11)])
        _bake_ffn(qm.layers[66].mlp, _cn_tot_spec(hidden))
        _bake_ffn(qm.layers[67].mlp, _cn_floor_spec(hidden))
        _bake_ffn(qm.layers[68].mlp, _cn_nib_spec(hidden))
        _bake_ffn(qm.layers[69].mlp, _cn_comp_spec(hidden))
        cn_trip = _cn_requant_triples()
        _bake_ffn(qm.layers[70].mlp, _requant_s1_spec(hidden, cn_trip))
        _bake_ffn(qm.layers[71].mlp, _requant_s2_spec(hidden, cn_trip))
        # Newton B (X0*C): L72 CNV gathers | L73 BC-consumer gathers |
        # L74 products | L75 tot | L76/77 carry | L78/79 req
        bake_nib_gather_heads(qm.layers[72].self_attn,
                              [(L.CNV + k, _tag_lane(f"CN{k}")) for k in range(11)])
        _bake_ffn(qm.layers[72].mlp, _with_reset(
            _noop_spec(hidden), range(L.CVAL, L.CVAL + 18)))
        bake_gather_heads(qm.layers[73].self_attn,
                          [(L.CVAL + j, _tag_lane(f"BC{j+9}")) for j in range(11)])
        _bake_ffn(qm.layers[74].mlp, _b_products_spec(hidden))
        _bake_ffn(qm.layers[75].mlp, _b_tot_spec(hidden))
        _bake_ffn(qm.layers[76].mlp, _b_carry_spec(hidden, range(0, 10)))
        _bake_ffn(qm.layers[77].mlp, _b_carry_spec(hidden, range(10, 20)))
        bc_trip = _b_requant_triples()
        _bake_ffn(qm.layers[78].mlp, _requant_s1_spec(hidden, bc_trip[:11]))
        _bake_ffn(qm.layers[79].mlp, _requant_s2_spec(hidden, bc_trip[:11]))
        _bake_ffn(qm.layers[80].mlp, _requant_s1_spec(hidden, bc_trip[11:]))
        _bake_ffn(qm.layers[81].mlp, _requant_s2_spec(hidden, bc_trip[11:]))
        # X2 = (X0*C)>>40: L82 tot | L83 floor | L84 nib | L85/86 req
        _bake_ffn(qm.layers[82].mlp, _x2_tot_spec(hidden))
        _bake_ffn(qm.layers[83].mlp, _x2_floor_spec(hidden))
        _bake_ffn(qm.layers[84].mlp, _x2_nib_spec(hidden))
        x2_trip = _x2_requant_triples()
        _bake_ffn(qm.layers[85].mlp, _requant_s1_spec(hidden, x2_trip))
        _bake_ffn(qm.layers[86].mlp, _requant_s2_spec(hidden, x2_trip))
    return model.requires_grad_(False)


# --------------------------------------------------------------- driver ----
def frame_tokens(a: int, b: int) -> List[int]:
    a &= MASK32
    b &= MASK32
    t = [MARK_ID["PC_M"]] + [fam_token(f"FILL{j}", 0) for j in range(4)]
    t += [MARK_ID["AX_M"]] + [fam_token(f"AXB{j}", (b >> (8 * j)) & 0xFF)
                              for j in range(4)]
    t += [MARK_ID["SP_M"]] + [fam_token(f"FILL{j}", 0) for j in range(4)]
    t += [MARK_ID["BP_M"]] + [fam_token(f"FILL{j}", 0) for j in range(4)]
    t += [MARK_ID["STK_M"]] + [fam_token(f"STKB{j}", (a >> (8 * j)) & 0xFF)
                               for j in range(4)]
    t += [MARK_ID["MEM_M"]] + [fam_token(f"FILL{j % 4}", 0) for j in range(8)]
    t += [MARK_ID["STEP_END"]]
    assert len(t) == FRAME_LEN
    return t


@torch.inference_mode()
def run_ar(model, prompt: torch.Tensor, n_new: int, guard=None):
    """Batched greedy decode: the PLAIN HF loop (input_ids only, KV cache, argmax)."""
    ids = prompt
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    if guard is not None:
        guard(out)
    cache = out.past_key_values
    emitted = [out.logits[:, -1].argmax(-1)]
    for _ in range(n_new - 1):
        nxt = emitted[-1][:, None]
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        if guard is not None:
            guard(out)
        emitted.append(out.logits[:, -1].argmax(-1))
    return torch.stack(emitted, 1), cache


def run_ar_checked(model, prompt, n_new):
    """Check the real model input contract and distinguish calls from sequence tokens."""
    contract = {"physical_forward_calls": 0, "batch_size": prompt.shape[0],
                "prefill_tokens_per_sequence": prompt.shape[1],
                "emitted_tokens_per_sequence": n_new,
                "total_emitted_sequence_tokens": prompt.shape[0]*n_new,
                "token_only": True, "custom_mask": False, "host_reciprocal": False}

    def check(module, positional, kwargs):
        assert not positional
        assert set(kwargs) <= {"input_ids", "past_key_values", "use_cache", "logits_to_keep"}
        ids = kwargs["input_ids"]
        assert ids.dtype == torch.int64 and ids.ndim == 2
        expected = prompt.shape[1] if contract["physical_forward_calls"] == 0 else 1
        assert ids.shape == (prompt.shape[0], expected)
        assert kwargs["use_cache"] is True
        contract["physical_forward_calls"] += 1

    hook = model.register_forward_pre_hook(check, with_kwargs=True)
    try:
        emitted, _ = run_ar(model, prompt, n_new=n_new)
    finally:
        hook.remove()
    assert contract["physical_forward_calls"] == n_new
    return emitted, contract


# ---------------------------------------------------------- substrate ----
def stage_substrate(ncases=64, verbose=True):
    import torch
    torch.manual_seed(0)
    model = build_model(n_layers=88)
    rng = np.random.default_rng(0)
    bs = [1, 2, 0x100, 0x10000, 0x1000000, 0xFF000000, 0xFFFFFF00, 0xFFFFFFFF,
          0x00FF0000, 0x0F0F0F0F] + [int(rng.integers(1, 2 ** 32)) for _ in range(ncases)]
    bs = sorted(set(bs))
    as_ = [0, 1, MASK32] + [int(rng.integers(0, 2 ** 32)) for _ in range(len(bs) - 3)]
    prompts = torch.tensor([[T_BOS] + frame_tokens(a, b) for a, b in zip(as_, bs)])

    emitted, _ = run_ar(model, prompts, n_new=12)
    ok_bp, ok_ext = 0, 0
    for i, b in enumerate(bs):
        e = emitted[i].tolist()
        if e[0] != MARK_ID["EXT"]:
            continue
        ok_ext += 1
        bpm1 = (b - 1) & MASK32
        got = [e[1 + k] - FAM_BASE[f"RECIP{k}"] for k in range(4)]
        want = [(bpm1 >> (8 * k)) & 0xFF for k in range(4)]
        if got == want:
            ok_bp += 1
        elif verbose and ok_bp < 4:
            print(f"  b={b:#010x}: b-1 want={want} got={got}")
    ok_rq, worst_rq = 0, 0.0
    for i, b in enumerate(bs):
        e = emitted[i].tolist()
        if e[5] != MARK_ID["SINKC"]:
            continue
        try:
            rqb = [e[6 + (5 - k)] - FAM_BASE[f"RQB{k}"] for k in range(6)]
        except KeyError:
            continue
        rq_int = sum(v << (8 * k) for k, v in enumerate(rqb))
        want = 1 << 40 if b == 1 else round((1 << 40) / b)
        err = abs(rq_int - want) / max(want, 1)
        worst_rq = max(worst_rq, err)
        if err < 2 ** -22:
            ok_rq += 1   # BLOCKED: the fp32 scalar->byte decompose wall (see doc)
        elif ok_rq + ok_bp < 8:
            print(f"  b={b:#010x}: Rq want {want:#x} got {rq_int:#x} rel-err {err:.2e}")
    n = len(bs)
    print(f"          Rq bytes {ok_rq}/{n} (worst rel err {worst_rq:.2e})")
    seq = torch.cat([prompts, emitted], 1)
    ok_sinkc = 0
    with torch.no_grad():
        hs = model(input_ids=seq, use_cache=False,
                   output_hidden_states=True).hidden_states
    sink_pos = 1 + FRAME_LEN + 5     # EXT(1) + 4 RECIP + SINKC
    h_sink = hs[-1][torch.arange(len(bs)), sink_pos]
    worst_r = 0.0
    for i, b in enumerate(bs):
        if emitted[i, 5].item() != MARK_ID["SINKC"]:
            continue
        ok_sinkc += 1
        r = float(h_sink[i, L.RSCALAR])
        want = 1.0 / b
        worst_r = max(worst_r, abs(r - want) / want)
    n = len(bs)
    print(f"substrate: EXT {ok_ext}/{n}  b-1 {ok_bp}/{n}  SINKC {ok_sinkc}/{n}"
          f"  worst |r-1/b|/(1/b) = {worst_r:.3e}")
    return ok_ext == n and ok_bp == n and ok_sinkc == n and worst_r < 1e-5
    # (Rq decompose is a documented BLOCKER: measured, see AUTONOMOUS_DIVIDE_05B.md)


def stage_multiply(ncases=64, verbose=True):
    """Isolated M1 multiply gate: teacher-force the correct b-1 RECIP and Rq RQB
    tokens (isolating the multiply from the decompose wall), then verify the 10
    emitted M1C limbs == the exact a*Rq product limbs (Python-int reference)."""
    import torch
    torch.manual_seed(0)
    model = build_model(n_layers=88)
    rng = np.random.default_rng(7)
    bs = [1, 2, 3, 0x100, 0xFFFF, 0x10000, 0xFFFFFFFF, 0x80000000] + \
        [int(rng.integers(1, 2 ** 32)) for _ in range(ncases)]
    bs = sorted(set(bs))
    as_ = [0, 1, MASK32, 0x7FFFFFFF] + [int(rng.integers(0, 2 ** 32))
                                        for _ in range(len(bs) - 4)]
    prompts = []
    meta = []
    for a, b in zip(as_, bs):
        rq = (1 << 40) // b
        ids = [T_BOS] + frame_tokens(a, b) + [MARK_ID["EXT"]]
        bpm1 = (b - 1) & MASK32
        ids += [fam_token(f"RECIP{k}", (bpm1 >> (8 * k)) & 0xFF) for k in range(4)]
        ids += [MARK_ID["SINKC"]]
        ids += [fam_token(f"RQB{k}", (rq >> (8 * k)) & 0xFF)
                for k in (5, 4, 3, 2, 1, 0)]
        prompts.append(ids)
        meta.append((a, rq))
    prompts = torch.tensor(prompts)
    emitted, _ = run_ar(model, prompts, n_new=37)   # CW0..17 + Z0..17 + ZEND
    ok = 0
    fails = []
    for row, (a, rq) in enumerate(meta):
        e = emitted[row].tolist()
        prod = a * rq
        good, got = True, []
        for k in range(18):
            tok = e[18 + k]                          # Z_k token
            if not (FAM_BASE[f"Z{k}"] <= tok < FAM_BASE[f"Z{k}"] + 256):
                good = False
                break
            got.append(tok - FAM_BASE[f"Z{k}"])
        # nibble 18 = the CW17 token's value mod 16 (the final overflow)
        if good:
            got.append(e[17] & 15)
        want = [(prod >> (4 * k)) & 15 for k in range(19)]
        if good and got == want:
            ok += 1
        elif len(fails) < 4:
            fails.append((hex(a), hex(rq), want[:10], got[:10], e[:3]))
    n = len(meta)
    print(f"carry-chain multiply: {ok}/{n} full 19-nibble products byte-exact")
    for f in fails:
        print("  FAIL a=%s Rq=%s want[:10]=%s got[:10]=%s first=%s" % f)
    return ok == n


def stage_seed(ncases=64, verbose=True):
    """Seed diagnostic: count errors <=1024 absolute units, not a division gate.

    Relative reciprocal error is abs(seed / (2^32/b) - 1), not abs_error/2^32.
    Fractional byte extraction remains a limitation; use the Newton trace audit
    for the separately measured arithmetic and reciprocal quality gates.
    """
    import torch
    torch.manual_seed(0)
    model = build_model(n_layers=88)
    rng = np.random.default_rng(11)
    bs = [1, 2, 3, 7, 11, 13, 0x100, 0x101, 0xFFFF, 0x10000, 0xFFFFFFFF, 0x80000000, 0x00FF0000] + \
        [int(rng.integers(1, 2 ** 32)) for _ in range(ncases)]
    bs = sorted(set(bs))
    as_ = [0] * len(bs)
    prompts = torch.tensor([[T_BOS] + frame_tokens(a, b) for a, b in zip(as_, bs)])
    emitted, _ = run_ar(model, prompts, n_new=10)  # EXT RECIP*4 SINKC SD3..SD0
    ok, worst, worst_relative = 0, 0.0, 0.0
    fails = []
    for i, b in enumerate(bs):
        e = emitted[i].tolist()
        if e[5] != MARK_ID["SINKC"]:
            continue
        if any(not 0 <= e[6+j] - FAM_BASE[f"SD{3-j}"] < 256 for j in range(4)):
            continue
        x0 = ((e[6] - FAM_BASE["SD3"]) << 24) + \
             ((e[7] - FAM_BASE["SD2"]) << 16) + \
             ((e[8] - FAM_BASE["SD1"]) << 8) + (e[9] - FAM_BASE["SD0"])
        want = (1 << 32) / b
        err = abs(x0 - want)
        worst = max(worst, err)
        worst_relative = max(worst_relative, err / want)
        if err <= 1024:
            ok += 1
        elif len(fails) < 4:
            fails.append((hex(b), round(want, 1), x0, round(err, 1)))
    n = len(bs)
    print(f"seed diagnostic: {ok}/{n} within 1024 absolute units of 2^32/b; "
          f"worst absolute {worst:.2e}, relative {worst_relative:.2e}")
    for f in fails:
        print("  FAIL b=%s want=%s got=%s abserr=%s" % f)
    return ok == n


def _reference_newton_tokens(b, x0, ordinal=0):
    """Read-only post-generation oracle for the sixty tokens of one iteration."""
    def product_carries(left, right, nleft, nright, count):
        carry = 0
        for k in range(count):
            column = sum(((left >> (4*i)) & 15) * ((right >> (4*(k-i))) & 15)
                         for i in range(nleft) if 0 <= k-i < nright)
            carry = (column + carry) >> 4
            yield carry

    expected = [fam_token(f"AC{k}", carry)
                for k, carry in enumerate(product_carries(b, x0, 8, 10, 18))]
    product = b * x0
    borrow = 0
    for k in range(11):
        delta = (2 if k == 10 else 0) - ((product >> (4*k)) & 15) - borrow
        borrow = int(delta < 0)
        expected.append(fam_token(f"CN{k}", (delta & 15) + 16*borrow))
    complement = ((1 << 41) - product) & ((1 << 44) - 1)
    expected += [fam_token(f"BC{k}", carry)
                 for k, carry in enumerate(product_carries(x0, complement, 10, 11, 20))]
    expected_x2 = (x0 * complement) >> 40
    expected += [fam_token(f"X2N{k}", ((expected_x2 >> (4*k)) & 15) + 16*ordinal)
                 for k in range(11)]
    return expected, expected_x2


def audit_newton_trace(emitted, b):
    """Read-only integer oracle AFTER generation, never fed back to the model."""
    e = list(emitted)
    if len(e) != 70:
        return {"b": b, "arithmetic_exact": False, "first_error": "expected 70 tokens"}
    expected = [MARK_ID["EXT"]] + [fam_token(f"RECIP{k}", ((b - 1) >> (8*k)) & 255)
                                              for k in range(4)] + [MARK_ID["SINKC"]]
    seed_values = [e[6+j] - FAM_BASE[f"SD{3-j}"] for j in range(4)]
    if any(not 0 <= value < 256 for value in seed_values):
        return {"b": b, "arithmetic_exact": False, "first_error": "seed token family"}
    expected += e[6:10]  # Audit arithmetic from the seed actually emitted.
    seed = sum(value << (8*(3-j)) for j, value in enumerate(seed_values))
    iteration, expected_x2 = _reference_newton_tokens(b, seed << 8)
    expected += iteration
    mismatch = next((j for j, (got, want) in enumerate(zip(e, expected)) if got != want), None)
    x2_values = [e[59+j] - FAM_BASE[f"X2N{j}"] for j in range(11)]
    x2 = sum(value << (4*j) for j, value in enumerate(x2_values)) \
        if all(0 <= value < 16 for value in x2_values) else None
    want = (1 << 40) // b if b else None
    return {"b": b, "seed": seed, "seed_absolute_error": seed - (1 << 32) / b if b else None,
            "arithmetic_exact": mismatch is None and len(e) == 70,
            "first_error": None if mismatch is None else
                {"offset": mismatch, "got_token": e[mismatch], "expected_token": expected[mismatch]},
            "expected_newton_x2": expected_x2, "x2": x2, "floor_2pow40_over_b": want,
            "reciprocal_absolute_error": None if x2 is None or want is None else abs(x2-want),
            "within_one": x2 is not None and want is not None and abs(x2-want) <= 1}


def _model_shape(model):
    cfg = model.config
    shape = {key: getattr(cfg, key) for key in
             ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
              "num_key_value_heads", "head_dim", "vocab_size", "rope_theta", "tie_word_embeddings")}
    expected = {"num_hidden_layers": 24, "hidden_size": 896, "intermediate_size": 4864,
                "num_attention_heads": 14, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 151936,
                "rope_theta": 1e6, "tie_word_embeddings": True}
    return {"layers": cfg.num_hidden_layers, "shape": shape,
            "original_24_layer_config": shape == expected,
            "parameters": sum(p.numel() for p in model.parameters()),
            "model_class": type(model).__name__, "dtype": str(next(model.parameters()).dtype),
            "tied_embedding_storage": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
            "compiled_ffn_units": [layer.mlp._compiled_units for layer in model.model.layers],
            "residual_channels_used": L.D_used}


def stage_newton(ncases=0, verbose=True, device="cpu", report_path=None):
    """Measure exact emitted-token Newton arithmetic and reciprocal accuracy separately.

    A rounded 32-bit seed does NOT guarantee +/-1 after one iteration.
    Even an ideal seed for b=0xa0000000 yields 384 instead of floor(...)=409.
    """
    torch.manual_seed(0)
    model = build_model(n_layers=88).to(device)
    rng = np.random.default_rng(23)
    bs = [1, 2, 3, 5, 7, 11, 13, 0x100, 0x101, 0xFFFF, 0x10000, 0xFFFFFFFF, 0x80000000,
          0xA0000000, 0x00FF0000, 0x0F0F0F0F] + [int(rng.integers(1, 2 ** 32))
                                     for _ in range(ncases)]
    bs = sorted(set(bs))
    prompts = torch.tensor([[T_BOS] + frame_tokens(0, b) for b in bs], device=device)
    # EXT RECIP0-3 SINKC SD3..0 AC0..17 CN0..10 BC0..19 X2N0..10 = 70 tokens.
    emitted, _ = run_ar(model, prompts, n_new=70)
    cases = [audit_newton_trace(e, b) for e, b in zip(emitted.tolist(), bs)]
    n = len(bs)
    exact = sum(case["arithmetic_exact"] for case in cases)
    accurate = sum(case.get("within_one", False) for case in cases)
    report = {**_model_shape(model),
              "input_ids_only": True, "tokens_generated": 70, "cases": cases,
              "arithmetic_exact": exact, "reciprocal_within_one": accurate, "total": n,
              "full_divmod_implemented": False}
    print(f"newton: arithmetic exact {exact}/{n}; reciprocal within one {accurate}/{n}", flush=True)
    for case in cases:
        if not case["arithmetic_exact"] or not case.get("within_one", False):
            print(json.dumps(case, sort_keys=True), flush=True)
    if report_path:
        with open(report_path, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return exact == accurate == n


def audit_newton_iterations(emitted, b, iterations):
    """Audit every arithmetic token, ordinal, and the emitted stop token."""
    e = list(emitted)
    first = audit_newton_trace(e[:70], b)
    size = 11 + 60*iterations
    if len(e) != size or first.get("x2") is None:
        return {"b": b, "arithmetic_exact": False, "within_one": False,
                "first_error": first["first_error"] or f"expected {size} tokens"}
    error = first["first_error"]
    checks = [{"ordinal": 0, "arithmetic_exact": first["arithmetic_exact"],
               "value": first["x2"], "expected_value": first["expected_newton_x2"]}]
    value = first["x2"]
    for ordinal in range(1, iterations):
        offset = 10 + 60*ordinal
        if value is None:
            break
        expected, want_value = _reference_newton_tokens(b, value, ordinal)
        mismatch = next((j for j, (got, want) in enumerate(zip(e[offset:offset+60], expected))
                         if got != want), None)
        if error is None and mismatch is not None:
            error = {"offset": offset+mismatch, "got_token": e[offset+mismatch],
                     "expected_token": expected[mismatch]}
        values = [e[offset+49+j] - FAM_BASE[f"X2N{j}"] - 16*ordinal for j in range(11)]
        value = sum(nibble << (4*j) for j, nibble in enumerate(values)) \
            if all(0 <= nibble < 16 for nibble in values) else None
        checks.append({"ordinal": ordinal, "arithmetic_exact": mismatch is None,
                       "value": value, "expected_value": want_value})
    stopped = e[-1] == fam_token("A0M", 0)
    if error is None and not stopped:
        error = {"offset": size-1, "got_token": e[-1], "expected_token": fam_token("A0M", 0)}
    want = (1 << 40) // b if b else None
    return {"b": b, "seed": first["seed"], "iterations": checks,
            "stop_token_exact": stopped,
            "arithmetic_exact": error is None and len(checks) == iterations,
            "first_error": error, "reciprocal": value,
            "floor_2pow40_over_b": want,
            "reciprocal_absolute_error": None if value is None or want is None else abs(value-want),
            "within_one": value is not None and want is not None and abs(value-want) <= 1}


def stage_newton2(ncases=0, verbose=True, device="cpu", report_path=None, iterations=2):
    """Bounded multi-iteration token audit, with actual shape and stop validation."""
    torch.manual_seed(0)
    model = build_model_consolidated(iterations=iterations).to(device)
    rng = np.random.default_rng(41)
    bs = [1, 2, 3, 5, 7, 11, 13, 0x100, 0x101, 0xFFFF, 0x10000, 0xFFFFFFFF,
          0x80000000, 0xA0000000, 0x00FF0000, 0x0F0F0F0F] + \
        [int(rng.integers(1, 2 ** 32)) for _ in range(ncases)]
    boundary = (1 << 33) // 3  # 2^32/b is near 1.5: the worst rounded-seed basin.
    bs = sorted(set(bs + [boundary-1, boundary, boundary+1]))
    prompts = torch.tensor([[T_BOS] + frame_tokens(0, b) for b in bs], device=device)
    size = 11 + 60*iterations
    emitted, contract = run_ar_checked(model, prompts, size)
    cases = [audit_newton_iterations(e, b, iterations) for e, b in zip(emitted.tolist(), bs)]
    n = len(bs)
    exact = sum(case["arithmetic_exact"] for case in cases)
    accurate = sum(case["within_one"] for case in cases)
    report = {**_model_shape(model), "input_ids_only": True, "tokens_generated": size,
              "newton_iterations": iterations, "input_contract": contract,
              "cases": cases, "arithmetic_exact": exact, "reciprocal_within_one": accurate,
              "total": n, "full_divmod_implemented": False}
    print(f"newton{iterations}: arithmetic exact {exact}/{n}; reciprocal within one {accurate}/{n}", flush=True)
    for case in cases:
        if not case["arithmetic_exact"] or not case["within_one"]:
            print(json.dumps(case, sort_keys=True), flush=True)
    if report_path:
        with open(report_path, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return exact == accurate == n


def _reference_divmod_extension(a, b, reciprocal):
    """Post-generation integer oracle; never supplied to the causal model."""
    def carries(left, right, nleft, nright, count):
        carry = 0
        for k in range(count):
            total = sum(((left >> (4*i)) & 15) * ((right >> (4*(k-i))) & 15)
                        for i in range(nleft) if 0 <= k-i < nright)
            carry = (total+carry) >> 4
            yield carry

    expected = [fam_token(f"CW{k}", carry)
                for k, carry in enumerate(carries(a, reciprocal, 8, 11, 18))]
    qhi = (a*reciprocal) >> 40
    expected += [fam_token(f"QHI{k}", (qhi >> (4*k)) & 15) for k in range(8)]
    product = qhi*b
    expected += [fam_token(f"GC{k}", carry)
                 for k, carry in enumerate(carries(qhi, b, 8, 8, 8))]
    borrow = 0
    for k in range(8):
        delta = ((a >> (4*k)) & 15) - ((product >> (4*k)) & 15) - borrow
        borrow = int(delta < 0)
        expected.append(fam_token(f"RN{k}", (delta & 15)+16*borrow))
    raw = (a-product) & MASK32
    borrow = 0
    for k in range(8):
        delta = ((raw >> (4*k)) & 15) - ((b >> (4*k)) & 15) - borrow
        borrow = int(delta < 0)
        expected.append(fam_token(f"Z{k}", (delta & 15)+16*borrow))
    correction = int(borrow == 0)
    quotient = (qhi+correction) & MASK32 if b else 0
    remainder = (raw-correction*b) & MASK32 if b else 0
    expected += [fam_token(f"QB{k}", (quotient >> (8*k)) & 255) for k in range(4)]
    expected += [fam_token(f"RB{k}", (remainder >> (8*k)) & 255) for k in range(4)]
    expected.append(MARK_ID["DIVEND"])
    return expected, {"quotient_estimate": qhi, "raw_remainder": raw, "correction": correction,
                      "correction_bound_holds": b == 0 or qhi <= a//b <= qhi+1}


def audit_divmod_trace(emitted, a, b):
    e = list(emitted)
    prefix = audit_newton_iterations(e[:191], b, 3)
    if len(e) != 250 or prefix.get("reciprocal") is None:
        return {"a": a, "b": b, "arithmetic_exact": False, "divmod_exact": False,
                "first_error": prefix["first_error"] or "expected 250 tokens"}
    expected, bounds = _reference_divmod_extension(a, b, prefix["reciprocal"])
    mismatch = next((j for j, (got, want) in enumerate(zip(e[191:], expected)) if got != want), None)
    error = prefix["first_error"]
    if error is None and mismatch is not None:
        error = {"offset": 191+mismatch, "got_token": e[191+mismatch],
                 "expected_token": expected[mismatch]}
    qs = [e[241+k]-FAM_BASE[f"QB{k}"] for k in range(4)]
    rs = [e[245+k]-FAM_BASE[f"RB{k}"] for k in range(4)]
    quotient = sum(value << (8*k) for k, value in enumerate(qs)) if all(0 <= v < 256 for v in qs) else None
    remainder = sum(value << (8*k) for k, value in enumerate(rs)) if all(0 <= v < 256 for v in rs) else None
    wantq, wantr = (a//b, a % b) if b else (0, 0)
    return {"a": a, "b": b, **bounds, "reciprocal": prefix["reciprocal"],
            "reciprocal_trace_exact": prefix["arithmetic_exact"],
            "reciprocal_within_one": prefix["within_one"] if b else None,
            "arithmetic_exact": error is None, "first_error": error,
            "quotient": quotient, "remainder": remainder,
            "expected_quotient": wantq, "expected_remainder": wantr,
            "divmod_exact": quotient == wantq and remainder == wantr,
            "stop_token_exact": e[-1] == MARK_ID["DIVEND"]}


def stage_divmod(ncases=0, device="cpu", report_path=None):
    """Bounded full unsigned DIV/MOD, including canonical zero-divisor behavior."""
    import resource
    import time
    started = time.monotonic()
    model = build_model_consolidated(full_divmod=True).to(device)
    pairs = [(0, 0), (1, 0), (MASK32, 0), (0, 1), (1, 1), (255, 1), (65535, 1),
             (0xFFFFFF, 1), (MASK32, 1), (0, 2), (1, 2), (2, 2), (3, 2),
             (MASK32, 2), (MASK32, 3), (MASK32, 7), (MASK32, 11), (MASK32, 13),
             (MASK32, 255), (MASK32, 256), (MASK32, 257), (MASK32, 65535),
             (MASK32, 65536), (MASK32, 0x80000000), (0x80000000, 0x80000000),
             (0x7FFFFFFF, 0x80000000), (MASK32, MASK32), (MASK32-1, MASK32),
             (0x12345678, 0x10101), (0xDEADBEEF, 257)]
    boundary = (1 << 33)//3
    pairs += [(MASK32, boundary+offset) for offset in (-1, 0, 1)]
    # Exact multiples and adjacent values exercise correction and byte carries.
    pairs += [(b*q+delta, b) for b, q in ((3, 255), (7, 65535), (257, 65535), (65535, 255))
              for delta in (-1, 0, 1)]
    rng = np.random.default_rng(93)
    pairs += [(int(rng.integers(0, 1 << 32)),
               int(rng.integers(1, (1 << 32) if j % 2 == 0 else (1 << 16))))
              for j in range(ncases)]
    prompts = torch.tensor([[T_BOS]+frame_tokens(a, b) for a, b in pairs], device=device)
    emitted, contract = run_ar_checked(model, prompts, 250)
    elapsed = time.monotonic()-started
    traces = emitted.tolist()
    cases = [{**audit_divmod_trace(e, a, b), "emitted_tokens": e}
             for e, (a, b) in zip(traces, pairs)]
    exact = sum(case["arithmetic_exact"] for case in cases)
    divmod_exact = sum(case["divmod_exact"] for case in cases)
    n = len(cases)
    report = {**_model_shape(model), "input_contract": contract, "cases": cases,
              "arithmetic_exact": exact, "divmod_exact": divmod_exact, "total": n,
              "full_divmod_implemented": True, "vm_composition": False,
              "resources": {"build_and_generation_seconds": elapsed,
                            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                            if str(device).startswith("cuda") else None},
              "zero_divisor_semantics": "quotient=0, remainder=0 (c4_min/isa.py DIV and MOD)"}
    print(f"divmod: arithmetic exact {exact}/{n}; quotient/remainder byte-exact {divmod_exact}/{n}", flush=True)
    for case in cases:
        if not case["arithmetic_exact"] or not case["divmod_exact"]:
            print(json.dumps({key: value for key, value in case.items()
                              if key != "emitted_tokens"}, sort_keys=True), flush=True)
    if report_path:
        with open(report_path, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return exact == divmod_exact == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["substrate", "seed", "multiply", "newton",
                                        "newton2", "newton3", "divmod"], default="substrate")
    ap.add_argument("--ncases", type=int, default=0, help="Extra random cases beyond the fixed edge cases")
    ap.add_argument("--device", default="cpu", help="Audit device; select a healthy GPU explicitly")
    ap.add_argument("--report", help="Write the arithmetic audit JSON")
    args = ap.parse_args()
    if args.stage == "divmod":
        ok = stage_divmod(ncases=args.ncases, device=args.device, report_path=args.report)
        print("DIVMOD", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.stage in ("newton2", "newton3"):
        ok = stage_newton2(ncases=args.ncases, device=args.device, report_path=args.report,
                           iterations=int(args.stage[-1]))
        print(args.stage.upper(), "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.stage == "newton":
        ok = stage_newton(ncases=args.ncases, device=args.device, report_path=args.report)
        print("NEWTON", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.stage == "seed":
        ok = stage_seed()
        print("SEED", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.stage == "multiply":
        ok = stage_multiply()
        print("MULTIPLY", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if args.stage == "substrate":
        ok = stage_substrate()
        print("SUBSTRATE", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)




# --------------------------------------------------- integer limb mul ----
def _m1_tokval_products_spec(dim):
    """LIMBTOK (own token's byte value) + the per-column product sums:
    the unit for pair (i, j) writes column (i+j)'s band TCA[2c+tgt]; products
    fire at every position but each column reads only its own lanes, so no
    gating is needed (all arithmetic position-local)."""
    spec = _empty(dim, 8)
    u = 0
    val_gate = {L.BYTE + v: float(v) for v in range(256)}
    u = _ident(spec, u, val_gate, L.LIMBTOK, 1.0)
    for i in range(4):
        for j in range(6):
            for tgt in (0, 1):
                c = i + j + tgt
                if c < 9:
                    u = _mul_gate(spec, u, L.AV + i, L.RQV + j,
                                  L.TCA + 2 * c + tgt, 1.0 / 60.0)
    return _truncate(spec, u)


def _m1_emit_pos(c):
    """The family of the position that EMITS M1C_c (its own token = limb c-1)."""
    return "RQB0" if c == 0 else f"M1C{c-1}"


def _m1_carry_spec(dim):
    """TOT_c = TCA[2c] + (TCA[2c+1] - own_prev_limb)/256 (the own input token at
    M1C_c IS column c-1's emitted limb; column 0 has no TC1 pairs and no
    subtraction -- gated on its tag)."""
    spec = _empty(dim, 8)
    u = 0
    for c in range(9):
        tagk = _tag_lane(_m1_emit_pos(c))
        u = _mul_gate(spec, u, tagk, L.TCA + 2 * c, L.TOT, 1.0 / 60.0)
        if c >= 1:
            u = _mul_gate(spec, u, tagk, L.TCA + 2 * c + 1, L.TOT,
                          (1.0 / 256.0) / 60.0)
            u = _mul_gate(spec, u, tagk, L.LIMBTOK, L.TOT,
                          -(1.0 / 256.0) / 60.0)
    return _truncate(spec, u)


def _m1_floor_spec(dim, cols):
    """FTOT = floor(TOT/256) for the given columns (thresholds 256k-0.5: exactly
    +-0.5 from every integer, so the clamps are exactly binary)."""
    spec = _empty(dim, 8)
    u = 0
    tcnt = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4, 5: 4, 6: 3, 7: 2, 8: 1}
    for c in cols:
        g = {_tag_lane(_m1_emit_pos(c)): 1.0}
        kmax = (65025 * tcnt[c] + 1100) // 256 + 1
        for k in range(1, kmax + 1):
            u = _clamp_ge(spec, u, {L.TOT: 1.0}, 256 * k - 0.5, g, L.FTOT, 1.0)
    return _truncate(spec, u)


def _m1_limb_spec(dim):
    """LIMB = TOT - 256*FTOT  (exact mod-256; FTOT from the prior layer)."""
    spec = _empty(dim, 8)
    u = 0
    for c in range(9):
        tagk = _tag_lane(_m1_emit_pos(c))
        u = _mul_gate(spec, u, tagk, L.TOT, L.LIMB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.FTOT, L.LIMB, -256.0 / 60.0)
    return _truncate(spec, u)


def _m1_requant_triples():
    t = [("RQB0", L.LIMB, "M1C0")]
    for c in range(8):
        t.append((f"M1C{c}", L.LIMB, f"M1C{c+1}"))
    return t




# ------------------------------------------- nibble-column multiply ----
def _nib_decompose(dim):
    """Exact nibble values: hi = floor(byte/16) via 15 clamps; lo = byte - 16*hi
    via two prior-layer products.  Two-layer construction; this is layer A
    (hi) and layer B (lo) is _nib_decompose_lo."""
    spec = _empty(dim, 8)
    u = 0
    for src, dst, nbytes in ((L.AV, L.ANIB, 4), (L.BV, L.BNIB, 4),
                             (L.XV, L.SDN, 4)):
        for b in range(nbytes):
            for k in range(1, 16):
                u = _clamp_ge(spec, u, {src + b: 1.0}, 16 * k - 0.5,
                              {L.ONE: 1.0}, dst + 2 * b + 1, 1.0)
    return _truncate(spec, u)


def _nib_decompose_lo(dim):
    """lo nibble = byte - 16*hi (hi from layer A)."""
    spec = _empty(dim, 8)
    u = 0
    for src, dst, nbytes in ((L.AV, L.ANIB, 4), (L.BV, L.BNIB, 4),
                             (L.XV, L.SDN, 4)):
        for b in range(nbytes):
            u = _mul_gate(spec, u, L.ONE, src + b, dst + 2 * b, 1.0 / 60.0)
            u = _mul_gate(spec, u, L.ONE, dst + 2 * b + 1, dst + 2 * b,
                          -16.0 / 60.0)
    return _truncate(spec, u)


def _nib_products_spec(dim):
    """NTCA[c] = sum_{i+j=c} a_i*Rq_j (+ CIN: the own token's byte value,
    a linear one-hot read, for the NEXT layer's carry term)."""
    spec = _empty(dim, 8)
    u = 0
    val_gate = {L.BYTE + v: float(v) for v in range(256)}
    u = _ident(spec, u, val_gate, L.CIN, 1.0)
    for i in range(8):
        for j in range(11):
            c = i + j
            u = _mul_gate(spec, u, L.ANIB + i, L.RNIB + j,
                          L.NTCA + c, 1.0 / 60.0)
    return _truncate(spec, u)


def _nib_carry_tot_spec(dim):
    """At the position emitting MC_c: NTOT = NTCA[2c] + (NTCA[2c+1] -
    own_prev_nibble_token)/16  (own token = the nibble emitted at MC_{c-1};
    column 0 has no carry)."""
    spec = _empty(dim, 8)
    u = 0
    # own nibble value from the one-hot: NIBTOK via the BYTE band low lanes
    val_gate = {L.BYTE + v: float(v & 15) for v in range(256)}
    for c in range(19):
        fam = "RQB0" if c == 0 else f"MC{c-1}"
        tagk = _tag_lane(fam)
        u = _mul_gate(spec, u, tagk, L.NTCA + 2 * c, L.NTOT, 1.0 / 60.0)
        if c >= 1:

            u = _mul_gate(spec, u, tagk, L.NIBTOK, L.NTOT, -(1.0 / 16.0) / 60.0)
    return _truncate(spec, u)


def _nib_floor_spec(dim):
    """NFT = floor(NTOT/16) (<= 120 clamps, thresholds 16k-0.5: exact)."""
    spec = _empty(dim, 8)
    u = 0
    for c in range(19):
        g = {_tag_lane("RQB0" if c == 0 else f"MC{c-1}"): 1.0}
        for k in range(1, 121):
            u = _clamp_ge(spec, u, {L.NTOT: 1.0}, 16 * k - 0.5, g, L.NFT, 1.0)
    return _truncate(spec, u)


def _nib_limb_spec(dim):
    """NLIMB = NTOT - 16*NFT  (NFT from the prior layer)."""
    spec = _empty(dim, 8)
    u = 0
    for c in range(19):
        tagk = _tag_lane("RQB0" if c == 0 else f"MC{c-1}")
        u = _mul_gate(spec, u, tagk, L.NTOT, L.NLIMB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.NFT, L.NLIMB, -16.0 / 60.0)
    return _truncate(spec, u)


def _nib_requant_spec(dim):
    """Nibble emission: NH_v = [NLIMB in [v-0.5, v+0.5)] (exact windows on the
    integer-round NLIMB) + the next column's PH lane.  ONE layer."""
    spec = _empty(dim, 8)
    u = 0
    pairs = [("RQB0", "MC0")] + [(f"MC{c}", f"MC{c+1}") for c in range(18)]
    for own, nxt in pairs:
        g = {_tag_lane(own): 1.0}
        for v in range(16):
            u = _clamp_ge(spec, u, {L.NLIMB: 1.0}, v - 0.5, g, L.NH + v, 100.0)
            u = _clamp_ge(spec, u, {L.NLIMB: 1.0}, v + 0.5, g, L.NH + v, -100.0)
        u = _ident(spec, u, g, L.PH + _ph_index(nxt), 1000.0)
    return _truncate(spec, u)




# ---------------------------------------- serial one-product multiply ----
def _serial_addends():
    """Weight-major order of the 88 schoolbook addends (i, j): i = a nibble
    (0..7), j = Rq nibble (0..10), weight k = i + j (0..17)."""
    order = []
    for k in range(18):
        for i in range(8):
            j = k - i
            if 0 <= j <= 10:
                order.append((i, j))
    assert len(order) == 88
    return order


def _serial_pos(t):
    """The family of the position that COMPUTES addend t (its own token carries
    addend t-1's nibble+carry; addend 0 runs at the RQB0 position)."""
    return "RQB0" if t == 0 else f"S{t-1}"


def _serial_products_spec(dim):
    """STCA[t] = a_{i_t} * r_{j_t} (unique unit per t, ungated: the value is
    broadcast-identical at every position; only S_t's lane is read there) +
    CIN = the own token's low nibble (linear one-hot read)."""
    spec = _empty(dim, 8)
    u = 0
    val_gate = {L.BYTE + v: float(v & 15) for v in range(256)}
    u = _ident(spec, u, val_gate, L.CIN, 1.0)
    for t, (i, j) in enumerate(_serial_addends()):
        u = _mul_gate(spec, u, L.ANIB + i, L.RNIB + j, L.STCA + t, 1.0 / 60.0)
    return _truncate(spec, u)


def _serial_tot_spec(dim):
    """SNTOT = STCA[t] + CIN at the position computing addend t (t = 0 has no
    carry-in: the RQB0 token's low nibble is Rq data, not a carry)."""
    spec = _empty(dim, 8)
    u = 0
    for t in range(88):
        tagk = _tag_lane(_serial_pos(t))
        u = _mul_gate(spec, u, tagk, L.STCA + t, L.SNTOT, 1.0 / 60.0)
        if t >= 1:
            u = _mul_gate(spec, u, tagk, L.CIN, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _serial_floor_spec(dim):
    """SNFT = floor(SNTOT/16) <= 15 (15 exact clamps; SNTOT <= 240 integer)."""
    spec = _empty(dim, 8)
    u = 0
    for t in range(88):
        g = {_tag_lane(_serial_pos(t)): 1.0}
        for k in range(1, 16):
            u = _clamp_ge(spec, u, {L.SNTOT: 1.0}, 16 * k - 0.5, g, L.SNFT, 1.0)
    return _truncate(spec, u)


def _serial_nib_spec(dim):
    """SNIB = SNTOT - 16*SNFT."""
    spec = _empty(dim, 8)
    u = 0
    for t in range(88):
        tagk = _tag_lane(_serial_pos(t))
        u = _mul_gate(spec, u, tagk, L.SNTOT, L.SNIB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.SNFT, L.SNIB, -16.0 / 60.0)
    return _truncate(spec, u)


def _serial_val_spec(dim):
    """SVAL = 16*SNIB + SNFT (one byte: the next position reads carry =
    SVAL & 15 and the nibble rides the high half).  SNIB from the prior layer."""
    spec = _empty(dim, 8)
    u = 0
    for t in range(88):
        tagk = _tag_lane(_serial_pos(t))
        u = _mul_gate(spec, u, tagk, L.SNIB, L.SVAL, 16.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.SNFT, L.SVAL, 1.0 / 60.0)
    return _truncate(spec, u)


def _serial_requant_triples():
    t = [("RQB0", L.SVAL, "S0")]
    for k in range(87):
        t.append((f"S{k}", L.SVAL, f"S{k+1}"))
    t.append(("S87", L.SVAL, "MEND"))
    return t




# ------------------------------------- carry-chain multiply (final) ----
# Per-weight column sums (NTCA, exact integers) + a carry-only byte-token
# chain (carry <= 113) + assembly positions that re-derive the nibbles from
# the gathered carries.  Positions: RQB0 computes weight 0 and emits CW0;
# CW_{k-1}'s position computes weight k and emits CW_k; after CW17, the Z
# positions emit the product nibbles.
def _cw_pos(k):
    """The family of the position that computes weight k (its own token is
    carry_{k-1}; weight 0 runs at RQB0 with no carry-in)."""
    return "RQB0" if k == 0 else f"CW{k-1}"


def _cw_tot_spec(dim):
    """SNTOT = NTCA[2k] + CIN at the weight-k position (CIN = own token's
    carry value; k = 0 omits it).  NTCA[2k] = the weight-k product sum."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(18):
        tagk = _tag_lane(_cw_pos(k))
        u = _mul_gate(spec, u, tagk, L.NTCA + k, L.SNTOT, 1.0 / 60.0)
        if k >= 1:
            u = _mul_gate(spec, u, tagk, L.CIN, L.SNTOT, 1.0 / 60.0)
    u = _mul_gate(spec, u, _tag_lane("A0M"), L.NTCA, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _cw_carry_spec(dim, ks):
    """SNFT = floor(SNTOT/16) (the weight's carry, <= 113; thresholds 16k-0.5
    on the integer SNTOT <= 1815: exact)."""
    spec = _empty(dim, 8)
    u = 0
    ks = list(ks)
    bounds = _product_carry_bounds(8, 10, 18)
    for k in ks:
        g = {_tag_lane(_cw_pos(k)): 1.0}
        for m in range(1, bounds[k]+1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    if 0 in ks:
        for m in range(1, bounds[0]+1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16*m-.5,
                            {_tag_lane("A0M"): 1.0}, L.SNFT, 1.0)
    return _truncate(spec, u)


def _cw_requant_triples():
    """Weight k's position emits the CW_k carry token (the byte value SNFT)."""
    return [(_cw_pos(k), L.SNFT, f"CW{k}") for k in range(18)]


# Assembly: Z_k emits product nibble k = (NTCA[2k] + carry_k) mod 16, with
# carry_k gathered from the CW_k token via content CAMs (2 layers of heads).
def _z_emit_pos(k):
    """The family of the position that EMITS Z_k (nibble k)."""
    return "CW17" if k == 0 else f"Z{k-1}"


def _z_tot_spec(dim):
    """At the nibble-k emitter: SNTOT = NTCA[2k] + CVAL_k (the gathered carry)."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(18):
        tagk = _tag_lane(_z_emit_pos(k))
        u = _mul_gate(spec, u, tagk, L.NTCA + k, L.SNTOT, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.CVAL + k, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _z_floor_spec(dim, ks=range(18)):
    """SNFT = floor(SNTOT/16) at the nibble-k emitter (SNTOT from the prior
    layer)."""
    spec = _empty(dim, 8)
    u = 0
    for k in ks:
        g = {_tag_lane(_z_emit_pos(k)): 1.0}
        for m in range(1, 115):
            u = _clamp_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    return _truncate(spec, u)


def _z_nib_spec(dim):
    """SNIB = SNTOT - 16*SNFT (the product nibble at weight k)."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(18):
        tagk = _tag_lane(_z_emit_pos(k))
        u = _mul_gate(spec, u, tagk, L.SNTOT, L.SNIB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.SNFT, L.SNIB, -16.0 / 60.0)
    return _truncate(spec, u)


def _z_requant_triples():
    return [(_z_emit_pos(k), L.SNIB, f"Z{k}") for k in range(18)] + \
        [("Z17", L.SNIB, "ZEND")]




# ----------------------------------------------------- Newton seed ----
# V = r * 2^32. Four seed bytes are extracted by re-deriving remainders from
# GATHERED values (SV via a val-CAM, prior bytes via byte-value CAMs).
# The existing integer-oriented requantizer is not floor-safe on fractional
# byte values. See the measured failures for b=7,11,13,257 in the audit.
def _seed_sv_spec(dim):
    """SV = r * 2^32; IND1/IND2 identify the small-divisor special cases."""
    spec = _empty(dim, 8)
    u = 0
    u = _mul_sat_gate(spec, u, L.RSCALAR, L.ONE, L.SV, float(2 ** 32))
    u = _mul_gate(spec, u, L.EQBV1, L.Z01, L.IND1, 1.0 / 60.0)
    u = _mul_gate(spec, u, L.EQBV2, L.Z01, L.IND2, 1.0 / 60.0)
    return _truncate(spec, u)


def _seed_scaled_spec(dim, j):
    """SB = (SV - sum_{i<j} byte_i * 256^(3-i)) / 256^(3-j) at the position
    emitting byte j (SINKC / SD3 / SD2 / SD1).  j = 0 reads the local SV;
    j >= 1 use the gathered SVG + XV (prior seed byte values)."""
    spec = _empty(dim, 8)
    u = 0
    fam = ["SINKC", "SD3", "SD2", "SD1"][j]
    div = float(256 ** (3 - j))
    tagk = _tag_lane(fam)
    if j == 0:
        u = _mul_sat_gate(spec, u, L.SV, tagk, L.SB, 1.0 / div, exclude=L.IND1)
    else:
        u = _mul_sat_gate(spec, u, L.SVG, tagk, L.SB, 1.0 / div, exclude=L.IND1)
        for i in range(j):
            w = float(256 ** (3 - i))
            u = _mul_sat_gate(spec, u, L.XV + 3 - i, tagk,
                              L.SB, -(w / div), exclude=L.IND1)
    # 2^32 cannot fit in four bytes. For b=1 emit the saturated seed 0xffffffff,
    # which produces 2^40-1 after one Newton step (one unit below the target).
    u = _mul_gate(spec, u, tagk, L.IND1, L.SB, 255.0 / 60.0)
    # FLOOR the three remainder-steering bytes (round(x-0.5) == floor(x);
    # with the residue-mod-16 NL path the shift is ramp-safe).  The LOW byte
    # keeps ROUND semantics: its <=0.5 error is invisible to Newton, and
    # rounding rescues the tiny-seed cases (b = 0xFFFFFFFF: floor(1.0000) = 1
    # -- a zero seed is multiplicatively fatal to the iteration).
    if j < 3:
        u = _ident(spec, u, {tagk: 1.0}, L.SB, -0.5)
        u = _mul_gate(spec, u, tagk, L.IND1, L.SB, 0.5 / 60.0)
    return _truncate(spec, u)


def _seed_requant_triples():
    return [("SINKC", L.SB, "SD3"), ("SD3", L.SB, "SD2"),
            ("SD2", L.SB, "SD1"), ("SD1", L.SB, "SD0")]




# ------------------------------------------------ delta-distance head ----
def _add_phase_head(attn, head=13):
    """ITER2 ~ 1 iff X2N10 exists at or before this position."""
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    lane = SLOW_LANES[head % 8]
    tag = _tag_lane("X2N10")
    wq[head * HD + lane, L.GQ + head] = AW
    wk[_kv_lane(head // 7, lane), tag] = AW
    wv[_kv_lane(head // 7, 34), tag] = 1.0          # V = 1 only at X2N10 rows
    wo[L.ITER2, head * HD + 34] = 1.0


def _add_done_head(attn, head=12):
    """Read the ordinal of the latest completed reciprocal; BOS supplies zero."""
    wq, wk, wv, wo = (attn.q_proj.weight, attn.k_proj.weight,
                       attn.v_proj.weight, attn.o_proj.weight)
    kv = head // 7
    lane = SLOW_LANES[head % 8]
    tag = _tag_lane("X2N10")
    wq[head * HD + lane, L.GQ + head] = AW
    wk[_kv_lane(kv, lane), tag] = AW
    wk[_kv_lane(kv, lane), L.BOSLANE] = 40.0
    wq[head * HD + 10, L.GQ + head] = 40.0
    wk[_kv_lane(kv, 10), tag] = 40.0
    for value in range(48):
        wv[_kv_lane(kv, 35), L.BYTE+value] = value // 16
        wv[_kv_lane(kv, 36), L.BYTE+value] = (value // 16) ** 2
    wo[L.DONE, head * HD + 35] = 1.0
    wo[L.QUERY_ORD2, head * HD + 36] = 1.0


def _add_operand_gathers(attn):
    """Match family AND completed-iteration ordinal, excluding partial new output.

    Head 12 of layer 3 has already read DONE from the emitted X2N10 tokens.
    The two extra RoPE pairs implement 2*q*k-k*k for ordinal matching;
    their frequencies are slow enough for this bounded three-iteration stream.
    """
    _add_nib_gather_heads(attn, [(L.RNIB+j, _tag_lane(f"X2N{j}")) for j in range(11)])
    wq, wk = attn.q_proj.weight, attn.k_proj.weight
    for head in range(11):
        wq[head*HD+15, L.DONE] = 2*AW
        wq[head*HD+16, L.ONE] = AW
    for kv in range(2):
        for value in range(48):
            ordinal = value // 16
            wk[_kv_lane(kv, 15), L.BYTE+value] = AW * ordinal
            wk[_kv_lane(kv, 16), L.BYTE+value] = -AW * ordinal**2


def bake_delta_copy(attn, dst_bands, src_bands, delta):
    """Copy bands from the position at relative distance -delta (2-freq fast-
    lane pattern: joint score peaks at Delta=-delta, rivals >= e^15 away for
    delta <= ~40).  V reads the SOURCE BANDS at that position."""
    _zero_attn(attn)
    wq, wk, wv, wo = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, \
        attn.o_proj.weight
    h = 0
    w1, w2 = 1.0, 1.5708
    for lane, wt in ((0, 30.0), (32, 30.0)):
        wq[h * HD + lane, L.ONE] = wt * math.cos(w1 * delta)
        wq[h * HD + lane + (32 if lane == 0 else -32), L.ONE] = \
            wt * math.sin(w1 * delta) if lane == 0 else wt * math.sin(w1 * delta)
    # pair 0: lanes (0, 32); pair 1: lanes (1, 33)
    wq[h * HD + 0, L.ONE] = 30.0 * math.cos(delta)
    wq[h * HD + 32, L.ONE] = 30.0 * math.sin(delta)
    wq[h * HD + 1, L.ONE] = 30.0 * math.cos(w2 * delta)
    wq[h * HD + 33, L.ONE] = 30.0 * math.sin(w2 * delta)
    for lane in (0, 32, 1, 33):
        wk[_kv_lane(0, lane), L.ONE] = 30.0
    for j, (dst, src) in enumerate(zip(dst_bands, src_bands)):
        wv[_kv_lane(0, 40 + j), src] = 1.0
        wo[dst, h * HD + 40 + j] = 1.0


# ============================== NEWTON STEP ============================== #
# X0 = seed*2^8 (four seed bytes; quality is measured separately). One step:
#   T = b*X0   (instance A: BNIB x RNIB -> ATCA, AC0..17 carry tokens)
#   C = 2^41 - T   (CN0..10 nibble borrow chain, merged mod-16 consumers)
#   X2 = (X0*C) >> 40  (instance B: RNIB x CNV -> BTCA, BC0..19, X2N0..10)
def _acw_pos(k):
    return "SD0" if k == 0 else f"AC{k-1}"


def _a_products_spec(dim):
    """ATCA[k] = sum_{i+j=k} b_i * X_j  (BNIB x RNIB; k = 0..17)."""
    spec = _empty(dim, 8)
    u = 0
    for i in range(8):
        for j in range(10):
            k = i + j
            if k < 18:
                src = L.SDN + (j - 2 if j >= 2 else j + 8)
                u = _mul_gate(spec, u, L.BNIB + i, src, L.ATCA + k,
                              1.0 / 60.0)
    return _truncate(spec, u)


def _a_tot_spec(dim):
    """SNTOT = ATCA[k] + CIN at the weight-k position (own token = carry).
    Weight 0 also fires at step 2's start (the X2N10 position, carry-in 0)."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(18):
        tagk = _tag_lane(_acw_pos(k))
        u = _mul_gate(spec, u, tagk, L.ATCA + k, L.SNTOT, 1.0 / 60.0)
        if k >= 1:
            u = _mul_gate(spec, u, tagk, L.CIN, L.SNTOT, 1.0 / 60.0)
    u = _mul_gate(spec, u, _tag_lane("X2N10"), L.ATCA, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _product_carry_bounds(nleft, nright, count, right_top=15):
    """Exact worst-case column carries for nonnegative radix-16 digits."""
    carry = 0
    bounds = []
    for k in range(count):
        total = sum(15 * (right_top if k-i == nright-1 else 15)
                    for i in range(nleft) if 0 <= k-i < nright)
        carry = (total + carry) // 16
        bounds.append(carry)
    return bounds


def _a_carry_spec(dim, ks):
    """SNFT = floor(SNTOT/16), including the second iteration's first carry."""
    spec = _empty(dim, 8)
    u = 0
    ks = list(ks)
    bounds = _product_carry_bounds(8, 10, 18)
    for k in ks:
        g = {_tag_lane(_acw_pos(k)): 1.0}
        for m in range(1, bounds[k] + 1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    if 0 in ks:
        for m in range(1, bounds[0] + 1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16*m - .5,
                          {_tag_lane("X2N10"): 1.0}, L.SNFT, 1.0)
    return _truncate(spec, u)


def _a_requant_triples():
    return [(_acw_pos(k), L.SNFT, f"AC{k}") for k in range(18)]


def _cn_tot_spec(dim):
    """At the CN_k position (k = 0..10): SNTOT = ATCA[k] + CVALk (the gathered
    AC_{k-1} carry token value; k = 0 has none)."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(11):
        tagk = _tag_lane(f"AC{17}" if k == 0 else f"CN{k-1}")
        u = _mul_gate(spec, u, tagk, L.ATCA + k, L.SNTOT, 1.0 / 60.0)
        if k >= 1:
            u = _mul_gate(spec, u, tagk, L.CVAL + k, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _cn_floor_spec(dim):
    """SNFT = floor(SNTOT/16) at the CN_k emitter (scratch for the nibble)."""
    spec = _empty(dim, 8)
    u = 0
    bounds = _product_carry_bounds(8, 10, 18)
    for k in range(11):
        g = {_tag_lane(f"AC{17}" if k == 0 else f"CN{k-1}"): 1.0}
        for m in range(1, bounds[k] + 1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    return _truncate(spec, u)


def _cn_nib_spec(dim):
    """SNIB = SNTOT - 16*SNFT (T's nibble k); complement follows next layer."""
    spec = _empty(dim, 8)
    u = 0
    for k in range(11):
        tagk = _tag_lane(f"AC{17}" if k == 0 else f"CN{k-1}")
        u = _mul_gate(spec, u, tagk, L.SNTOT, L.SNIB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.SNFT, L.SNIB, -16.0 / 60.0)
    return _truncate(spec, u)


def _cn_comp_spec(dim):
    """Emit (C nibble) + 16*borrow_out for 2^41 - b*X0.

    A prior CN token carries borrow_in explicitly in bit 4.  Compute both
    d = bit_k - SNIB - borrow_in and [d < 0] from existing input lanes;
    reading newly written CMPS in this same FFN would be a dead dependency.
    The top constant is 2, since 2^41 == 2 * 16^10.
    """
    spec = _empty(dim, 8)
    u = 0
    for k in range(11):
        tagk = _tag_lane(f"AC{17}" if k == 0 else f"CN{k-1}")
        terms = {L.SNIB: 1.0}
        u = _mul_gate(spec, u, tagk, L.SNIB, L.CMPS, -1.0 / 60.0)
        if k:
            for value in range(16, 32):
                terms[L.BYTE + value] = 1.0
                u = _mul_gate(spec, u, tagk, L.BYTE + value, L.CMPS, -1.0 / 60.0)
        bit = 2 if k == 10 else 0
        if k == 10:
            u = _ident(spec, u, {tagk: 1.0}, L.CMPS, 2.0)
        u = _integer_ge(spec, u, terms, bit + 0.5, {tagk: 1.0}, L.CMPS, 32.0)
    return _truncate(spec, u)


def _mul_sat_gate(spec, u, a_band, b_band, dst, scale, exclude=None):
    """Scale a scalar by a binary gate using exact power-of-two factors.

    SiLU acts on 32*gate, never on the data: SiLU(1) is not 1, so the old
    orientation corrupted small byte values by 27%. SiLU(32) == 32 in fp32.
    The callers' scales are powers of two, keeping both zero and large values
    representable without a gratuitous multiply/divide by 60.
    """
    _grow(spec, u)
    if exclude is None:
        spec["W_up"][u, b_band] += 32.0
    else:
        # Margin-separated AND(gate, NOT exclude): +/-32, not zero at the
        # excluded case, so tiny normalization errors cannot open a large-data gate.
        spec["W_up"][u, b_band] += 64.0
        spec["W_up"][u, exclude] -= 64.0
        spec["W_up"][u, L.ONE] -= 32.0
    spec["W_gate"][u, a_band] += scale
    spec["W_down"][dst, u] += 1.0 / 32.0
    return u + 1


def _sdn_override_spec(dim):
    """At ITER2 positions retain all ten low X2 nibbles, including bits 0..7.

    SDN[0:8] keeps the original seed-byte layout (X nibbles 2..9), and
    SDN[8:10] holds X nibbles 0..1. No new residual channels are needed.
    """
    spec = _empty(dim, 8)
    u = 0
    for j in range(8):
        u = _mul_gate(spec, u, L.ITER2, L.SDN + j, L.SDN + j, -1.0 / 60.0)
        u = _mul_gate(spec, u, L.ITER2, L.RNIB + j + 2, L.SDN + j, 1.0 / 60.0)
    for j in range(2):
        u = _mul_gate(spec, u, L.ITER2, L.RNIB + j, L.SDN + 8 + j, 1.0 / 60.0)
    return _truncate(spec, u)


def _cn_requant_triples():
    return [(f"AC{17}" if k == 0 else f"CN{k-1}", L.CMPS, f"CN{k}")
            for k in range(11)]


def _b_products_spec(dim):
    """BTCA[k] = sum_{i+j=k} X_i * C_j  (RNIB x CNV; k = 0..19)."""
    spec = _empty(dim, 8)
    u = 0
    for i in range(10):
        for j in range(11):
            k = i + j
            if k < 20:
                src = L.SDN + (i - 2 if i >= 2 else i + 8)
                u = _mul_gate(spec, u, src, L.CNV + j, L.BTCA + k,
                              1.0 / 60.0)
    return _truncate(spec, u)


def _bcw_pos(k):
    return "CN10" if k == 0 else f"BC{k-1}"


def _b_tot_spec(dim):
    spec = _empty(dim, 8)
    u = 0
    for k in range(20):
        tagk = _tag_lane(_bcw_pos(k))
        u = _mul_gate(spec, u, tagk, L.BTCA + k, L.SNTOT, 1.0 / 60.0)
        if k >= 1:
            u = _mul_gate(spec, u, tagk, L.CIN, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _b_carry_spec(dim, ks):
    spec = _empty(dim, 8)
    u = 0
    bounds = _product_carry_bounds(10, 11, 20, right_top=2)
    for k in ks:
        g = {_tag_lane(_bcw_pos(k)): 1.0}
        for m in range(1, bounds[k] + 1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    return _truncate(spec, u)


def _b_requant_triples():
    return [(_bcw_pos(k), L.SNFT, f"BC{k}") for k in range(20)]


def _x2_tot_spec(dim):
    """At the X2N_j emitter (j = 0..10): SNTOT = BTCA[j+10] + CVALj (the
    gathered BC_{j+9} carry)."""
    spec = _empty(dim, 8)
    u = 0
    for j in range(11):
        tagk = _tag_lane(f"BC{19}" if j == 0 else f"X2N{j-1}")
        if j + 10 < 20:
            u = _mul_gate(spec, u, tagk, L.BTCA + j + 10, L.SNTOT, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.CVALX + j, L.SNTOT, 1.0 / 60.0)
    return _truncate(spec, u)


def _x2_floor_spec(dim):
    spec = _empty(dim, 8)
    u = 0
    bounds = _product_carry_bounds(10, 11, 21, right_top=2)
    for j in range(11):
        g = {_tag_lane(f"BC{19}" if j == 0 else f"X2N{j-1}"): 1.0}
        for m in range(1, bounds[j+10] + 1):
            u = _integer_ge(spec, u, {L.SNTOT: 1.0}, 16 * m - 0.5, g, L.SNFT, 1.0)
    return _truncate(spec, u)


def _x2_nib_spec(dim):
    spec = _empty(dim, 8)
    u = 0
    for j in range(11):
        tagk = _tag_lane(f"BC{19}" if j == 0 else f"X2N{j-1}")
        u = _mul_gate(spec, u, tagk, L.SNTOT, L.SNIB, 1.0 / 60.0)
        u = _mul_gate(spec, u, tagk, L.SNFT, L.SNIB, -16.0 / 60.0)
    return _truncate(spec, u)


def _x2_requant_triples():
    return [(f"BC{19}" if j == 0 else f"X2N{j-1}", L.SNIB, f"X2N{j}")
            for j in range(11)]




def _qhi_positions():
    return ["CW17"] + [f"QHI{k}" for k in range(7)]


def _rem_positions():
    return ["GC7"] + [f"RN{k}" for k in range(7)]


def _compare_positions():
    return ["RN7"] + [f"Z{k}" for k in range(7)]


def _final_positions():
    return ["Z7"] + [f"QB{k}" for k in range(3)], ["QB3"] + [f"RB{k}" for k in range(3)]


def _add_mux_gathers(attn, destinations, primary, alternate, alternate_owners,
                     nibble=False, recency=False):
    """Select one of two family sets by the current token's phase tag."""
    wq, wk, wv, wo = (attn.q_proj.weight, attn.k_proj.weight,
                       attn.v_proj.weight, attn.o_proj.weight)
    value_lane = 33 if nibble else 32
    source_band, count = (L.NIBV, 16) if nibble else (L.BYTE, 256)
    for kv in range(2):
        for value in range(count):
            wv[_kv_lane(kv, value_lane), source_band+value] = value
        for family in set(filter(None, primary)):
            wk[_kv_lane(kv, 18), _tag_lane(family)] = -AW
        for family in set(filter(None, alternate)):
            wk[_kv_lane(kv, 18), _tag_lane(family)] = AW
    for head, (dst, first, second) in enumerate(zip(destinations, primary, alternate)):
        lane, kv = SLOW_LANES[head % 8], head // 7
        wq[head*HD+lane, L.GQ+head] = AW
        for family in (first, second):
            if family is not None:
                wk[_kv_lane(kv, lane), _tag_lane(family)] = AW
        wq[head*HD+18, L.GQ+head] = -AW
        for own in alternate_owners:
            wq[head*HD+18, _tag_lane(own)] += 2*AW
        wo[dst, head*HD+value_lane] = 1
    if recency:
        _add_recency(attn, 0, len(destinations))


def _add_full_operand_gathers(attn):
    """Reciprocal operands, or corrected remainder digits in the final byte phase."""
    _, rpos = _final_positions()
    _add_mux_gathers(attn, [L.RNIB+j for j in range(11)],
                     [f"X2N{j}" for j in range(11)],
                     [f"Z{j}" if j < 8 else None for j in range(11)], rpos, nibble=True)
    wq, wk = attn.q_proj.weight, attn.k_proj.weight
    # A negative squared ordinal distance has zero matching baseline. Non-X2
    # sources carry no ordinal features, so the phase mux can select Z digits.
    for head in range(11):
        wq[head*HD+15, L.DONE] = 2*AW
        wq[head*HD+16, L.ONE] = AW
        wq[head*HD+17, L.QUERY_ORD2] = -AW
    for kv in range(2):
        wk[_kv_lane(kv, 15), L.ORD] = AW
        wk[_kv_lane(kv, 16), L.ORD2] = -AW
        for family in [f"X2N{j}" for j in range(11)]:
            wk[_kv_lane(kv, 17), _tag_lane(family)] = AW


def _add_correction_gather(attn):
    """GE is one iff the final r0-b digit has no borrow."""
    lane = SLOW_LANES[0]
    attn.q_proj.weight[lane, L.GQ] = AW
    attn.k_proj.weight[lane, _tag_lane("Z7")] = AW
    for value in range(16):
        attn.v_proj.weight[32, L.BYTE+value] = 1
    attn.o_proj.weight[L.GE, 32] = 1


def _full_products_spec(dim):
    spec, u = _empty(dim, 8), 0
    for i in range(8):
        for j in range(8-i):
            u = _mul_gate(spec, u, L.QNIB+i, L.BNIB+j, L.GCOLS+i+j, 1/60)
    return _truncate(spec, u)


def _full_gc_tot_spec(dim):
    spec, u = _empty(dim, 8), 0
    for k in range(8):
        tag = _tag_lane("QHI7" if k == 0 else f"GC{k-1}")
        u = _mul_gate(spec, u, tag, L.GCOLS+k, L.SNTOT, 1/60)
        if k:
            u = _mul_gate(spec, u, tag, L.CIN, L.SNTOT, 1/60)
    return _truncate(spec, u)


def _full_floor_spec(dim, owners, bounds):
    spec, u = _empty(dim, 8), 0
    for own, maximum in zip(owners, bounds):
        for carry in range(1, maximum+1):
            u = _integer_ge(spec, u, {L.SNTOT: 1}, 16*carry-.5,
                            {_tag_lane(own): 1}, L.SNFT)
    return _truncate(spec, u)


def _full_tot_spec(dim, owners, columns, carries, offset=0):
    spec, u = _empty(dim, 8), 0
    for k, own in enumerate(owners):
        tag = _tag_lane(own)
        u = _mul_gate(spec, u, tag, columns+offset+k, L.SNTOT, 1/60)
        if offset or k:
            u = _mul_gate(spec, u, tag, carries+k, L.SNTOT, 1/60)
    return _truncate(spec, u)


def _full_nib_spec(dim, owners):
    spec, u = _empty(dim, 8), 0
    for own in owners:
        tag = _tag_lane(own)
        u = _mul_gate(spec, u, tag, L.SNTOT, L.SNIB, 1/60)
        u = _mul_gate(spec, u, tag, L.SNFT, L.SNIB, -16/60)
    return _truncate(spec, u)


def _full_subtract_spec(dim, owners, left, right, scalar_right=False):
    """Digit subtraction emits nibble+16*borrow, using only prior-layer lanes."""
    spec, u = _empty(dim, 8), 0
    for k, own in enumerate(owners):
        tag = _tag_lane(own)
        rhs = right if scalar_right else right+k
        terms = {rhs: 1, left+k: -1}
        u = _mul_gate(spec, u, tag, left+k, L.CMPS, 1/60)
        u = _mul_gate(spec, u, tag, rhs, L.CMPS, -1/60)
        if k:
            for value in range(16, 32):
                terms[L.BYTE+value] = 1
                u = _mul_gate(spec, u, tag, L.BYTE+value, L.CMPS, -1/60)
        u = _integer_ge(spec, u, terms, .5, {tag: 1}, L.CMPS, 32)
    return _truncate(spec, u)


def _full_zero_spec(dim):
    spec = _empty(dim)
    u = _mul_gate(spec, 0, L.ZV, L.Z01, L.ZERO, 1/60)
    return _truncate(spec, u)


def _full_final_prepare_spec(dim):
    spec, u = _empty(dim, 8), 0
    qpos, rpos = _final_positions()
    for k, own in enumerate(qpos):
        tag = _tag_lane(own)
        u = _mul_gate(spec, u, tag, L.QNIB+2*k, L.FINAL, 1/60)
        u = _mul_gate(spec, u, tag, L.QNIB+2*k+1, L.FINAL, 16/60)
        if k == 0:
            u = _mul_gate(spec, u, tag, L.GE, L.FINAL, 1/60)
        else:
            # Increment carried iff the previous original byte was 255 and
            # its emitted byte is zero. Ordinary zero bytes cannot false-fire.
            u = _integer_ge(spec, u, {L.QNIB+2*k-2: 1, L.QNIB+2*k-1: 1,
                                       L.BYTE: 1}, 30.5, {tag: 1}, L.FINAL)
    for k, own in enumerate(rpos):
        tag = _tag_lane(own)
        for part, weight in ((0, 1), (1, 16)):
            u = _mul_gate(spec, u, tag, L.CNV+2*k+part, L.FINAL, weight/60)
            u = _mul_gate(spec, u, tag, L.RNIB+2*k+part, L.RDELTA, weight/60)
            u = _mul_gate(spec, u, tag, L.CNV+2*k+part, L.RDELTA, -weight/60)
    return _truncate(spec, u)


def _full_final_adjust_spec(dim):
    spec, u = _empty(dim, 8), 0
    u = _mul_gate(spec, u, L.GE, L.RDELTA, L.FINAL, 1/60)
    qpos, _ = _final_positions()
    for own in qpos:
        u = _integer_ge(spec, u, {L.FINAL: 1}, 255.5,
                        {_tag_lane(own): 1}, L.FINAL, -256)
    return _truncate(spec, u)


def _full_final_zero_spec(dim):
    spec = _empty(dim)
    u = _mul_gate(spec, 0, L.ZERO, L.FINAL, L.FINAL, -1/60)
    return _truncate(spec, u)


def _full_end_spec(dim):
    spec = _empty(dim)
    u = _ident(spec, 0, {_tag_lane("RB3"): 1}, L.PH+_ph_index("DIVEND"), 1000)
    return _truncate(spec, u)


def _install_full_divmod(qm, iterations):
    """Install the final phases without adding layers, channels, or FFN width."""
    A, hidden = qm.layers, 896
    for layer in (4, 5, 6, 7, 8, 12):
        _zero_attn(A[layer].self_attn)
    _add_full_operand_gathers(A[4].self_attn)
    _, rpos = _final_positions()
    _add_mux_gathers(A[5].self_attn, [L.CNV+j for j in range(11)],
                     [f"CN{j}" for j in range(11)],
                     [f"RN{j}" if j < 8 else None for j in range(11)],
                     _compare_positions()+rpos, nibble=True, recency=True)
    _add_val_gather(A[5].self_attn, [(L.SVG, _tag_lane("SINKC"), L.SV)], head0=11)
    _add_mux_gathers(A[6].self_attn, [L.CVALX+j for j in range(11)],
                     [f"BC{j+9}" for j in range(11)],
                     [f"GC{j-1}" if 1 <= j < 8 else None for j in range(11)],
                     _rem_positions(), recency=True)
    _add_mux_gathers(A[7].self_attn, [L.CVAL+j for j in range(11)],
                     [None]+[f"AC{j-1}" for j in range(1, 11)],
                     [f"CW{j+9}" if j < 8 else None for j in range(11)],
                     _qhi_positions(), recency=True)
    _add_nib_gather_heads(A[8].self_attn,
                         [(L.QNIB+j, _tag_lane(f"QHI{j}")) for j in range(8)])
    _add_correction_gather(A[12].self_attn)

    def bake(layer, *specs):
        _bake_ffn(A[layer].mlp, _merge_specs(list(specs)))

    bake(8, _a_products_spec(hidden), _b_products_spec(hidden),
         _nib_products_spec(hidden), _bp_a_spec(hidden), _full_products_spec(hidden))
    bake(9, *[_seed_scaled_spec(hidden, j) for j in range(4)],
         _a_tot_spec(hidden), _b_tot_spec(hidden), _cw_tot_spec(hidden),
         _bp_b_spec(hidden), _full_gc_tot_spec(hidden),
         _full_subtract_spec(hidden, _compare_positions(), L.CNV, L.BNIB))
    gcpos = ["QHI7"] + [f"GC{k}" for k in range(7)]
    gcbounds = _product_carry_bounds(8, 8, 8)
    for li, (ka, kb) in enumerate(((0, 7), (7, 14), (14, 20))):
        specs = [_a_carry_spec(hidden, range(ka, min(kb, 18))),
                 _b_carry_spec(hidden, range(ka, kb)),
                 _cw_carry_spec(hidden, range(ka, min(kb, 18)))]
        if li == 0:
            specs += [_bp_c_spec(hidden), _full_floor_spec(hidden, gcpos[:4], gcbounds[:4])]
        elif li == 1:
            specs += [_full_zero_spec(hidden)]
        else:
            specs += [_full_floor_spec(hidden, gcpos[4:], gcbounds[4:]),
                      _full_final_prepare_spec(hidden)]
        bake(10+li, *specs)

    qpos, rpos = _final_positions()
    gc_triples = [(own, L.SNFT, f"GC{k}") for k, own in enumerate(gcpos)]
    compare_triples = [(own, L.CMPS, f"Z{k}") for k, own in enumerate(_compare_positions())]
    final_triples = [(own, L.FINAL, f"QB{k}") for k, own in enumerate(qpos)] + \
                    [(own, L.FINAL, f"RB{k}") for k, own in enumerate(rpos)]
    b1 = (_bp_requant_triples()+_seed_requant_triples()+_a_requant_triples()[:9]
          +_b_requant_triples()[:10]+_cw_requant_triples()[:9]+gc_triples
          +[("A0M", L.SNFT, "CW0"), ("X2N10", L.SNFT, "AC0")])
    b2 = (_a_requant_triples()[9:]+_b_requant_triples()[10:]
          +_cw_requant_triples()[9:]+compare_triples+final_triples)
    b1_no_seed = [t for t in b1 if t[0] not in SEED_RESIDUE_SRCS and t[0] != "X2N10"]
    b1_no_seed.append(("X2N10", L.SNFT, None))
    bake(13, _requant_s1_spec(hidden, b1), _step2_gate_spec(hidden, iterations),
         _full_final_adjust_spec(hidden))
    bake(14, _requant_s2_spec(hidden, b1_no_seed), _full_final_zero_spec(hidden))
    bake(15, _requant_s1_spec(hidden, b2))
    bake(16, _requant_s2_spec(hidden, b2), _full_end_spec(hidden))

    qhi_triples = [(own, L.SNIB, f"QHI{k}") for k, own in enumerate(_qhi_positions())]
    rem_triples = [(own, L.CMPS, f"RN{k}") for k, own in enumerate(_rem_positions())]
    bake(17, _cn_tot_spec(hidden), _x2_tot_spec(hidden),
         _full_tot_spec(hidden, _qhi_positions(), L.NTCA, L.CVAL, offset=10),
         _full_tot_spec(hidden, _rem_positions(), L.GCOLS, L.CVALX))
    bake(18, _cn_floor_spec(hidden),
         _full_floor_spec(hidden, _qhi_positions(), _product_carry_bounds(8, 10, 18)[10:18]),
         _full_floor_spec(hidden, _rem_positions(), gcbounds))
    bake(19, _x2_floor_spec(hidden))
    bake(20, _cn_nib_spec(hidden), _x2_nib_spec(hidden),
         _full_nib_spec(hidden, _qhi_positions()+_rem_positions()),
         _requant_s2_spec(hidden, _seed_requant_triples(), SEED_RESIDUE_SRCS))
    bake(21, _cn_comp_spec(hidden),
         _full_subtract_spec(hidden, _rem_positions(), L.ANIB, L.SNIB, scalar_right=True),
         _requant_s1_spec(hidden, _x2_requant_triples()), _requant_s1_spec(hidden, qhi_triples))
    bake(22, _requant_s1_spec(hidden, _cn_requant_triples()),
         _requant_s2_spec(hidden, _x2_requant_triples()), _requant_s2_spec(hidden, qhi_triples),
         _requant_s1_spec(hidden, rem_triples))
    bake(23, _requant_s2_spec(hidden, _cn_requant_triples()), _requant_s2_spec(hidden, rem_triples))


# ==================== CONSOLIDATED 24-LAYER BUILD (phase-sharing) ============ #
# Every segment's stages coexist in ONE skeleton: bands are per-position state,
# FFN units are tag-gated, products write segment-distinct bands.  A position
# only ever reads bands its own segment wrote -- garbage written by other
# segments' units at the same layer is never read downstream.
def build_model_consolidated(n_layers: int = 24, seed: int = 0, iterations: int = 3,
                             full_divmod: bool = False):
    """Stock Qwen2.5-0.5B shape (24 layers) with the phase-shared schedule."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    hidden = 896
    if iterations not in (2, 3):
        raise ValueError("The compiled ordinal encoding supports two or three iterations")
    if full_divmod and iterations != 3:
        raise ValueError("Full DIV/MOD uses the three-iteration reciprocal")
    cfg = Qwen2Config(
        hidden_size=hidden, intermediate_size=4864, num_hidden_layers=n_layers,
        num_attention_heads=14, num_key_value_heads=2, head_dim=64,
        vocab_size=151936, rope_theta=1.0e6, tie_word_embeddings=True,
        rms_norm_eps=1e-6, hidden_act="silu", max_position_embeddings=32768,
        attention_dropout=0.0, use_cache=False, use_sliding_window=False,
        attn_implementation="eager")
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg).to(DT).eval()
    model.config._attn_implementation = "eager"
    gamma = torch.full((hidden,), NORM_K / math.sqrt(hidden), dtype=DT)
    with torch.no_grad():
        model.model.norm.weight.copy_(gamma)
        model.model.norm.weight[L.COMP] = 0.0
        qm = model.model
        qm.embed_tokens.weight.zero_()
        qm.embed_tokens.weight[:NEXT_ID].copy_(build_embeddings(hidden))
        assert model.lm_head.weight.data_ptr() == qm.embed_tokens.weight.data_ptr()
        for layer in qm.layers:
            layer.input_layernorm.weight.copy_(gamma)
            layer.post_attention_layernorm.weight.copy_(gamma)
            _zero_attn(layer.self_attn)
            _bake_ffn(layer.mlp, _noop_spec(hidden))

        A = qm.layers
        # ---- attn layers -------------------------------------------------
        # L0: operand gathers (a/b bytes + seed bytes)
        _add_gather_heads(A[0].self_attn,
                          [(L.AV + j, _tag_lane(f"STKB{j}")) for j in range(4)] +
                          [(L.BV + j, _tag_lane(f"AXB{j}")) for j in range(4)] +
                          [(L.XV + 3 - i, _tag_lane(f"SD{3-i}")) for i in range(4)])
        # L1/L2: nibble decompose (hi then lo)
        _bake_ffn(A[1].mlp, _nib_decompose(hidden))
        _bake_ffn(A[2].mlp, _nib_decompose_lo(hidden))
        # L3: sink, reciprocal-exists flag, and last completed iteration ordinal.
        _add_sink_head(A[3].self_attn)
        _add_phase_head(A[3].self_attn)
        _add_done_head(A[3].self_attn)
        # L4: operand gather uses the ordinal read at L3, before the SDN override.
        _add_operand_gathers(A[4].self_attn)
        _bake_ffn(A[4].mlp, _merge_specs([_seed_sv_spec(hidden),
                                          _sdn_override_spec(hidden)]))
        # L5: CNV (C nibbles) + SVG (seed scalar, SV@L4 ✓)
        _add_nib_gather_heads(A[5].self_attn,
                              [(L.CNV + k, _tag_lane(f"CN{k}")) for k in range(11)],
                              recency=True)
        _add_val_gather(A[5].self_attn, [(L.SVG, _tag_lane("SINKC"), L.SV)],
                        head0=11)
        # L6: X2's carry gathers write CVALX (distinct band: their BC targets
        # do not exist at CN positions, and an unmatched gather writes uniform-
        # average garbage -- it must not touch CN's CVAL).
        _add_gather_heads(A[6].self_attn,
                          [(L.CVALX + j, _tag_lane(f"BC{j+9}"))
                           for j in range(11)], recency=True)
        # L7: CVAL for the CN consumers (AC0-9 carry tokens)
        _add_gather_heads(A[7].self_attn,
                          [(L.CVAL + k, _tag_lane(f"AC{k-1}")) for k in range(1, 11)],
                          recency=True)

        # ---- FFN layers ---------------------------------------------------
        # L8: all products + bp_a
        _bake_ffn(A[8].mlp, _merge_specs([
            _a_products_spec(hidden), _b_products_spec(hidden),
            _nib_products_spec(hidden), _bp_a_spec(hidden)]))
        # L9: seed scaled (all j) + tots + bp_b
        _bake_ffn(A[9].mlp, _merge_specs([
            _seed_scaled_spec(hidden, 0), _seed_scaled_spec(hidden, 1),
            _seed_scaled_spec(hidden, 2), _seed_scaled_spec(hidden, 3),
            _a_tot_spec(hidden), _b_tot_spec(hidden), _cw_tot_spec(hidden),
            _bp_b_spec(hidden)]))
        # L10-12: carries (3 width-fitting splits) + bp_c at L10
        for li, (ka, kb) in enumerate(((0, 7), (7, 14), (14, 20))):
            specs = [_a_carry_spec(hidden, range(ka, min(kb, 18))),
                     _b_carry_spec(hidden, range(ka, kb)),
                     _cw_carry_spec(hidden, range(ka, min(kb, 18)))]
            if li == 0:
                specs.append(_bp_c_spec(hidden))
            _bake_ffn(A[10 + li].mlp, _merge_specs(specs))
        # L13/14 + L15/16: requat batches (seed+bp in batch 1)
        b1 = (_bp_requant_triples() + _seed_requant_triples()
              + _a_requant_triples()[:9] + _b_requant_triples()[:10]
              + _cw_requant_triples()[:9]
              + [("X2N10", L.SNFT, "AC0")])
        b2 = (_a_requant_triples()[9:] + _b_requant_triples()[10:]
              + _cw_requant_triples()[9:])
        # the X2N10->AC0 PH is owned by _step2_gate_spec (cancel-on-ITER2);
        # its s2 ident here would land AFTER the cancel and resurrect it
        b1_no_seed = [t for t in b1
                      if t[0] not in SEED_RESIDUE_SRCS and t[0] != "X2N10"]
        b1_no_seed.append(("X2N10", L.SNFT, None))  # Carry LO, phase owned by the gate.
        _bake_ffn(A[13].mlp, _merge_specs([
            _requant_s1_spec(hidden, b1), _step2_gate_spec(hidden, iterations)]))
        _bake_ffn(A[14].mlp, _requant_s2_spec(hidden, b1_no_seed))
        _bake_ffn(A[15].mlp, _requant_s1_spec(hidden, b2))
        _bake_ffn(A[16].mlp, _requant_s2_spec(hidden, b2))
        # L17: CN/Z/X2 totals
        _bake_ffn(A[17].mlp, _merge_specs([
            _cn_tot_spec(hidden), _z_tot_spec(hidden), _x2_tot_spec(hidden)]))
        # L18/19: floors (split for width)
        _bake_ffn(A[18].mlp, _merge_specs([
            _cn_floor_spec(hidden), _z_floor_spec(hidden, range(0, 9))]))
        _bake_ffn(A[19].mlp, _merge_specs([
            _z_floor_spec(hidden, range(9, 18)), _x2_floor_spec(hidden)]))
        # L20: nibbles + the seed's residue-NL requat s2.  The z/x2 nib units
        # are tag-gated -- they cannot clobber CN's SNIB at CN positions.
        _bake_ffn(A[20].mlp, _merge_specs([
            _cn_nib_spec(hidden), _z_nib_spec(hidden), _x2_nib_spec(hidden),
            _requant_s2_spec(hidden, _seed_requant_triples(),
                             SEED_RESIDUE_SRCS)]))
        # L21: CN complement (reads SNIB@L20-OUTPUT) + X2/Z requat s1
        _bake_ffn(A[21].mlp, _merge_specs([
            _cn_comp_spec(hidden),
            _requant_s1_spec(hidden, _x2_requant_triples()),
            _requant_s1_spec(hidden, _z_requant_triples())]))
        # L22: CN requat s1 + X2/Z requat s2
        _bake_ffn(A[22].mlp, _merge_specs([
            _requant_s1_spec(hidden, _cn_requant_triples()),
            _requant_s2_spec(hidden, _x2_requant_triples()),
            _requant_s2_spec(hidden, _z_requant_triples())]))
        # L23: CN requat s2
        _bake_ffn(A[23].mlp, _requant_s2_spec(hidden, _cn_requant_triples()))
        if full_divmod:
            _install_full_divmod(qm, iterations)
    return model.requires_grad_(False)


if __name__ == "__main__":
    main()
