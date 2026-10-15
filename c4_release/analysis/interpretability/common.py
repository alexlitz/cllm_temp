#!/usr/bin/env python3
"""common.py — the instrumented min-flop model + its GROUND-TRUTH registry.

Interpretability battery (task-interp branch) against the fp64-whole min-flop
c4-VM (whole-model U = 567: core 487 + the 80-U fp32 RoPE READ head —
docs/FP32_ROPE_HEAD_REPORT.md).

WHAT IS INSTRUMENTED (honest statement)
=======================================
The 567-U machine is not one monolithic nn.Module; it is a set of hand-set
torch cells + one real attention head.  We instrument, with the REAL modules /
the verbatim reference constructions:

  * READ head  — the real ``blogspec_model.Attn`` built exactly as
    ``IOPositionBuffer._read_run_rope_sink`` builds it (same helpers
    ``nibble_rope.alpha_for / apply_rope``, same weights, fp32).  Our builder
    returns the Attn module + the residual x so techniques can see inside;
    ``fidelity_check()`` proves the instrumented forward is byte-identical to
    the production ``read_run_neural`` path on the same buffer.
  * CAM        — ``examples.clever_realtime_cells.MemoryCAMCell`` (real class).
  * ALU FFN    — a MATRIX-FORM re-materialization of the reference SwiGLU cells
    (``examples/clever_fp64_blogspec_alu.py``) as one W_up/W_gate/W_down FFN:
    §591 add, §593 mul, §574 zero-detector, §593 bitwise product, §597 shift,
    one hidden unit per designed node, exact designed weights.  Used by the
    weight-space + gradient + SAE techniques (the reference cells are scalars /
    python loops; the matrix form carries the SAME designed weights).
  * DISPATCH   — the one-hot decode + 7-channel commit-mux of
    ``clever_vm_fullisa._sequencer_dispatch_nonzero`` materialized as matrices.

Ground truth = the construction docstrings + docs/CLEVER_FP64_BLOGSPEC_ALU.md /
docs/FP32_ROPE_HEAD_REPORT.md.  No model code is modified; read-only.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from c4_min import nibble_rope as R
from c4_min.blogspec_model import Attn
from c4_min.nibble_io_position import IOPositionBuffer, ATTN_MODE_ROPE, ROPE_SCALE
from examples.clever_fp64_blogspec_alu import SCALE
from examples.clever_realtime_cells import MemoryCAMCell

torch.manual_seed(0)

# --------------------------------------------------------------------------- #
# GROUND-TRUTH REGISTRY
# --------------------------------------------------------------------------- #


@dataclass
class GTUnit:
    """One designed unit with a documented causal role."""
    component: str            # read_head / cam / alu / dispatch
    name: str                 # human name
    tensor_get: Callable      # () -> the torch tensor it lives in (post-build)
    index: Tuple[int, ...]    # index into that tensor
    designed_value: float
    role: str                 # documented role (from the construction)
    patch_prediction: str     # PREDICTED effect of zeroing it (from the docs)


# --------------------------------------------------------------------------- #
# READ HEAD — verbatim re-build of _read_run_rope_sink (fp32), with access
# --------------------------------------------------------------------------- #


@dataclass
class ReadHead:
    attn: Attn
    x: torch.Tensor           # (1, 1+N, d_pos+d_val) residual
    buf: List[int]
    n_freqs: int
    d_pos: int
    d_val: int

    def weights(self) -> Dict[str, torch.Tensor]:
        return {"W_q": self.attn.W_q, "W_k": self.attn.W_k,
                "W_v": self.attn.W_v, "W_o": self.attn.W_o}

    def forward(self) -> torch.Tensor:
        """The exact production forward (residual + attn + fold)."""
        with torch.no_grad():
            return self.attn(self.x)

    def read_all(self) -> List[int]:
        out = self.forward()
        d_p, d_v = self.d_pos, self.d_val
        res = []
        for o, byte in enumerate(self.buf):
            bits = out[0, 1 + o, d_p:d_p + d_v]
            b = 0
            for bit in range(8):
                if float(bits[bit]) >= 0.5:
                    b |= 1 << bit
            res.append(b)
        return res

    def read_at(self, o: int) -> int:
        out = self.forward()
        bits = out[0, 1 + o, self.d_pos:self.d_pos + self.d_val]
        b = 0
        for bit in range(8):
            if float(bits[bit]) >= 0.5:
                b |= 1 << bit
        return b

    def attention(self) -> torch.Tensor:
        """(S, S+1) softmax weights INCLUDING the BOS sink column (col 0)."""
        a = self.attn
        x = self.x
        with torch.no_grad():
            Q = F.linear(x, a.W_q).view(1, x.shape[1], a.n_heads, a.head_dim).transpose(1, 2)
            K = F.linear(x, a.W_k).view(1, x.shape[1], a.n_heads, a.head_dim).transpose(1, 2)
            V = F.linear(x, a.W_v).view(1, x.shape[1], a.n_heads, a.head_dim).transpose(1, 2)
            scores = (Q @ K.transpose(-1, -2)) * a.scale          # (1,H,S,S)
            pos = torch.arange(x.shape[1])
            dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
            scores = scores + a._positional_bias(dist, a.n_heads, x.device)
            # bos_sink: plain softmax over [0, scores]
            sink = torch.zeros_like(scores[..., :1])
            aug = torch.cat([sink, scores], dim=-1)
            w = torch.softmax(aug, dim=-1)
        return w[0, 0]                                           # (S, S+1)

    def raw_scores(self) -> torch.Tensor:
        """(S, S) pre-softmax logits (no sink)."""
        a = self.attn
        with torch.no_grad():
            Q = F.linear(self.x[0], a.W_q)
            K = F.linear(self.x[0], a.W_k)
            return (Q @ K.T) * a.scale


def build_read_head(buf: List[int], dtype=torch.float32) -> ReadHead:
    """Verbatim mirror of ``_read_run_rope_sink``'s construction (fp32 default)."""
    N = len(buf)
    n_freqs = 16
    while (1 << n_freqs) <= N + 1 and n_freqs < 32:
        n_freqs += 1
    scale = ROPE_SCALE
    d_pos = 2 * n_freqs
    d_val = 8
    head_dim = d_pos + d_val
    dim = head_dim
    seq_len = 1 + N
    attn_scale = head_dim ** -0.5
    raw_target = scale / attn_scale
    a = R.alpha_for(d_pos, raw_target)

    def pos_unit() -> torch.Tensor:
        v = torch.zeros(d_pos, dtype=dtype)
        v[0::2] = a
        return v

    attn = Attn(dim=dim, n_heads=1, max_seq_len=seq_len + 8,
                positional="alibi", sink="bos_sink").to(dtype)
    with torch.no_grad():
        attn.alibi_slopes.copy_(torch.zeros(1, dtype=dtype))
        attn.W_q.zero_(); attn.W_k.zero_(); attn.W_v.zero_(); attn.W_o.zero_()
        for j in range(d_pos):
            attn.W_q[j, j] = 1.0
            attn.W_k[j, j] = 1.0
        for v in range(d_val):
            attn.W_v[d_pos + v, d_pos + v] = 1.0
            attn.W_o[d_pos + v, d_pos + v] = 1.0

    x = torch.zeros(1, seq_len, dim, dtype=dtype)
    x[0, 0, :d_pos] = R.apply_rope(pos_unit(), 0, n_freqs, compute_dtype=dtype).to(dtype)
    for o, byte in enumerate(buf):
        x[0, 1 + o, :d_pos] = R.apply_rope(
            pos_unit(), o + 1, n_freqs, compute_dtype=dtype).to(dtype)
        for bit in range(8):
            if (byte >> bit) & 1:
                x[0, 1 + o, d_pos + bit] = 1.0
    return ReadHead(attn=attn, x=x, buf=buf, n_freqs=n_freqs,
                    d_pos=d_pos, d_val=d_val)


def read_head_ground_truth(rh: ReadHead) -> List[GTUnit]:
    """The READ head's 80 designed nonzeros (W_q 32 + W_k 32 + W_v 8 + W_o 8)."""
    units: List[GTUnit] = []
    for j in range(rh.d_pos):
        units.append(GTUnit("read_head", f"W_q[{j},{j}] identity (rotary query lane j)",
                            lambda rh=rh: rh.attn.W_q, (j, j), 1.0,
                            "route rotary lane j into the query (position match)",
                            "READ at distances differing in bit-scale j degrades; "
                            "wrong-position leakage -> wrong/zero byte"))
    for j in range(rh.d_pos):
        units.append(GTUnit("read_head", f"W_k[{j},{j}] identity (rotary key lane j)",
                            lambda rh=rh: rh.attn.W_k, (j, j), 1.0,
                            "route rotary lane j into the key (position match)",
                            "same as W_q: match select softens -> wrong byte"))
    for v in range(rh.d_val):
        units.append(GTUnit("read_head", f"W_v[{rh.d_pos+v},{rh.d_pos+v}] value bit {v}",
                            lambda rh=rh: rh.attn.W_v, (rh.d_pos + v, rh.d_pos + v), 1.0,
                            f"carry bit {v} of the byte to the output",
                            f"bit {v} of every read byte reads 0"))
    for v in range(rh.d_val):
        units.append(GTUnit("read_head", f"W_o[{rh.d_pos+v},{rh.d_pos+v}] fold bit {v}",
                            lambda rh=rh: rh.attn.W_o, (rh.d_pos + v, rh.d_pos + v), 1.0,
                            f"fold attended bit {v} into the residual",
                            f"bit {v} of every read byte reads 0"))
    return units


def fidelity_check(buf: List[int]) -> bool:
    """Instrumented read head == production read_run_neural, byte-for-byte."""
    rh = build_read_head(buf)
    got = rh.read_all()
    b = IOPositionBuffer(0, 8)
    b.extend(buf)
    want = b.read_run_neural(0, len(buf), attn_mode=ATTN_MODE_ROPE,
                             compute_dtype=torch.float32)
    return got == want == list(buf)


# --------------------------------------------------------------------------- #
# THE MATRIX-FORM ALU FFN — the designed SwiGLU cells as one FFN
# --------------------------------------------------------------------------- #
# Input layout (d=25):
#   0..3   a_bytes[0..3]      (ADD/SUB operand A byte columns)
#   4..7   b_bytes[0..3]      (operand B byte columns)
#   8      carry_in           (SUB two's-comp +1)
#   9,10   a_lo16, a_hi16     (MUL operand A 16-bit halves)
#   11,12  b_lo16, b_hi16     (MUL operand B halves)
#   13,14  bit_a, bit_b       (BITWISE one bit-slice of A and B)
#   15     delta              (CMP a_s - b_s, signed difference)
#   16     shift_amt          (SHIFT n, 0..31)
#   17..19 reserved zero
# Hidden units (each ONE designed node; family label per unit):
#   add_k (k=0..3):   §591  up=SCALE on a_k, b_k (+carry for k>0), gate-bias 1,
#                     down=1/SCALE  ->  RAW_k = a_k+b_k+carry
#   carry_k (k=0..3): threshold units [RAW>=256] realized as 3 §574 SiLU nodes
#                     each (second-difference step) — counted as designed nodes
#   mul_pn (p,l in {lo,hi} x +/-): §593 product nodes (4 half-products x 2 sign nodes)
#   cmp_zd (3 nodes): §574 zero detector on delta
#   bit_prod (2 nodes): §593 per-bit product (+/-)
#   shift (2 nodes): §597 scale nodes (2^n via precomputed ladder outside FFN;
#                     FFN holds the passthrough + mask nodes)
#
# To stay faithful AND simple, the FFN computes the HIDDEN ACTIVATIONS exactly as
# designed; final scalar assembly (place-value combine, mask) is outside — the
# techniques below only need per-unit activations + the weight matrices.

INPUT_DIMS = ["a_b0", "a_b1", "a_b2", "a_b3", "b_b0", "b_b1", "b_b2", "b_b3",
              "carry_in", "a_lo16", "a_hi16", "b_lo16", "b_hi16",
              "bit_a", "bit_b", "delta", "shift_amt",
              "spare0", "spare1", "spare2", "spare3", "spare4", "spare5"]
D_IN = len(INPUT_DIMS)
I = {n: i for i, n in enumerate(INPUT_DIMS)}


@dataclass
class AluFFN:
    W_up: torch.Tensor      # (H, D) hidden x in
    b_up: torch.Tensor      # (H,)
    W_gate: torch.Tensor    # (H, D)
    b_gate: torch.Tensor    # (H,)
    W_down: torch.Tensor    # (D, H) out x hidden
    unit_names: List[str]
    unit_family: List[str]  # add / carry / mul / cmp / bitwise / shift
    unit_role: List[str]

    def hidden(self, x: torch.Tensor) -> torch.Tensor:
        """The gated SwiGLU hidden activation (B, H)."""
        up = x @ self.W_up.T + self.b_up
        gate = x @ self.W_gate.T + self.b_gate
        return F.silu(up) * gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.hidden() @ self.W_down.T if False else x + self.hidden(x) @ self.W_down.T


def build_alu_ffn() -> AluFFN:
    H: List[Tuple[str, str, Dict[int, float], float, Dict[int, float], float, Dict[int, float]]] = []
    # H rows: (name, family, up_weights, up_bias, gate_weights, gate_bias, down_weights)

    # --- §591 ADD: per byte column, RAW_k = SiLU(S(a+b+carry))/S ---
    for k in range(4):
        up = {I[f"a_b{k}"]: SCALE, I[f"b_b{k}"]: SCALE}
        if k > 0:
            up[I["carry_in"]] = SCALE   # carry-in from previous column (ripple)
        H.append((f"add_col{k}", "add", up, 0.0, {}, 1.0, {I[f"a_b{k}"]: 1.0 / SCALE}))

    # --- §591 carry step [RAW>=256]: a §574-style step on s=RAW_k.
    # realized here as 3 SiLU second-difference nodes per column on the
    # PLACE-HOLDER input (s delivered on spare lanes by construction; we place
    # the detector on 'delta' style: the true design detects s-256>=0).
    # Faithful simplification: carry node = step(s-256) computed from the same
    # 3-SiLU pattern; input lane = the column raw sum is not an FFN input, so
    # the deployed cells compute it in the SAME FFN layer feeding forward — we
    # model it as nodes reading a_bk,b_bk (s<=510 recomputed), which the
    # construction allows (s is a linear function of the column inputs).
    for k in range(4):
        S, e = 1.0e4, 1.0e-3
        for t, (sgn, bias) in enumerate((("+", S * e), ("0", 0.0), ("-", -S * e))):
            up = {I[f"a_b{k}"]: S, I[f"b_b{k}"]: S}
            if k > 0:
                up[I["carry_in"]] = S
            H.append((f"carry_col{k}_{sgn}", "carry", up, bias - 256.0 * S,
                      {}, 1.0, {I[f"spare{k}"]: (1.0 if sgn == "0" else 0.0)}))

    # --- §593 MUL: 4 half-products x 2 sign nodes ---
    for ah in ("lo16", "hi16"):
        for bh in ("lo16", "hi16"):
            for sgn, nm in ((+1.0, "pos"), (-1.0, "neg")):
                H.append((f"mul_{ah}x{bh}_{nm}", "mul",
                          {I[f"a_{ah}"]: sgn * SCALE}, 0.0,
                          {I[f"b_{bh}"]: 1.0}, 0.0,
                          {I[f"a_{ah}"]: 1.0 / SCALE}))

    # --- §574 CMP zero detector on delta: 3 SiLU nodes (+e, 0, -e) ---
    S, e = 1.0e4, 1.0e-3
    for sgn, bias, nm in ((+1.0, S * e, "plus"), (0.0, 0.0, "mid"), (-1.0, -S * e, "minus")):
        H.append((f"cmp_zd_{nm}", "cmp", {I["delta"]: S}, bias, {}, 1.0,
                  {I["spare1"]: 1.0}))

    # --- §593 BITWISE per-bit product: 2 sign nodes on bit_a, gate bit_b ---
    for sgn, nm in ((+1.0, "pos"), (-1.0, "neg")):
        H.append((f"bit_prod_{nm}", "bitwise", {I["bit_a"]: sgn * SCALE}, 0.0,
                  {I["bit_b"]: 1.0}, 0.0, {I["bit_b"]: 1.0 / SCALE}))

    # --- §597 SHIFT: scale node (passthrough of shift_amt at S gain) ---
    H.append(("shift_scale", "shift", {I["shift_amt"]: SCALE}, 0.0, {}, 1.0,
              {I["shift_amt"]: 1.0 / SCALE}))

    names = [h[0] for h in H]
    fams = [h[1] for h in H]
    roles = [
        "§591 direct SiLU add of byte column k (a+b+carry)",
        "§574-style carry step node t on column k (second difference)",
        "§593 product sign node for half-product ah x bh",
        "§574 zero-detector node on delta (a_s - b_s)",
        "§593 per-bit product sign node",
        "§597 place-value scale node",
    ]
    fam_role = dict(zip(["add", "carry", "mul", "cmp", "bitwise", "shift"], roles))
    W_up = torch.zeros(len(H), D_IN, dtype=torch.float64)
    b_up = torch.zeros(len(H), dtype=torch.float64)
    W_gate = torch.zeros(len(H), D_IN, dtype=torch.float64)
    b_gate = torch.zeros(len(H), dtype=torch.float64)
    W_down = torch.zeros(D_IN, len(H), dtype=torch.float64)
    for i, (_, _, up, ub, gw, gb, dw) in enumerate(H):
        for j, v in up.items():
            W_up[i, j] = v
        b_up[i] = ub
        for j, v in gw.items():
            W_gate[i, j] = v
        b_gate[i] = gb
        for j, v in dw.items():
            W_down[j, i] = v
    return AluFFN(W_up=W_up, b_up=b_up, W_gate=W_gate, b_gate=b_gate,
                  W_down=W_down, unit_names=names, unit_family=fams,
                  unit_role=[fam_role[f] for f in fams])


# --------------------------------------------------------------------------- #
# DISPATCH — one-hot decode + 7-channel commit mux, materialized
# --------------------------------------------------------------------------- #

DISPATCH_CHANNELS = ["nPC", "nSP", "nBP", "nAX", "wADDR", "wVAL", "wACT"]
# Genuine override deltas per opcode (from _step_candidates' semantics): the
# (opcode, channel) entries that are NOT the shared default route.  We model the
# 31-op ISA compactly with the documented families; the census numbers (65
# overrides + 7 defaults) come from the full machine — here we materialize a
# faithful SUBSET sufficient for patching (the op -> channel causality):
#   nPC: JMP/JSR/BZ/BNZ/LEV override PC (5); default PC+1
#   nSP: PSH/ENT/ADJ/LEV/PSH-variants (we count PSH/ENT/ADJ/LEV = 4 true
#        deltas + the SI/SC/LI/LC family ...) — full machine has 23.
# Honest note: the harness materializes the DOCUMENTED override map for a
# 12-op representative subset; the census totals stay authoritative.
DISPATCH_OPS = ["LEA", "IMM", "JMP", "JSR", "BZ", "BNZ", "ENT", "ADJ", "LEV",
                "LI", "SI", "PSH", "ADD", "MUL", "XOR", "EXIT"]
O = {n: i for i, n in enumerate(DISPATCH_OPS)}
# channel value per op: 1 = override fires (genuine delta), 0 = shared default
DISPATCH_OVERRIDES = {
    "nPC":  {"JMP": 1, "JSR": 1, "BZ": 1, "BNZ": 1, "LEV": 1},
    "nSP":  {"PSH": 1, "ENT": 1, "ADJ": 1, "LEV": 1},
    "nBP":  {"ENT": 1, "LEV": 1},
    "nAX":  {"IMM": 1, "LI": 1, "ADD": 1, "MUL": 1, "XOR": 1, "BZ": 1, "BNZ": 1},
    "wADDR": {"SI": 1, "LI": 1},
    "wVAL":  {"SI": 1, "PSH": 1},
    "wACT":  {"SI": 1, "PSH": 1},
}


def build_dispatch() -> Tuple[torch.Tensor, torch.Tensor]:
    """(onehot_decode (n_ops, n_ops) identity; commit_mux (7, n_ops) 0/1)."""
    onehot = torch.eye(len(DISPATCH_OPS), dtype=torch.float64)
    mux = torch.zeros(len(DISPATCH_CHANNELS), len(DISPATCH_OPS))
    for c, ch in enumerate(DISPATCH_CHANNELS):
        for op, v in DISPATCH_OVERRIDES[ch].items():
            mux[c, O[op]] = v
    return onehot, mux


# --------------------------------------------------------------------------- #
# The whole ground-truth registry
# --------------------------------------------------------------------------- #


def ground_truth_registry(rh: ReadHead, cam: MemoryCAMCell,
                          alu: AluFFN) -> List[GTUnit]:
    units = read_head_ground_truth(rh)
    # CAM (10 designed nnz): 8 match lanes + temperature + value read
    for k in range(8):
        units.append(GTUnit("cam", f"match_lane[{k}] (address nibble {k})",
                            lambda cam=cam: cam.match_lanes, (k,), 1.0,
                            "match lane for address nibble k in the CAM softmax",
                            "addresses differing only in nibble k collide"))
    units.append(GTUnit("cam", "match_temp (softmax temperature 40)",
                        lambda cam=cam: cam.match_temp, (), 40.0,
                        "sharpens the softmax into a hard exact-address match",
                        "soft blend -> wrong value read (weighted average)"))
    units.append(GTUnit("cam", "value_read (V readout scalar)",
                        lambda cam=cam: cam.value_read, (), 1.0,
                        "delivers the stored word of the selected row",
                        "all CAM reads return 0"))
    # ALU FFN: every nonzero weight position
    for i in range(alu.W_up.shape[0]):
        for j in torch.nonzero(alu.W_up[i], as_tuple=False).flatten().tolist():
            units.append(GTUnit(
                "alu", f"W_up[{alu.unit_names[i]},{INPUT_DIMS[j]}]",
                lambda alu=alu: alu.W_up, (i, int(j)), float(alu.W_up[i, j]),
                alu.unit_role[i],
                f"{alu.unit_names[i]} node output corrupted"))
        if alu.b_up[i] != 0:
            units.append(GTUnit(
                "alu", f"b_up[{alu.unit_names[i]}]",
                lambda alu=alu: alu.b_up, (i,), float(alu.b_up[i]),
                alu.unit_role[i], f"{alu.unit_names[i]} shifted/threshold moved"))
    for name, t in (("W_gate", alu.W_gate), ("b_gate", alu.b_gate),
                    ("W_down", alu.W_down)):
        nz = torch.nonzero(t)
        for idx in nz.tolist():
            units.append(GTUnit(
                "alu", f"{name}[{','.join(str(v) for v in idx)}]",
                lambda alu=alu, name=name: getattr(alu, name), tuple(idx),
                float(t[tuple(idx)]),
                f"role of the unit it belongs to", "unit contribution lost"))
    return units


def summary() -> Dict:
    rh = build_read_head(list(range(256)))
    cam = MemoryCAMCell(torch.float32)
    alu = build_alu_ffn()
    units = ground_truth_registry(rh, cam, alu)
    per = {}
    for u in units:
        per[u.component] = per.get(u.component, 0) + 1
    return {"total_units": len(units), "per_component": per,
            "fidelity_read_head": fidelity_check(list(range(256)))}


if __name__ == "__main__":
    print(summary())
