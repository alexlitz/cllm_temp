#!/usr/bin/env python3
r"""twin.py — a TRAINABLE twin of the shipped fp64 min-param machine (llmvm-fp64).

*[draft — AI-written, pending review]*

Same cell structure and wiring as the census cells of ``Fp64WholeFullISAVM``
(examples/clever_fp64_machine_census.py: add/sub column cell, §593 product gate,
§653 log-sink reciprocal, bit-explosion per-bit cell, §574 zero detector + sign
read, §597 shift base, CAM match lanes, one-hot decode, the 7-channel commit mux,
the sequencer framing scalars) — but every stored weight position is a free
parameter ``theta[name]`` instead of a literal.  The fixed PLUMBING (instruction
fetch, byte / 16-bit-half / bit splitting by integer ops, the int64 +-1 divide
correction, the latest-write-wins dict behind the CAM cell, the I/O syscall
boundary) is identical to the shipped package — the same split the SGD attractor
work (docs/SGD_FULLISA_ATTRACTOR.md) uses.

Two roles:
  * training:  the unit forward functions below are differentiable in theta
               (torch fp64), used by train_rung1.py;
  * execution: ``make_trained_vm_class(theta)`` returns a subclass of the
               shipped ``Fp64WholeFullISAVM`` whose step computes every
               candidate / decode / commit through theta (gate_corpus.py,
               proof_step_trained.py).

Lanes and routing.  The commit mux is ``next_c = sum_k onehot_k * (R_c[k] . L_c)``
over a fixed lane bank ``L_c`` per channel c (PC / SP / BP / AX / write-address /
write-value / write-active).  MASKED arm: R_c restricted to the hand-built
sparsity (derived automatically from the shipped step, never retyped);
UNMASKED arm: R_c dense.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List

import numpy as np
import torch

F = torch.nn.functional
HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
PKG = os.environ.get("C4_FP64_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop"))
if PKG not in sys.path:
    sys.path.insert(0, PKG)

DT = torch.float64
M32 = 0xFFFFFFFF
NUM_OPS = 40
IO_OPS = (30, 31, 32, 33)

# --------------------------------------------------------------------------- #
# parameter layout
# --------------------------------------------------------------------------- #
LANES = {
    # channel: lane names (fixed bank; lane values computed from state + theta)
    "pc": ["pc_next", "imm", "bz_t", "bnz_t", "lev_pc"],
    "sp": ["sp", "sp_m", "sp_p", "sp_adj", "sp_ent", "sp_lev"],
    "bp": ["bp", "bp_ent", "bp_lev"],
    "ax": ["ax", "imm32", "lea", "li", "lc", "add", "sub", "eq", "ne", "lt", "gt", "le",
           "ge", "or", "and", "xor", "shl", "shr", "mul", "div", "mod"],
    "wa": ["sp_m", "stk"],
    "wv": ["ax32", "ax8", "ret", "bp32"],
    "wact": ["one"],
}
CHANNELS = list(LANES)

SPEC: Dict[str, tuple] = {
    # unit "dec": opcode one-hot decode, the 2c*op - c^2 nearest-centre head
    "dec.c": (NUM_OPS,),
    # unit "add": §591 byte-column add cell + carry/mod + byte radix recombine
    "add.wa": (), "add.wb": (), "add.wc": (), "add.wd": (), "add.mb": (), "add.rad": (),
    # unit "mul": §593 product gate p = wd * silu(wu*a) * (wg*b), half radix
    "mul.wu": (), "mul.wg": (), "mul.wd": (), "mul.wH": (),
    # unit "bit": per-bit §593 product + per-op combine + 2^i ladder base
    "bit.wu": (), "bit.wd": (), "bit.comb": (3, 3), "bit.w2": (),
    # unit "cmp": §574 zero detector (3 SiLU nodes) + threshold, sign reads, combos
    "cmp.s": (3,), "cmp.b": (2,), "cmp.d": (3,), "cmp.teq": (),
    "cmp.lt": (2,), "cmp.gt": (2,), "cmp.combo": (6, 4),
    # unit "fold": two's-complement sign fold + the 2^32 value-fold base (fp_mask)
    "fold.sign": (), "fold.fold": (),
    # unit "shift": §597 scale base
    "shift.w2": (),
    # unit "div": §653 log-sink reciprocal: log seeds, query lanes, sink route/value
    "div.L16": (), "div.Ld": (15,), "div.wq": (8,), "div.route": (), "div.sinkv": (),
    # unit "cam": match lanes, match threshold, value read
    "cam.wm": (8,), "cam.tc": (), "cam.wv": (),
    # unit "frame": sequencer framing scalars
    "frame.pc_inc": (), "frame.stride": (), "frame.lev": (), "frame.jsr_inc": (),
    "frame.b256": (), "frame.b128": (),
}
for _c, _l in LANES.items():
    SPEC[f"route.{_c}"] = (NUM_OPS, len(_l))

UNIT_OF = lambda name: name.split(".")[0]  # noqa: E731
CMP_OPS = ["EQ", "NE", "LT", "GT", "LE", "GE"]
BIT_OPS = ["OR", "AND", "XOR"]


def n_positions(theta, mask=None) -> int:
    n = 0
    for k, v in theta.items():
        a = np.asarray(v, dtype=np.float64)
        if mask is not None and k in mask:
            a = a * mask[k]
        n += int(np.count_nonzero(a))
    return n


# --------------------------------------------------------------------------- #
# the unit forward functions (torch; differentiable in theta)
# --------------------------------------------------------------------------- #
def _t(x):
    if isinstance(x, (int, float, np.ndarray)):
        return torch.tensor(x, dtype=DT)
    return x


def silu(x):
    return F.silu(x)


def dec_logits(th, op):
    """op (B,) fp64 -> logits (B,40): 2*c*op - c^2 (argmax = nearest centre)."""
    c = _t(th["dec.c"])
    return 2.0 * op.unsqueeze(-1) * c - c * c


def dec_onehot(th, op):
    lg = dec_logits(th, op)
    return F.one_hot(lg.argmax(-1), NUM_OPS).to(DT)


def add_column(th, a, b, c):
    """one byte column: raw = wd*silu(wa*a + wb*b + wc*c); cout = floor(raw/mb);
    res = raw - mb*cout.  a,b in [0,255], c in {0,1}."""
    raw = th["add.wd"] * silu(th["add.wa"] * a + th["add.wb"] * b + th["add.wc"] * c)
    cout = torch.floor(raw / th["add.mb"])
    res = raw - th["add.mb"] * cout
    return raw, cout, res


def _bytes(x):
    xi = x.round().to(torch.int64) & M32
    return [((xi >> (8 * k)) & 0xFF).to(DT) for k in range(4)]


def add32(th, v, x, sub=False):
    """32-bit v + x (or v - x via ~x + 1) through the trained column cell, 4-column
    ripple, radix recombine.  Byte split / complement are fixed plumbing."""
    if sub:
        xi = (~(x.round().to(torch.int64) & M32)) & M32
        x = xi.to(DT)
        carry = torch.ones_like(v)
    else:
        carry = torch.zeros_like(v)
    vb, xb = _bytes(v), _bytes(x)
    out = torch.zeros_like(v)
    scale = torch.ones_like(v)
    for k in range(4):
        _, carry, res = add_column(th, vb[k], xb[k], carry)
        out = out + res * scale
        scale = scale * th["add.rad"]
    return out


def mul_gate(th, a, b):
    return silu(th["mul.wu"] * a) * (th["mul.wg"] * b) * th["mul.wd"]


def mul32(th, a, b):
    """(a*b) mod 2^32 via 3 trained half-products + trained half radix; the 16-bit
    split and the final int64 fold are the shipped plumbing."""
    ai = a.round().to(torch.int64) & M32
    bi = b.round().to(torch.int64) & M32
    al = (ai & 0xFFFF).to(DT); ah = ((ai >> 16) & 0xFFFF).to(DT)
    bl = (bi & 0xFFFF).to(DT); bh = ((bi >> 16) & 0xFFFF).to(DT)
    low = mul_gate(th, al, bl) + (mul_gate(th, al, bh) + mul_gate(th, ah, bl)) * th["mul.wH"]
    li = low.round().to(torch.int64) & M32
    return li.to(DT)


def bit_lane(th, a, b):
    """per-bit cell: p = wd*silu(wu*a)*b; r_op = ca*a + cb*b + cp*p (OR, AND, XOR)."""
    p = silu(th["bit.wu"] * a) * b * th["bit.wd"]
    C = _t(th["bit.comb"])
    return [C[i, 0] * a + C[i, 1] * b + C[i, 2] * p for i in range(3)]


def bitwise32(th, a, b):
    ai = a.round().to(torch.int64) & M32
    bi = b.round().to(torch.int64) & M32
    sh = torch.arange(32)
    ab = ((ai.unsqueeze(-1) >> sh) & 1).to(DT)
    bb = ((bi.unsqueeze(-1) >> sh) & 1).to(DT)
    rs = bit_lane(th, ab, bb)
    pw = _t(th["bit.w2"]) ** sh.to(DT)
    return [(r * pw).sum(-1) for r in rs]


def fold_signed(th, v):
    return torch.where(v >= th["fold.sign"], v - th["fold.fold"], v)


def fmask(th, x):
    """fp_mask with the trained value-fold base (shipped: 2^32 literal)."""
    m = th["fold.fold"]
    return x - m * torch.floor(x / m)


def zd(th, d):
    s, b, dd = _t(th["cmp.s"]), _t(th["cmp.b"]), _t(th["cmp.d"])
    return (dd[0] * silu(s[0] * d + b[0]) + dd[1] * silu(s[1] * d)
            + dd[2] * silu(s[2] * d + b[1]))


def cmp_feats(th, d):
    eq = (zd(th, d) > th["cmp.teq"]).to(DT)
    L, G = _t(th["cmp.lt"]), _t(th["cmp.gt"])
    lt = (L[0] * d + L[1] > 0).to(DT)
    gt = (G[0] * d + G[1] > 0).to(DT)
    return eq, lt, gt


def eqz_gate(th, x):
    return zd(th, x) > th["cmp.teq"]


def cmp6(th, v, ax):
    d = fold_signed(th, v) - fold_signed(th, ax)
    eq, lt, gt = cmp_feats(th, d)
    feats = torch.stack([eq, lt, gt, torch.ones_like(eq)], -1)
    C = _t(th["cmp.combo"])
    return [(feats * C[i]).sum(-1) for i in range(6)]


def shift2(th, v, n):
    """SHL/SHR exactly as the shipped _shift_candidates, base 2 -> theta."""
    n_c = torch.clamp(n, max=32.0)
    two_n = torch.pow(_t(th["shift.w2"]), n_c)
    shl = fmask(th, v * two_n)
    vs = fold_signed(th, v)
    shr = fmask(th, torch.floor(vs / two_n))
    return shl, shr


def recip(th, b):
    """§653 log-sink reciprocal with trained seeds:
    logv_j = wq_j * (j*L16 + Ld[d_j]) over the nibbles d_j of (b-1);
    recip = route*e^-mx / (sinkv*e^-mx + sum_j e^(logv_j - mx))."""
    m = (b.round().to(torch.int64) - 1) & M32
    d = torch.stack([((m >> (4 * j)) & 0xF) for j in range(8)], -1)      # (B,8) int
    Ld = torch.cat([torch.zeros(1, dtype=DT), _t(th["div.Ld"])])         # index 0 unused
    Ld_full = torch.cat([Ld[:1], Ld[1:]])
    seeds = Ld_full[d.clamp(min=0)]                                       # (B,8)
    j = torch.arange(8, dtype=DT)
    logv = _t(th["div.wq"]) * (j * th["div.L16"] + seeds)
    logv = torch.where(d > 0, logv, torch.full_like(logv, -1e30))
    mx = torch.clamp(logv.max(-1).values, min=0.0)
    e0 = torch.exp(-mx)
    denom = th["div.sinkv"] * e0 + torch.exp(logv - mx.unsqueeze(-1)).sum(-1)
    return th["div.route"] * e0 / denom


def divmod32(th, a, b):
    """(a//b, a%b) with (0,0) at b==0: trained reciprocal, then the shipped
    plumbing (round, one +-1 int64 correction, remainder, b==0 select)."""
    r = recip(th, torch.where(b == 0, torch.ones_like(b), b))
    q = (a * r).round()
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    qi = q.to(torch.int64)
    hi = qi * bi
    q = torch.where(hi > ai, q - 1.0, q)
    q = torch.where(hi + bi <= ai, q + 1.0, q)
    qi = q.round().to(torch.int64)
    rr = (ai - qi * bi)
    zb = b == 0
    q = torch.where(zb, torch.zeros_like(q), q)
    rr = torch.where(zb, torch.zeros_like(rr), rr)
    return q, (rr & M32).to(DT)


def cam_match(th, eqpat):
    """eqpat (N,8) in {0,1}: per-nibble address equality -> full-match decision."""
    return ((eqpat * _t(th["cam.wm"])).sum(-1) > th["cam.tc"])


# --------------------------------------------------------------------------- #
# lanes of one step, given state + memory reads (all through theta)
# --------------------------------------------------------------------------- #
def step_lanes(th, PC, SP, BP, AX, imm, rd):
    """rd(addr) -> latest value (the CAM read; already * cam.wv).  Returns
    {channel: (B, n_lanes)}.  Mirrors the shipped _step_candidates exactly, with
    each literal replaced by its theta position."""
    st = th["frame.stride"]
    stk = rd(SP)
    li_v = rd(AX)
    lev_bp = rd(BP)
    lev_pc = rd(BP + st)
    pc_next = PC + th["frame.pc_inc"]
    eqz = eqz_gate(th, AX)                                 # branch gate (AX == 0)
    v = fmask(th, stk)
    axm = fmask(th, AX)
    lc_b = li_v - th["frame.b256"] * torch.floor(li_v / th["frame.b256"])
    lc_s = torch.where(lc_b >= th["frame.b128"], lc_b - th["frame.b256"], lc_b)
    cm = cmp6(th, stk, AX)
    bw = bitwise32(th, v, axm)
    shl, shr = shift2(th, v, AX)
    q, r = divmod32(th, v, axm)
    L = {
        "pc": [pc_next, imm, torch.where(eqz, imm, pc_next),
               torch.where(eqz, pc_next, imm), lev_pc],
        "sp": [SP, SP - st, SP + st, SP + st * imm, SP - st - st * imm,
               BP + th["frame.lev"]],
        "bp": [BP, SP - st, lev_bp],
        "ax": [AX, fmask(th, imm), fmask(th, BP + st * imm), fmask(th, li_v),
               fmask(th, lc_s), add32(th, stk, AX), add32(th, stk, AX, sub=True)]
              + cm + bw + [shl, shr, mul32(th, v, axm), fmask(th, q), fmask(th, r)],
        "wa": [SP - st, stk],
        "wv": [fmask(th, AX), AX - th["frame.b256"] * torch.floor(AX / th["frame.b256"]),
               fmask(th, PC + th["frame.jsr_inc"]), fmask(th, BP)],
        "wact": [PC * 0.0 + 1.0],
    }
    return L


def route(th, onehot, lanes, mask=None):
    out = {}
    lanes = {c: torch.stack(lanes[c], -1) for c in CHANNELS}
    for c in CHANNELS:
        R = _t(th[f"route.{c}"])
        if mask is not None:
            R = R * mask[f"route.{c}"]
        coef = onehot @ R                                   # (B, n_lanes)
        out[c] = (coef * lanes[c]).sum(-1)
    return out


# --------------------------------------------------------------------------- #
# the executable trained machine
# --------------------------------------------------------------------------- #
def theta_as_floats(theta):
    out = {}
    for k, v in theta.items():
        a = np.asarray(v, dtype=np.float64)
        out[k] = float(a) if a.ndim == 0 else torch.tensor(a, dtype=DT)
    return out


def make_trained_vm_class(theta, mask=None):
    from c4vm_minflop import isa
    from c4vm_minflop.fp64_whole import Fp64WholeFullISAVM
    from c4vm_minflop.vm_fullisa import FullISACleverVM

    th = theta_as_floats(theta)
    rmask = None
    if mask is not None:
        rmask = {k: torch.tensor(np.asarray(v), dtype=DT) for k, v in mask.items()}

    # the CAM match cell must select exactly the full-match rows on its whole
    # domain (256 equality patterns) for the dict lookup below to equal it
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=DT)
    want = pats.sum(-1) == 8
    cam_ok = bool((cam_match(th, pats) == want).all())

    class TrainedFp64VM(Fp64WholeFullISAVM):
        THETA = th
        RMASK = rmask
        CAM_CELL_OK = cam_ok

        def _rd(self, addr):
            return self.mem.read(addr) * self.THETA["cam.wv"]

        def _decode(self, op_f):
            return dec_onehot(self.THETA, op_f)

        def _commit(self, onehot, lanes):
            return route(self.THETA, onehot, lanes, rmask)

        def _is_halt(self, onehot):
            return onehot[:, isa.HALT] > 0.5

        def _neural_step(self):
            th = self.THETA
            op_f, imm_f, in_range = self.code.fetch(self.PC)
            onehot = self._decode(op_f)
            lanes = step_lanes(th, self.PC, self.SP, self.BP, self.AX, imm_f, self._rd)
            nx = self._commit(onehot, lanes)
            is_halt = self._is_halt(onehot)
            alive = (~self.halted) & (in_range > 0.5)
            self.PC = torch.where(alive, nx["pc"], self.PC)
            self.SP = torch.where(alive, nx["sp"], self.SP)
            self.BP = torch.where(alive, nx["bp"], self.BP)
            self.AX = torch.where(alive, nx["ax"], self.AX)
            self.mem.write(nx["wa"], nx["wv"], nx["wact"] * alive.to(DT))
            self.halted = self.halted | (is_halt & (~self.halted)) | (in_range <= 0.5)

        def step(self):
            # the shipped I/O-syscall intercept (FullISACleverVM.step), unchanged;
            # every non-I/O op runs the trained datapath
            op_f, imm_f, in_range = self.code.fetch(self.PC)
            op_i = int(op_f[0].round().item())
            if (in_range[0] <= 0.5) or bool(self.halted[0]) or (op_i not in IO_OPS):
                return self._neural_step()
            saved = FullISACleverVM.__bases__[0].step
            try:
                FullISACleverVM.__bases__[0].step = lambda s: s._neural_step()
                return FullISACleverVM.step(self)
            finally:
                FullISACleverVM.__bases__[0].step = saved

    return TrainedFp64VM
