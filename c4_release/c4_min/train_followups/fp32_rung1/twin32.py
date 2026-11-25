#!/usr/bin/env python3
r"""twin32.py — a TRAINABLE twin of the shipped fp32 limb machine (llmvm-fp32,
``Fp32LimbFullISAVM``), the fp32 counterpart of train_from_random/twin.py.

*[draft — AI-written, pending review]*

Every 32-bit value is a (hi, lo) pair of 16-bit halves, as in the shipped machine.
Every stored weight position of the cell structure is a free parameter
``theta[name]``.  On the machine path every unit runs in torch.float32 (theta cast
to fp32 0-dim tensors, inputs fp32); the training losses call the same functions
with float64 tensors (the functions are dtype-generic).

Units (shipped fp32 code they stand in for):
  dec    40 decode centres, logits 2 c op - c^2            (_one_hot)
  add    byte column  raw = wd*silu(wa a + wb b + wc c), carry floor(raw/mb), radix
         rad; 4 columns -> halves lo = r0 + rad r1, hi = r2 + rad r3
         (_add32_halves / _sub32_halves on ADD/SUB and inside DIV/SHR)
  half   the half base H: carry normaliser hnorm (lo -> floor(lo/H) carry, hi mod H)
         and fold16 (_fold16, the carries of every address/framing add)
  mul    §593 gate (silu(wu a)+silu(wn a))*(wg b)*wd on byte limbs, limb radix r
         (limbs.limb_mul_from_limbs, swiglu_mul593)
  bit    per-bit gate (silu(wu a)+silu(wn a))*b*wd, 3x3 combine, ladder base w2 on
         16-bit halves (BitSerialBitwise, _SCALE_593 form)
  cmp    zero detector + sign reads on HALF differences |d| < 2^16, sign threshold
         fold.sign (32768), 6x4 predicate combine; the half -> 32-bit composition is
         the fixed boolean plumbing of _eq_halves / _ge_s32_halves
  shift  base w2 of 2^n (_pow2_halves); SHL via mul, SHR via div (_shr_halves)
  div    bit-serial restoring division (_divmod_halves): trained doubling factor dbl
         and quotient increment qinc; compare = cmp unit, subtract = add unit
  cam    8 nibble match lanes, threshold, value read (as the fp64 twin)
  byte   b256 / b128 (LC / SC byte fold, signed-char threshold)
  frame  pc_inc, stride, lev, jsr_inc
  route  7-channel commit mux over a fixed lane bank; one coefficient per (op, lane)
         applied to both halves

Fixed plumbing (same split as the fp64 twin): fetch, integer byte / bit splitting of
the halves, the latest-write-wins dict behind the CAM cell, the I/O intercept.
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np
import torch

F = torch.nn.functional
HERE = os.path.dirname(os.path.abspath(__file__))
C4R = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPO = os.path.abspath(os.path.join(C4R, ".."))
PKG = os.environ.get("C4_FP32_PKG", os.path.join(REPO, "hf_release", "c4-vm-minflop-fp32"))
if PKG not in sys.path:
    sys.path.insert(0, PKG)

FP = torch.float32
NUM_OPS = 40
IO_OPS = (30, 31, 32, 33)
M16 = 0xFFFF

LANES = {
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
    "dec.c": (NUM_OPS,),
    "add.wa": (), "add.wb": (), "add.wc": (), "add.wd": (), "add.mb": (), "add.rad": (),
    "half.H": (),
    "mul.wu": (), "mul.wn": (), "mul.wg": (), "mul.wd": (), "mul.r": (),
    "bit.wu": (), "bit.wn": (), "bit.wd": (), "bit.comb": (3, 3), "bit.w2": (),
    "cmp.s": (3,), "cmp.b": (2,), "cmp.d": (3,), "cmp.teq": (),
    "cmp.lt": (2,), "cmp.gt": (2,), "cmp.combo": (6, 4),
    "fold.sign": (),
    "shift.w2": (),
    "div.dbl": (), "div.qinc": (),
    "cam.wm": (8,), "cam.tc": (), "cam.wv": (),
    "frame.pc_inc": (), "frame.stride": (), "frame.lev": (), "frame.jsr_inc": (),
    "frame.b256": (), "frame.b128": (),
}
for _c, _l in LANES.items():
    SPEC[f"route.{_c}"] = (NUM_OPS, len(_l))

UNIT_OF = lambda name: name.split(".")[0]  # noqa: E731
CMP_OPS = ["EQ", "NE", "LT", "GT", "LE", "GE"]


def silu(x):
    return F.silu(x)


def T_(th, k):
    return th[k]


# --------------------------------------------------------------------------- #
# plumbing (integer splitting, as the fp64 twin's _bytes)
# --------------------------------------------------------------------------- #
def _bytes_h(hi, lo):
    hi_i = hi.round().to(torch.int64) & M16
    lo_i = lo.round().to(torch.int64) & M16
    dt = lo.dtype
    return [(lo_i & 0xFF).to(dt), (lo_i >> 8).to(dt), (hi_i & 0xFF).to(dt), (hi_i >> 8).to(dt)]


def _bits16(x):
    xi = x.round().to(torch.int64) & M16
    sh = torch.arange(16)
    return ((xi.unsqueeze(-1) >> sh) & 1).to(x.dtype)


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #
def dec_logits(th, op):
    c = th["dec.c"]
    return 2.0 * op.unsqueeze(-1) * c - c * c


def dec_onehot(th, op):
    return F.one_hot(dec_logits(th, op).argmax(-1), NUM_OPS).to(op.dtype)


def add_column(th, a, b, c):
    raw = th["add.wd"] * silu(th["add.wa"] * a + th["add.wb"] * b + th["add.wc"] * c)
    cout = torch.floor(raw / th["add.mb"])
    res = raw - th["add.mb"] * cout
    return raw, cout, res


def add32h(th, vh, vl, xh, xl, sub=False):
    """(v +- x) mod 2^32 on halves through the trained byte column (4-column ripple,
    radix recombine into halves).  The complement for SUB is fixed plumbing."""
    if sub:
        xh = ((~(xh.round().to(torch.int64) & M16)) & M16).to(vl.dtype)
        xl = ((~(xl.round().to(torch.int64) & M16)) & M16).to(vl.dtype)
        carry = torch.ones_like(vl)
    else:
        carry = torch.zeros_like(vl)
    vb, xb = _bytes_h(vh, vl), _bytes_h(xh, xl)
    r = []
    for k in range(4):
        _, carry, res = add_column(th, vb[k], xb[k], carry)
        r.append(res)
    lo = r[0] + th["add.rad"] * r[1]
    hi = r[2] + th["add.rad"] * r[3]
    return hi, lo


def fold16(th, x):
    H = th["half.H"]
    return x - H * torch.floor(x / H)


def hnorm(th, hi, lo):
    """carry-normalise a half pair: lo -> [0,H) with carry floor(lo/H) into hi, hi mod H."""
    H = th["half.H"]
    c = torch.floor(lo / H)
    lo = lo - H * c
    hi = hi + c
    return hi - H * torch.floor(hi / H), lo


def mul_gate(th, a, b):
    return (silu(th["mul.wu"] * a) + silu(th["mul.wn"] * a)) * (th["mul.wg"] * b) * th["mul.wd"]


def mul32h(th, ah, al, bh, bl):
    A, B = _bytes_h(ah, al), _bytes_h(bh, bl)
    cols = [torch.zeros_like(al) for _ in range(4)]
    for i in range(4):
        for j in range(4 - i):
            cols[i + j] = cols[i + j] + mul_gate(th, A[i], B[j])
    r = th["mul.r"]
    carry = torch.zeros_like(al)
    out = []
    for p in range(4):
        v = cols[p] + carry
        carry = torch.floor(v / r)
        out.append(v - r * carry)
    lo = out[0] + r * out[1]
    hi = out[2] + r * out[3]
    return fold16(th, hi), fold16(th, lo)


def bit_lane(th, a, b):
    p = (silu(th["bit.wu"] * a) + silu(th["bit.wn"] * a)) * b * th["bit.wd"]
    C = th["bit.comb"]
    return [C[i, 0] * a + C[i, 1] * b + C[i, 2] * p for i in range(3)]


def bitwise16(th, a, b):
    ab, bb = _bits16(a), _bits16(b)
    rs = bit_lane(th, ab, bb)
    pw = th["bit.w2"] ** torch.arange(16, dtype=a.dtype)
    return [(r * pw).sum(-1) for r in rs]


def zd(th, d):
    s, b, dd = th["cmp.s"], th["cmp.b"], th["cmp.d"]
    return (dd[0] * silu(s[0] * d + b[0]) + dd[1] * silu(s[1] * d)
            + dd[2] * silu(s[2] * d + b[1]))


def cmp_feats(th, d):
    eq = (zd(th, d) > th["cmp.teq"]).to(d.dtype)
    L, G = th["cmp.lt"], th["cmp.gt"]
    lt = (L[0] * d + L[1] > 0).to(d.dtype)
    gt = (G[0] * d + G[1] > 0).to(d.dtype)
    return eq, lt, gt


def eqz(th, x):
    return zd(th, x) > th["cmp.teq"]


def cmp32_feats(th, vh, vl, xh, xl):
    """(EQ, LT_signed, GT_signed, LT_unsigned) from the half features; the boolean
    composition mirrors _eq_halves / _ge_s32_halves / _ge_u32_halves."""
    eh, lh, gh = cmp_feats(th, vh - xh)
    el, ll, gl = cmp_feats(th, vl - xl)
    EQ = eh * el
    GTu = torch.clamp(gh + eh * gl, max=1.0)
    LTu = torch.clamp(lh + eh * ll, max=1.0)
    sa = vh >= th["fold.sign"]
    sb = xh >= th["fold.sign"]
    diff = sa ^ sb
    GT = torch.where(diff, sb.to(vl.dtype), GTu)
    LT = torch.where(diff, sa.to(vl.dtype), LTu)
    return EQ, LT, GT, LTu


def cmp6(th, vh, vl, xh, xl):
    EQ, LT, GT, _ = cmp32_feats(th, vh, vl, xh, xl)
    feats = torch.stack([EQ, LT, GT, torch.ones_like(EQ)], -1)
    C = th["cmp.combo"]
    return [(feats * C[i]).sum(-1) for i in range(6)]


def pow2h(th, n):
    w2 = th["shift.w2"]
    p = w2 ** torch.clamp(n, max=31.0)
    p = torch.where(n >= 32.0, torch.zeros_like(p), p)
    return fold16(th, torch.floor(p / th["half.H"])), fold16(th, p)


def shl1(th, hi, lo, bit):
    dbl, H = th["div.dbl"], th["half.H"]
    lo2 = lo * dbl + bit
    c = torch.floor(lo2 / H)
    lo = lo2 - c * H
    hi2 = hi * dbl + c
    return hi2 - torch.floor(hi2 / H) * H, lo


def divmod32h(th, vh, vl, dh, dl):
    """unsigned restoring long division on halves (_divmod_halves), (0,0) at d == 0."""
    vh, vl = fold16(th, vh), fold16(th, vl)
    z = torch.zeros_like(vl)
    bh, bl = _bits16(vh), _bits16(vl)
    qh, ql, rh, rl = z, z, z, z
    for i in range(31, -1, -1):
        bit = bh[..., i - 16] if i >= 16 else bl[..., i]
        rh, rl = shl1(th, rh, rl, bit)
        qh, ql = shl1(th, qh, ql, z)
        _, _, _, LTu = cmp32_feats(th, rh, rl, dh, dl)
        ge = LTu < 0.5
        sh, sl = add32h(th, rh, rl, dh, dl, sub=True)
        rh = torch.where(ge, sh, rh)
        rl = torch.where(ge, sl, rl)
        ql = torch.where(ge, ql + th["div.qinc"], ql)
    dz = eqz(th, dh) & eqz(th, dl)
    qh, ql = torch.where(dz, z, qh), torch.where(dz, z, ql)
    rh, rl = torch.where(dz, z, rh), torch.where(dz, z, rl)
    return fold16(th, qh), fold16(th, ql), fold16(th, rh), fold16(th, rl)


def shr32h(th, vh, vl, n):
    """arithmetic SHR as the shipped _shr_halves (m = 2^32 - 1), on twin units."""
    vh, vl = fold16(th, vh), fold16(th, vl)
    z = torch.zeros_like(vl)
    neg = vh >= th["fold.sign"]
    nh, nl = add32h(th, z, z, vh, vl, sub=True)
    magh, magl = torch.where(neg, nh, vh), torch.where(neg, nl, vl)
    dh, dl = pow2h(th, n)
    qh, ql, _, _ = divmod32h(th, magh, magl, dh, dl)
    one = torch.ones_like(vl)
    dm1h, dm1l = add32h(th, dh, dl, z, one, sub=True)
    adjh, adjl = add32h(th, magh, magl, dm1h, dm1l)
    qnh, qnl, _, _ = divmod32h(th, adjh, adjl, dh, dl)
    ngh, ngl = add32h(th, z, z, qnh, qnl, sub=True)
    oh, ol = torch.where(neg, ngh, qh), torch.where(neg, ngl, ql)
    big = n >= 32.0
    Hm1 = th["half.H"] - 1.0
    oh = torch.where(big & neg, Hm1 + z, oh)
    ol = torch.where(big & neg, Hm1 + z, ol)
    return fold16(th, oh), fold16(th, ol)


def cam_match(th, eqpat):
    return ((eqpat * th["cam.wm"]).sum(-1) > th["cam.tc"])


# --------------------------------------------------------------------------- #
# lanes of one step (mirrors Fp32LimbFullISAVM._candidates; every literal -> theta)
# --------------------------------------------------------------------------- #
def step_lanes(th, PC, SP, BP, AX, IMM, rd, cache=None):
    """PC..IMM: (hi, lo) pairs; rd(hi, lo) -> (hi, lo) (the CAM read, * cam.wv).
    Returns {channel: [ (hi, lo) per lane ]}."""
    st = th["frame.stride"]
    f = lambda p: (fold16(th, p[0]), fold16(th, p[1]))  # noqa: E731
    (PCh, PCl), (SPh, SPl), (BPh, BPl), (AXh, AXl), (Ih, Il) = PC, SP, BP, AX, IMM
    z = torch.zeros_like(PCl)
    one = torch.ones_like(PCl)
    stk = rd(SPh, SPl)
    li = rd(AXh, AXl)
    lev_bp = rd(BPh, BPl)
    lev_pc = rd(*hnorm(th, BPh, BPl + st))
    pc_next = hnorm(th, PCh, PCl + th["frame.pc_inc"])
    axz = eqz(th, AXh) & eqz(th, AXl)
    v = f(stk)
    axm = f(AX)
    imm = (Ih, Il)
    bz = (torch.where(axz, Ih, pc_next[0]), torch.where(axz, Il, pc_next[1]))
    bnz = (torch.where(axz, pc_next[0], Ih), torch.where(axz, pc_next[1], Il))
    sp_m = hnorm(th, SPh, SPl - st)
    sp_p = hnorm(th, SPh, SPl + st)
    sp_adj = hnorm(th, SPh + st * Ih, SPl + st * Il)
    sp_ent = hnorm(th, SPh - st * Ih, SPl - st - st * Il)
    sp_lev = hnorm(th, BPh, BPl + th["frame.lev"])
    lea = f(hnorm(th, BPh + st * Ih, BPl + st * Il))
    b256, b128 = th["frame.b256"], th["frame.b128"]
    ax8 = (z, AXl - b256 * torch.floor(AXl / b256))
    ret = f(hnorm(th, PCh, PCl + th["frame.jsr_inc"]))
    if cache is not None and "alu" in cache:
        alu = cache["alu"]
    else:
        alu = _alu_lanes(th, v, axm, li, z)
        if cache is not None:
            cache["alu"] = [(a.detach(), b.detach()) for a, b in alu]
    return {
        "pc": [pc_next, imm, bz, bnz, lev_pc],
        "sp": [(SPh, SPl), sp_m, sp_p, sp_adj, sp_ent, sp_lev],
        "bp": [(BPh, BPl), sp_m, lev_bp],
        "ax": [(AXh, AXl), f(imm), lea] + list(alu),
        "wa": [sp_m, stk],
        "wv": [axm, ax8, ret, f((BPh, BPl))],
        "wact": [(z, one)],
    }


def _alu_lanes(th, v, axm, li, z):
    """the frame-independent AX lanes (li, lc, add, sub, 6 cmp, 3 bitwise, shl, shr,
    mul, div, mod), in LANES['ax'] order from 'li'."""
    f = lambda p: (fold16(th, p[0]), fold16(th, p[1]))  # noqa: E731
    b256, b128 = th["frame.b256"], th["frame.b128"]
    lc_b = li[1] - b256 * torch.floor(li[1] / b256)
    neg = lc_b >= b128
    lcn = hnorm(th, z, lc_b - b256)
    lc = f((torch.where(neg, lcn[0], z), torch.where(neg, lcn[1], lc_b)))
    add = f(add32h(th, v[0], v[1], axm[0], axm[1]))
    sub = f(add32h(th, v[0], v[1], axm[0], axm[1], sub=True))
    cm = [(z, c) for c in cmp6(th, v[0], v[1], axm[0], axm[1])]
    bl = bitwise16(th, fold16(th, v[1]), fold16(th, axm[1]))
    bh = bitwise16(th, fold16(th, v[0]), fold16(th, axm[0]))
    bw = [f((bh[i], bl[i])) for i in range(3)]
    nsh = torch.where(axm[0] > 0, torch.full_like(axm[1], 63.0),
                      torch.clamp(fold16(th, axm[1]), max=63.0))
    p2 = pow2h(th, nsh)
    shl = mul32h(th, v[0], v[1], p2[0], p2[1])
    shr = shr32h(th, v[0], v[1], nsh)
    mul = mul32h(th, v[0], v[1], axm[0], axm[1])
    qh, ql, rh_, rl_ = divmod32h(th, v[0], v[1], axm[0], axm[1])
    return [f(li), lc, add, sub] + cm + bw + [shl, shr, mul, (qh, ql), (rh_, rl_)]


def stack_lanes(L):
    return {c: torch.stack([torch.stack(p, -1) for p in L[c]], 1) for c in CHANNELS}


def route(th, onehot, lanes, mask=None):
    """lanes: {c: (B, n_lanes, 2)} -> {c: (B, 2)}."""
    out = {}
    for c in CHANNELS:
        R = th[f"route.{c}"]
        if mask is not None:
            R = R * mask[f"route.{c}"].to(R.dtype)
        coef = onehot.to(R.dtype) @ R
        out[c] = (coef.unsqueeze(-1).to(lanes[c].dtype) * lanes[c]).sum(1)
    return out


# --------------------------------------------------------------------------- #
def theta_as(theta, dtype=FP):
    out = {}
    for k, v in theta.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().to(dtype)
        else:
            out[k] = torch.tensor(np.asarray(v, dtype=np.float64), dtype=dtype)
    return out


def theta32_exact(theta):
    """every theta value must be fp32-representable (the machine is fp32)."""
    bad = []
    for k, v in theta.items():
        a = np.asarray(v, dtype=np.float64)
        if not np.array_equal(a.astype(np.float32).astype(np.float64), a):
            bad.append(k)
    return bad


def make_trained_vm_class(theta, mask=None):
    from c4vm_minflop_fp32 import isa
    from c4vm_minflop_fp32.fp32_limb import Fp32LimbFullISAVM

    th = theta_as(theta, FP)
    rmask = None if mask is None else {k: torch.tensor(np.asarray(v), dtype=FP)
                                       for k, v in mask.items()}
    pats = torch.tensor([[(p >> j) & 1 for j in range(8)] for p in range(256)], dtype=FP)
    cam_ok = bool((cam_match(th, pats) == (pats.sum(-1) == 8)).all())

    class TrainedFp32VM(Fp32LimbFullISAVM):
        THETA = th
        RMASK = rmask
        CAM_CELL_OK = cam_ok
        NOT_FP32 = theta32_exact(theta)

        def _rd(self, hi, lo):
            vh, vl = self.mem.read(hi, lo)
            w = self.THETA["cam.wv"]
            return vh * w, vl * w

        def _neural_step(self, op, imm_hi, imm_lo, in_range):
            t = self.THETA
            onehot = dec_onehot(t, op)
            L = step_lanes(t, (self.PChi, self.PClo), (self.SPhi, self.SPlo),
                           (self.BPhi, self.BPlo), (self.AXhi, self.AXlo),
                           (imm_hi, imm_lo), self._rd)
            nx = route(t, onehot, stack_lanes(L), self.RMASK)
            is_halt = onehot[:, isa.HALT] > 0.5
            alive = (~self.halted) & (in_range > 0.5)
            af = alive.to(FP)
            for reg, c in (("PC", "pc"), ("SP", "sp"), ("BP", "bp"), ("AX", "ax")):
                setattr(self, reg + "hi", torch.where(alive, nx[c][:, 0], getattr(self, reg + "hi")))
                setattr(self, reg + "lo", torch.where(alive, nx[c][:, 1], getattr(self, reg + "lo")))
            self.mem.write(nx["wa"][:, 0], nx["wa"][:, 1], nx["wv"][:, 0], nx["wv"][:, 1],
                           nx["wact"][:, 1] * af)
            self.halted = self.halted | (is_halt & (~self.halted)) | (in_range <= 0.5)

    return TrainedFp32VM
