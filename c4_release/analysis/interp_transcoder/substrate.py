# substrate.py — the transcoder testbed: the INTERP_SAE min-flop layer machine
# (analysis/interp_sae/minflop_machine.py, imported UNMODIFIED) + a genuine
# x1-only layer-2 ("R1 bus readout") so the MLP is causally load-bearing.
#
# WHY A NEW READOUT IS NEEDED (measured in check_vacuity()):
#   MinFlopLayerMachine.readout() recomputes every op result from the INTEGER
#   operands (a_i, b_i, imm) and reads x1 ONLY at dim 48 (sinkval, written by
#   the ATTENTION head).  The designed MLP's outputs (dims 52/53/54/57/59) are
#   never read -> replacing the MLP by anything (even zeros) leaves `out`
#   byte-exact.  A replacement-fidelity / attribution-graph test on that
#   readout would be vacuous, so we add R1:
#
#   x1  = xa + W_down h                     (verbatim substrate, fp64)
#   out = UNEMBED(x1)                       per-op linear target T_op(x1)
#                                           + the VM commit path (round, mask)
#
#   NO layer-2 MLP: the whole-value 32-bit wrap (carry-out of a+b) CANNOT be
#   an exact fp64 SiLU step — a step sharp to 1 integer unit over a 2^33
#   range must be exact to 2^-32 relative on the bus, i.e. needs ~2^64*S
#   dynamic range > fp64's 2^53 (measured: ramp-difference step is off by
#   ~2e-6 -> ~1e4 integer units at large sums).  The deployed machine avoids
#   this by stepping per BYTE column (raw<=511); this substrate's bus
#   superposes the bytes, so the wrap lives in the commit path (round+mask,
#   the exp-11 readout basis).  Consequence: this substrate has ONE MLP
#   layer -> no cross-layer transcoder (stated, not skipped silently).
#
#   per-op linear target ("logit") T_op, and which residual dims it reads:
#     ADD  T = 2^32*x1[52]       out = round(T) mod 2^32  (MLP add bus)
#     SUB  T = 2^32*x1[53] + 1   out = round(T) mod 2^32  (MLP sub bus a+~b)
#     MUL  T = 2^32*x1[54]       out = round(T) mod 2^32  (MLP mul products)
#     EQ   T = x1[57]                         (MLP §574 zero-detector)
#     AND4 T = x1[59]                         (MLP bit products, bits 0..3)
#     OR4  T = sum_i 2^i(x[24+i]+x[32+i]) - x1[59]
#     XOR4 T = sum_i 2^i(x[24+i]+x[32+i]) - 2 x1[59]
#     DIV/MOD  §653 from x1[48] (attn sinkval) and a,b = 2^32*x1[12], x1[13]
#              (layer-2 magic floor + ±1 correct, verbatim arithmetic)
#     LT   T = x1[50] - x1[51] (<0)       SHL/SHR from x1[12]/x1[50], x1[14]
#   -> MLP-DEPENDENT ops: ADD SUB MUL EQ AND4 OR4 XOR4
#      MLP-INERT ops (read attention/embedding dims only): DIV MOD LT SHL SHR
#   Bitwise ops are 4-bit (the substrate's MLP has bit-product units for bits
#   0..3 only) — documented scope, not a hidden restriction.
#
# HONEST SCOPE: the embed / attention / MLP arithmetic is the substrate's,
# verbatim; the unembed wiring is OURS (like INTERP_SAE's residual wiring)
# and is byte-exact-validated in validate().
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_sae.minflop_machine import (  # noqa: E402  (unmodified)
    D, D_MODEL, DT, M32, MG, SIGN32, MinFlopLayerMachine)

OPS = ["ADD", "SUB", "MUL", "EQ", "AND4", "OR4", "XOR4",
       "DIV", "MOD", "LT", "SHL", "SHR"]
MLP_OPS = ["ADD", "SUB", "MUL", "EQ", "AND4", "OR4", "XOR4"]
INERT_OPS = ["DIV", "MOD", "LT", "SHL", "SHR"]
# substrate op index used for the embed one-hot (bitwise -> AND/OR/XOR)
SUB_OP = {"ADD": 0, "SUB": 1, "MUL": 2, "DIV": 3, "MOD": 4, "AND4": 5,
          "OR4": 6, "XOR4": 7, "SHL": 8, "SHR": 9, "EQ": 10, "LT": 11}
S2 = 200.0
P32 = 2.0 ** 32
L2_NAMES = ["wrapA_hi", "wrapA_lo", "wrapS_hi", "wrapS_lo"]


def ref_result(opn, a, b, imm):
    """32-bit integer reference (int64 tensors)."""
    sa = torch.where(a >= SIGN32, a - (1 << 32), a)
    sb = torch.where(b >= SIGN32, b - (1 << 32), b)
    if opn == "ADD":
        return (a + b) & M32
    if opn == "SUB":
        return (a - b) & M32
    if opn == "MUL":
        return (a * b) & M32
    if opn == "DIV":
        return a // b
    if opn == "MOD":
        return a % b
    if opn == "AND4":
        return (a & b) & 15
    if opn == "OR4":
        return (a | b) & 15
    if opn == "XOR4":
        return (a ^ b) & 15
    if opn == "SHL":
        return (a << imm) & M32
    if opn == "SHR":
        return torch.where(sa < 0, ((sa >> imm) + (1 << 32)) & M32, a >> imm)
    if opn == "EQ":
        return (a == b).long()
    if opn == "LT":
        return (sa < sb).long()
    raise ValueError(opn)


class R1Machine:
    """MinFlopLayerMachine (embed, attn, MLP verbatim) + x1-only unembed.
    forward() supports zero-patch masks for ACDC and an `mlp_fn` override
    (transcoder splice).  The L2 wrap units below are NOT on the forward path:
    they exist only for measure_l2_wrap_precision() (why there is no L2 MLP)."""

    def __init__(self):
        self.m = MinFlopLayerMachine()
        self.W_up, self.W_gate = self.m.W_up, self.m.W_gate
        self.b_up, self.b_gate = self.m.up_bias, self.m.gate_bias
        self.W_down = self.m.W_down
        self.unit_names = list(self.m.unit_names)
        self.H = self.m.H
        # ---- L2 designed wrap units (4): two SiLU ramps per wrap ----
        W2u = torch.zeros(4, D_MODEL, dtype=DT)
        b2u = torch.zeros(4, dtype=DT)
        W2d = torch.zeros(D_MODEL, 4, dtype=DT)
        for j, (dim, off) in enumerate(((D["res_add"], -P32), (D["carry"], 1.0 - P32))):
            for s, (sh, sign) in enumerate(((0.75, +1.0), (0.25, -1.0))):
                u = 2 * j + s
                W2u[u, dim] = S2 * P32
                b2u[u] = S2 * (off + sh)
                # step = (ramp_hi - ramp_lo)/(0.5 S2);  x2[dim] -= step (bus units)
                W2d[dim, u] = -sign / (0.5 * S2)
        self.W2_up, self.b2_up, self.W2_down = W2u, b2u, W2d

    # ------------------------------------------------------------------ #
    def embed_attn(self, op, a, b, imm):
        x0 = self.m.embed(op, a, b, imm)
        attn = self.m.attn_sink(x0, b, a)
        return x0, attn

    def mlp_parts(self, xa, mask_up=None, mask_gate=None, mask_down=None,
                  unit_mask=None):
        Wu = self.W_up if mask_up is None else self.W_up * mask_up
        Wg = self.W_gate if mask_gate is None else self.W_gate * mask_gate
        h = torch.nn.functional.silu(xa @ Wu.T + self.b_up) * (xa @ Wg.T + self.b_gate)
        if unit_mask is not None:
            h = h * unit_mask
        Wd = self.W_down if mask_down is None else self.W_down * mask_down
        return h, h @ Wd.T

    def l2(self, x1, mask2=None):
        h2 = torch.nn.functional.silu(x1 @ self.W2_up.T + self.b2_up)
        if mask2 is not None:
            h2 = h2 * mask2
        return h2, h2 @ self.W2_down.T

    # ------------------------------------------------------------------ #
    @staticmethod
    def targets(x1, x2):
        """per-op LINEAR targets T_op (the 'logits' for attribution)."""
        bsum = sum((2.0 ** i) * (x1[:, D["abit"] + i] + x1[:, D["bbit"] + i])
                   for i in range(4))
        return dict(
            ADD=P32 * x1[:, D["res_add"]],
            SUB=P32 * x1[:, D["carry"]] + 1.0,
            MUL=P32 * x1[:, D["res_mul"]],
            EQ=x1[:, D["zd"]],
            AND4=x1[:, D["res_and"]],
            OR4=bsum - x1[:, D["res_and"]],
            XOR4=bsum - 2.0 * x1[:, D["res_and"]],
            QF=(P32 * x1[:, D["a"]]) * x1[:, D["sinkval"]],
            LT=x1[:, D["asign"]] - x1[:, D["bsign"]],
        )

    @staticmethod
    def decode(opn, x1, x2, T):
        """unembed + commit path (round / mask / layer-2 nodes) -> int64."""
        if opn in ("ADD", "SUB", "MUL"):
            v = T[opn].round()
            v = torch.nan_to_num(v, nan=-1.0, posinf=-1.0, neginf=-1.0)
            v = v.clamp(-2.0 ** 62, 2.0 ** 62).to(torch.int64)
            return v & M32
        if opn in ("EQ", "AND4", "OR4", "XOR4"):
            v = torch.nan_to_num(T[opn].round(), nan=-1.0).clamp(-1e15, 1e15)
            return v.to(torch.int64)
        a = torch.nan_to_num((P32 * x1[:, D["a"]]).round(), nan=0.0).clamp(0, 2 ** 40).to(torch.int64)
        if opn in ("DIV", "MOD"):
            b = torch.nan_to_num((P32 * x1[:, D["b"]]).round(), nan=1.0).clamp(1, 2 ** 40).to(torch.int64)
            r = x1[:, D["sinkval"]]
            qf = a.to(DT) * r
            q = ((qf - 0.5) + MG) - MG
            q = torch.nan_to_num(q.round(), nan=0.0).clamp(-2 ** 40, 2 ** 40)
            qi = q.to(torch.int64)
            hi = qi * b
            q = torch.where(hi > a, q - 1.0, q)
            q = torch.where(hi + b <= a, q + 1.0, q)
            qi = q.round().to(torch.int64)
            return qi if opn == "DIV" else a - qi * b
        if opn == "LT":
            return (T["LT"] < 0).long()
        imm = torch.nan_to_num((32.0 * x1[:, D["imm"]]).round(), nan=0.0).clamp(0, 31).to(torch.int64)
        if opn == "SHL":
            return (a << imm) & M32
        if opn == "SHR":
            a_s = torch.nan_to_num((P32 * x1[:, D["asign"]]).round(), nan=0.0).clamp(-2 ** 40, 2 ** 40)
            v = torch.floor(a_s / (2.0 ** imm.to(DT)))
            v = torch.where(v < 0, v + P32, v)
            return v.to(torch.int64)
        raise ValueError(opn)

    # ------------------------------------------------------------------ #
    def forward(self, opn_list, a, b, imm, mlp_fn=None, masks=None,
                x0_mask=None, extra_x1=None):
        """opn_list: list/array of op names (len N).  masks: dict of zero-patch
        masks (mask_up, mask_gate, mask_down, unit_mask, mask_res (64,),
        ).  mlp_fn(xa)->(64-d MLP output) replaces the MLP.
        x0_mask: (64,) zero-patch of input/attention residual dims (node ACDC).
        extra_x1: (N,64) added to x1 (steering)."""
        masks = masks or {}
        op_sub = torch.tensor([SUB_OP[o] for o in opn_list], dtype=torch.int64)
        x0, attn = self.embed_attn(op_sub, a, b, imm)
        xa = x0 + attn
        if x0_mask is not None:
            xa = xa * x0_mask
        if mlp_fn is None:
            h, mo = self.mlp_parts(xa, masks.get("mask_up"), masks.get("mask_gate"),
                                   masks.get("mask_down"), masks.get("unit_mask"))
        else:
            h, mo = None, mlp_fn(xa)
        res = xa if masks.get("mask_res") is None else xa * masks["mask_res"]
        x1 = res + mo
        if extra_x1 is not None:
            x1 = x1 + extra_x1
        x2 = x1
        T = self.targets(x1, x2)
        out = torch.zeros(len(opn_list), dtype=torch.int64)
        opn_arr = np.asarray(opn_list)
        for o in set(opn_list):
            sel = torch.from_numpy(np.nonzero(opn_arr == o)[0])
            out[sel] = self.decode(o, x1[sel], x2[sel], {k: v[sel] for k, v in T.items()})
        return dict(x0=x0, attn=attn, xa=xa, h=h, mlp_out=mo, x1=x1, T=T, out=out)


# ---------------------------------------------------------------------- #
# batteries
# ---------------------------------------------------------------------- #
def battery(opn, n, seed):
    """per-op targeted battery (edge cases exercised: overflow, equal pairs,
    small/exact divisors, sign crossings)."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 1 << 32, n, dtype=np.int64)
    b = rng.integers(1, 1 << 32, n, dtype=np.int64)
    imm = rng.integers(0, 32, n, dtype=np.int64)
    q = n // 4
    if opn in ("ADD", "SUB", "MUL"):
        a[:q] = rng.integers(0, 256, q); b[:q] = rng.integers(0, 256, q)
        a[q:2 * q] = rng.integers(0, 1 << 16, q); b[q:2 * q] = rng.integers(0, 1 << 16, q)
        a[0], b[0] = M32, M32
        a[1], b[1] = 0, 0
    if opn in ("EQ", "LT"):
        h = n // 2
        b[:h] = a[:h]                       # 50% equal pairs (EQ exercised)
        b[h:h + q // 2] = a[h:h + q // 2] ^ (1 << 31)   # sign crossings
        b[h + q // 2:h + q] = (a[h + q // 2:h + q] + 1) & M32  # off-by-one
    if opn in ("AND4", "OR4", "XOR4"):
        a[:q] = rng.integers(0, 16, q); b[:q] = rng.integers(0, 16, q)
    if opn in ("DIV", "MOD"):
        b[:q] = rng.integers(1, 4097, q)
        qq = rng.integers(1, 1 << 20, q)
        a[:q] = np.minimum(qq * b[:q] + rng.integers(0, 2, q) * (b[:q] - 1), M32)
        m = min(32, q)
        b[q:q + m] = 1 << rng.permutation(32)[:m] if m < 32 else 1 << np.arange(32)
        if 2 * q > q + m:
            b[q + m:2 * q] = rng.integers(1 << 30, 1 << 32, 2 * q - q - m)
    ops = [opn] * n
    return ops, torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(imm)


def mixed_battery(n_per_op, seed, ops=OPS):
    parts = [battery(o, n_per_op, seed + 17 * i) for i, o in enumerate(ops)]
    opl = sum((p[0] for p in parts), [])
    return (opl, torch.cat([p[1] for p in parts]), torch.cat([p[2] for p in parts]),
            torch.cat([p[3] for p in parts]))


def exact_frac(machine, ops, a, b, imm, **kw):
    f = machine.forward(ops, a, b, imm, **kw)
    opn = np.asarray(ops)
    res = {}
    for o in sorted(set(ops)):
        sel = torch.from_numpy(np.nonzero(opn == o)[0])
        ref = ref_result(o, a[sel], b[sel], imm[sel])
        res[o] = float((f["out"][sel] == ref).double().mean())
    return res, f


def validate(n=4000, seed=123):
    M = R1Machine()
    ops, a, b, imm = mixed_battery(n, seed)
    res, f = exact_frac(M, ops, a, b, imm)
    return res


def measure_l2_wrap_precision(n=20000, seed=3):
    """Would a designed SiLU-ramp wrap unit (the §600 carry step applied to
    the WHOLE-value bus) be exact?  Measured: error of 2^32*x2[52] vs a+b mod
    2^32 when the wrap is done by the two-ramp step instead of the mask."""
    M = R1Machine()
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    b = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    f = M.forward(["ADD"] * n, a, b, torch.zeros(n, dtype=torch.int64))
    h2, mo2 = M.l2(f["x1"])
    v = P32 * (f["x1"] + mo2)[:, D["res_add"]]
    ref = ((a + b) & M32).to(DT)
    err = (v - ref).abs()
    return dict(n=n, max_abs_err_integer_units=float(err.max()),
                frac_exact_after_round=float((v.round() == ref).double().mean()),
                step_err_max=float((h2[:, 0] - h2[:, 1]).div(0.5 * S2).sub(
                    ((a + b) >= (1 << 32)).to(DT)).abs().max()))


def check_vacuity(n=2000, seed=7):
    """The SUBSTRATE's own readout ignores the MLP: zero h -> out unchanged."""
    m = MinFlopLayerMachine()
    rng = np.random.default_rng(seed)
    op = torch.from_numpy(rng.integers(0, 12, n))
    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    b = torch.from_numpy(rng.integers(1, 1 << 32, n, dtype=np.int64))
    imm = torch.from_numpy(rng.integers(0, 32, n, dtype=np.int64))
    f = m(op, a, b, imm)
    x1z = f["xa"].clone()                     # MLP output replaced by ZERO
    out_z, _ = m.readout(x1z, a, b, imm, op, torch.zeros_like(f["h"]))
    x1r = f["xa"] + torch.randn_like(f["x1"]) * 1e3 * (torch.arange(64) != D["sinkval"])
    out_r, _ = m.readout(x1r, a, b, imm, op, torch.zeros_like(f["h"]))
    return dict(n=n, zero_mlp_out_identical=bool((out_z == f["out"]).all()),
                random_1e3_noise_except_dim48_identical=bool((out_r == f["out"]).all()),
                readout_reads_x1_dims=[D["sinkval"]])


if __name__ == "__main__":
    print("vacuity of substrate readout:", check_vacuity())
    print("R1 byte-exact per op:", validate())
    print("why no L2 MLP (SiLU-ramp whole-value wrap):", measure_l2_wrap_precision())
