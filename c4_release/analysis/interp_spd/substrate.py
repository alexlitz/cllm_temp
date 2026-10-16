# substrate.py — the two weight-matrix substrates SPD is run on (analysis-only).
#
# S1  "BUS MACHINE": the composed min-flop layer machine of INTERP_SAE
#     (analysis/interp_sae/minflop_machine.py, d_model=64, fp64) — its
#     genuine designed SwiGLU MLP W_up (25x64) / W_gate (25x64) / W_down
#     (64x25) + fixed biases, UNMODIFIED.  One analysis-side change of READOUT:
#     the module's own readout() recomputes every op except DIV/MOD from the
#     raw integer operands and never reads the MLP (measured: zeroing ALL of h
#     leaves `out` byte-identical on 20k tokens — see check_mlp_inert()).  So
#     on the SAE substrate no MLP unit is load-bearing for `out`.  To give SPD
#     (and the gold ACDC) a target in which the designed units ARE load-bearing
#     we decode each op's result from the unit's designed OUTPUT-BUS dim of x1:
#       ADD  = round(x1[52]*2^32) & M32          (4 add byte columns superpose)
#       SUB  = (round(x1[53]*2^32) + 1) & M32    (4 sub byte columns, a+~b+1)
#       MUL  = round(x1[54]*2^32) & M32          (ll + 2^16(lh+hl) pos/neg pairs)
#       AND4 = round(x1[59])                     (4 per-bit products = low nibble of a&b)
#       EQ   = x1[57] > 0.5                      (§574 zd second difference)
#     byte-exact (L-inf 0) on every battery we use (verify_bus()).  The 7
#     remaining ops never touch the MLP (out of SPD scope; stated).
#
# S2  "READ HEAD": wave-1's verbatim READ head (analysis/interpretability/
#     common.build_read_head; RoPE position match + bos sink, W_q/W_k/W_v/W_o
#     40x40, 80 designed nonzeros), promoted to fp64.  out = x + attn_out,
#     behaviour = all 8 bits of every byte decode (>=0.5) correctly.  Ground
#     truth (wave-1 + INTERP_ACDC): the whole attention machinery is causally
#     INERT under zero-patching — the residual carries the bits.
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from analysis.interp_sae.minflop_machine import (D, OP_IDX,  # noqa: E402
                                                 MinFlopLayerMachine)

DT = torch.float64
M32 = 0xFFFFFFFF
BUS_OPS = ["ADD", "SUB", "MUL", "AND4", "EQ"]
BUS_DIM = {"ADD": 52, "SUB": 53, "MUL": 54, "AND4": 59, "EQ": 57}
BUS_DIMS = [52, 53, 54, 57, 59]


# =========================================================================== #
# S1 — the bus machine
# =========================================================================== #
class BusMachine:
    """drop=("zd1","zd2","zd3") gives the S1-noZD sub-MLP (the units are
    independent; dropping a family removes its rows/cols and its behaviour)."""

    def __init__(self, drop=()):
        self.m = MinFlopLayerMachine()
        keep = [j for j, nm in enumerate(self.m.unit_names) if nm not in drop]
        self.W = {"up": self.m.W_up[keep].clone(), "gate": self.m.W_gate[keep].clone(),
                  "down": self.m.W_down[:, keep].clone()}
        self.b_up = self.m.up_bias[keep].clone()
        self.b_gate = self.m.gate_bias[keep].clone()
        self.unit_names = [self.m.unit_names[j] for j in keep]
        self.H = len(keep)
        self.ops = [o for o in BUS_OPS if not (o == "EQ" and "zd1" in drop)]
        self.bus_dims = [d for d in BUS_DIMS if not (d == 57 and "zd1" in drop)]

    # ---- data ----
    def embed_attn(self, op, a, b, imm):
        x0 = self.m.embed(op, a, b, imm)
        return x0 + self.m.attn_sink(x0, b, a)            # xa (MLP input)

    def mlp(self, xa, W=None):
        W = W or self.W
        hu = xa @ W["up"].T + self.b_up
        hg = xa @ W["gate"].T + self.b_gate
        h = torch.nn.functional.silu(hu) * hg
        return xa + h @ W["down"].T, h

    @staticmethod
    def decode(x1):
        return {
            "ADD": torch.round(x1[:, 52] * 2.0 ** 32).to(torch.int64) & M32,
            "SUB": (torch.round(x1[:, 53] * 2.0 ** 32).to(torch.int64) + 1) & M32,
            "MUL": torch.round(x1[:, 54] * 2.0 ** 32).to(torch.int64) & M32,
            "AND4": torch.round(x1[:, 59]).to(torch.int64),
            "EQ": (x1[:, 57] > 0.5).to(torch.int64),
        }

    @staticmethod
    def reference(a, b):
        sa = torch.where(a >= 2 ** 31, a - 2 ** 32, a)
        sb = torch.where(b >= 2 ** 31, b - 2 ** 32, b)
        return {"ADD": (a + b) & M32, "SUB": (a - b) & M32, "MUL": (a * b) & M32,
                "AND4": (a & b) & 0xF, "EQ": (sa == sb).long()}

    # ---- the designed slices (the parameter-space "units") ----
    def slices(self):
        """64 nonzero designed slices: W_up row j, W_gate row j (nonzero only),
        W_down col j.  Each is a rank-1 matrix e_j (x) w (or w (x) e_j)."""
        out = []
        for j, nm in enumerate(self.unit_names):
            out.append(("up", "row", j, nm))
        for j, nm in enumerate(self.unit_names):
            if self.W["gate"][j].abs().max() > 0:
                out.append(("gate", "row", j, nm))
        for j, nm in enumerate(self.unit_names):
            out.append(("down", "col", j, nm))
        return out

    @staticmethod
    def slice_name(s):
        mat, kind, j, nm = s
        return f"{mat}:{nm}"

    def zero_slices(self, sl):
        W = {k: v.clone() for k, v in self.W.items()}
        for mat, kind, j, _ in sl:
            if kind == "row":
                W[mat][j, :] = 0.0
            else:
                W[mat][:, j] = 0.0
        return W


def bus_battery(n_per_op=2048, seed=7, ops=None):
    """Per-op held-out battery (ops ADD SUB MUL AND4 EQ; AND4 tokens carry the
    AND one-hot).  Mixes uniform 32-bit, small bytes, equal operands, boundary
    values and near-equal pairs so that every designed path is exercised (the
    arc's battery lesson: rare paths look dead unless exercised)."""
    rng = np.random.default_rng(seed)
    oplist = list(ops or BUS_OPS)
    ops, A, B = [], [], []
    for o in oplist:
        n = n_per_op
        a = rng.integers(0, 1 << 32, n, dtype=np.int64)
        b = rng.integers(0, 1 << 32, n, dtype=np.int64)
        q = n // 8
        a[:q] = rng.integers(0, 256, q); b[:q] = rng.integers(0, 256, q)     # small
        frac_eq = 0.5 if o == "EQ" else 0.1
        ne = int(n * frac_eq)
        a[q:q + ne] = rng.integers(0, 1 << 32, ne); b[q:q + ne] = a[q:q + ne]  # equal
        k = q + ne
        nn = n // 16
        b[k:k + nn] = (a[k:k + nn] + rng.choice([-1, 1], nn)) & M32          # near-equal
        k += nn
        bnd = np.array([0, 1, 0xFF, 0x100, 0xFFFF, 0x10000, 0x7FFFFFFF,
                        0x80000000, 0xFFFFFFFF], dtype=np.int64)
        a[k:k + 18] = rng.choice(bnd, 18); b[k:k + 18] = rng.choice(bnd, 18)
        ops.append(np.full(n, OP_IDX["AND" if o == "AND4" else o]))
        A.append(a); B.append(b)
    op = torch.from_numpy(np.concatenate(ops))
    a = torch.from_numpy(np.concatenate(A)); b = torch.from_numpy(np.concatenate(B))
    imm = torch.zeros_like(a)
    opname = np.repeat(np.array(oplist), n_per_op)
    return op, a, b, imm, opname


def verify_bus(bm: BusMachine, op, a, b, imm):
    xa = bm.embed_attn(op, a, b, imm)
    x1, _ = bm.mlp(xa)
    got, ref = bm.decode(x1), bm.reference(a, b)
    return {o: float((got[o] == ref[o]).double().mean()) for o in bm.ops}


def check_mlp_inert(n=20000, seed=123):
    """The SAE substrate's own readout never reads the MLP: zero all of h."""
    from analysis.interp_sae.collect import sample_tokens
    m = MinFlopLayerMachine()
    op, a, b, imm = sample_tokens(n, np.random.default_rng(seed))
    f = m(op, a, b, imm)
    outz, _ = m.readout(f["xa"].clone(), a, b, imm, op, torch.zeros_like(f["h"]))
    return float((outz - f["out"]).abs().max()), n


def bus_exact(bm, W, op, a, b, imm, opname, xa=None):
    """per-op byte-exact fraction with weights W (op-selected bus behaviour)."""
    if xa is None:
        xa = bm.embed_attn(op, a, b, imm)
    x1, _ = bm.mlp(xa, W)
    got, ref = bm.decode(x1), bm.reference(a, b)
    res = {}
    for o in bm.ops:
        sel = torch.from_numpy(opname == o)
        res[o] = float((got[o][sel] == ref[o][sel]).double().mean())
    return res


def gold_acdc(bm: BusMachine, op, a, b, imm, opname, order="reverse"):
    """Zero-patch ACDC over the 64 designed slices, per behaviour op, to a
    fixpoint (INTERP_ACDC algorithm: start all-live, sweep reverse order,
    permanently zero a slice if the op's byte-exact match stays 1.0).
    Also the single-slice knockout census (each slice alone)."""
    xa = bm.embed_attn(op, a, b, imm)
    sl = bm.slices()
    out = {}
    for o in bm.ops + ["UNION"]:
        def ok(dead):
            r = bus_exact(bm, bm.zero_slices(dead), op, a, b, imm, opname, xa)
            return all(v >= 1.0 for v in r.values()) if o == "UNION" else r[o] >= 1.0
        dead, changed, sweeps, fw = [], True, 0, 0
        while changed:
            changed = False; sweeps += 1
            for s in reversed(sl):
                if s in dead:
                    continue
                fw += 1
                if ok(dead + [s]):
                    dead.append(s); changed = True
        live = [bm.slice_name(s) for s in sl if s not in dead]
        knock = {}
        for s in sl:
            r = bus_exact(bm, bm.zero_slices([s]), op, a, b, imm, opname, xa)
            knock[bm.slice_name(s)] = (min(r.values()) if o == "UNION" else r[o])
        out[o] = dict(circuit=live, n_circuit=len(live), sweeps=sweeps, forwards=fw,
                      knockout_match=knock,
                      knockout_causal=[k for k, v in knock.items() if v < 1.0])
    return out


# =========================================================================== #
# S2 — the READ head (wave-1 build_read_head, fp64)
# =========================================================================== #
class ReadHeadSubstrate:
    MATS = ["q", "k", "v", "o"]

    def __init__(self, n=256, nbytes=16, seed=5):
        sys.path.insert(0, os.path.join(_REPO, "analysis", "interpretability"))
        from common import build_read_head
        rng = np.random.default_rng(seed)
        bufs = [list(int(x) for x in rng.integers(0, 256, nbytes)) for _ in range(n)]
        rhs = [build_read_head(b) for b in bufs]
        a0 = rhs[0].attn
        self.d_pos, self.dim = rhs[0].d_pos, a0.W_q.shape[0]
        self.scale = float(a0.scale)
        L = rhs[0].x.shape[1]
        pos = torch.arange(L)
        dist = (pos.view(-1, 1) - pos.view(1, -1)).abs().float()
        self.bias = a0._positional_bias(dist, a0.n_heads, rhs[0].x.device)[0, 0].to(DT)
        self.W = {"q": a0.W_q.detach().to(DT).clone(), "k": a0.W_k.detach().to(DT).clone(),
                  "v": a0.W_v.detach().to(DT).clone(), "o": a0.W_o.detach().to(DT).clone()}
        for r in rhs[1:]:   # weights are buffer-independent (same N)
            assert torch.equal(r.attn.W_q.to(DT), self.W["q"])
        self.x = torch.cat([r.x.to(DT) for r in rhs], 0)          # (n, L, dim)
        self.bits = self.x[:, 1:, self.d_pos:self.d_pos + 8].clone()  # truth (n,N,8)
        self.n, self.L = n, L

    def forward(self, W=None, x=None):
        W = W or self.W
        x = self.x if x is None else x
        Q = x @ W["q"].T; K = x @ W["k"].T; V = x @ W["v"].T
        sc = (Q @ K.transpose(1, 2)) * self.scale + self.bias
        w = torch.softmax(torch.cat([torch.zeros_like(sc[..., :1]), sc], -1), -1)
        attn_out = (w[..., 1:] @ V) @ W["o"].T
        return x + attn_out

    def decode_ok(self, out):
        got = (out[:, 1:, self.d_pos:self.d_pos + 8] >= 0.5).to(DT)
        return (got == self.bits).all(-1).all(-1)                  # per buffer

    def gold(self):
        """zero-patch per matrix (+ all) — the behavioural knockout census."""
        res = {}
        for combo in (["q"], ["k"], ["v"], ["o"], ["q", "k", "v", "o"]):
            W = {k: (torch.zeros_like(v) if k in combo else v) for k, v in self.W.items()}
            res["+".join(combo)] = float(self.decode_ok(self.forward(W)).double().mean())
        res["clean"] = float(self.decode_ok(self.forward()).double().mean())
        return res


if __name__ == "__main__":
    torch.set_num_threads(12)
    print("MLP inert for the SAE substrate's own readout: max|d out| =",
          check_mlp_inert())
    bm = BusMachine()
    op, a, b, imm, opname = bus_battery()
    print("bus readout exact:", bus_exact(bm, bm.W, op, a, b, imm, opname))
    rh = ReadHeadSubstrate()
    print("read head gold:", rh.gold())
