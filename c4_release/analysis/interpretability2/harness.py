#!/usr/bin/env python3
"""harness.py — shared substrate for wave-2 interpretability experiments (7-14)
on the min-flop c4 VM transformer (fp64 whole-value cells, the #963 datapath).

Everything here is READ-ONLY w.r.t. the repo models: we re-implement the
documented ALU stages (examples/clever_fp64_whole_runtime.py /
examples/clever_fp64_blogspec_alu.py) as EXPLICIT staged graphs with named,
patchable edges, and validate them byte-exact against the real cells before any
experiment uses them.  All experiments import from here.

Stage conventions follow the census (examples/c4_census.py _FP64_DEPTH):
ADD/SUB 2, MUL 4, DIV 6, BITWISE 3, CMP 2, SHIFT 2.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

F = torch.nn.functional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

MASK32 = 0xFFFFFFFF
DT = torch.float64
SCALE = 1.0e6
POW16 = 16.0 ** torch.arange(8, dtype=DT)
NEG = -1e30
MG = 2.0 ** 52

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def silu(x):
    return F.silu(x)


# =========================================================================== #
# STAGED / PATCHABLE OPS.  Each returns a dict of named tensors (the trace) or
# accepts an `edges` dict {edge_name: value} overriding the documented weight.
# =========================================================================== #
def add_staged(a, b, edges=None, sub=False):
    """§591 byte-column add with carry ripple.  Depth model (census):
    L1 = raw column sums (+ ripple carry), L2 = place recombine + mask."""
    e = {"up_a": SCALE, "up_b": SCALE, "up_carry": SCALE, "down": 1.0 / SCALE,
         "gate_bias": 1.0, "carry_thresh": 256.0, "mod_base": 256.0,
         "place_0": 1.0, "place_1": 256.0, "place_2": 65536.0, "place_3": 16777216.0}
    if edges:
        e.update({k: 0.0 if v is None else v for k, v in edges.items()})

    def s_add(x, y):  # the §591 gate with patchable weights
        return silu(e["up_a"] * x + e["up_b"] * y + 0.0) * e["down"]

    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    if sub:
        bi = (~bi) & MASK32
    carry = torch.ones_like(a, dtype=DT) if sub else torch.zeros_like(a, dtype=DT)
    tr = {"a_cols": [], "b_cols": [], "raw": [], "carry_out": [], "res": []}
    acols = [((ai >> (8 * k)) & 0xFF).to(DT) for k in range(4)]
    bcols = [((bi >> (8 * k)) & 0xFF).to(DT) for k in range(4)]
    for k in range(4):
        # raw = ((a+b) + carry) via two chained §591 gates (AddSubCell._column:
        # swiglu_add(swiglu_add(ak,bk), carry)); up_a/up_b on the first gate,
        # up_a(reused)/up_carry on the second (one SHARED cell reused, census).
        first = silu(e["up_a"] * acols[k] + e["up_b"] * bcols[k]) * e["down"]
        raw = silu(e["up_a"] * first + e["up_carry"] * carry) * e["down"]
        cout = torch.floor(raw / e["carry_thresh"])
        res = raw - e["mod_base"] * cout
        tr["a_cols"].append(acols[k]); tr["b_cols"].append(bcols[k])
        tr["raw"].append(raw); tr["carry_out"].append(cout); tr["res"].append(res)
        carry = cout
    out = (tr["res"][0] * e["place_0"] + tr["res"][1] * e["place_1"]
           + tr["res"][2] * e["place_2"] + tr["res"][3] * e["place_3"])
    tr["out_unmasked"] = out
    tr["out"] = out.round().to(torch.int64) & MASK32
    return tr


def mul_staged(a, b, edges=None):
    """§593 direct mul on 16-bit halves.  Census depth 4:
    L1 4 chunk products | L2 (p_lh+p_hl) | L3 +p_ll,*2^16 | L4 mask."""
    e = {"up_pos": SCALE, "up_neg": -SCALE, "gate_n1": 1.0, "gate_n2": 1.0,
         "down_n1": 1.0 / SCALE, "down_n2": 1.0 / SCALE,
         "place_cross": 65536.0, "place_hh": 4294967296.0}
    if edges:
        e.update({k: 0.0 if v is None else v for k, v in edges.items()})

    def s_mul(x, y):  # (silu(S x) + silu(-S x)) * y / S
        n1 = silu(e["up_pos"] * x) * e["gate_n1"] * e["down_n1"]
        n2 = silu(e["up_neg"] * x) * e["gate_n2"] * e["down_n2"]
        return (n1 + n2) * y

    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    al = (ai & 0xFFFF).to(DT); ah = ((ai >> 16) & 0xFFFF).to(DT)
    bl = (bi & 0xFFFF).to(DT); bh = ((bi >> 16) & 0xFFFF).to(DT)
    tr = {"al": al, "ah": ah, "bl": bl, "bh": bh}
    for nm, (x, y) in {"p_ll": (al, bl), "p_lh": (al, bh),
                       "p_hl": (ah, bl), "p_hh": (ah, bh)}.items():
        tr[nm] = s_mul(x, y)
        tr[nm + "_n1"] = silu(e["up_pos"] * x) * e["gate_n1"] * e["down_n1"]
        tr[nm + "_n2"] = silu(e["up_neg"] * x) * e["gate_n2"] * e["down_n2"]
    cross = tr["p_lh"] + tr["p_hl"]                          # L2
    low = tr["p_ll"] + cross * e["place_cross"]              # L3
    li = low.round().to(torch.int64) & MASK32                # L4 mask
    tr["cross"] = cross; tr["low"] = low
    tr["out64"] = tr["p_ll"] + cross * e["place_cross"] + tr["p_hh"] * e["place_hh"]
    tr["out"] = li
    return tr


def div_staged(a, b, edges=None):
    """§653 log-sink div.  Census depth 6:
    L1 log-keys | L2 softmax1 sink -> recip | L3 qf = a*recip |
    L4 §555 magic floor -> q0 | L5 ±1 correction -> q | L6 remainder + mask."""
    e = {"logq_lane": 1.0, "recip_route": 1.0, "qf_a": 1.0, "magic": MG,
         "corr_step": 1.0}
    if edges:
        e.update({k: 0.0 if v is None else v for k, v in edges.items()})
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    m = (bi - 1) & MASK32
    d = torch.stack([((m >> (4 * j)) & 0xF).to(DT) for j in range(8)], dim=-1)
    logv = torch.where(d > 0, torch.log(POW16.to(a.device) * d) * e["logq_lane"],
                       torch.full_like(d, NEG))                       # L1
    mx = torch.clamp(logv.max(dim=-1).values, min=0.0)
    denom = torch.exp(-mx) + torch.exp(logv - mx.unsqueeze(-1)).sum(dim=-1)
    recip = (torch.exp(-mx) / denom) * e["recip_route"]               # L2
    qf = a * recip * e["qf_a"]                                        # L3
    q = ((qf - 0.5) + e["magic"]) - e["magic"]                        # L4 magic floor
    q = q.round()
    corr_dir = torch.zeros_like(q)                                    # L5
    for _ in range(1):
        qi = q.round().to(torch.int64)
        hi = qi * bi
        dec = (hi > ai).to(DT); inc = ((hi + bi) <= ai).to(DT)
        corr_dir = inc - dec
        q = q + (dec * (-1.0) + inc * 1.0) * e["corr_step"]
    qi = q.round().to(torch.int64)
    r = (ai - qi * bi) & MASK32                                       # L6
    zb = (bi == 0)
    q = torch.where(zb, torch.zeros_like(q), q)
    r = torch.where(zb, torch.zeros_like(r), r.to(DT))
    tr = {"nibbles": d, "logv": logv, "recip": recip, "qf": qf, "q0": None,
          "corr_dir": corr_dir, "q": q, "r": r}
    # q0 (pre-correction floor result), recovered by replaying without corr:
    q0 = (((qf - 0.5) + e["magic"]) - e["magic"]).round()
    tr["q0"] = torch.where(zb, torch.zeros_like(q0), q0)
    tr["out"] = tr["q"]
    return tr


def bitwise_staged(a, b, op="XOR", edges=None):
    """§593 bit-explosion.  Census depth 3:
    L1 per-bit products | L2 per-bit combine | L3 place recombine + mask."""
    coefs = {"OR": (1.0, 1.0, -1.0), "AND": (0.0, 0.0, 1.0), "XOR": (1.0, 1.0, -2.0)}[op]
    e = {"up_pos": SCALE, "up_neg": -SCALE, "gate_n1": 1.0, "gate_n2": 1.0,
         "down_n1": 1.0 / SCALE, "down_n2": 1.0 / SCALE,
         "comb_a": coefs[0], "comb_b": coefs[1], "comb_p": coefs[2]}
    if edges:
        e.update({k: 0.0 if v is None else v for k, v in edges.items()})
    ai = a.round().to(torch.int64); bi = b.round().to(torch.int64)
    shifts = torch.arange(32)
    abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)
    bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
    prod = ((silu(e["up_pos"] * abits) * e["down_n1"] * e["gate_n1"]
             + silu(e["up_neg"] * abits) * e["down_n2"] * e["gate_n2"])) * bbits  # L1
    rbits = e["comb_a"] * abits + e["comb_b"] * bbits + e["comb_p"] * prod        # L2
    acc = (rbits * (2.0 ** shifts.to(DT))).sum(-1)                                # L3
    tr = {"abits": abits, "bbits": bbits, "prod": prod, "rbits": rbits,
          "acc": acc, "out": acc.round().to(torch.int64) & MASK32}
    return tr


def cmp_staged(a, b, op="EQ", edges=None):
    """§574 CMP.  Census depth 2: L1 signed fold + delta | L2 predicates."""
    e = {"zd_scale": 1.0e4, "zd_eps": 1.0e-3, "sign_base": float(1 << 31),
         "fold_base": float(1 << 32)}
    if edges:
        e.update({k: 0.0 if v is None else v for k, v in edges.items()})

    def signed(x):
        xi = x.round().to(torch.int64)
        xf = x.to(DT)
        return torch.where(xi >= int(e["sign_base"]), xf - e["fold_base"], xf)

    da, db = signed(a), signed(b)
    delta = da - db
    S, ep = e["zd_scale"], e["zd_eps"]
    k = S * ep * (2.0 * torch.sigmoid(torch.tensor(S * ep)).item() - 1.0)
    eqz = (silu(S * delta + S * ep) - 2.0 * silu(S * delta) + silu(S * delta - S * ep)) / k
    lt, gt = (delta < 0).to(DT), (delta > 0).to(DT)
    eq = (eqz > 0.5)
    preds = {"EQ": eq, "NE": ~eq, "LT": lt > 0.5, "GT": gt > 0.5,
             "LE": (lt > 0.5) | eq, "GE": (gt > 0.5) | eq}
    tr = {"da": da, "db": db, "delta": delta, "eqz": eqz,
          "out": preds[op].to(torch.int64)}
    return tr


# =========================================================================== #
# VALIDATION: staged graphs must be byte-exact vs the REAL cells/runtime.
# =========================================================================== #
def validate(n=2000, seed=2):
    from examples.clever_fp64_blogspec_alu import (AddSubCell, MulCell,
                                                   BitExplodeBitwiseCell, CmpCell)
    rng = np.random.default_rng(seed)
    ok = {}

    a = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64)).to(DT)
    b = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64)).to(DT)
    cell = AddSubCell()
    ok["ADD"] = int((add_staged(a, b)["out"] - cell(a, b, "+")).abs().max()) == 0
    ok["SUB"] = int((add_staged(a, b, sub=True)["out"] - cell(a, b, "-")).abs().max()) == 0

    mcell = MulCell()
    got = mul_staged(a, b)["out64"].round().cpu().numpy().astype(object)
    ref = np.asarray(mcell(a, b)).astype(object)
    ok["MUL"] = int(np.abs(got - ref).max()) == 0

    from c4_min.nibble_logsink_div import divmod_logsink
    qs = div_staged(a, b)["q"].round().to(torch.int64).numpy()
    rs = div_staged(a, b)["r"].round().to(torch.int64).numpy()
    rq = np.array([divmod_logsink(int(x), int(y))[0] for x, y in zip(a.to(torch.int64), b.to(torch.int64))])
    rr = np.array([divmod_logsink(int(x), int(y))[1] for x, y in zip(a.to(torch.int64), b.to(torch.int64))])
    ok["DIV"] = int(np.abs(qs - rq).max()) == 0
    ok["MOD"] = int(np.abs(rs - rr).max()) == 0

    for op in ("OR", "AND", "XOR"):
        bc = BitExplodeBitwiseCell(op)
        ok[op] = int((bitwise_staged(a, b, op)["out"] - bc(a, b)).abs().max()) == 0

    cc = CmpCell()
    worst = 0
    for op in ("EQ", "LT", "GT", "LE", "GE", "NE"):
        worst = max(worst, int((cmp_staged(a, b, op)["out"] - cc(a, b, op)).abs().max()))
    ok["CMP"] = worst == 0
    return ok


# =========================================================================== #
# Controlled whole-VM programs (register trajectories via the real runtime).
# =========================================================================== #
def run_probe(op_name, x, y, mask=MASK32):
    """One IMM x / PSH / IMM y / OP / HALT program on Fp64WholeFullISAVM."""
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    from c4_min import isa
    code = isa.assemble([("IMM", x), ("PSH", 0), ("IMM", y), (op_name, 0), ("HALT", 0)])
    vm = Fp64WholeFullISAVM(code, B=1, device="cpu", mask=mask)
    traj = []
    steps = 0
    while steps < 64 and not bool(vm.halted[0]):
        vm.step(); steps += 1
        traj.append({"pc": int(vm.PC[0].round().item()), "ax": int(vm.AX[0].round().item())})
    return traj


def battery(n=2000, seed=3, low=0, high=1 << 32):
    rng = np.random.default_rng(seed)
    a = torch.from_numpy(rng.integers(low, high, n, dtype=np.int64)).to(DT)
    b = torch.from_numpy(rng.integers(low, high, n, dtype=np.int64)).to(DT)
    return a, b


def save_json(name, obj):
    import json
    p = os.path.join(RESULTS_DIR, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    print(f"[saved] {p}")
    return p


if __name__ == "__main__":
    print(validate())
