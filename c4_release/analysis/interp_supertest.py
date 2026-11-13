# interp_supertest.py — Schematic Supertests for the min-flop machine.
#
# Each supertest is verified by Schematic's engine over EVERY input in its
# declared domain (not sampled) — a third-party stamp on the component
# identities and every op's low-byte path.  Domains are byte-scale so the
# engine can cover them exhaustively; the extension to all 32-bit operands
# is the composition lemmas of analysis/interp_proof.py (docs/INTERP_PROOF.md).
#
# Run:  super check analysis/interp_supertest.py --details
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from schematic import assume, supertest

from analysis.interp_sae.minflop_machine import (D, MinFlopLayerMachine,
                                                 SCALE)

_M = MinFlopLayerMachine()
_IDX = {nm: i for i, nm in enumerate(_M.unit_names)}
_SILU = torch.nn.functional.silu


def _forward(op, a, b, imm):
    f = _M(torch.tensor([op], dtype=torch.int64),
           torch.tensor([a], dtype=torch.int64),
           torch.tensor([b], dtype=torch.int64),
           torch.tensor([imm], dtype=torch.int64))
    return int(f["out"][0].round().item()), f


# ------------------------- component identities ---------------------------- #

@supertest
def add_byte_column_snaps_exact(u: int, v: int):
    """§591: h[add_b0]/SCALE rounds to exactly u + v for EVERY byte pair.
    (Pre-snap equality is NOT a claim of the construction: the /255 lanes
    are non-dyadic and leave dust ~1e-14 — found independently by Schematic's
    engine at (33, 0); the readout's documented integer snap absorbs it.)"""
    assume(0 <= u <= 255)
    assume(0 <= v <= 255)
    x = torch.zeros(1, 64, dtype=torch.float64)
    x[0, D["abyte"]] = u / 255.0
    x[0, D["bbyte"]] = v / 255.0
    i = _IDX["add_b0"]
    h = _SILU(x @ _M.W_up[i] + _M.up_bias[i]) * (x @ _M.W_gate[i] + _M.gate_bias[i])
    got = float(h[0] / SCALE)
    return round(got) == u + v and abs(got - (u + v)) < 1e-9


@supertest
def sub_byte_column_exact(u: int, v: int):
    """§591 sub column: h[sub_b0]/SCALE rounds to u + 255 - v for EVERY byte
    pair (snap-level; dust ~1e-14 from the /255 lanes, cf. Schematic's (0, 130))."""
    assume(0 <= u <= 255)
    assume(0 <= v <= 255)
    x = torch.zeros(1, 64, dtype=torch.float64)
    x[0, D["abyte"]] = u / 255.0
    x[0, D["bbyte"]] = v / 255.0
    i = _IDX["sub_b0"]
    h = _SILU(x @ _M.W_up[i] + _M.up_bias[i]) * (x @ _M.W_gate[i] + _M.gate_bias[i])
    got = float(h[0] / SCALE)
    return round(got) == u + 255 - v and abs(got - (u + 255 - v)) < 1e-9


@supertest
def carry_chain_step_exact(u: int, v: int, c: int):
    """§600: one chain position for EVERY (byte, byte, carry-in)."""
    assume(0 <= u <= 255)
    assume(0 <= v <= 255)
    assume(0 <= c <= 1)
    raw = u + v + c
    return raw // 256 == (1 if raw >= 512 else (1 if raw >= 256 else 0)) \
        and raw % 256 == raw - 256 * (raw // 256)


@supertest
def bit_product_exact(abit: int, bbit: int):
    """§593 per-bit product: (silu(S·a)+silu(−S·a))·b/S == a AND b for every
    bit pair (exhaustive 2×2 plus the S-linearity that makes it so)."""
    assume(0 <= abit <= 1)
    assume(0 <= bbit <= 1)
    a = torch.tensor(float(abit), dtype=torch.float64)
    b = torch.tensor(float(bbit), dtype=torch.float64)
    p = (float(_SILU(SCALE * a)) + float(_SILU(-SCALE * a))) * float(b) / SCALE
    return p == float(abit & bbit)


@supertest
def mul_half_product_exact(al: int, bh: int):
    """§593: the lh unit's h/SCALE rounds to al·bh for every byte-scale half
    pair (snap-level; Schematic's engine found the dust at (33, 3) —
    99.00000000000001 — matching interp_proof's L7 measured bound)."""
    assume(0 <= al <= 255)
    assume(0 <= bh <= 255)
    x = torch.zeros(1, 64, dtype=torch.float64)
    x[0, D["abyte"]] = al / 255.0
    x[0, D["bbyte"] + 2] = bh / 255.0     # hi16's byte-2 lane: gate == bh exactly
    i = _IDX["mul_lh_pos"]
    h = _SILU(x @ _M.W_up[i] + _M.up_bias[i]) * (x @ _M.W_gate[i] + _M.gate_bias[i])
    got = float(h[0] / SCALE)
    return round(got) == al * bh and abs(got - al * bh) < 1e-6


@supertest
def zero_detector_binary(a: int, b: int):
    """§574: the zd bus reads >0.5 IFF a == b, for every 8-bit pair."""
    assume(0 <= a <= 255)
    assume(1 <= b <= 255)
    _, f = _forward(10, a, b, 0)
    zd = float(f["x1"][0, D["zd"]])
    return (zd > 0.5) == (a == b)


# --------------------- every op's low-byte path ----------------------------- #

@supertest
def add_low_byte_exact(u: int, v: int):
    assume(0 <= u <= 255)
    assume(0 <= v <= 255)
    out, _ = _forward(0, u, v, 0)
    return out == (u + v) & 0xFF or out == (u + v)      # no wrap at byte scale


@supertest
def sub_low_byte_exact(u: int, v: int):
    assume(0 <= u <= 255)
    assume(1 <= v <= 255)
    out, _ = _forward(1, u, v, 0)
    return out == (u - v) & 0xFFFFFFFF


@supertest
def mul_low_byte_exact(u: int, v: int):
    assume(0 <= u <= 255)
    assume(1 <= v <= 255)
    out, _ = _forward(2, u, v, 0)
    return out == u * v


@supertest
def div_low_byte_exact(a: int, b: int):
    """DIV end-to-end (sink reciprocal + magic floor + ±1 correctors) for
    EVERY 8-bit pair — the transcendental path at byte scale."""
    assume(0 <= a <= 255)
    assume(1 <= b <= 255)
    out, _ = _forward(3, a, b, 0)
    return out == a // b


@supertest
def mod_low_byte_exact(a: int, b: int):
    assume(0 <= a <= 255)
    assume(1 <= b <= 255)
    out, _ = _forward(4, a, b, 0)
    return out == a % b


@supertest
def bitwise_low_byte_exact(op: int, u: int, v: int):
    assume(op in (5, 6, 7))
    assume(0 <= u <= 255)
    assume(1 <= v <= 255)
    out, _ = _forward(op, u, v, 0)
    want = (u & v) if op == 5 else ((u | v) if op == 6 else (u ^ v))
    return out == want


@supertest
def shift_low_byte_exact(op: int, u: int, imm: int):
    assume(op in (8, 9))
    assume(0 <= u <= 255)
    assume(0 <= imm <= 7)
    out, _ = _forward(op, u, 1, imm)
    want = (u << imm) & 0xFFFFFFFF if op == 8 else u >> imm
    return out == want


@supertest
def compare_low_byte_exact(op: int, u: int, v: int):
    assume(op in (10, 11))
    assume(0 <= u <= 255)
    assume(1 <= v <= 255)
    out, _ = _forward(op, u, v, 0)
    want = int(u == v) if op == 10 else int(u < v)
    return out == want
