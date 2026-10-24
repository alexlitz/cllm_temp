# machine2.py — a TWO-MLP-LAYER min-flop substrate + CROSS-LAYER ground-truth
# registry (wave 4 of the interpretability-on-ground-truth arc).
#
# WHY: INTERP_TRANSCODERS (wave 3) scored transcoders on the single-MLP d=64
# substrate and could not build a cross-layer transcoder ("no second MLP layer",
# docs/INTERP_TRANSCODERS.md §1.3).  This module supplies the missing second
# layer: four chained-op machines where
#
#   x0  = EMBED(a, b, c)          4-bit operands, documented residual layout
#   xa  = x0                       (NO attention layer: the substrate isolates
#                                  the two-MLP chain — honest scope)
#   h1  = SwiGLU_MLP1(xa)          r1 = op1(a, b)      §591/§600-style units
#   x1  = xa + W1_down h1
#   h2  = SwiGLU_MLP2(x1)          r2 = op2(r1, c)     §593/§597-style units
#   x2  = x1 + W2_down h2
#   out = round(T(x2))             T = a documented LINEAR readout of x2
#
# Layer-2 units read the residual dims that Layer-1 units WROTE (the genuine
# cross-layer flow), plus operand dims from the embed.  The registry records
# the cross-layer edges (L1 unit -> residual dim -> L2 unit) and a
# hand-derived predicted ablation predicate for every unit, verified
# exhaustively by validate().
#
# The four machines (construction styles):
#   AM  ADD -> MUL   §591 nibble sum + §600 two-ramp carry (L1) ->
#                   §593 half-product pairs (L2).  r1 = a+b, r2 = r1*c.
#   SA  SUB -> ADD   §591 two's-complement sum + §600 two-ramp borrow (L1) ->
#                   §591 nibble sum + §600 carry ramp (L2).
#                   r1 = (a-b) mod 16, r2 = (r1+c) mod 16.
#   XA  XOR -> AND   §593 per-bit product pairs + passthroughs (L1) ->
#                   §593 per-bit product pairs (L2).
#                   r1 = a^b, r2 = r1 & c.
#   SS  SUB -> SHL   §591/§600 sub (L1, same as SA) -> §597 place-value nibble
#                   shift realized as a §593 product with the shift flag as
#                   the LINEAR gate (L2).  r1 = (a-b) mod 16, r2 = r1*(1+15c),
#                   c in {0,1}.
#
# EXACTNESS (the wave-3 §1.3 constraint, respected by construction): every
# pre-activation is S*(integer) with |integer| <= 31 and S = 1e6, so
#   silu(S*v)  = S*v  exactly for integer v >= 1   (sigma(1e6) == 1.0 in fp64)
#   silu(S*v)  = -0.0 exactly for integer v <= -1  (sigma(-1e6) == 0.0)
#   silu(0)    = 0
# i.e. silu(S*(v-t)) / S == (v-t)_+ EXACTLY for integer v-t.  All buses are
# integers <= 450, exact in fp64.  The "-SCALE" SwiGLU halves are dead by
# construction (h == -0.0 on every token), exactly as in the wave-3 substrate
# — they are kept, documented, and never aligned-to by anything.
#
# §574 zero detector: NOT used by these op chains (no equality readout); every
# other documented unit style here is the deployed construction (§591 SiLU
# add, §593 SwiGLU product incl. the -SCALE half, §600 carry chain realized as
# the two-ramp difference (v-t)_+ - (v-t-1)_+ = [v > t], §597 place-value
# shift).  Wiring (which residual dim each unit reads/writes) is ours, like
# minflop_machine.py / interp_das machines.py.
from __future__ import annotations

import os
import sys

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

DT = torch.float64
SCALE = 1.0e6            # §591/§593 SCALE (the deployed constant)
M16 = 15
NB = 4                   # operand width: 4 bits


# ---------------------------------------------------------------------- #
# unit + machine specification
# ---------------------------------------------------------------------- #
class UnitSpec:
    """One designed hidden unit of MLP layer 1 or 2.

    up/gate: dict residual-dim-name -> weight (the W_up / W_gate row);
    ub/gb: biases; writes: list of (dim-name, down-weight);
    role: the documented role; sec: the BLOG_SPEC §-construction;
    pred: predicted [zero-ablating this unit changes out] predicate over
    (a, b, c) int64 tensors -> bool tensor (hand-derived from the design
    algebra; verified exhaustively by validate());
    dead: predicted identically-zero activation (the -SCALE halves).
    """

    def __init__(self, layer, name, up, gate, ub, gb, writes, role, sec,
                 pred=None, dead=False):
        self.layer, self.name = layer, name
        self.up, self.gate, self.ub, self.gb = up, gate, ub, gb
        self.writes, self.role, self.sec = writes, role, sec
        self.pred, self.dead = pred, dead


def _never(a, b, c):
    return torch.zeros(a.shape, dtype=torch.bool)


def _l1_add():
    """AM layer 1: r1 = a + b via §591 sum + §600 two-ramp carry."""
    return [
        UnitSpec(1, "s_ab", {"a": 15 * SCALE, "b": 15 * SCALE}, {}, 0.0, 1.0,
                 [("r1bus", 1.0), ("r1lo", 1.0)],
                 "nibble sum s = a+b (SiLU-saturated identity), writes the "
                 "spent place-value bus and the r1 low nibble; at s=16 "
                 "zeroing pushes r1lo negative, firing the L2 -SCALE half",
                 "§591",
                 pred=lambda a, b, c: (c >= 1) & (a + b >= 1)),
        UnitSpec(1, "cr_hi", {"a": 15 * SCALE, "b": 15 * SCALE}, {},
                 -15 * SCALE, 1.0, [("r1k", 1.0), ("r1lo", -16.0)],
                 "carry ramp (a+b-15)_+; with cr_lo forms the §600 carry "
                 "k = [a+b >= 16]", "§600",
                 pred=lambda a, b, c: (c >= 1) & (a + b >= 17)),
        UnitSpec(1, "cr_lo", {"a": 15 * SCALE, "b": 15 * SCALE}, {},
                 -16 * SCALE, 1.0, [("r1k", -1.0), ("r1lo", 16.0)],
                 "carry ramp (a+b-16)_+; k = cr_hi - cr_lo", "§600",
                 pred=lambda a, b, c: (c >= 1) & (a + b >= 17)),
    ]


def _l1_sub():
    """SA/SS layer 1: r1 = (a-b) mod 16 via §591 two's complement + §600
    two-ramp borrow detector."""
    return [
        UnitSpec(1, "s_dif", {"a": 15 * SCALE, "b": -15 * SCALE}, {},
                 15 * SCALE, 1.0, [("r1bus", 1.0), ("r1lo", 1.0)],
                 "two's-complement sum a + 15 - b (always >= 0)", "§591",
                 pred=None),      # filled per machine (depends on layer 2)
        UnitSpec(1, "tc_one", {"one": SCALE}, {}, 0.0, 1.0, [("r1lo", 1.0)],
                 "the two's-complement +1 term (constant write)", "§591",
                 pred=None),
        UnitSpec(1, "bo_hi", {"a": 15 * SCALE, "b": -15 * SCALE}, {},
                 1 * SCALE, 1.0, [("r1k", 1.0), ("r1lo", -16.0)],
                 "borrow ramp (a-b+1)_+; with bo_lo forms k = [a >= b]", "§600",
                 pred=None),
        UnitSpec(1, "bo_lo", {"a": 15 * SCALE, "b": -15 * SCALE}, {},
                 0.0, 1.0, [("r1k", -1.0), ("r1lo", 16.0)],
                 "borrow ramp (a-b)_+", "§600", pred=None),
    ]


def _l2_am():
    return [
        UnitSpec(2, "p_lo_pos", {"r1lo": SCALE}, {"c": 15.0}, 0.0, 0.0,
                 [("p_lo", 1.0)],
                 "low-half product r1lo * c (gate = c, linear)", "§593",
                 pred=lambda a, b, c: (((a + b) % 16) * c >= 1)),
        UnitSpec(2, "p_lo_neg", {"r1lo": -SCALE}, {"c": 15.0}, 0.0, 0.0,
                 [("p_lo", 1.0)],
                 "the -SCALE half of the low product: dead by construction "
                 "(silu(-S r1lo) = -0.0 for r1lo >= 1)", "§593",
                 pred=_never, dead=True),
        UnitSpec(2, "p_hi_pos", {"r1k": SCALE}, {"c": 15.0}, 0.0, 0.0,
                 [("p_hi", 1.0)],
                 "high-half product r1k * c: the STAGE-1 CARRY DETECTOR "
                 "consumed by stage 2's operand encoding", "§593",
                 pred=lambda a, b, c: (a + b >= 16) & (c >= 1)),
        UnitSpec(2, "p_hi_neg", {"r1k": -SCALE}, {"c": 15.0}, 0.0, 0.0,
                 [("p_hi", 1.0)],
                 "the -SCALE half of the high product (dead)", "§593",
                 pred=_never, dead=True),
    ]


def _l2_sa():
    return [
        UnitSpec(2, "s_rc", {"r1lo": SCALE, "c": 15 * SCALE}, {}, 0.0, 1.0,
                 [("r2bus", 1.0)],
                 "nibble sum r1 + c on the STAGE-1 OUTPUT dim r1lo", "§591",
                 pred=lambda a, b, c: ((((a - b) % 16) + c) >= 1)),
        UnitSpec(2, "ca_hi", {"r1lo": SCALE, "c": 15 * SCALE}, {},
                 -15 * SCALE, 1.0, [("r2bus", -16.0), ("k2", 1.0)],
                 "carry ramp (r1+c-15)_+: stage-2 wrap detector reading the "
                 "stage-1 r1 dim", "§600",
                 pred=lambda a, b, c: ((((a - b) % 16) + c) >= 16)),
        UnitSpec(2, "ca_lo", {"r1lo": SCALE, "c": 15 * SCALE}, {},
                 -16 * SCALE, 1.0, [("r2bus", 16.0), ("k2", -1.0)],
                 "carry ramp (r1+c-16)_+; with ca_hi computes (r1+c) mod 16 "
                 "exactly for r1+c <= 31 (the two-ramp §600 wrap)", "§600",
                 pred=lambda a, b, c: ((((a - b) % 16) + c) >= 17)),
    ]


def _l2_xa():
    units = []
    for i in range(NB):
        units.append(UnitSpec(
            2, f"yp{i}", {f"r1b{i}": SCALE}, {f"cb{i}": 1.0}, 0.0, 0.0,
            [("r2bus", float(2 ** i))],
            f"AND bit {i}: product r1b{i} * c_i on the STAGE-1 XOR-bit dim",
            "§593",
            pred=lambda a, b, c, i=i: (
                (((a ^ b) >> i) & 1) * ((c >> i) & 1) == 1)))
        units.append(UnitSpec(
            2, f"yn{i}", {f"r1b{i}": -SCALE}, {f"cb{i}": 1.0}, 0.0, 0.0,
            [("r2bus", float(2 ** i))],
            f"the -SCALE half of AND bit {i} (dead)", "§593",
            pred=_never, dead=True))
    return units


def _l2_ss():
    return [
        UnitSpec(2, "pas_r", {"r1lo": SCALE}, {}, 0.0, 1.0, [("r2bus", 1.0)],
                 "shift passthrough r1 (the x2^0 place value)", "§597",
                 pred=lambda a, b, c: (((a - b) % 16) >= 1)),
        UnitSpec(2, "sh_pos", {"r1lo": SCALE}, {"cb0": 1.0}, 0.0, 0.0,
                 [("r2bus", 15.0)],
                 "shift amount as the LINEAR GATE: r1 * c (nibble shift "
                 "r1 << 4c = r1 + 15 r1 c)", "§593+§597",
                 pred=lambda a, b, c: (((a - b) % 16) >= 1) & (c == 1)),
        UnitSpec(2, "sh_neg", {"r1lo": -SCALE}, {"cb0": 1.0}, 0.0, 0.0,
                 [("r2bus", 15.0)],
                 "the -SCALE half of the shift product (dead)", "§593+§597",
                 pred=_never, dead=True),
    ]


def _l1_xa():
    units = []
    for i in range(NB):
        units += [
            UnitSpec(1, f"xp{i}", {f"ab{i}": SCALE}, {f"bb{i}": 1.0}, 0.0, 0.0,
                     [(f"r1b{i}", -2.0), ("r1bus", -float(2 ** (i + 1)))],
                     f"XOR bit {i}: -2 * a_i b_i product", "§593",
                     pred=lambda a, b, c, i=i: (
                         ((a >> i) & 1) & ((b >> i) & 1) & ((c >> i) & 1) == 1)),
            UnitSpec(1, f"xn{i}", {f"ab{i}": -SCALE}, {f"bb{i}": 1.0}, 0.0, 0.0,
                     [(f"r1b{i}", -2.0), ("r1bus", -float(2 ** (i + 1)))],
                     f"the -SCALE half of the XOR product (dead)", "§593",
                     pred=_never, dead=True),
            UnitSpec(1, f"pa{i}", {f"ab{i}": SCALE}, {}, 0.0, 1.0,
                     [(f"r1b{i}", 1.0), ("r1bus", float(2 ** i))],
                     f"a_i passthrough into the XOR bit; zeroing it can push "
                     f"r1b{i} negative, which fires the L2 -SCALE half (|x| "
                     "reconstruction) — accounted for in the predicate",
                     "§593",
                     pred=lambda a, b, c, i=i: (
                         (((a >> i) & 1) & ((c >> i) & 1)) == 1)),
            UnitSpec(1, f"pb{i}", {f"bb{i}": SCALE}, {}, 0.0, 1.0,
                     [(f"r1b{i}", 1.0), ("r1bus", float(2 ** i))],
                     f"b_i passthrough into the XOR bit", "§593",
                     pred=lambda a, b, c, i=i: (
                         (((b >> i) & 1) & ((c >> i) & 1)) == 1)),
        ]
    return units


# per-machine layer-1 ablation predicates (the L2 continuation differs).
# NOTE the general rule these encode: zeroing an L1 unit can push a residual
# dim NEGATIVE, and a §593 pos+neg pair then reconstructs |x| (the -SCALE
# half fires) — the predicates account for it (verified exhaustively).
def _sa_l1_preds():
    r1 = lambda a, b: (a - b) % 16
    return {
        "s_dif": lambda a, b, c: (
            ((a < b) & ~((a == 0) & (b == 15)))
            | ((a >= b) & (((r1(a, b) + c) % 16) >= 1))),
        "tc_one": lambda a, b, c: (c >= 1) | (r1(a, b) >= 1),
        "bo_hi": lambda a, b, c: (a > b),
        "bo_lo": lambda a, b, c: (a > b) & (c != 16 - (a - b)),
    }


def _ss_l1_preds():
    r1 = lambda a, b: (a - b) % 16
    return {
        "s_dif": lambda a, b, c: (
            ((a < b) & ~((a == 0) & (b == 15)))
            | (a == b) & (c == 1) | (a > b)),
        "tc_one": lambda a, b, c: (r1(a, b) >= 1) | (c == 1),
        "bo_hi": lambda a, b, c: (a >= b),
        "bo_lo": lambda a, b, c: (a > b),
    }


class MachineSpec:
    def __init__(self, key, style, op1, op2, l1_dims, l2_dims, units1, units2,
                 target, ref, c_domain, merged_atoms):
        self.key, self.style = key, style
        self.op1, self.op2 = op1, op2
        self.l1_dims, self.l2_dims = l1_dims, l2_dims   # written dims per layer
        self.units1, self.units2 = units1, units2
        self.target = target      # dict dim-name -> readout weight (T = sum)
        self.ref = ref            # (a, b, c int64 tensors) -> int64 tensor
        self.c_domain = c_domain  # valid c values (list)
        self.merged_atoms = merged_atoms  # stage-merged alternative atoms


def _atoms_am(a, b, c):
    return {"a*c": (a * c).double(), "b*c": (b * c).double(),
            "(a+b)*c": ((a + b) * c).double(), "a+b": (a + b).double(),
            "a": a.double(), "b": b.double(), "c": c.double()}


def _atoms_sa(a, b, c):
    r1 = (a - b) % 16
    return {"r1": r1.double(), "r1+c": (r1 + c).double(),
            "(r1+c)%16": ((r1 + c) % 16).double(), "a": a.double(),
            "b": b.double(), "c": c.double(), "a-b+15": (a - b + 15).double()}


def _atoms_xa(a, b, c):
    return {"a&c": (a & c).double(), "b&c": (b & c).double(),
            "a&b": (a & b).double(), "a^b": (a ^ b).double(),
            "(a^b)&c": ((a ^ b) & c).double(), "a|c": (a | c).double(),
            "a": a.double(), "b": b.double()}


def _atoms_ss(a, b, c):
    r1 = (a - b) % 16
    return {"r1": r1.double(), "r1*c": (r1 * c).double(),
            "a*c": (a * c).double(), "b*c": (b * c).double(),
            "a": a.double(), "b": b.double()}


def build_specs():
    specs = {}
    specs["AM"] = MachineSpec(
        "AM", "arith-§591/§600", "ADD", "MUL",
        ["r1lo", "r1k", "r1bus"], ["p_lo", "p_hi"],
        _l1_add(), _l2_am(),
        {"p_lo": 1.0, "p_hi": 16.0},
        lambda a, b, c: (a + b) * c, list(range(16)), _atoms_am)
    specs["SA"] = MachineSpec(
        "SA", "arith-§591/§600", "SUB", "ADD",
        ["r1lo", "r1k", "r1bus"], ["r2bus", "k2"],
        _l1_sub(), _l2_sa(),
        {"r2bus": 1.0},
        lambda a, b, c: (((a - b) % 16) + c) % 16, list(range(16)), _atoms_sa)
    specs["XA"] = MachineSpec(
        "XA", "bitwise-§593", "XOR", "AND",
        [f"r1b{i}" for i in range(NB)] + ["r1bus"], ["r2bus"],
        _l1_xa(), _l2_xa(),
        {"r2bus": 1.0},
        lambda a, b, c: (a ^ b) & c, list(range(16)), _atoms_xa)
    specs["SS"] = MachineSpec(
        "SS", "shift-§593+§597", "SUB", "SHL",
        ["r1lo", "r1k", "r1bus"], ["r2bus"],
        _l1_sub(), _l2_ss(),
        {"r2bus": 1.0},
        lambda a, b, c: (((a - b) % 16)) * (1 + 15 * c), [0, 1], _atoms_ss)
    # fill the L1 ablation predicates that depend on the layer-2 continuation
    for key, preds in (("SA", _sa_l1_preds()), ("SS", _ss_l1_preds())):
        by = {u.name: u for u in specs[key].units1}
        for n, p in preds.items():
            by[n].pred = p
    return specs


EMBED_DIMS = (["a", "b", "c"]
              + [f"ab{i}" for i in range(NB)] + [f"bb{i}" for i in range(NB)]
              + [f"cb{i}" for i in range(NB)] + ["one"])
OP1_REFS = {
    "ADD": lambda a, b: a + b,
    "SUB": lambda a, b: (a - b) % 16,
    "XOR": lambda a, b: a ^ b,
}


class TwoMLPMachine:
    """The two-MLP substrate.  forward() supports unit zero-masks per layer,
    per-layer transcoder splices (mlp1_fn / mlp2_fn) and an input-dim mask
    (knockouts).  Everything fp64; byte-exact by validate()."""

    def __init__(self, key):
        self.spec = build_specs()[key]
        self.key = key
        dims = EMBED_DIMS + self.spec.l1_dims + self.spec.l2_dims
        self.dim_names = dims
        self.D = {n: i for i, n in enumerate(dims)}
        self.d_model = len(dims)
        self.unit_names = [f"L{u.layer}:{u.name}" for u in self.units]
        self.H1, self.H2 = len(self.spec.units1), len(self.spec.units2)
        self.H = self.H1 + self.H2
        self._build_weights()
        self._build_registry()

    @property
    def units(self):
        return self.spec.units1 + self.spec.units2

    # ---------------- weights ----------------
    def _rows(self, units):
        Wu = torch.zeros(len(units), self.d_model, dtype=DT)
        Wg = torch.zeros(len(units), self.d_model, dtype=DT)
        bu = torch.zeros(len(units), dtype=DT)
        bg = torch.zeros(len(units), dtype=DT)
        for j, u in enumerate(units):
            for nm, w in u.up.items():
                Wu[j, self.D[nm]] = w
            for nm, w in u.gate.items():
                Wg[j, self.D[nm]] = w
            bu[j], bg[j] = u.ub, u.gb
        return Wu, Wg, bu, bg

    def _build_weights(self):
        (self.W1_up, self.W1_gate, self.b1_up, self.b1_gate) = \
            self._rows(self.spec.units1)
        (self.W2_up, self.W2_gate, self.b2_up, self.b2_gate) = \
            self._rows(self.spec.units2)
        # hidden activations are S-scaled (h = S * natural value, the §591/
        # §593 convention), so the down matrix entries are w / SCALE:
        # unit contribution = h * (w/S) = natural_value * w exactly.
        self.W1_down = torch.zeros(self.d_model, self.H1, dtype=DT)
        self.W2_down = torch.zeros(self.d_model, self.H2, dtype=DT)
        for j, u in enumerate(self.spec.units1):
            for nm, w in u.writes:
                self.W1_down[self.D[nm], j] += w / SCALE
        for j, u in enumerate(self.spec.units2):
            for nm, w in u.writes:
                self.W2_down[self.D[nm], j] += w / SCALE
        self.rvec = torch.zeros(self.d_model, dtype=DT)
        for nm, w in self.spec.target.items():
            self.rvec[self.D[nm]] = w

    # ---------------- embed / forward ----------------
    def embed(self, a, b, c):
        N = a.shape[0]
        x = torch.zeros(N, self.d_model, dtype=DT)
        x[:, self.D["a"]] = a.to(DT) / 15.0
        x[:, self.D["b"]] = b.to(DT) / 15.0
        x[:, self.D["c"]] = c.to(DT) / 15.0
        for i in range(NB):
            x[:, self.D[f"ab{i}"]] = ((a >> i) & 1).to(DT)
            x[:, self.D[f"bb{i}"]] = ((b >> i) & 1).to(DT)
            x[:, self.D[f"cb{i}"]] = ((c >> i) & 1).to(DT)
        x[:, self.D["one"]] = 1.0
        return x

    def _mlp(self, x, Wu, Wg, bu, bg, mask=None):
        h = torch.nn.functional.silu(x @ Wu.T + bu) * (x @ Wg.T + bg)
        if mask is not None:
            h = h * mask
        return h

    def forward(self, a, b, c, mlp1_fn=None, mlp2_fn=None,
                unit_mask1=None, unit_mask2=None, x0_mask=None):
        a, b, c = a.to(torch.int64), b.to(torch.int64), c.to(torch.int64)
        x0 = self.embed(a, b, c)
        xa = x0 if x0_mask is None else x0 * x0_mask
        if mlp1_fn is None:
            h1 = self._mlp(xa, self.W1_up, self.W1_gate, self.b1_up,
                           self.b1_gate, unit_mask1)
            m1 = h1 @ self.W1_down.T
        else:
            h1, m1 = None, mlp1_fn(xa)
        x1 = xa + m1
        if mlp2_fn is None:
            h2 = self._mlp(x1, self.W2_up, self.W2_gate, self.b2_up,
                           self.b2_gate, unit_mask2)
            m2 = h2 @ self.W2_down.T
        else:
            h2, m2 = None, mlp2_fn(x1)
        x2 = x1 + m2
        T = x2 @ self.rvec
        out = torch.round(torch.nan_to_num(T, nan=-1.0)).to(torch.int64)
        return dict(x0=x0, xa=xa, h1=h1, m1=m1, x1=x1, h2=h2, m2=m2,
                    x2=x2, T=T, out=out)

    def ref(self, a, b, c):
        return self.spec.ref(a.to(torch.int64), b.to(torch.int64),
                             c.to(torch.int64))

    def ref1(self, a, b):
        return OP1_REFS[self.spec.op1](a.to(torch.int64), b.to(torch.int64))

    # ---------------- ground-truth registry ----------------
    def _build_registry(self):
        units = []
        for u in self.units:
            units.append(dict(
                name=f"L{u.layer}:{u.name}", layer=u.layer, sec=u.sec,
                role=u.role, dead_by_construction=bool(u.dead),
                reads=sorted(set(u.up) | set(u.gate)),
                gate_reads=sorted(u.gate),
                writes=[[nm, w] for nm, w in u.writes],
                pred=None))
        # dims: written-by / read-by
        dim_info = {}
        for nm in self.dim_names:
            dim_info[nm] = dict(dim=self.D[nm], written_by=[], read_by=[],
                                readout=bool(nm in self.spec.target))
        for u in self.units:
            for nm, _ in u.writes:
                dim_info[nm]["written_by"].append(f"L{u.layer}:{u.name}")
        for u in self.units:
            for nm in set(u.up) | set(u.gate):
                dim_info[nm]["read_by"].append(f"L{u.layer}:{u.name}")
        # cross-layer edges: L1 unit -> dim -> L2 unit (dim written by L1,
        # read by L2)
        l1_writers = {}
        for u in self.spec.units1:
            for nm, _ in u.writes:
                l1_writers.setdefault(nm, []).append(u.name)
        cross = []
        for u in self.spec.units2:
            for nm in set(u.up) | set(u.gate):
                for w in l1_writers.get(nm, []):
                    cross.append([f"L1:{w}", nm, f"L2:{u.name}"])
        self.registry = dict(
            machine=self.key, style=self.spec.style,
            op1=self.spec.op1, op2=self.spec.op2,
            d_model=self.d_model, dim_names=self.dim_names,
            H1=self.H1, H2=self.H2, units=units,
            dims=dim_info, cross_edges=cross,
            readout={k: v for k, v in self.spec.target.items()},
            embed_dims=EMBED_DIMS,
            l1_dims=self.spec.l1_dims, l2_dims=self.spec.l2_dims,
            c_domain=self.spec.c_domain,
            merged_atom_names=list(self.spec.merged_atoms(
                *[torch.zeros(1, dtype=torch.int64)] * 3).keys()))
        # gold edges for attribution scoring
        self.gold = dict(
            in1={("in", self.D[nm], j) for j, u in
                 enumerate(self.spec.units1) for nm in set(u.up) | set(u.gate)},
            down1={("down", self.D[nm], j) for j, u in
                   enumerate(self.spec.units1) for nm, _ in u.writes},
            in2={("in", self.D[nm], j) for j, u in
                 enumerate(self.spec.units2) for nm in set(u.up) | set(u.gate)},
            down2={("down", self.D[nm], j) for j, u in
                   enumerate(self.spec.units2) for nm, _ in u.writes},
            cross={tuple(e) for e in cross})

    def merged_atoms(self, a, b, c):
        return self.spec.merged_atoms(a, b, c)

    def unit_ablation_effects(self, a, b, c):
        """ground-truth zero-ablation census: for every unit, the boolean
        [zero-ablating it changes out] over the given battery."""
        base = self.forward(a, b, c)["out"]
        eff = {}
        for layer in (1, 2):
            us = self.spec.units1 if layer == 1 else self.spec.units2
            for j, u in enumerate(us):
                mask = torch.ones(len(us), dtype=DT)
                mask[j] = 0.0
                kw = {f"unit_mask{layer}": mask}
                out = self.forward(a, b, c, **kw)["out"]
                eff[f"L{layer}:{u.name}"] = (out != base)
        return eff

    # ---------------- validation ----------------
    def exhaustive(self):
        cs = self.spec.c_domain
        aa, bb, cc = torch.meshgrid(torch.arange(16), torch.arange(16),
                                    torch.tensor(cs, dtype=torch.int64),
                                    indexing="ij")
        return aa.reshape(-1), bb.reshape(-1), cc.reshape(-1)

    def validate(self, n_random=1000, seed=123, verbose=True):
        """the battery: EXHAUSTIVE over the full (a,b,c) domain (4096 for
        AM/SA/XA, 512 for SS — every edge case is included by definition)
        + n_random extra draws at a second seed; checks:
        (1) out byte-exact vs the integer reference, all cases;
        (2) the layer-1 intermediate r1 exact on its designed dims;
        (3) weight sparsity == the registry's read/write claims;
        (4) every unit's hand-derived ablation predicate == the real
            zero-ablation effect over the exhaustive domain;
        (5) dead units are identically 0; live units are not."""
        a, b, c = self.exhaustive()
        rng = np.random.default_rng(seed)
        ar = torch.from_numpy(rng.integers(0, 16, n_random, dtype=np.int64))
        br = torch.from_numpy(rng.integers(0, 16, n_random, dtype=np.int64))
        cr = torch.from_numpy(np.random.choice(self.spec.c_domain, n_random)
                              .astype(np.int64))
        A = torch.cat([a, ar]); B = torch.cat([b, br]); C = torch.cat([c, cr])
        f = self.forward(A, B, C)
        ref = self.ref(A, B, C)
        res = dict(n=int(A.shape[0]), out_mismatches=int((f["out"] != ref).sum()))
        # (2) r1 intermediate: recompute from the designed r1 dims
        #     (per-machine r1 recipe: AM = r1lo + 16*k; SA/SS = r1lo;
        #      XA = the four r1 bits)
        if self.key == "AM":
            r1 = torch.round(f["x1"][:, self.D["r1lo"]]
                             + 16.0 * f["x1"][:, self.D["r1k"]]).to(torch.int64)
        elif self.key in ("SA", "SS"):
            r1 = torch.round(f["x1"][:, self.D["r1lo"]]).to(torch.int64)
        else:
            r1 = torch.zeros_like(ref)
            for i in range(NB):
                r1 = r1 + (f["x1"][:, self.D[f"r1b{i}"]].round()
                           .to(torch.int64) << i)
        ref1 = self.ref1(A, B)
        res["r1_mismatches"] = int((r1 != ref1).sum())
        # (3) sparsity == registry
        sp_ok = True
        for j, u in enumerate(self.units):
            Wu = self.W1_up[j] if u.layer == 1 else self.W2_up[j - self.H1]
            Wg = self.W1_gate[j] if u.layer == 1 else \
                self.W2_gate[j - self.H1]
            Wd = self.W1_down[:, j] if u.layer == 1 else \
                self.W2_down[:, j - self.H1]
            claim = set(self.D[nm] for nm in set(u.up) | set(u.gate))
            sp_ok &= bool(((Wu != 0) | (Wg != 0)).nonzero().flatten()
                          .tolist() and
                          set(((Wu != 0) | (Wg != 0)).nonzero().flatten()
                              .tolist()) == claim)
            wd = set(Wd.nonzero().flatten().tolist())
            wclaim = set(self.D[nm] for nm, _ in u.writes)
            sp_ok &= wd == wclaim
        res["sparsity_matches_registry"] = bool(sp_ok)
        # (4) ablation predicates (on the exhaustive part only)
        ae = self.unit_ablation_effects(a, b, c)
        uidx = {f"L{u.layer}:{u.name}": u for u in self.units}
        pred_fail = []
        for nm, eff in ae.items():
            u = uidx[nm]
            if u.pred is None:
                pred_fail.append([nm, "NO_PREDICATE"])
                continue
            pred = u.pred(a, b, c)
            if not bool((pred == eff).all()):
                pred_fail.append([nm, int((pred != eff).sum())])
        res["ablation_predicate_failures"] = pred_fail
        # (5) dead/live units
        H = torch.cat([f["h1"], f["h2"]], 1)
        dead_obs = (H.abs().max(0).values == 0)
        dead_claim = torch.tensor([u.dead for u in self.units])
        res["dead_units_as_designed"] = bool((dead_obs == dead_claim).all())
        res["n_units"] = self.H
        res["n_live"] = int((~dead_obs).sum())
        res["n_cross_edges"] = len(self.registry["cross_edges"])
        if verbose:
            print(f"[{self.key}] validate: n={res['n']} "
                  f"out_mismatches={res['out_mismatches']} "
                  f"r1_mismatches={res['r1_mismatches']} "
                  f"sparsity_ok={res['sparsity_matches_registry']} "
                  f"dead_ok={res['dead_units_as_designed']} "
                  f"pred_failures={pred_fail} "
                  f"units={self.H} live={res['n_live']} "
                  f"cross_edges={res['n_cross_edges']}")
        return res


def validate_all():
    specs = build_specs()
    out = {}
    for key in specs:
        M = TwoMLPMachine(key)
        out[key] = M.validate()
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    validate_all()
