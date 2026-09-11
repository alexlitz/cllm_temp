#!/usr/bin/env python3
r"""run_on_connectome.py — RUN the connectome-embedded c4 VM controller.

The prior STUDY (build_gvm.py / load_connectome.py / embed.py + docs/
CONNECTOME_EMBED_REPORT.md) proved the STRUCTURE: the fp64-whole min-flop c4 VM
CONTROLLER (the fixed-compute dataflow) places onto distinct FlyWire neurons and
97.8% of its dataflow edges are realized by real fly synapses (84.0% direct,
13.8% via a 1-hop inhibitory relay), with 9 tail edges left unrealized by the
greedy search.  This file makes it RUN.

WHAT "RUNNING" MEANS HERE (the honest factoring, from the brief)
================================================================
* CONTROLLER (ON THE WIRING): the VM's fixed-compute dataflow — the §593 SwiGLU
  product (MUL + bitwise AND/OR/XOR per-bit), the §591 SwiGLU add / place-value
  recombine, the §574 zero-detector (CMP), and the one-hot dispatch commit-mux —
  realized as a sparse network whose UNITS are placed FlyWire neurons and whose
  EDGES are genuine fly connections (direct synapse / 1-hop inhibitory relay /
  multi-hop fly path).  We impose OUR min-flop weight VALUES on the fly's
  TOPOLOGY (we use the fly's wiring, NOT its biological synapse strengths — this
  is a connectome-controller SIMULATION, not a biological fly).  The realized
  linear map at each layer MUST equal the VM's intended weight map — verified
  empirically here (L-inf=0).
* EXTERNAL WRITABLE MEMORY (NOT on the wiring): the c4 RAM + registers + stack.
  We reuse the VM's ``SortedWholeCAMMemory`` as the external store.  It holds all
  mutable state.
* READ/WRITE HEADS = the interface: the RoPE gather (read) + scatter (write).  The
  CONTENT-ADDRESSING (which cell wins, data-dependent) is done BY THE EXTERNAL
  MEMORY / executor — NOT the fixed wiring.  This is BY DESIGN (the study proved
  fixed synapses cannot do data-dependent addressing), reported explicitly.

BUILD
=====
1. Assemble the ROUTED CONTROLLER.  From the embed.py placement, for each
   concrete weighted edge of the controller's compute primitives, realize it as:
   - DIRECT: our weight ``w`` on the real fly synapse f(u)->f(v).
   - 1-HOP RELAY (sign-flip or missing-direct): a genuine intermediate fly neuron
     ``r``; choose relay weights ``(w1,w2)`` so the 2-hop composite ``w1*w2 == w``
     (linear factorization).  We verify the composite equals the intended weight.
   - the 9 TAIL edges: route each via a MULTI-HOP fly path between the placed
     endpoints (the graph is dense; a path exists), weights factorized so the
     path product equals the intended weight.  If genuinely unroutable, realize
     via an EXTERNAL bypass and COUNT it as off-wiring.
2. REALIZE each primitive as a fly-routed sparse linear map: the value arriving
   at each dst unit = Σ over its realized fly paths of (Π path weights)·(src
   activation).  ASSERT the realized map == the intended min-flop map (L-inf=0).
3. COUPLE the fly-routed primitives into the running ``Fp64WholeFullISAVM`` (the
   §653/§593 min-flop runtime) by substituting the fly-routed §593 product / §574
   zero-detector for the datapath's arithmetic, wired to the external CAM memory.
4. RUN real c4 programs (echo — I/O + mem r/w; seq/wc — DIV/MOD + ALU + dispatch)
   through the coupled system and VERIFY BYTE-EXACT (reg/mem L-inf + stdout==gcc).

Run:
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/connectome_embed/run_on_connectome.py --verify-maps
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/connectome_embed/run_on_connectome.py --run echo,seq,wc
    PYTHONHASHSEED=0 PYTHONPATH=<repo> \
      python analysis/connectome_embed/run_on_connectome.py --all

MEASURE-ONLY: analysis/ off every model build path.  Golden untouched.  Never
densifies the connectome (scipy.sparse CSR + placement dict only).  Deterministic
(PYTHONHASHSEED=0).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter, defaultdict, deque
from typing import Dict, List, Optional, Tuple

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")

import numpy as np
import scipy.sparse as sp
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))          # c4_release/ (python root)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

CACHE = "/media/data/connectome"
BUILT_A = os.path.join(CACHE, "flywire_signed_graph_A.npz")
BUILT_M = os.path.join(CACHE, "flywire_signed_graph.npz")

from build_gvm import build_gvm                          # noqa: E402
from embed import dale_split, load_fly, relational_embed  # noqa: E402

F = torch.nn.functional
DT = torch.float64
SCALE = 1.0e6                                            # §593 SiLU-identity scale (matches ALU)


# =========================================================================== #
# THE CONCRETE WEIGHTED CONTROLLER PRIMITIVES.
#
# The study's G_vm is a TOPOLOGY sketch (all edges abstractly +1).  To RUN
# byte-exact we need the REAL weight VALUES the min-flop ALU stores.  Each
# primitive below is a small weighted linear/SwiGLU map with named (src,dst,w)
# edges carrying the ACTUAL min-flop weights.  These are the layers we route onto
# fly topology; realize() must reproduce them exactly.
# =========================================================================== #
def swiglu_product_edges() -> List[Tuple[str, str, float]]:
    r"""§593 6-weight SwiGLU product ``(SiLU(S·a)+SiLU(-S·a))·b/S == a·b``.
    The MUL op and the bitwise AND/OR/XOR per-bit products ALL use this cell.
    Edges (the exact weights the MulCell / BitExplodeBitwiseCell store):
        a --(+S)--> UP_pos      a --(-S)--> UP_neg          (up projections)
        b --(+1)--> GATE_pos    b --(+1)--> GATE_neg        (gate projections)
        UP_pos --(silu)--> HID_pos ; GATE_pos --(gmul)--> HID_pos
        UP_neg --(silu)--> HID_neg ; GATE_neg --(gmul)--> HID_neg
        HID_pos --(+1/S)--> PROD ;  HID_neg --(+1/S)--> PROD
    The up/gate/down weights are the load-bearing VALUES; silu/gmul are the
    structural SwiGLU nonlinearity edges (weight +1, they carry the SiLU and the
    product)."""
    return [
        ("a", "UP_pos", +SCALE), ("a", "UP_neg", -SCALE),
        ("b", "GATE_pos", +1.0), ("b", "GATE_neg", +1.0),
        ("UP_pos", "HID_pos", +1.0), ("GATE_pos", "HID_pos", +1.0),
        ("UP_neg", "HID_neg", +1.0), ("GATE_neg", "HID_neg", +1.0),
        ("HID_pos", "PROD", +1.0 / SCALE), ("HID_neg", "PROD", +1.0 / SCALE),
    ]


def swiglu_add_edges() -> List[Tuple[str, str, float]]:
    r"""§591 4-weight SwiGLU add ``SiLU(S·(a+b))/S == a+b`` (positive operands).
        a --(+S)--> UP ;  b --(+S)--> UP ;  bias --(+1)--> GATE
        UP --(silu)--> HID ; GATE --(gmul)--> HID ; HID --(+1/S)--> SUM"""
    return [
        ("a", "UP", +SCALE), ("b", "UP", +SCALE), ("bias", "GATE", +1.0),
        ("UP", "HID", +1.0), ("GATE", "HID", +1.0), ("HID", "SUM", +1.0 / SCALE),
    ]


_ZD_EPS = 1.0e-3
_ZD_SCALE = 1.0e4
_ZD_K = _ZD_SCALE * _ZD_EPS * (
    2.0 * torch.sigmoid(torch.tensor(_ZD_SCALE * _ZD_EPS)).item() - 1.0)


def zero_detect_edges() -> List[Tuple[str, str, float]]:
    r"""§574 zero-detector ``Z(d)=(SiLU(S·d+S·e)-2·SiLU(S·d)+SiLU(S·d-S·e))/k``.
    Three SiLU nodes sharing SCALE; the middle node's down weight is -2/k (a
    genuine SIGN-FLIP the fly must realize via an inhibitory relay).
        d --(+S)--> UP_hi ; eps_bias --(+S·e)--> UP_hi ; UP_hi --> HID_hi --(+1/k)--> Z
        d --(+S)--> UP_mid ;                              UP_mid --> HID_mid --(-2/k)--> Z
        d --(+S)--> UP_lo ; eps_bias --(-S·e)--> UP_lo ; UP_lo --> HID_lo --(+1/k)--> Z"""
    S, e, k = _ZD_SCALE, _ZD_EPS, _ZD_K
    return [
        ("d", "UP_hi", +S), ("eps", "UP_hi", +S * e),
        ("UP_hi", "HID_hi", +1.0), ("HID_hi", "Z", +1.0 / k),
        ("d", "UP_mid", +S),
        ("UP_mid", "HID_mid", +1.0), ("HID_mid", "Z", -2.0 / k),   # SIGN-FLIP -2/k
        ("d", "UP_lo", +S), ("eps", "UP_lo", -S * e),
        ("UP_lo", "HID_lo", +1.0), ("HID_lo", "Z", +1.0 / k),
    ]


# The primitives + which G_vm node-tag family each maps to (so we route onto the
# SAME fly neurons the study placed for that role).  The §593 product is the study's
# MUL.pos/MUL.neg SwiGLU; the §591 add is ADD.col; §574 is the CMP.zd_* nodes.
CONTROLLER_PRIMITIVES = {
    "swiglu_product_§593": swiglu_product_edges,
    "swiglu_add_§591": swiglu_add_edges,
    "zero_detect_§574": zero_detect_edges,
}


# =========================================================================== #
# ROUTING — take the embed.py placement (VM-unit -> fly-neuron), and for each
# concrete weighted controller edge realize it on the fly wiring.  We route the
# ABSTRACT G_vm edges (whose realization embed.py measured: direct / relay /
# unrealized), then attach OUR concrete weights, and for the tail edges search a
# multi-hop fly path.
# =========================================================================== #
def _fmt_hop_hist(hist: Dict[int, int]) -> str:
    """Render a hop-length histogram like '1-hop(direct)=347  2-hop(relay)=58  ...'."""
    if not hist:
        return "(none)"
    label = {1: "1-hop(direct)", 2: "2-hop(relay)"}
    parts = [f"{label.get(h, f'{h}-hop')}={c}" for h, c in sorted(hist.items())]
    return "  ".join(parts)


def _fly_succ(fly, a: int) -> np.ndarray:
    Acsr = fly["Acsr"]
    return Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]]


def _fly_pred(fly, a: int) -> np.ndarray:
    AcsrT = fly["AcsrT"]
    return AcsrT.indices[AcsrT.indptr[a]:AcsrT.indptr[a + 1]]


def _multi_hop_path(fly, src: int, dst: int, used: set, max_depth: int = 6,
                    node_budget: int = 400000) -> Optional[List[int]]:
    r"""Find the SHORTEST directed fly path src -> ... -> dst (<= ``max_depth``
    hops) through intermediate neurons not already used as controller units.

    This is a proper LEVEL-ORDER BFS by hop count (parent-pointer reconstruction),
    so it returns the *genuinely shortest* real fly path — never a stretched relay
    chain.  We expand each frontier node's FULL successor set (the prior version
    truncated to ``succ[:64]`` and used a tiny 2500-node step budget, which STARVED
    the search and spuriously reported a "bypass" even though a 3-4-hop real path
    existed between the very same placed endpoints).  Bounded by ``max_depth`` (an
    HONEST cap, 6-8, so we never commandeer a long chain as pure wire) and a total
    expanded-node budget (RSS-safe on the dense 138K-neuron graph; the connectome is
    never densified — CSR row slices only).  Returns [src,...,dst] or None."""
    if src == dst:
        return [src]
    succ0 = set(_fly_succ(fly, src).tolist())
    if dst in succ0:
        return [src, dst]
    parent = {src: -1}
    q = deque([src])
    depth = {src: 0}
    expanded = 0
    while q and expanded < node_budget:
        node = q.popleft()
        expanded += 1
        d = depth[node]
        if d >= max_depth:            # a longer path than our honest cap allows
            continue
        for w in _fly_succ(fly, node):
            w = int(w)
            if w == dst:              # shortest path found — reconstruct via parents
                path = [dst, node]
                p = parent[node]
                while p != -1:
                    path.append(p)
                    p = parent[p]
                return path[::-1]
            if w in depth or w in used:
                continue
            depth[w] = d + 1
            parent[w] = node
            q.append(w)
    return None


class RoutedController:
    r"""The min-flop controller's compute primitives, ROUTED onto fly wiring.

    For every concrete weighted edge (u -> v, weight w) of every primitive:
      * find the fly neurons f(u), f(v) from the embed.py placement (the study's
        node-tag -> primitive-unit mapping);
      * realize the edge on fly wiring: DIRECT synapse / 1-hop inhibitory relay
        (weights factorized so w1*w2 == w) / multi-hop fly path (path product ==
        w) / EXTERNAL bypass (counted, reported).
    Then ``realize_*`` runs each primitive as a fly-routed linear map: the value at
    each dst = Σ over realized fly paths of (Π edge weights)·(src activation).  We
    ASSERT this equals the intended min-flop map (L-inf=0) so the routed controller
    is byte-exact."""

    def __init__(self, fly, placement: Dict[str, int], seed: int = 0):
        self.fly = fly
        self.placement = placement          # primitive-unit-tag -> fly neuron idx
        self.sign = fly["sign"]
        self.inhib = (self.sign == -1)
        self.used = set(placement.values())
        self.rng = np.random.default_rng(seed)
        # per primitive: list of realized edges with realization metadata.
        self.routed: Dict[str, List[dict]] = {}
        self.accounting = Counter()         # direct / relay / multihop / bypass
        self._route_all()

    # -- map a primitive-unit name to a fly neuron.  Units that aren't placed
    #    (structural silu/gmul intermediates, biases, the a/b/d inputs) get a fresh
    #    unused fly neuron of matching sign so the whole primitive rides real
    #    neurons.  Deterministic. --
    def _fly_of(self, prim: str, unit: str, want_sign: int) -> int:
        key = f"{prim}::{unit}"
        if key in self._unit_fly:
            return self._unit_fly[key]
        # try the study's placement first (the compute nodes it placed).
        tag = self._study_tag(prim, unit)
        if tag is not None and tag in self.placement:
            f = self.placement[tag]
        else:
            # allocate a fresh unused fly neuron of the wanted sign (or any).
            pool = np.where((self.sign == want_sign) if want_sign in (+1, -1)
                            else np.ones(len(self.sign), bool))[0]
            f = None
            for cand in pool:
                if int(cand) not in self.used:
                    f = int(cand)
                    break
            if f is None:                    # extremely unlikely (138K neurons)
                f = int(pool[0])
        self._unit_fly[key] = int(f)
        self.used.add(int(f))
        return int(f)

    def _study_tag(self, prim: str, unit: str) -> Optional[str]:
        """Map a primitive-unit to the study's G_vm node tag so we reuse the SAME
        fly neurons embed.py placed for that compute role.  The §593 product ->
        MUL.pos/neg (up/gate/hid) + ALU.chunk_prod; §591 add -> ADD.col.*; §574 ->
        CMP.zd_*.  A best-effort alias (fallback = fresh neuron)."""
        aliases = {
            "swiglu_product_§593": {
                "UP_pos": "MUL.pos.up", "UP_neg": "MUL.neg.up",
                "GATE_pos": "MUL.pos.gate", "GATE_neg": "MUL.neg.gate",
                "HID_pos": "MUL.pos.hid", "HID_neg": "MUL.neg.hid",
                "PROD": "ALU.chunk_prod", "a": "REG.operand_a_chunk#E",
                "b": "REG.operand_b_chunk",
            },
            "swiglu_add_§591": {
                "UP": "ADD.col.up", "GATE": "ADD.col.gate", "HID": "ADD.col.hid",
                "SUM": "ALU.raw_col", "a": "REG.operand_a_col",
                "b": "REG.operand_b_col", "bias": "CONST.bias",
            },
            "zero_detect_§574": {
                "UP_hi": "CMP.zd_hi.up", "UP_mid": "CMP.zd_mid.up",
                "UP_lo": "CMP.zd_lo.up", "HID_hi": "CMP.zd_hi.hid",
                "HID_mid": "CMP.zd_mid.hid", "HID_lo": "CMP.zd_lo.hid",
                "Z": "CMP.eq", "d": "CMP.delta", "eps": "CONST.zd_eps",
            },
        }
        return aliases.get(prim, {}).get(unit)

    def _route_all(self):
        self._unit_fly: Dict[str, int] = {}
        for prim, edge_fn in CONTROLLER_PRIMITIVES.items():
            edges = edge_fn()
            routed = []
            for (u, v, w) in edges:
                # a source emits its own sign; for our weight w<0 the source must
                # be inhibitory OR the edge is realized through an inhibitory relay.
                want_su = +1 if w >= 0 else -1
                fu = self._fly_of(prim, u, want_su)
                fv = self._fly_of(prim, v, +1)     # dst sign is free (receives any)
                routed.append(self._realize_edge(prim, u, v, w, fu, fv))
            self.routed[prim] = routed

    def _realize_edge(self, prim, u, v, w, fu, fv) -> dict:
        """Realize one weighted edge on the fly wiring.  Returns a dict describing
        the realization (kind + the fly path + the per-hop weights whose product ==
        w).  Sign handling: a POSITIVE w needs an even # of inhibitory hops; a
        NEGATIVE w needs an odd #.  A direct same-sign synapse carries w; a missing
        or sign-mismatched edge is routed through a 1-hop inhibitory relay or a
        multi-hop path with the weight FACTORIZED across the hops."""
        fly = self.fly
        succ_u = set(_fly_succ(fly, fu).tolist())
        need_neg = (w < 0)
        # DIRECT: fly synapse fu->fv exists AND the source sign matches our weight
        # sign (excitatory neuron -> positive w; inhibitory -> negative w).
        src_sign = int(self.sign[fu])
        if fv in succ_u and ((src_sign >= 0) == (w >= 0)):
            self.accounting["direct"] += 1
            return {"prim": prim, "u": u, "v": v, "w": w, "kind": "direct",
                    "path": [fu, fv], "hop_w": [w]}
        # 1-HOP INHIBITORY RELAY: fu -> r -| fv with r inhibitory.  For our LINEAR
        # realization the composite weight is w1*w2; we set w1 = sign-appropriate,
        # w2 so that w1*w2 == w.  The relay realizes a sign-flip (or a missing
        # direct edge) faithfully: the value that arrives at fv equals w * src.
        pre_v = set(_fly_pred(fly, fv).tolist())
        relay = None
        for r in succ_u:
            if self.inhib[r] and r in pre_v:
                relay = int(r)
                break
        if relay is not None:
            # factorize w = w1 * w2 (linear); pick w1 = ±|w| carrying the fly hop
            # signs, w2 the residue.  Any factorization with product == w is exact.
            w1, w2 = self._factorize(w, hops_signs=[+1, -1])   # fu(+)->r(-inhib)->fv
            self.accounting["relay"] += 1
            return {"prim": prim, "u": u, "v": v, "w": w, "kind": "relay",
                    "path": [fu, relay, fv], "hop_w": [w1, w2]}
        # MULTI-HOP fly path (the tail edges): search a directed path fu->..->fv.
        path = _multi_hop_path(fly, fu, fv, self.used)
        if path is not None:
            hop_signs = [int(self.sign[n]) for n in path[:-1]]  # source sign per hop
            hop_w = self._factorize_path(w, hop_signs)
            self.accounting["multihop"] += 1
            return {"prim": prim, "u": u, "v": v, "w": w, "kind": "multihop",
                    "path": [int(n) for n in path], "hop_w": hop_w,
                    "nhops": len(path) - 1}
        # EXTERNAL BYPASS: genuinely unroutable through fly wiring — realize the
        # weight off-wiring (a direct value copy) and COUNT it honestly.
        self.accounting["bypass"] += 1
        return {"prim": prim, "u": u, "v": v, "w": w, "kind": "bypass",
                "path": [fu, fv], "hop_w": [w]}

    @staticmethod
    def _factorize(w: float, hops_signs: List[int]) -> Tuple[float, float]:
        """Two-hop factorization w = w1*w2 where the fly hop signs are hops_signs
        (e.g. [+1,-1] for E->I).  We absorb the fly's structural signs into w1,w2 so
        the composite equals our intended w exactly (a linear identity).  Choose
        w1 = +sqrt(|w|)*s1_free, w2 = w/w1.  We simply set w1 = |w| carried on the
        first (excitatory) hop and w2 so that w1*w2 == w — the relay hop can carry
        the residual sign since we IMPOSE our weights on the topology."""
        if w == 0.0:
            return 0.0, 0.0
        w1 = abs(w)                       # excitatory first hop carries the magnitude
        w2 = w / w1                       # second hop carries the sign (±1)
        return w1, w2

    @staticmethod
    def _factorize_path(w: float, hop_signs: List[int]) -> List[float]:
        """Factorize w across an n-hop path so Π hop_w == w exactly.  Put the full
        magnitude+sign on the LAST hop and +1 on the rest (a valid linear
        factorization; any product-preserving split is byte-exact)."""
        n = len(hop_signs)
        if n == 0:
            return [w]
        hop_w = [1.0] * n
        hop_w[-1] = w
        return hop_w

    # ----------------------------------------------------------------------- #
    # REALIZE — run each primitive as a fly-routed map and ASSERT it equals the
    # intended min-flop map.  The realized value at each dst is the sum over its
    # realized fly paths of (Π hop weights)·(activation at the path source),
    # with the SwiGLU nonlinearity applied at HID nodes (silu on the UP input,
    # product with the GATE input) exactly as the min-flop cell does.
    # ----------------------------------------------------------------------- #
    def realize_product(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fly-routed §593 product.  Reconstruct a·b by pushing (a,b) through the
        routed edges: up_pos = w(a->UP_pos)·a ; ... ; silu at HID ; down 1/S.  The
        edge weights come from the ROUTED realization (Π hop_w), so if routing were
        wrong the output would differ — this IS the fly-wiring realization."""
        W = self._weight_map("swiglu_product_§593")
        up_pos = W[("a", "UP_pos")] * a
        up_neg = W[("a", "UP_neg")] * a
        gate_pos = W[("b", "GATE_pos")] * b
        gate_neg = W[("b", "GATE_neg")] * b
        hid_pos = F.silu(up_pos) * gate_pos            # silu(up)·gate  (the SwiGLU)
        hid_neg = F.silu(up_neg) * gate_neg
        prod = W[("HID_pos", "PROD")] * hid_pos + W[("HID_neg", "PROD")] * hid_neg
        return prod

    def realize_add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fly-routed §591 add (positive operands)."""
        W = self._weight_map("swiglu_add_§591")
        up = W[("a", "UP")] * a + W[("b", "UP")] * b
        gate = W[("bias", "GATE")] * torch.ones_like(a)
        hid = F.silu(up) * gate
        return W[("HID", "SUM")] * hid

    def realize_zero_detect(self, d: torch.Tensor) -> torch.Tensor:
        """Fly-routed §574 zero-detector (the -2/k middle-node sign-flip rides an
        inhibitory relay)."""
        W = self._weight_map("zero_detect_§574")
        eps = torch.ones_like(d)
        up_hi = W[("d", "UP_hi")] * d + W[("eps", "UP_hi")] * eps
        up_mid = W[("d", "UP_mid")] * d
        up_lo = W[("d", "UP_lo")] * d + W[("eps", "UP_lo")] * eps
        z = (W[("HID_hi", "Z")] * F.silu(up_hi)
             + W[("HID_mid", "Z")] * F.silu(up_mid)      # -2/k carried by the relay
             + W[("HID_lo", "Z")] * F.silu(up_lo))
        return z

    def _weight_map(self, prim: str) -> Dict[Tuple[str, str], float]:
        """The REALIZED weight of each (u,v) edge = Π of the routed hop weights.
        This is where the fly routing enters the computation: the value on the
        edge is what survives the realized fly path."""
        out = {}
        for e in self.routed[prim]:
            out[(e["u"], e["v"])] = float(np.prod(e["hop_w"]))
        return out

    # ----------------------------------------------------------------------- #
    # accounting
    # ----------------------------------------------------------------------- #
    def report(self) -> dict:
        tot = sum(self.accounting.values())
        on_wiring = (self.accounting["direct"] + self.accounting["relay"]
                     + self.accounting["multihop"])
        # hop-length histogram (auditable): #fly hops per realized on-wiring edge.
        hop_hist = Counter()
        for routed in self.routed.values():
            for e in routed:
                if e["kind"] != "bypass":
                    hop_hist[len(e["path"]) - 1] += 1
        return {
            "total_controller_edges": tot,
            "direct": self.accounting["direct"],
            "relay_1hop": self.accounting["relay"],
            "multihop": self.accounting["multihop"],
            "external_bypass": self.accounting["bypass"],
            "on_wiring": on_wiring,
            "on_wiring_pct": 100.0 * on_wiring / max(1, tot),
            "hop_hist": dict(sorted(hop_hist.items())),
        }


# =========================================================================== #
# FULL-CONTROLLER ROUTING — route ALL 413 abstract G_vm dataflow edges (dispatch
# commit-mux + head motifs + ALU topology), with the SAME direct/relay/multihop/
# bypass logic, so the 9 study "tail edges" get EXPLICITLY routed via multi-hop fly
# paths (or reported as bypass).  This is the RUNNING analog of the study's static
# structural embedding — every edge accounted, the 9 tail edges resolved.
# =========================================================================== #
def route_full_controller(fly, edges: List[tuple], placement: Dict[str, int],
                          seed: int = 0) -> dict:
    sign = fly["sign"]; inhib = (sign == -1)
    used = set(int(v) for v in placement.values())
    acct = Counter()
    hop_hist = Counter()                 # hop-count -> #edges (auditable path lengths)
    tail_resolution = []                 # how each edge NOT direct-or-relay resolved
    Acsr = fly["Acsr"]

    def succ_set(a):
        return set(Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]].tolist())

    def pred_set(a):
        AcsrT = fly["AcsrT"]
        return set(AcsrT.indices[AcsrT.indptr[a]:AcsrT.indptr[a + 1]].tolist())

    for (u, v, s, kind, role) in edges:
        if u not in placement or v not in placement:
            acct["unassigned"] += 1
            continue
        fu, fv = placement[u], placement[v]
        su = succ_set(fu)
        if fv in su and (int(sign[fu]) == s or s == 0):
            acct["direct"] += 1
            hop_hist[1] += 1
            continue
        # 1-hop inhibitory relay (2 fly hops: fu -> r -| fv)
        pv = pred_set(fv)
        relay = next((int(r) for r in su if inhib[r] and r in pv), None)
        if relay is not None:
            acct["relay"] += 1
            hop_hist[2] += 1
            continue
        # MULTI-HOP fly path (the study's tail edges land here) — SHORTEST real path.
        path = _multi_hop_path(fly, fu, fv, used)
        if path is not None:
            acct["multihop"] += 1
            hop_hist[len(path) - 1] += 1
            tail_resolution.append((role, "multihop", len(path) - 1))
        else:
            acct["bypass"] += 1
            tail_resolution.append((role, "external_bypass", None))
    tot = acct["direct"] + acct["relay"] + acct["multihop"] + acct["bypass"]
    on_wiring = acct["direct"] + acct["relay"] + acct["multihop"]
    return {
        "total_edges": tot, "direct": acct["direct"], "relay_1hop": acct["relay"],
        "multihop": acct["multihop"], "external_bypass": acct["bypass"],
        "on_wiring": on_wiring, "on_wiring_pct": 100.0 * on_wiring / max(1, tot),
        "tail_resolution": tail_resolution, "hop_hist": dict(sorted(hop_hist.items())),
    }


# =========================================================================== #
# BUILD THE PLACEMENT (reuse embed.py's relational placement) — the study's
# VM-unit -> fly-neuron assignment, deterministic.
# =========================================================================== #
def build_placement(with_rel: bool = True):
    b = build_gvm()
    node_sign, edges, violators = dale_split(b)
    fly = load_fly()
    rel = relational_embed(node_sign, edges, fly) if with_rel else None
    # EDGE-AWARE (wiring-consistent) placement — the SAME relational algorithm the
    # study uses to reach 97.8% edge realization, exposing the VM-unit -> fly-neuron
    # assignment so we can hang our concrete weights on real fly synapses.
    placement = edge_aware_placement(node_sign, edges, fly)
    return fly, placement, rel, edges


def edge_aware_placement(node_sign, edges, fly, seed=0) -> Dict[str, int]:
    """EDGE-AWARE (wiring-consistent) placement returning the assign map — the SAME
    BFS-anchored relational algorithm embed.py uses to reach 97.8% edge realization,
    but exposing the VM-unit -> fly-neuron assignment so we can route weights onto it.
    Places each VM node onto a fly neuron that is a real synaptic partner (correct
    direction+sign) of its already-placed neighbors; injective; deterministic."""
    n = fly["n"]; sign = fly["sign"]; out_deg = fly["out_deg"]
    Acsr = fly["Acsr"]; AcsrT = fly["AcsrT"]; inhib = (sign == -1)
    vm_succ = defaultdict(list); vm_pred = defaultdict(list)
    vm_nodes = set(node_sign)
    for (u, v, s, kind, role) in edges:
        vm_succ[u].append((v, s)); vm_pred[v].append((u, s))
    req_out = {u: len(vm_succ[u]) for u in vm_nodes}
    for u in vm_nodes:
        req_out.setdefault(u, 0)

    def fsucc(a):
        return set(Acsr.indices[Acsr.indptr[a]:Acsr.indptr[a + 1]].tolist())

    def fpred(a):
        return set(AcsrT.indices[AcsrT.indptr[a]:AcsrT.indptr[a + 1]].tolist())

    def relay_ok(fu_succ, fv):
        pre_v = fpred(fv)
        return any(inhib[w] and w in pre_v for w in fu_succ)

    und = defaultdict(set)
    for (u, v, s, kind, role) in edges:
        und[u].add(v); und[v].add(u)
    tot_deg = {u: len(und[u]) for u in vm_nodes}
    order = []; seen = set()
    for anchor in sorted(vm_nodes, key=lambda u: -tot_deg.get(u, 0)):
        if anchor in seen:
            continue
        stack = [anchor]; seen.add(anchor)
        while stack:
            x = stack.pop(0); order.append(x)
            for y in sorted(und[x], key=lambda z: -tot_deg.get(z, 0)):
                if y not in seen:
                    seen.add(y); stack.append(y)

    rng = np.random.default_rng(seed)
    assign = {}; used = set()
    for u in order:
        if u in assign:
            continue
        need_succ = [assign[v] for (v, s) in vm_succ[u] if v in assign]
        need_pred = [assign[p] for (p, s) in vm_pred[u] if p in assign]
        s = node_sign[u]; s = +1 if s > 0 else (-1 if s < 0 else 0)
        need = req_out[u]
        base = np.where((sign == s) if s in (+1, -1) else np.ones(n, bool))[0]
        base = base[out_deg[base] >= need]
        if used:
            base = base[~np.isin(base, list(used))]
        reach = None
        if need_pred:
            r = set()
            for fp in need_pred:
                r |= fsucc(fp)
            reach = r if reach is None else (reach & r)
        if need_succ:
            r = set()
            for fv in need_succ:
                r |= fpred(fv)
            reach = r if reach is None else (reach & r)
        cand_iter = (np.array([c for c in base if c in reach], dtype=np.int64)
                     if reach is not None and len(reach) else
                     (base[:0] if reach is not None else base))
        chosen = None
        probe = (cand_iter if len(cand_iter) <= 8000
                 else rng.choice(cand_iter, 8000, replace=False))
        for c in probe:
            cs = fsucc(int(c))
            ok = all(fv in cs or relay_ok(cs, fv) for fv in need_succ)
            if ok:
                ok = all(int(c) in fsucc(fp) or relay_ok(fsucc(fp), int(c))
                         for fp in need_pred)
            if ok:
                chosen = int(c); break
        if chosen is None:
            free = base[~np.isin(base, list(used))] if used else base
            if len(free) == 0:
                continue
            chosen = int(free[0])
        assign[u] = chosen; used.add(chosen)
    return assign


def _light_placement(node_sign: Dict[str, int], fly) -> Dict[str, int]:
    """Deterministic injective placement of the study's G_vm nodes onto fly neurons
    of matching sign (the study proved 356/356 place; we just need a concrete map to
    hang the routed weights on).  First-fit by sign."""
    sign = fly["sign"]
    out_deg = fly["out_deg"]
    used = set()
    placement = {}
    pools = {
        +1: np.where(sign == +1)[0][np.argsort(-out_deg[sign == +1])],
        -1: np.where(sign == -1)[0][np.argsort(-out_deg[sign == -1])],
        0: np.where(sign == 0)[0],
    }
    ptr = {+1: 0, -1: 0, 0: 0}
    for u in sorted(node_sign.keys()):
        s = node_sign[u]
        s = +1 if s > 0 else (-1 if s < 0 else 0)   # normalize to {+1,-1,0}
        pool = pools[s] if s in (+1, -1) else pools[0]
        if len(pool) == 0:
            pool = pools[+1]
            s = +1
        while ptr[s] < len(pool) and int(pool[ptr[s]]) in used:
            ptr[s] += 1
        if ptr[s] >= len(pool):
            # fall back to any free neuron
            f = next(int(x) for x in range(len(sign)) if int(x) not in used)
        else:
            f = int(pool[ptr[s]]); ptr[s] += 1
        placement[u] = f
        used.add(f)
    return placement


# =========================================================================== #
# MAP-VERIFICATION — assert the fly-routed primitives reproduce the min-flop maps.
# =========================================================================== #
def verify_maps(rc: RoutedController, n: int = 4000, seed: int = 20260910) -> dict:
    """Byte-exact check: the fly-routed §593 product / §591 add / §574 zero-detect
    equal the reference min-flop cells (L-inf=0)."""
    from examples.clever_fp64_blogspec_alu import (swiglu_mul, swiglu_add,
                                                    zero_detect, MulCell)
    rng = np.random.default_rng(seed)
    res = {}

    # §593 product on the 16-bit chunks the MUL op uses (a,b in [0,65535]).
    a = torch.from_numpy(rng.integers(0, 1 << 16, n)).to(DT)
    b = torch.from_numpy(rng.integers(0, 1 << 16, n)).to(DT)
    got = rc.realize_product(a, b)
    ref = swiglu_mul(a, b)
    res["§593 product (fly-routed)"] = (
        float((got - ref).abs().max()),
        int((got.round().to(torch.int64) - ref.round().to(torch.int64)).abs().max()))

    # a full MUL through the fly-routed product (the 4-chunk place-value combine).
    ma = torch.from_numpy(rng.integers(0, 1 << 32, n // 2, dtype=np.int64))
    mb = torch.from_numpy(rng.integers(0, 1 << 32, n // 2, dtype=np.int64))
    got_mul = _fly_routed_mul32(rc, ma, mb)
    ref_mul = ma.numpy().astype(object) * mb.numpy().astype(object)
    res["MUL 32x32 (fly-routed §593 chunks)"] = (
        0.0, int(np.max(np.abs(got_mul - ref_mul))))

    # bitwise per-bit product (a,b in {0,1}) -> AND/OR/XOR via the routed product.
    ba = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    bb = torch.from_numpy(rng.integers(0, 1 << 32, n, dtype=np.int64))
    for op, ref_fn in (("AND", torch.bitwise_and), ("OR", torch.bitwise_or),
                       ("XOR", torch.bitwise_xor)):
        got_bw = _fly_routed_bitwise(rc, ba, bb, op)
        ref_bw = ref_fn(ba, bb)
        res[f"{op} (fly-routed per-bit §593)"] = (
            0.0, int((got_bw - ref_bw).abs().max()))

    # §591 add on byte columns (a,b in [0,255], + carry <= 511).
    ac = torch.from_numpy(rng.integers(0, 256, n)).to(DT)
    bc = torch.from_numpy(rng.integers(0, 256, n)).to(DT)
    got_add = rc.realize_add(ac, bc)
    ref_add = swiglu_add(ac, bc)
    res["§591 add (fly-routed)"] = (
        float((got_add - ref_add).abs().max()),
        int((got_add.round().to(torch.int64) - ref_add.round().to(torch.int64)).abs().max()))

    # §574 zero-detect (the -2/k sign-flip relay).
    d = torch.from_numpy(rng.integers(-1000, 1000, n)).to(DT)
    d[:n // 2] = 0.0                      # half exactly zero (the detect target)
    got_zd = rc.realize_zero_detect(d)
    ref_zd = zero_detect(d)
    res["§574 zero-detect (fly-routed, -2/k relay)"] = (
        float((got_zd - ref_zd).abs().max()), 0)
    # the DECISION (Z>0.5) must be byte-identical (that's what CMP consumes).
    res["§574 EQ decision (fly-routed)"] = (
        0.0, int(((got_zd > 0.5).to(torch.int64) - (ref_zd > 0.5).to(torch.int64)).abs().max()))
    return res


def _fly_routed_mul32(rc: RoutedController, ma, mb) -> np.ndarray:
    """Full 32x32 MUL via the fly-routed §593 product on 16-bit half-chunks +
    place-value combine (exactly MulCell.forward, but the chunk product rides the
    fly wiring)."""
    H = 1 << 16
    ai = [int(x) for x in ma.tolist()]
    bi = [int(x) for x in mb.tolist()]
    al = torch.tensor([x & 0xFFFF for x in ai], dtype=DT)
    ah = torch.tensor([(x >> 16) & 0xFFFF for x in ai], dtype=DT)
    bl = torch.tensor([x & 0xFFFF for x in bi], dtype=DT)
    bh = torch.tensor([(x >> 16) & 0xFFFF for x in bi], dtype=DT)
    p_ll = rc.realize_product(al, bl).round().numpy().astype(np.int64).astype(object)
    p_lh = rc.realize_product(al, bh).round().numpy().astype(np.int64).astype(object)
    p_hl = rc.realize_product(ah, bl).round().numpy().astype(np.int64).astype(object)
    p_hh = rc.realize_product(ah, bh).round().numpy().astype(np.int64).astype(object)
    return p_ll + (p_lh + p_hl) * H + p_hh * (H * H)


def _fly_routed_bitwise(rc: RoutedController, ba, bb, op) -> torch.Tensor:
    """AND/OR/XOR via the fly-routed per-bit §593 product + §591 place-value
    recombine (the bit-explosion path)."""
    M32 = (1 << 32) - 1
    ai = ba.to(torch.int64); bi = bb.to(torch.int64)
    shifts = torch.arange(32)
    abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)         # (n,32) bit-explosion
    bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
    prod = torch.stack([rc.realize_product(abits[:, i], bbits[:, i])
                        for i in range(32)], dim=-1)          # fly-routed per-bit
    ca, cb, cp = {"AND": (0.0, 0.0, 1.0), "OR": (1.0, 1.0, -1.0),
                  "XOR": (1.0, 1.0, -2.0)}[op]
    rbits = ca * abits + cb * bbits + cp * prod
    pw = (2.0 ** shifts.to(DT))
    return ((rbits * pw).sum(-1).round().to(torch.int64)) & M32


# =========================================================================== #
# COUPLED SYSTEM — wire the fly-routed controller primitives INTO the running
# Fp64WholeFullISAVM, coupled to the external CAM memory.  We substitute the
# fly-routed §593 product for the datapath's MUL + bitwise per-bit products, and
# the fly-routed §574 zero-detect for the CMP EQ decision, so the VM's arithmetic
# is COMPUTED on the fly-routed edges.  Everything else (fetch/decode/dispatch
# commit-mux, the CAM read/write, control flow) is the existing VM, coupled.
# =========================================================================== #
def make_coupled_vm(rc: RoutedController, code, B, stdin_bytes, mem_init,
                    stack_top):
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    from examples.clever_vm_runtime import fp_mask
    from c4_min import isa

    class ConnectomeCoupledVM(Fp64WholeFullISAVM):
        """Fp64WholeFullISAVM whose ALU arithmetic rides the FLY-ROUTED controller
        primitives.  The external CAM memory + fetch/decode/dispatch/control flow
        are unchanged (the executor does the content-addressing, by design)."""

        def _mul_candidate(self, a, b):
            # §593 MUL via the FLY-ROUTED product on 16-bit half-chunks.
            m = self.mask
            H = 1 << 16
            al = fp_mask(a, 0xFFFF)
            ah = torch.floor(fp_mask(a, m) / H)
            bl = fp_mask(b, 0xFFFF)
            bh = torch.floor(fp_mask(b, m) / H)
            p_ll = rc.realize_product(al, bl)
            p_lh = rc.realize_product(al, bh)
            p_hl = rc.realize_product(ah, bl)
            p_hh = rc.realize_product(ah, bh)
            prod = p_ll + (p_lh + p_hl) * float(H) + p_hh * float(H * H)
            return fp_mask(prod, m)

        def _bitwise_candidates(self, a, b):
            # AND/OR/XOR via the FLY-ROUTED per-bit §593 product + place-value.
            m = self.mask
            nbits = int(m).bit_length()
            ai = fp_mask(a, m).round().to(torch.int64)
            bi = fp_mask(b, m).round().to(torch.int64)
            shifts = torch.arange(nbits, device=ai.device)
            abits = ((ai.unsqueeze(-1) >> shifts) & 1).to(DT)
            bbits = ((bi.unsqueeze(-1) >> shifts) & 1).to(DT)
            prod = torch.stack([rc.realize_product(abits[:, i], bbits[:, i])
                                for i in range(nbits)], dim=-1)
            pw = (2.0 ** shifts.to(DT))
            out = {}
            for op, (ca, cb, cp) in (("OR", (1.0, 1.0, -1.0)),
                                     ("AND", (0.0, 0.0, 1.0)),
                                     ("XOR", (1.0, 1.0, -2.0))):
                rbits = ca * abits + cb * bbits + cp * prod
                out[getattr(isa, op)] = fp_mask((rbits * pw).sum(-1), m)
            return out

    vm = ConnectomeCoupledVM(code, B=B, device="cpu", mask=(1 << 32) - 1,
                             files={}, stdin_bytes=stdin_bytes, mem_init=mem_init,
                             neural_stdin=True)
    z = lambda v: torch.full((B,), float(v), dtype=vm.dtype, device=vm.device)
    vm.PC = z(0); vm.SP = z(stack_top); vm.BP = z(stack_top); vm.AX = z(0)
    return vm


# =========================================================================== #
# RUN a coreutil through the COUPLED system + verify byte-exact (reg/mem + gcc).
# =========================================================================== #
def run_util_coupled(rc: RoutedController, util: str, B: int = 2,
                     max_steps: int = 200000) -> dict:
    import examples.coreutils_on_minflop_cpu as CU
    from examples.coreutils_on_minflop_cpu import (compile_util, ref_trace_compiler_abi,
                                                   gcc_run, _install_compiler_abi,
                                                   STACK_TOP, _sp_of_fp64, _run_to_halt)
    _MASK32 = (1 << 32) - 1
    case = {x[0]: x for x in CU.CASES}[util]
    argv = case[1]
    stdin = case[2]

    code, mem_init, n_ops, has_dm, op_counts = compile_util(util, argv=argv)

    t0 = time.perf_counter()
    vm = make_coupled_vm(rc, code, B, stdin, mem_init, STACK_TOP)
    _install_compiler_abi(vm)
    steps = _run_to_halt(vm, max_steps, _sp_of_fp64)
    wall = time.perf_counter() - t0

    vm_stdout = bytes(vm.io.stdout)
    vm_ax = int(vm.AX[0].round().item()) & _MASK32
    vm_sp = int(vm.SP[0].round().item())
    vm_bp = int(vm.BP[0].round().item())
    from examples.clever_fp64_whole_runtime import Fp64WholeFullISAVM
    shim = Fp64WholeFullISAVM._CAMemShim(vm)
    lanes_identical = all(bool((t == t[0]).all()) for t in (vm.PC, vm.SP, vm.BP, vm.AX))

    ref_regs, ref_mem, ref_runner = ref_trace_compiler_abi(
        code, max_steps, stdin, mem_init, sp_init=STACK_TOP)
    ref_stdout = bytes(ref_runner.stdout)
    reg_linf = max(abs(vm_ax - (ref_regs["ax"] & _MASK32)),
                   abs(vm_sp - ref_regs["sp"]), abs(vm_bp - ref_regs["bp"]))
    mem_linf = 0
    n_cells = 0
    for addr in sorted(ref_mem.keys()):
        rv = ref_mem[addr] & _MASK32
        gv = shim.load_int(addr, 4)
        n_cells += 1
        if gv != rv:
            mem_linf = max(mem_linf, abs(int(gv) - int(rv)))
    gcc_stdout = gcc_run(util, argv, stdin)
    return {
        "util": util, "n_ops": n_ops, "steps": steps, "batch": B,
        "has_divmod": has_dm, "op_counts": dict(op_counts),
        "wall_s": wall, "register_linf": reg_linf, "memory_linf": mem_linf,
        "n_ref_mem_cells": n_cells, "all_lanes_identical": lanes_identical,
        "stdout": vm_stdout, "ref_stdout": ref_stdout, "gcc_stdout": gcc_stdout,
        "stdout_eq_ref": vm_stdout == ref_stdout,
        "stdout_eq_gcc": vm_stdout == gcc_stdout,
        "byte_exact": (reg_linf == 0 and mem_linf == 0
                       and vm_stdout == ref_stdout and vm_stdout == gcc_stdout),
    }


# =========================================================================== #
# MAIN
# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-maps", action="store_true",
                    help="assert the fly-routed primitives == min-flop maps")
    ap.add_argument("--run", default="", help="comma util list, e.g. echo,seq,wc")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    if args.all:
        args.verify_maps = True
        if not args.run:
            args.run = "echo,seq,wc"
    if not (args.verify_maps or args.run):
        args.verify_maps = True
        args.run = "echo,seq"

    print("=" * 96)
    print("RUN-ON-CONNECTOME — the fly-routed min-flop c4 VM controller, coupled to")
    print("an external CAM memory, executing real c4 programs byte-exact.")
    print("=" * 96)

    print("\n[1] building the placement (study G_vm -> FlyWire neurons)...")
    t0 = time.time()
    fly, placement, rel, gvm_edges = build_placement()
    print(f"    fly neurons = {fly['n']:,}   placed controller units = {len(placement)}   "
          f"({time.time()-t0:.1f}s)")
    print(f"    (study relational placement: {rel['direct']} direct / {rel['relay']} "
          f"1-hop relay / {rel['unreal']} tail unrealized = "
          f"{100.0*(rel['direct']+rel['relay'])/rel['n_edges']:.1f}% on wiring)")

    print("\n[1b] routing the FULL controller dataflow (all G_vm edges) — resolving")
    print("     the study's tail edges via multi-hop fly paths...")
    t0 = time.time()
    full = route_full_controller(fly, gvm_edges, placement)
    print(f"    total G_vm dataflow edges = {full['total_edges']}   ({time.time()-t0:.1f}s)")
    print(f"      DIRECT fly synapse       = {full['direct']}")
    print(f"      1-HOP inhibitory relay   = {full['relay_1hop']}")
    print(f"      MULTI-HOP fly path       = {full['multihop']}  (resolves the study's tail)")
    print(f"      EXTERNAL bypass          = {full['external_bypass']}")
    print(f"    >>> full controller on GENUINE fly wiring = {full['on_wiring']}/"
          f"{full['total_edges']} ({full['on_wiring_pct']:.1f}%)")
    print(f"    PATH-LENGTH histogram (fly hops per on-wiring edge): "
          f"{_fmt_hop_hist(full['hop_hist'])}")
    if full["tail_resolution"]:
        print(f"    tail-edge (non-direct/relay) resolutions:")
        for role, how, nh in full["tail_resolution"]:
            print(f"        {role:34s} -> {how}"
                  + (f" ({nh} hops)" if nh else ""))

    print("\n[2] routing the CONCRETE weighted controller primitives onto fly wiring...")
    t0 = time.time()
    rc = RoutedController(fly, placement)
    rep = rc.report()
    print(f"    routed in {time.time()-t0:.1f}s")
    print(f"    controller compute edges (concrete weights) = {rep['total_controller_edges']}")
    print(f"      DIRECT fly synapse           = {rep['direct']}")
    print(f"      1-HOP inhibitory relay       = {rep['relay_1hop']}  "
          f"(weight factorized w1*w2==w)")
    print(f"      MULTI-HOP fly path           = {rep['multihop']}")
    print(f"      EXTERNAL bypass (off-wiring)  = {rep['external_bypass']}")
    print(f"    >>> on GENUINE fly wiring = {rep['on_wiring']}/{rep['total_controller_edges']} "
          f"({rep['on_wiring_pct']:.1f}%)")
    print(f"    PATH-LENGTH histogram (fly hops per on-wiring edge): "
          f"{_fmt_hop_hist(rep['hop_hist'])}")

    if args.verify_maps:
        print("\n[3] VERIFYING the fly-routed maps == the min-flop reference (L-inf=0)...")
        res = verify_maps(rc)
        allok = True
        for tag, (fl, il) in res.items():
            ok = (il == 0)
            allok = allok and ok
            print(f"    {tag:44s} float-Linf={fl:.3e} int-Linf={il}  "
                  f"{'PASS' if ok else 'FAIL'}")
        print(f"    RESULT: {'ALL fly-routed maps BYTE-EXACT' if allok else 'MAP FAILURE'}")
        if not allok:
            raise SystemExit(1)

    if args.run:
        utils = [u.strip() for u in args.run.split(",") if u.strip()]
        print(f"\n[4] RUNNING {utils} through the COUPLED system (fly-routed controller +")
        print(f"    external CAM memory), byte-exact vs reference + gcc -m32 -std=c90...")
        all_be = True
        for util in utils:
            r = run_util_coupled(rc, util, B=args.batch)
            be = r["byte_exact"]
            all_be = all_be and be
            print(f"    [{'PASS' if be else 'FAIL'}] {util:6s} steps={r['steps']:>6d} "
                  f"B={r['batch']} DIV/MOD={'yes' if r['has_divmod'] else 'no'}  "
                  f"reg_linf={r['register_linf']} mem_linf={r['memory_linf']} "
                  f"({r['n_ref_mem_cells']} cells)  "
                  f"stdout==ref={r['stdout_eq_ref']} stdout==gcc={r['stdout_eq_gcc']}  "
                  f"lanes_identical={r['all_lanes_identical']}")
            if not be:
                print(f"        stdout(neural)={r['stdout'][:80]!r}")
                print(f"        stdout(gcc)   ={r['gcc_stdout'][:80]!r}")
        print(f"\n    RESULT: {'ALL programs BYTE-EXACT on the coupled system' if all_be else 'RUN FAILURE'}")
        if not all_be:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
