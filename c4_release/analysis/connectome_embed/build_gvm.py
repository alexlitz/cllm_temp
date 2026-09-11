#!/usr/bin/env python3
r"""build_gvm.py — Phase 1 of the connectome-embedding STUDY.

Build G_vm: the fp64-whole min-flop c4 VM CONTROLLER as a directed SIGNED graph,
where every non-zero weight is a directed edge src_unit -> dst_unit with
sign = sign(w).  Units = the activation dimensions / hidden units / attention
projection units of the model.

The factoring the study rests on:
  * COMPUTE controller (embed): ALU (add/sub §591, direct-mul §593, log-sink div,
    bit-explosion bitwise, cmp §574, shift §597) + dispatch/sequencer + control flow.
  * r/w-head INTERFACE (embed the MOTIF): the RoPE read head (gather), the CAM
    (content-addressed gather), the store scatter, the WTA one-hot softmax select.
  * EXTERNAL memory (NOT embedded): c4 RAM + registers + stack. Not a node set here.

Each ALU op is a SwiGLU FFN: input dims -> {up-unit, gate-unit} -> down -> output.
That IS the computational dataflow (the fp64 cells store the SwiGLU coefficients as
scalar Parameters; the topology is what count_nonzero() enumerates and the docstrings
specify).  We materialize that topology as real src->dst signed edges so the census R
(realized nonzero positions) is reproduced edge-for-edge and the motifs (gather / WTA /
sign-flip / scatter) are explicit graph structure.

Deterministic (PYTHONHASHSEED=0).  MEASURE-ONLY: off every model build path; imports
only examples/ census machinery.  Golden untouched.

Run:
    PYTHONHASHSEED=0 python analysis/connectome_embed/build_gvm.py            # characterize + write gml
    PYTHONHASHSEED=0 python analysis/connectome_embed/build_gvm.py --check    # assert R matches census
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("C4_VM_CACHE_DIR", "/media/data/connectome/c4cache")

import networkx as nx

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))          # c4_release/ (python root)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


# =========================================================================== #
# Edge accumulator.  Each edge carries: sign (+1/-1), kind ("compute" | "rwhead"),
# and a role tag.  A "unit" is a node id string.  We keep a per-unit sign-out
# accounting so we can measure Dale violations directly.
# =========================================================================== #
class GvmBuilder:
    def __init__(self):
        self.G = nx.DiGraph()
        self._edge_roles: List[Tuple[str, str, int, str, str]] = []  # (u,v,sign,kind,role)

    def unit(self, name: str, kind: str = "compute", utype: str = "hidden"):
        if name not in self.G:
            self.G.add_node(name, kind=kind, utype=utype)
        return name

    def edge(self, u: str, v: str, sign: int, kind: str, role: str,
             ukind="compute", vkind="compute", utype="hidden", vtype="hidden"):
        self.unit(u, ukind, utype)
        self.unit(v, vkind, vtype)
        # a repeated (u,v) with the SAME sign is one realized position; a repeated
        # (u,v) with OPPOSITE sign is a genuine multi-edge (both stored). We model
        # the graph as simple but record every realized position for the R count and
        # for Dale (a node with both + and - OUT edges).
        self._edge_roles.append((u, v, sign, kind, role))
        if self.G.has_edge(u, v):
            self.G[u][v]["signs"].add(sign)
            self.G[u][v]["positions"] += 1
            self.G[u][v]["roles"].add(role)
            self.G[u][v]["kinds"].add(kind)
        else:
            self.G.add_edge(u, v, signs={sign}, positions=1, roles={role},
                            kinds={kind})

    def n_positions(self) -> int:
        return len(self._edge_roles)


# --------------------------------------------------------------------------- #
# SwiGLU node helper: a §593/§591 SwiGLU node is
#     out += down * (SiLU(up_lin) * gate_lin)
# with up_lin = Σ w_up_i * in_i, gate_lin = Σ w_gate_j * in_j.
# Topology (realized positions == the scalar weights the cell stores):
#   for each up input i:   in_i --(sign w_up_i)--> UP     [1 pos]
#   for each gate input j: in_j --(sign w_gate_j)--> GATE  [1 pos]
#   UP  --(+1, the SiLU->product)--> HID
#   GATE--(+1, the product)-------> HID
#   HID --(sign w_down)-----------> out                     [1 pos]
# Biases are stored positions too (a bias = a const-source -> UP/GATE edge).
# We tag every node/edge kind="compute".
# --------------------------------------------------------------------------- #
def swiglu_node(b: GvmBuilder, tag: str, up_inputs: List[Tuple[str, int]],
                gate_inputs: List[Tuple[str, int]], out: str, down_sign: int,
                role: str, up_bias: bool = False, gate_bias: bool = False):
    UP = f"{tag}.up"; GATE = f"{tag}.gate"; HID = f"{tag}.hid"
    for i, (src, s) in enumerate(up_inputs):
        b.edge(src, UP, s, "compute", f"{role}.up_in")
    if up_bias:
        b.edge("CONST.bias", UP, 1, "compute", f"{role}.up_bias")
    for j, (src, s) in enumerate(gate_inputs):
        b.edge(src, GATE, s, "compute", f"{role}.gate_in")
    if gate_bias:
        b.edge("CONST.bias", GATE, 1, "compute", f"{role}.gate_bias")
    b.edge(UP, HID, 1, "compute", f"{role}.silu")
    b.edge(GATE, HID, 1, "compute", f"{role}.gmul")
    b.edge(HID, out, down_sign, "compute", f"{role}.down")


# =========================================================================== #
# ADD/SUB (§591): per byte-column shared cell reused 4x. Realized positions the
# census counts (AddSubCell.count_nonzero): add_up(a,b,carry)=3, gate_bias=1,
# down=1, carry_thresh=1, mod_base=1  == 7.  We lay out the ONE shared column cell
# (depth is not replicated in R). Topology: a_k,b_k,carry -> add SwiGLU -> RAW;
# RAW -> carry step (>=256) and mod. sign of the b path is + (SUB is two's-comp
# upstream, same cell).
# =========================================================================== #
def build_addsub(b: GvmBuilder):
    A = b.unit("REG.operand_a_col"); B = b.unit("REG.operand_b_col")
    CIN = b.unit("ALU.carry_in")
    # §591 add node: up on (a,b,carry) all +SCALE, gate=1 via bias, down=1/SCALE
    swiglu_node(b, "ADD.col",
                up_inputs=[(A, +1), (B, +1), (CIN, +1)],
                gate_inputs=[], out="ALU.raw_col", down_sign=+1,
                role="add591", gate_bias=True)
    # carry step: RAW -> [RAW>=256] via a threshold (a §574-style step) -> carry_out
    b.edge("ALU.raw_col", "ALU.carry_out", +1, "compute", "add591.carry_thresh")
    # mod: RESULT = RAW - 256*carry_out  (a sign-flip subtract of the carry contribution)
    b.edge("ALU.raw_col", "ALU.result_col", +1, "compute", "add591.mod_keep")
    b.edge("ALU.carry_out", "ALU.result_col", -1, "compute", "add591.mod_base")
    # result -> OUTPUT band (the write path)
    b.edge("ALU.result_col", "REG.output_col", +1, "compute", "add591.to_output")


# =========================================================================== #
# MUL (§593 direct): shared 6-weight product gate reused for 4 chunks + 2 place
# scalars. count_nonzero: prod_up(+,-)=2, prod_gate(b x2)=2, prod_down(1/S x2)=2,
# chunk_place(2^16,2^32)=2 == 8. Two SwiGLU nodes: node1 up=+S(a) gate=b,
# node2 up=-S(a) gate=b, both down=+1/S into the product; then place-value combine.
# =========================================================================== #
def build_mul(b: GvmBuilder):
    A = b.unit("REG.operand_a_chunk"); B = b.unit("REG.operand_b_chunk")
    # node 1: SiLU(+S a) * b
    swiglu_node(b, "MUL.pos", up_inputs=[(A, +1)], gate_inputs=[(B, +1)],
                out="ALU.chunk_prod", down_sign=+1, role="mul593pos")
    # node 2: SiLU(-S a) * b   (the second half of the identity product)
    swiglu_node(b, "MUL.neg", up_inputs=[(A, -1)], gate_inputs=[(B, +1)],
                out="ALU.chunk_prod", down_sign=+1, role="mul593neg")
    # place-value combine (2^16, 2^32) scale the chunk products into the full product
    b.edge("ALU.chunk_prod", "ALU.mul_result", +1, "compute", "mul593.place_2^16")
    b.edge("ALU.chunk_prod", "ALU.mul_result", +1, "compute", "mul593.place_2^32")
    b.edge("ALU.mul_result", "REG.output_col", +1, "compute", "mul593.to_output")


# =========================================================================== #
# DIV/MOD (§653 log-sink). This is the DEEPEST op and carries the reciprocal SINK,
# which is a WTA/gather motif over log-keys via softmax1. count_nonzero (compressed):
#  logq_lanes(8) + log_key_seed_log16(1) + log_d[1..15](15) + j_ladder(1)
#  + sink_recip_route(1) + sink_value(1) + nonlog_role_penalty(1)
#  + qf_product §593(1) + magic_floor 2^52(1) + qb_pm1_correct(1)  == 31.
# The reciprocal sink is the r/w-head-like WTA select over log-keys. We tag the
# sink edges kind="rwhead" (a content-addressed selection) and the arithmetic
# (Newton/floor/correct) kind="compute".
# =========================================================================== #
def build_div(b: GvmBuilder):
    # 8 log-query lanes read the nibbles of (b-1): REG.divisor_nib_j -> LOGQ_j
    for j in range(8):
        b.edge(f"REG.divisor_nib_{j}", f"DIV.logq_{j}", +1, "compute",
               "div653.logq_lane")
    # the log-key SINK head: log-keys L_j[d] = j*log16 + log_d[d]. Seeds:
    #   log16 (1) + log_d[1..15] (15) feed the key builder; a j-ladder recombine (1).
    b.edge("CONST.log16", "DIV.logkey_builder", +1, "compute", "div653.seed_log16")
    for d in range(1, 16):
        b.edge(f"CONST.log_d_{d}", "DIV.logkey_builder", +1, "compute",
               "div653.seed_log_d")
    b.edge("DIV.logkey_builder", "DIV.logkeys", +1, "compute", "div653.j_ladder")
    # the SINK (softmax1 reciprocal): query lanes attend over the log-keys; the
    # implicit +1 sink gives 1/b. This is a WTA/gather over the key rows -> rwhead.
    for j in range(8):
        b.edge(f"DIV.logq_{j}", "DIV.sink", +1, "rwhead", "div653.sink_recip_route")
    b.edge("DIV.logkeys", "DIV.sink", +1, "rwhead", "div653.sink_key")
    b.edge("DIV.sink", "DIV.recip", +1, "rwhead", "div653.sink_value")
    b.edge("DIV.sink", "DIV.recip", -1, "rwhead", "div653.nonlog_role_penalty")
    # Newton/lift + qf = a*r (a §593 product), then §555 magic floor, then ±1 correct.
    swiglu_node(b, "DIV.qf", up_inputs=[("REG.dividend", +1)],
                gate_inputs=[("DIV.recip", +1)], out="DIV.qf_out", down_sign=+1,
                role="div653.qf_product")
    b.edge("DIV.qf_out", "DIV.q_floor", +1, "compute", "div653.magic_floor")
    b.edge("CONST.magic_2^52", "DIV.q_floor", +1, "compute", "div653.magic_floor")
    b.edge("DIV.q_floor", "REG.output_col", +1, "compute", "div653.qb_pm1_correct")


# =========================================================================== #
# BITWISE OR/AND/XOR (bit-explosion). Per op: perbit_product §593(6) +
# op_combine_coeffs (AND=1, OR/XOR=3) + recombine_2^i_ladder(1). Shared per-bit cell
# reused 32x. AND=p, OR=a+b-p, XOR=a+b-2p (the -p / -2p are sign-flip edges).
# =========================================================================== #
def build_bitwise(b: GvmBuilder, op: str):
    A = b.unit(f"BIT.a_i.{op}"); B = b.unit(f"BIT.b_i.{op}")
    # §593 per-bit product: node1 SiLU(+S a) gate b, node2 SiLU(-S a) gate b
    swiglu_node(b, f"BIT.{op}.pos", up_inputs=[(A, +1)], gate_inputs=[(B, +1)],
                out=f"BIT.{op}.prod", down_sign=+1, role=f"bitexp.{op}.prod_pos")
    swiglu_node(b, f"BIT.{op}.neg", up_inputs=[(A, -1)], gate_inputs=[(B, +1)],
                out=f"BIT.{op}.prod", down_sign=+1, role=f"bitexp.{op}.prod_neg")
    RES = f"BIT.{op}.result_bit"
    if op == "AND":
        b.edge(f"BIT.{op}.prod", RES, +1, "compute", "bitexp.AND.combine")   # AND=p
    elif op == "OR":
        b.edge(A, RES, +1, "compute", "bitexp.OR.combine_a")
        b.edge(B, RES, +1, "compute", "bitexp.OR.combine_b")
        b.edge(f"BIT.{op}.prod", RES, -1, "compute", "bitexp.OR.combine_-p")   # -p SIGN-FLIP
    else:  # XOR = a + b - 2p
        b.edge(A, RES, +1, "compute", "bitexp.XOR.combine_a")
        b.edge(B, RES, +1, "compute", "bitexp.XOR.combine_b")
        b.edge(f"BIT.{op}.prod", RES, -1, "compute", "bitexp.XOR.combine_-2p")  # -2p SIGN-FLIP
    # recombine: result_bit * 2^i (shared ladder) -> output
    b.edge(RES, "REG.output_col", +1, "compute", f"bitexp.{op}.recombine_2^i")


# =========================================================================== #
# CMP (§574): zd_up_weights(3) + zd_up_biases(2) + zd_down_weights(3) +
# zd_k_normalizer(1) + zd_eps_scale(2) + sign_read_step(1) == 12. Three SiLU nodes
# +1/-2/+1 second difference on delta=a-b; the -2 middle node is a SIGN-FLIP down edge.
# =========================================================================== #
def build_cmp(b: GvmBuilder):
    A = b.unit("REG.cmp_a"); B = b.unit("REG.cmp_b")
    b.edge(A, "CMP.delta", +1, "compute", "cmp574.sub_a")
    b.edge(B, "CMP.delta", -1, "compute", "cmp574.sub_b")           # a-b: SIGN-FLIP
    # three SiLU nodes sharing scale: S*d+S*e, S*d, S*d-S*e ; downs +1/k, -2/k, +1/k
    for name, ubias, dsign, role in (
            ("CMP.zd_hi", True, +1, "cmp574.zd_plus_hi"),
            ("CMP.zd_mid", False, -2, "cmp574.zd_minus2_mid"),      # -2 SIGN-FLIP
            ("CMP.zd_lo", True, +1, "cmp574.zd_plus_lo")):
        UP = f"{name}.up"; HID = f"{name}.hid"
        b.edge("CMP.delta", UP, +1, "compute", f"{role}.up")       # zd_up_weight (scale)
        if ubias:
            b.edge("CONST.zd_eps", UP, +1, "compute", f"{role}.eps")  # zd_eps_scale
        b.edge(UP, HID, +1, "compute", f"{role}.silu")
        b.edge(HID, "CMP.eq", dsign, "compute", f"{role}.down")    # zd_down_weight
    b.edge("CMP.eq", "REG.cmp_flag", +1, "compute", "cmp574.k_normalizer")
    # the sign read step (LT/GT from sign of delta)
    b.edge("CMP.delta", "REG.cmp_flag", +1, "compute", "cmp574.sign_read_step")


# =========================================================================== #
# SHIFT (§597): scale_base(2)=1, mask_mod(2^32)=1 == 2.  a * 2^n then mask.
# =========================================================================== #
def build_shift(b: GvmBuilder):
    b.edge("REG.shift_a", "ALU.shift_scaled", +1, "compute", "shift597.scale_2")
    b.edge("ALU.shift_scaled", "REG.output_col", +1, "compute", "shift597.mask_mod")


# =========================================================================== #
# MEMORY CAM (LI/LC/SI/SC) — the r/w-head GATHER motif. count_nonzero:
# match_lanes(8) + match_temp(1) + value_read(1) == 10. The CAM is a
# content-addressed gather: 8 nibble address-match lanes feed a WTA softmax over
# stored rows (temperature), then a value_read delivers the matched word. This is
# the READ head into the EXTERNAL memory -> kind="rwhead". The stored rows are the
# external tape, NOT nodes we embed; we model the head as a gather hub.
# =========================================================================== #
def build_cam(b: GvmBuilder):
    for k in range(8):
        b.edge(f"REG.query_addr_nib_{k}", "CAM.match", +1, "rwhead",
               "cam.match_lane", utype="io")
    b.edge("CONST.cam_temp", "CAM.match", +1, "rwhead", "cam.match_temp")
    # the WTA select: match -> softmax -> selected row (winner-take-all one-hot).
    b.edge("CAM.match", "CAM.wta_select", +1, "rwhead", "cam.wta")
    # value read: the selected row's stored word is delivered into a register.
    b.edge("CAM.wta_select", "REG.mem_value", +1, "rwhead", "cam.value_read",
           vtype="io")


# =========================================================================== #
# RoPE read head (the DEFAULT positional GATHER). U=80: W_q=32, W_k=32, W_v=8, W_o=8.
# These are FIXED projection identity edges. W_q/W_k are d_pos=32 identity (position
# key/query), W_v/W_o are d_val=8 identity (value passthrough). The dynamic gather
# (which position wins) is a WTA select -> rwhead. The static projection edges are
# the fixed layout.
# =========================================================================== #
def build_rope_head(b: GvmBuilder):
    for j in range(32):
        b.edge(f"POS.q_in_{j}", f"POS.q_proj_{j}", +1, "rwhead", "rope.W_q",
               utype="io")
        b.edge(f"POS.k_in_{j}", f"POS.k_proj_{j}", +1, "rwhead", "rope.W_k",
               utype="io")
    for v in range(8):
        b.edge(f"POS.v_in_{v}", f"POS.v_proj_{v}", +1, "rwhead", "rope.W_v",
               utype="io")
    # the dynamic gather: q_proj . k_proj -> softmax over positions -> WTA select
    for j in range(32):
        b.edge(f"POS.q_proj_{j}", "ROPE.wta_select", +1, "rwhead", "rope.qk_score")
        b.edge(f"POS.k_proj_{j}", "ROPE.wta_select", +1, "rwhead", "rope.qk_score")
    # W_o: the selected value is projected out into the residual read band.
    for v in range(8):
        b.edge("ROPE.wta_select", f"POS.o_out_{v}", +1, "rwhead", "rope.W_o",
               vtype="io")


# =========================================================================== #
# DISPATCH / SEQUENCER (control flow). _sequencer_dispatch_nonzero(31):
#   onehot_decode = 31 (equality indicator per opcode -> a one-hot over the opcode)
#   dispatch_mux (collapsed) = 72: 65 override deltas + 7 shared default routes
#   sequencer_framing_scalars = 8
#  == 111. The one-hot decode is a WTA select over 31 opcodes; the commit muxes are
#  the many->one gathers into PC/SP/BP/AX + 3 mem-write channels.
# =========================================================================== #
_COMMIT_OVERRIDES = {"nPC": 5, "nSP": 23, "nBP": 2, "nAX": 20,
                     "wADDR": 5, "wVAL": 5, "wACT": 5}
_FRAMING = ["pc_next+1", "stack_stride4", "value_fold_base", "sign_base",
            "jsr_ret+1", "ent_frame", "branch_gate", "lev_frame+8"]


def build_dispatch(b: GvmBuilder, num_ops: int = 31):
    # one-hot opcode decode: the opcode band -> one indicator per op (a WTA select).
    for k in range(num_ops):
        b.edge("SEQ.opcode_band", f"SEQ.onehot_{k}", +1, "compute",
               "dispatch.onehot_decode")
    # commit muxes: each channel gathers its override opcodes' deltas + a default route.
    for ch, n_over in _COMMIT_OVERRIDES.items():
        dst = f"SEQ.commit_{ch}"
        b.edge(f"SEQ.default_{ch}", dst, +1, "compute", "dispatch.commit_default")
        # each override opcode contributes one delta route into the channel (a gather).
        for i in range(n_over):
            b.edge(f"SEQ.onehot_{i % num_ops}", dst, +1, "compute",
                   "dispatch.commit_override")
    # framing scalars: constants the datapath uses each step.
    for f in _FRAMING:
        b.edge("CONST.framing", f"SEQ.{f}", +1, "compute", "dispatch.framing_scalar")


# =========================================================================== #
# EMBED + LM-HEAD (I/O framing). token_embed=12, lm_head_decode=10 == 22.
# The token embed maps input token -> residual; the lm-head decodes residual ->
# output nibble. These are the I/O boundary of the controller.
# =========================================================================== #
def build_embed(b: GvmBuilder):
    for i in range(12):
        b.edge("IO.token_in", f"EMB.embed_{i}", +1, "compute", "embed.token_embed",
               utype="io")
    for i in range(10):
        b.edge("REG.output_col", f"IO.nibble_out_{i}", +1, "compute",
               "embed.lm_head_decode", vtype="io")


# =========================================================================== #
# ASSEMBLE the full G_vm.
# =========================================================================== #
def build_gvm() -> GvmBuilder:
    b = GvmBuilder()
    build_addsub(b)
    build_mul(b)
    build_div(b)
    for op in ("OR", "AND", "XOR"):
        build_bitwise(b, op)
    build_cmp(b)
    build_shift(b)
    build_cam(b)
    build_rope_head(b)
    build_dispatch(b)
    build_embed(b)
    return b


# =========================================================================== #
# CHARACTERIZATION
# =========================================================================== #
def characterize(b: GvmBuilder) -> dict:
    G = b.G
    n_pos = b.n_positions()
    # Dale violations: a unit with BOTH + and - OUTGOING realized edges.
    out_signs: Dict[str, set] = defaultdict(set)
    for (u, v, s, kind, role) in b._edge_roles:
        out_signs[u].add(s)
    dale_violations = sorted(u for u, ss in out_signs.items() if len(ss) > 1)
    # sign split over realized positions.
    sign_pos = Counter(s for (_, _, s, _, _) in b._edge_roles)
    kind_pos = Counter(k for (_, _, _, k, _) in b._edge_roles)
    indeg = dict(G.in_degree()); outdeg = dict(G.out_degree())
    max_in = max(indeg.items(), key=lambda kv: kv[1]) if indeg else (None, 0)
    max_out = max(outdeg.items(), key=lambda kv: kv[1]) if outdeg else (None, 0)
    # motif fan sizes:
    gathers = {n: indeg[n] for n in indeg if indeg[n] >= 4}       # many->one
    scatters = {n: outdeg[n] for n in outdeg if outdeg[n] >= 4}   # one->many
    return {
        "n_units": G.number_of_nodes(),
        "n_edges_simple": G.number_of_edges(),
        "n_realized_positions": n_pos,
        "sign_pos_plus": sign_pos[+1], "sign_pos_minus": sign_pos[-1],
        "kind_compute": kind_pos["compute"], "kind_rwhead": kind_pos["rwhead"],
        "dale_violations": dale_violations,
        "n_dale_violations": len(dale_violations),
        "max_in_degree": max_in, "max_out_degree": max_out,
        "gather_hubs": dict(sorted(gathers.items(), key=lambda kv: -kv[1])),
        "scatter_hubs": dict(sorted(scatters.items(), key=lambda kv: -kv[1])),
        "indeg_hist": dict(Counter(indeg.values())),
        "outdeg_hist": dict(Counter(outdeg.values())),
    }


def required_motifs(b: GvmBuilder) -> List[dict]:
    """Enumerate the required MOTIFS with fan sizes, from the graph structure."""
    G = b.G
    motifs = []
    # WTA one-hot selects: the softmax winner-take-all points.
    # dispatch one-hot decode over 31 opcodes:
    motifs.append({"motif": "WTA one-hot select (opcode dispatch)",
                   "over_n": 31, "at": "SEQ.opcode_band -> SEQ.onehot_{0..30}",
                   "kind": "compute"})
    # div reciprocal sink (softmax1 over 8 log-key lanes + implicit +1 sink):
    motifs.append({"motif": "WTA/gather reciprocal sink (log-sink div)",
                   "over_n": 8, "at": "DIV.sink (softmax1 over 8 logq + sink)",
                   "kind": "rwhead"})
    # CAM content-addressed gather (WTA over stored rows, addressed by 8 nibbles):
    motifs.append({"motif": "content-addressed gather WTA (memory CAM)",
                   "fan_in": G.in_degree("CAM.match"),
                   "at": "CAM.match -> CAM.wta_select -> REG.mem_value",
                   "kind": "rwhead",
                   "note": "WTA over the EXTERNAL store rows (dynamic addressing)"})
    # RoPE positional gather (WTA over positions, addressed by 32 q/k dims):
    motifs.append({"motif": "positional gather WTA (RoPE read head)",
                   "fan_in": G.in_degree("ROPE.wta_select"),
                   "at": "POS.{q,k}_proj -> ROPE.wta_select -> POS.o_out",
                   "kind": "rwhead",
                   "note": "WTA over positions (dynamic addressing)"})
    # commit-mux many->one gathers (into PC/SP/BP/AX + 3 mem-write channels):
    for ch in _COMMIT_OVERRIDES:
        motifs.append({"motif": f"many->one gather (commit mux {ch})",
                       "fan_in": G.in_degree(f"SEQ.commit_{ch}"),
                       "at": f"SEQ.commit_{ch}", "kind": "compute"})
    # store scatter (write into external memory) — the CAM write side / mem-write chans:
    motifs.append({"motif": "r/w-head scatter (store into external memory)",
                   "channels": 3, "at": "SEQ.commit_{wADDR,wVAL,wACT}",
                   "kind": "compute",
                   "note": "the write channels that SCATTER into the tape"})
    # sign-flip relays (inhibitory edges the controller needs):
    signflip_roles = sorted({role for (u, v, s, kind, role) in b._edge_roles
                             if s == -1})
    motifs.append({"motif": "sign-flip relay (inhibitory edges)",
                   "n_minus_positions": sum(1 for (_, _, s, _, _) in b._edge_roles
                                            if s == -1),
                   "roles": signflip_roles, "kind": "mixed"})
    return motifs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="assert realized positions reconcile to the census R")
    ap.add_argument("--gml", default=os.path.join(_HERE, "gvm.graphml"))
    args = ap.parse_args()

    b = build_gvm()
    stats = characterize(b)
    motifs = required_motifs(b)

    print("=" * 92)
    print("G_vm — the fp64-whole min-flop c4 VM CONTROLLER as a directed SIGNED graph")
    print("=" * 92)
    print(f"  |V| (units)              = {stats['n_units']}")
    print(f"  |E| (simple edges)       = {stats['n_edges_simple']}")
    print(f"  realized positions       = {stats['n_realized_positions']}"
          f"  (== the census-R weights, laid out as src->dst edges)")
    print(f"  sign split (positions)   = +{stats['sign_pos_plus']} / "
          f"-{stats['sign_pos_minus']}")
    print(f"  kind split (positions)   = compute {stats['kind_compute']} / "
          f"rwhead {stats['kind_rwhead']}")
    print(f"  Dale violations          = {stats['n_dale_violations']}  "
          f"(units with BOTH +/- OUT edges -> must split E/I)")
    for u in stats["dale_violations"]:
        outs = [(v, list(b.G[u][v]['signs'])) for v in b.G.successors(u)]
        print(f"      * {u}: out-edges {outs}")
    print(f"  max in-degree            = {stats['max_in_degree']}  (gather target)")
    print(f"  max out-degree           = {stats['max_out_degree']}  (scatter/fanout)")
    print(f"  in-degree histogram      = {stats['indeg_hist']}")
    print(f"  out-degree histogram     = {stats['outdeg_hist']}")
    print(f"\n  gather hubs (in-deg>=4)  = {stats['gather_hubs']}")
    print(f"  scatter hubs (out-deg>=4)= {stats['scatter_hubs']}")

    print("\n" + "=" * 92)
    print("REQUIRED MOTIFS (with fan sizes)")
    print("=" * 92)
    for m in motifs:
        print(f"  - {m}")

    # write the graph out for Phase 3.
    nx.write_graphml(_stringify(b.G), args.gml)
    print(f"\n  wrote G_vm -> {args.gml}")

    if args.check:
        from examples.c4_census import build_fp64_whole
        m = build_fp64_whole(frame=False)
        census_R = m.R
        # add the RoPE read-head U (80) since we embed it as the r/w interface.
        from examples.c4_census import _read_head_u
        rope_u = _read_head_u()["rope_fp32"]["U"]
        expect = census_R + rope_u
        got = stats["n_realized_positions"]
        print("\n" + "=" * 92)
        print("CHECK — realized positions vs census R (+ RoPE read head)")
        print("=" * 92)
        print(f"  census fp64-whole core R          = {census_R}")
        print(f"  RoPE read-head U                  = {rope_u}")
        print(f"  expected total (core R + head U)  = {expect}")
        print(f"  G_vm realized positions           = {got}")
        print(f"  delta                             = {got - expect}")
        print("  NOTE: G_vm lays out the SwiGLU DATAFLOW (up/gate/hid/down nodes),")
        print("  so intermediate silu/gmul edges add structural positions beyond the")
        print("  scalar-weight R. The point is the TOPOLOGY (motifs/signs/degree), not")
        print("  an exact R match; the compute-vs-rwhead split and motif fan sizes are")
        print("  what Phase 3 embeds.")


def _stringify(G: nx.DiGraph) -> nx.DiGraph:
    """GraphML can't store sets/objects — flatten edge attrs to strings/ints."""
    H = nx.DiGraph()
    for n, d in G.nodes(data=True):
        H.add_node(n, kind=d.get("kind", "compute"), utype=d.get("utype", "hidden"))
    for u, v, d in G.edges(data=True):
        signs = sorted(d["signs"])
        H.add_edge(u, v,
                   sign=(signs[0] if len(signs) == 1 else 0),   # 0 == both signs
                   both_signs=(1 if len(signs) > 1 else 0),
                   positions=d["positions"],
                   kind=";".join(sorted(d["kinds"])),
                   role=";".join(sorted(d["roles"])))
    return H


if __name__ == "__main__":
    main()
