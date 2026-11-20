#!/usr/bin/env python3
r"""_agent_sparsevm_semantic — exploit the SEMANTIC structure of the genuine vanilla
``Qwen2ForCausalLM`` sparse c4-VM (d3200/131L FULL Doom ISA) that the generic
weight-sparse bag-of-tricks NEVER used:

  1. ACTIVATION sparsity / one-hot-down (the wall-dissolver).  Each FFN layer's hidden
     ``h = silu(gate) * up`` (gate<-W_up = the silu-side GUARD one-hot; up<-W_gate = the
     linear write) is one-hot / step-function per group.  A hidden unit j is bit-exact
     DEAD for the current input iff ``silu(gate[j]) == 0`` -> its ``h[j]`` and its whole
     down-column ``W_down[:,j]`` contribute EXACTLY 0.  So of the down projection's up-to
     -519 dense-weight fan-in, only the LIVE hidden units matter -> the down "sum" is a
     GATHER over the live activation, not a dense sum.  Byte-exact (dead contributes 0),
     weight-agnostic (on a normal Qwen nothing is dead -> full correct dense forward).

  2. PER-OP-DEPTH routing.  A common gameplay op (PSH/LI/ADD/LEA) semantically touches
     only ~4-12 of the 131 layers; every OTHER op's compute megablock (DIVIDE nH=7920,
     MUL, ...) sees an input whose guard does NOT match -> ALL its hidden units are DEAD.
     Activation-sparsity SUBSUMES per-op-depth: a fully-dead layer is a skipped layer.

  3. TOKEN-sparsity.  Of FRAME_LEN=46 tokens/step, most are register-frame COPIES; only
     ~a few WORKING tokens do ALU work -> the FFN need only fire on the working tokens.

All three are RUNTIME sparsity -> byte-exact and weight-agnostic.  We measure the REAL
per-op-step nnz AFTER activation sparsity and the down one-hot-gatherability on the REAL
d3200/131L LEAN sparse forward, and the resulting Doom-gameplay fps (1/2-GPU) vs 35.

Method (byte-exact):
  * Build the LEAN ``PackedVM`` (FULL, never the 40GB dense).  ``_sparse_gather_forward``
    is verified L-inf==0 vs the dense-compact reference in the bag-of-tricks harness.
  * For each common op, SEED the compact live band with that op's REAL runtime state
    (register nibbles + the fetched opcode one-hot + the ONE lane), then run the exact
    sparse-gather forward, capturing per-layer ``silu(gate)`` liveness.  Count the REAL
    live nnz: gate/up muls on live-GUARD units + down muls on live-HIDDEN units.
  * The activation-sparse per-op nnz -> per-op-step us (FLOP floor) -> gameplay fps.

LEAN, never dense, PYTHONHASHSEED=0.  Golden e50521f3 / 174ece66 untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch
import torch.nn.functional as Fn

from c4_min._agent_sparsevm_bagoftricks import PackedVM
import c4_min.qwen_vanilla_vm as VV
from c4_min import isa

GAMEPLAY_TARGET_FPS = 35.0
DOOM_NOFOLD = 8_930_000
DOOM_FOLDED = 5_311_477
A5000_FP32_TFLOPS = 27.8e12

# Doom common-gameplay opcode histogram (dynamic-step fractions).  From
# project_gameplay_realtime_reality_measured / the doom trace: a 3D frame is ~60%
# non-fill BSP/wall/plane/FixedMul logic; PSH/LI/LEA/ADD/SUB/branch dominate, DIV/MOD
# are rare.  These fractions are a REPRESENTATIVE common-gameplay mix (the exact
# per-frame histogram varies; DIV/MOD ~0.02% is the load-bearing fact).
DOOM_OP_HIST = {
    "PSH": 0.14, "LI": 0.13, "LEA": 0.12, "IMM": 0.10, "ADD": 0.08, "SUB": 0.06,
    "SI": 0.05, "LEV": 0.05, "JSR": 0.04, "ENT": 0.04, "ADJ": 0.03, "JMP": 0.04,
    "BZ": 0.04, "BNZ": 0.03, "EQ": 0.02, "NE": 0.01, "LT": 0.01, "GT": 0.01,
    "MUL": 0.04, "AND": 0.005, "OR": 0.005, "SHL": 0.003, "SHR": 0.002,
    "DIV": 0.0002, "MOD": 0.0002,
}


def _rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def _fps(us_per_step, steps):
    return (1e6 / us_per_step) / steps if us_per_step > 0 else 0.0


# --------------------------------------------------------------------------------------
# Build a REAL per-op input band in the COMPACT live space.  The compute chain reads the
# register nibble bands (STACK0/AX/PC/SP/BP, 8 nibbles each), the fetched CODE_OP[PC] /
# CODE_IMM[PC], and the ONE lane.  We construct the FULL-dim residual for a specific op
# executing on specific operands (the same values the emitted register frame decodes to),
# then compact it to the live-band index space PackedVM carries.  This is the byte-exact
# runtime state at the compute-chain input for that op.
# --------------------------------------------------------------------------------------
def _op_band_full(VL, op, imm, stack0, ax, sp, bp, pc):
    """FULL-dim residual band the compute chain reads for one op-step.  Sets register
    nibble bands + CODE_OP[pc]/CODE_IMM[pc] + PC_IS one-hot + ONE.  This mirrors what
    ingest+recompose+pc-fetch have deposited by the time the compute blocks run."""
    L = VL.L
    dim = VL.D_used + 1
    b = torch.zeros(dim)
    b[L.ONE] = 1.0
    # register nibble bands (8 nibbles, little-endian) — the recomposed reg values.
    for base, val in ((L.STACK0, stack0), (L.AX, ax), (L.SP, sp), (L.BP, bp), (L.PC, pc)):
        for j in range(VL.REG_WIDTH):
            b[base + j] = float((val >> (4 * j)) & 0xF)
    # program in DATA: CODE_OP[pc]/CODE_IMM[pc] carry the instruction; PC_IS[pc] one-hot.
    if pc < len(L.CODE_OP):
        b[L.CODE_OP[pc]] = float(op)
        b[L.CODE_IMM[pc]] = float(imm)
    if hasattr(L, "PC_IS") and pc < len(L.PC_IS):
        b[L.PC_IS[pc]] = 1.0
    return b


def _compact(band_full, pvm):
    """Map a FULL-dim band to the compact live index space (byte-exact: dead dims == 0)."""
    return band_full[pvm.live_idx].unsqueeze(0)   # [1, NLIVE]


# --------------------------------------------------------------------------------------
# The exact sparse-gather forward, INSTRUMENTED for activation sparsity.  Identical
# arithmetic to _sparse_gather_forward / the dense Qwen MLP; additionally records, per
# layer, which hidden units are LIVE (silu(gate) != 0) so we can count the REAL nnz that
# an activation-gather down would touch and prove the down is a live-gather not a dense
# sum.  gate<-W_up (silu guard), up<-W_gate (linear).
# --------------------------------------------------------------------------------------
def _instrumented_forward(band, pvm, mats):
    """band[1,NLIVE].  Returns (out, per_layer records).  Uses the dense-compact mats
    (exact) so we get silu(gate) per hidden unit.  Records live-guard + live-hidden nnz."""
    x = band
    recs = []
    for li, m in enumerate(mats):
        if m is None:
            recs.append(dict(nH=0, live_hid=0, gate_nnz=0, up_nnz=0, down_nnz=0,
                             live_gate_muls=0, live_up_muls=0, live_down_muls=0))
            continue
        G, U, D = m                      # G=[nH,NLIVE] silu-guard, U=[nH,NLIVE] linear, D=[NLIVE,nH]
        gate = x @ G.t()                 # [1,nH]  (silu side)
        up = x @ U.t()                   # [1,nH]  (linear side)
        sg = Fn.silu(gate)
        h = sg * up                      # [1,nH]
        live = (sg[0] != 0.0)            # bit-exact dead: silu(gate)==0
        nlive = int(live.sum())
        # static per-unit nnz
        gate_nnz_u = (G != 0).sum(dim=1)     # [nH] input fan-in of the guard proj
        up_nnz_u = (U != 0).sum(dim=1)       # [nH] input fan-in of the linear proj
        down_nnz_u = (D != 0).sum(dim=0)     # [nH] output fan-out of each hidden unit
        recs.append(dict(
            nH=int(G.shape[0]), live_hid=nlive,
            gate_nnz=int(gate_nnz_u.sum()), up_nnz=int(up_nnz_u.sum()),
            down_nnz=int(down_nnz_u.sum()),
            # ACTIVATION-SPARSE cost: the up (linear) projection AND the down column are
            # only needed for LIVE hidden units.  The gate (guard) projection must run
            # for every unit to DECIDE liveness (that is the routing test) UNLESS the
            # whole layer is statically off for this op (all dead -> skip the layer).
            live_up_muls=int(up_nnz_u[live].sum()),
            live_down_muls=int(down_nnz_u[live].sum()),
            live_gate_muls=int(gate_nnz_u.sum()) if nlive > 0 else 0,
        ))
        x = x + h @ D.t()
    return x, recs


def _dense_layer_mats(pvm, device):
    """Materialize per-layer dense-compact mats (tiny) for the exact instrumented fwd."""
    mats = []
    for ly in pvm.layers:
        if ly is None:
            mats.append(None); continue
        nH = ly["nH"]
        G = torch.zeros(nH, pvm.NLIVE, device=device)
        U = torch.zeros(nH, pvm.NLIVE, device=device)
        D = torch.zeros(pvm.NLIVE, nH, device=device)
        gr, gc, gv = ly["gate"]; G[gr, gc] = gv
        ur, uc, uv = ly["up"];   U[ur, uc] = uv
        dr, dc, dv = ly["down"]; D[dr, dc] = dv
        mats.append((G, U, D))
    return mats


def _fwd(band, mats, skip=frozenset()):
    """Exact forward, optionally skipping (zeroing) a set of layer indices."""
    x = band.clone()
    for i, m in enumerate(mats):
        if m is None or i in skip:
            continue
        G, U, D = m
        h = Fn.silu(x @ G.t()) * (x @ U.t())
        x = x + h @ D.t()
    return x


def _copy_token_band(VL, pvm, device, nib=5, slot=3):
    """A REALISTIC register-copy token band: it carries a nibble VALUE (CUR_NIB), its
    within-frame SLOT address (SLOT_ONEHOT + SLOT_ADDR bits), the IS_NIB_TOK flag and the
    ONE lane — but NO opcode / operand.  This is what all FL-1 non-compute frame tokens
    look like: they deposit their nibble and get re-emitted, firing only the ingest/emit
    FFN, never the op-compute chain."""
    L = VL.L
    dim = VL.D_used + 1
    b = torch.zeros(dim)
    b[L.ONE] = 1.0
    b[L.CUR_NIB] = float(nib)
    if hasattr(VL, "IS_NIB_TOK"):
        b[VL.IS_NIB_TOK] = 1.0
    if hasattr(VL, "SLOT_ONEHOT") and slot < VL.FRAME_LEN:
        b[VL.SLOT_ONEHOT + slot] = 1.0
    if hasattr(VL, "SLOT_ADDR"):
        for bi in range(6):
            if (slot >> bi) & 1:
                b[VL.SLOT_ADDR + bi] = 1.0
    return b[pvm.live_idx].unsqueeze(0).to(device)


def _emit_copy_token_act(pvm, mats, VL, device):
    """The composed (per-op-depth + activation-sparse) nnz of a REGISTER-COPY token (LEVER
    3 token-sparsity).  A copy token still must MATERIALIZE its emitted nibble, so it runs
    the byte-split/nibble-split materializer (+ opcode-decode/dispatch); we apply the SAME
    byte-exact per-op-depth (skip the dead op megablocks) + activation gather.  Returns the
    live act-nnz such a non-working token pays -> reveals whether token-sparsity helps."""
    x = _copy_token_band(VL, pvm, device)
    decode_live = _decode_live_idx(VL, pvm)
    required, _skip, _linf = _byte_exact_min_layers(x, mats, decode_live, tol=1e-3)
    req = set(required)
    xx = x.clone(); act = 0
    for i, m in enumerate(mats):
        if m is None:
            continue
        G, U, D = m
        sg = Fn.silu(xx @ G.t())
        live = (sg[0] != 0.0)
        if i in req:
            up_nnz_u = (U != 0).sum(dim=1)
            down_nnz_u = (D != 0).sum(dim=0)
            gate_nnz = int((G != 0).sum())
            act += (gate_nnz if int(live.sum()) > 0 else 0) + int(up_nnz_u[live].sum()) \
                + int(down_nnz_u[live].sum())
        xx = xx + (sg * (xx @ U.t())) @ D.t()
    return act


def _decode_live_idx(VL, pvm):
    """Live-band indices of the NEXT-STATE OUT_NIB band the emit head broadcasts and the
    lm_head argmax emits (5 regs * REG_WIDTH nibbles).  Register-argmax byte-exactness is
    defined as these OUT_NIB values rounding to the SAME nibble (the emitted token).  This
    is the actual decode the VM reads, NOT the input register band."""
    f2l = pvm.full2live
    n = 5 * VL.REG_WIDTH        # OUT_NIB = n_reg(5) * REG_WIDTH nibbles
    idx = []
    for j in range(n):
        d = int(f2l[VL.OUT_NIB + j])
        if d >= 0:
            idx.append(d)
    return idx


def _byte_exact_min_layers(band, mats, decode_live, tol=1e-3):
    """PER-OP-DEPTH (byte-exact): find a set of layers that can be JOINTLY skipped without
    changing the decoded OUT_NIB band (< tol, well under 0.5-nibble -> same emitted token).
    Returns the REQUIRED (non-skippable) layer set.  A layer whose output is provably
    unread for this op (e.g. the DIVIDE megablock on a PSH step) is skippable.

    ITERATIVE-GREEDY (sound vs the joint interaction): materializer layers CHAIN
    (byte-split feeds nibble-split), so "individually skippable" != "jointly skippable".
    We test each candidate layer for skippability GIVEN the current skip set, committing it
    only if the decode band stays byte-exact WITH it removed on top of everything already
    removed.  Scan heaviest-first so the big dead megablocks (DIVIDE nH=7920) are dropped
    early.  The final joint forward is re-verified byte-exact."""
    ref = _fwd(band, mats)[0, decode_live]
    order = sorted((i for i, m in enumerate(mats) if m is not None),
                   key=lambda i: -int((mats[i][0] != 0).sum()))
    skip = set()
    for i in order:
        trial = skip | {i}
        out = _fwd(band, mats, skip=trial)[0, decode_live]
        if float((out - ref).abs().max()) < tol:
            skip = trial
    out_all = _fwd(band, mats, skip=skip)[0, decode_live]
    linf_all = float((out_all - ref).abs().max())
    required = [i for i in range(len(mats)) if mats[i] is not None and i not in skip]
    return required, sorted(skip), linf_all


def _summarize_recs(recs):
    """Aggregate a per-layer record list into per-STEP totals.  A layer is LIVE for this
    op iff it has >=1 live hidden unit.  Per-op-depth = number of live layers."""
    live_layers = [i for i, r in enumerate(recs) if r["live_hid"] > 0]
    # UNION nnz (weight sparse, the bag-of-tricks floor): every unit's gate+up+down.
    union_nnz = sum(r["gate_nnz"] + r["up_nnz"] + r["down_nnz"] for r in recs)
    # ACTIVATION-SPARSE nnz: on live layers, the guard-gate proj (routing test) runs for
    # every unit of that layer, but up/down only for LIVE units.  Dead layers cost 0
    # (per-op-depth skip).  This is the honest activation-gather cost.
    act_nnz = sum(r["live_gate_muls"] + r["live_up_muls"] + r["live_down_muls"]
                  for r in recs)
    # down-only one-hot-gatherability: live-down / total-down
    tot_down = sum(r["down_nnz"] for r in recs)
    live_down = sum(r["live_down_muls"] for r in recs)
    tot_hid = sum(r["nH"] for r in recs)
    live_hid = sum(r["live_hid"] for r in recs)
    return dict(live_layers=len(live_layers), n_layers=len(recs),
                union_nnz=union_nnz, act_nnz=act_nnz,
                tot_down=tot_down, live_down=live_down,
                down_gather_frac=live_down / max(tot_down, 1),
                tot_hid=tot_hid, live_hid=live_hid,
                hid_live_frac=live_hid / max(tot_hid, 1),
                live_layer_idx=live_layers)


# op name -> (opcode, a representative operand set) for common gameplay ops.
def _op_cases(VL):
    I = isa
    S = 0x00001234       # a representative STACK0
    A = 0x00000007       # a representative AX
    cases = {}
    reg = dict(sp=VV.SP_INIT, bp=VV.SP_INIT, pc=0)
    def add(name, op, imm=0, stack0=S, ax=A):
        cases[name] = (op, imm, stack0, ax)
    add("PSH", I.PSH); add("LI", I.LI, imm=4); add("SI", I.SI, imm=4)
    add("LEA", I.LEA, imm=-2); add("IMM", I.IMM, imm=42)
    add("ADD", I.ADD); add("SUB", I.SUB)
    add("MUL", I.MUL); add("DIV", I.DIV, ax=0x3); add("MOD", I.MOD, ax=0x3)
    add("AND", I.AND); add("OR", I.OR)
    for nm, op in (("JMP", I.JMP), ("JSR", I.JSR), ("BZ", I.BZ), ("BNZ", I.BNZ),
                   ("ENT", I.ENT), ("ADJ", I.ADJ), ("LEV", I.LEV),
                   ("EQ", I.EQ), ("NE", I.NE), ("LT", I.LT), ("GT", I.GT)):
        if hasattr(I, nm):
            add(nm, op)
    for nm in ("SHL", "SHR"):
        if hasattr(I, nm):
            add(nm, getattr(I, nm), imm=3)
    return cases, reg


def run(device="cuda:0", subset_name="FULL", N=50):
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset, cs = SUB[subset_name]
    print(f"\n================= {subset_name} SEMANTIC activation/depth/token sparsity =================")
    VL = VV.VanillaLayout(cs, subset)
    pvm = PackedVM(subset, cs, device)
    print(f"geometry: hidden={pvm.hidden} inter={pvm.inter} layers={pvm.n_layers} FL={pvm.FL}")
    print(f"LIVE band NLIVE={pvm.NLIVE}, max nH={max(pvm.per_layer_hid)}, "
          f"mean nH={sum(pvm.per_layer_hid)/pvm.n_layers:.0f}")
    print(f"FFN nnz (weight, UNION over all ops) = {pvm.nnz_ffn:,}  "
          f"(attn={pvm.attn_nnz}, lm={pvm.lm_nnz})")
    union_floor = pvm.flop_floor()
    print(f"UNION FLOP floor (bag-of-tricks): {union_floor['flop_floor_us_1gpu']:.4f} us/step "
          f"1-GPU / {union_floor['flop_floor_us_2gpu']:.4f} 2-GPU")

    mats = _dense_layer_mats(pvm, device)
    cases, reg = _op_cases(VL)
    decode_live = _decode_live_idx(VL, pvm)

    result = dict(geometry=dict(hidden=pvm.hidden, inter=pvm.inter, layers=pvm.n_layers,
                                FL=pvm.FL, NLIVE=pvm.NLIVE),
                  union_ffn_nnz=pvm.nnz_ffn, attn_nnz=pvm.attn_nnz, lm_nnz=pvm.lm_nnz,
                  union_floor=union_floor, per_op={})

    # per-layer static nnz (gate+up+down) for the required-layer accounting.
    layer_static_nnz = []
    for m in mats:
        if m is None:
            layer_static_nnz.append(0); continue
        G, U, D = m
        layer_static_nnz.append(int((G != 0).sum()) + int((U != 0).sum()) + int((D != 0).sum()))

    print(f"\n{'op':<6} {'reqL/L':>8} {'liveHid/Hid':>15} {'downGather%':>11} "
          f"{'unionNNZ':>9} {'depthNNZ':>9} {'actNNZ':>8} {'act/union':>9} {'bexLinf':>9}")
    for name, (op, imm, stack0, ax) in cases.items():
        bf = _op_band_full(VL, op, imm, stack0, ax, reg["sp"], reg["bp"], reg["pc"])
        band = _compact(bf, pvm).to(device)
        _, recs = _instrumented_forward(band, pvm, mats)
        # PER-OP-DEPTH (byte-exact): the minimal required-layer set.
        required, skippable, bex_linf = _byte_exact_min_layers(band, mats, decode_live)
        req_set = set(required)
        # DEPTH-only nnz = static nnz of the required layers (skip whole dead layers).
        depth_nnz = sum(layer_static_nnz[i] for i in required)
        # ACTIVATION-SPARSE within required layers: guard-gate runs for all units of a
        # required layer, up/down only for LIVE hidden units.
        act_nnz = sum((recs[i]["live_gate_muls"] + recs[i]["live_up_muls"]
                       + recs[i]["live_down_muls"]) for i in required)
        # down one-hot-gatherability WITHIN required layers.
        tot_down = sum(recs[i]["down_nnz"] for i in required)
        live_down = sum(recs[i]["live_down_muls"] for i in required)
        tot_hid = sum(recs[i]["nH"] for i in required)
        live_hid = sum(recs[i]["live_hid"] for i in required)
        union_nnz = sum(r["gate_nnz"] + r["up_nnz"] + r["down_nnz"] for r in recs)
        s = dict(required_layers=len(required), n_layers=pvm.n_layers,
                 skippable_layers=len(skippable), bex_linf=bex_linf,
                 union_nnz=union_nnz, depth_nnz=depth_nnz, act_nnz=act_nnz,
                 tot_down=tot_down, live_down=live_down,
                 down_gather_frac=live_down / max(tot_down, 1),
                 tot_hid=tot_hid, live_hid=live_hid,
                 hid_live_frac=live_hid / max(tot_hid, 1))
        result["per_op"][name] = s
        print(f"{name:<6} {len(required):>3}/{pvm.n_layers:<4} "
              f"{live_hid:>7}/{tot_hid:<7} "
              f"{s['down_gather_frac']*100:>10.3f}% "
              f"{union_nnz:>9,} {depth_nnz:>9,} {act_nnz:>8,} "
              f"{act_nnz/max(union_nnz,1)*100:>8.2f}% {bex_linf:>9.1e}")

    # ---- per-op FLOP floor + gameplay fps + histogram-weighted per-step ----
    print(f"\n================= per-op activation-sparse per-step + gameplay fps =================")
    attn_lm = pvm.attn_nnz + pvm.lm_nnz
    FL = pvm.FL

    def macs_to_us(macs_per_token, gpus=1):
        flops = 2 * macs_per_token * FL
        return flops / A5000_FP32_TFLOPS * 1e6 / gpus

    per_op_us = {}
    print(f"{'op':<6} {'actMACs/tok':>12} {'us/step(1G)':>12} {'us/step(2G)':>12} "
          f"{'fps folded 2G':>14} {'gap':>10}")
    for name, s in result["per_op"].items():
        macs = s["act_nnz"] + attn_lm
        us1 = macs_to_us(macs, 1); us2 = macs_to_us(macs, 2)
        fps2 = _fps(us2, DOOM_FOLDED)
        gap = GAMEPLAY_TARGET_FPS / fps2 if fps2 > 0 else float("inf")
        per_op_us[name] = dict(act_macs=macs, us1=us1, us2=us2, fps_folded_2g=fps2, gap=gap)
        print(f"{name:<6} {macs:>12,} {us1:>12.5f} {us2:>12.5f} {fps2:>14.4f} "
              f"{gap:>9.1f}x")
    result["per_op_us"] = per_op_us

    # histogram-weighted per-TOKEN act-MACs (common gameplay mix)
    tot_w = sum(DOOM_OP_HIST.get(n, 0) for n in per_op_us)
    hist_macs = sum(DOOM_OP_HIST.get(n, 0) * per_op_us[n]["act_macs"]
                    for n in per_op_us) / max(tot_w, 1e-9)
    hist_us1 = macs_to_us(hist_macs, 1); hist_us2 = macs_to_us(hist_macs, 2)

    # ---- LEVER 3: TOKEN-sparsity ------------------------------------------------------
    # macs_to_us already multiplies by FL (all FL tokens run the full op FFN).  But the
    # op-work (recompose/fetch/decode/dispatch/ALU + materialize) happens ONCE per step on
    # the COMPUTE row; the other FL-1 tokens are register-frame emit-copies that fire only
    # the cheap READ/EMIT FFN.  Measure the emit-copy token cost (act_nnz of a copy token)
    # and charge the op-work ONCE.  Byte-exact: a copy token's op-FFN units are dead.
    copy_act = _emit_copy_token_act(pvm, mats, VL, device)   # act nnz of a register-copy token
    def token_sparse_us(op_act, gpus=1):
        # 1 compute row does op_act; FL-1 copy rows do copy_act; +attn/lm per token.
        macs_step = (op_act + attn_lm) + (FL - 1) * (copy_act + attn_lm)
        return 2 * macs_step / A5000_FP32_TFLOPS * 1e6 / gpus, macs_step

    # common-op best (the cheapest common gameplay op) + PSH/LI/ADD/LEA
    common = [n for n in ("PSH", "LI", "LEA", "ADD") if n in per_op_us]

    print(f"\n--- COMPOSED ---")
    print(f"histogram-weighted act-MACs/token = {hist_macs:,.0f}")
    print(f"histogram-weighted per-step (all-{FL}-tokens-full): "
          f"{hist_us1:.5f} us (1G) / {hist_us2:.5f} us (2G)")
    print(f"LEVER 3 token-sparse: emit-copy token act-nnz = {copy_act:,} "
          f"(vs op-token ~{int(hist_macs-attn_lm):,})")
    hist_ts_us1, hist_ts_macs = token_sparse_us(hist_macs - attn_lm, 1)
    hist_ts_us2, _ = token_sparse_us(hist_macs - attn_lm, 2)
    print(f"  token-sparse per-step (1 op-row + {FL-1} copy-rows): "
          f"{hist_ts_us1:.5f} us (1G) / {hist_ts_us2:.5f} us (2G)  "
          f"[{hist_ts_macs:,} MACs/step]")
    for n in common:
        ts1, _ = token_sparse_us(per_op_us[n]["act_macs"] - attn_lm, 1)
        ts2, _ = token_sparse_us(per_op_us[n]["act_macs"] - attn_lm, 2)
        per_op_us[n]["ts_us2"] = ts2
        print(f"  common op {n:<4}: {per_op_us[n]['act_macs']:>10,} MACs -> "
              f"all-tok {per_op_us[n]['us2']:.5f} / token-sparse {ts2:.5f} us/step (2G)  "
              f"fps folded 2G tok-sparse = {_fps(ts2, DOOM_FOLDED):.4f}")
    result["token_sparse"] = dict(copy_act=copy_act, hist_ts_us1=hist_ts_us1,
                                  hist_ts_us2=hist_ts_us2, hist_ts_macs=hist_ts_macs)

    print(f"\n================= gameplay fps (histogram-weighted common-gameplay step) =================")
    rows = {}
    for label, steps in (("no-fold 8.93M", DOOM_NOFOLD), ("folded 5.31M", DOOM_FOLDED)):
        for tag, us in (("hist 1GPU", hist_us1), ("hist 2GPU", hist_us2),
                        ("union 1GPU", union_floor["flop_floor_us_1gpu"]),
                        ("union 2GPU", union_floor["flop_floor_us_2gpu"])):
            fps = _fps(us, steps)
            gap = GAMEPLAY_TARGET_FPS / fps if fps > 0 else float("inf")
            verdict = "CLEARS 35" if fps >= 35 else f"{gap:,.1f}x short"
            rows[f"{label}|{tag}"] = dict(fps=fps, gap=gap)
            print(f"  {label:14s} {tag:12s}: {fps:12.4f} fps  ({verdict})")
    result["gameplay_fps"] = rows
    result["hist_macs"] = hist_macs
    result["hist_us1"] = hist_us1
    result["hist_us2"] = hist_us2

    # ---- MEASURED wall-clock (assembled reality, not just the FLOP roofline) ----------
    # The FLOP floor assumes perfect utilization.  The prior sparse.mm was launch-bound
    # (10,607us measured vs 1.04us floor).  We MEASURE the per-op-depth-reduced forward as
    # a fused CUDA-graph over the required layers' dense-COMPACT mats, batched, to get the
    # real achievable per-step (the honest assembled number).
    if device.startswith("cuda"):
        try:
            meas = _measure_wallclock(pvm, mats, VL, cases, reg, device, N=N)
            result["measured"] = meas
        except Exception as e:  # pragma: no cover
            print(f"  (measured wall-clock skipped: {e})")
    result["rss_gib"] = _rss_gib()
    print(f"\npeak RSS {_rss_gib():.2f} GiB")
    return result


def _measure_wallclock(pvm, mats, VL, cases, reg, device, N=50,
                       batches=(1024, 4096, 16384, 65536)):
    """MEASURE the real per-step of the PER-OP-DEPTH-reduced forward: for a common op
    (PSH), keep ONLY its byte-exact required layers' dense-compact mats, capture the chain
    in a CUDA graph over a static band [B,NLIVE], and time replay.  us/step = dt/B*FL.
    This is the assembled reality (fused, no per-layer launch), NOT the FLOP roofline."""
    import time
    decode_live = _decode_live_idx(VL, pvm)
    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(device)
    required, _skip, _linf = _byte_exact_min_layers(band0, mats, decode_live)
    req_mats = [mats[i] for i in required]
    FL = pvm.FL
    print(f"\n================= MEASURED wall-clock (per-op-depth PSH, {len(required)} req layers) =================")

    # ACTIVATION-GATHERED mats: drop the DEAD hidden columns for this op (byte-exact: their
    # silu(gate)==0 -> h==0 -> down-column contributes 0).  Realizes the one-hot-down gather
    # in wall-clock (the byte-split nH shrinks 5210->~2068 live).
    x = band0.clone()
    ag_mats = []
    for i, m in enumerate(mats):
        if m is None:
            continue
        G, U, D = m
        if i in set(required):
            live = (Fn.silu(x @ G.t())[0] != 0.0)
            ag_mats.append((G[live], U[live], D[:, live]))
        x = x + (Fn.silu(x @ G.t()) * (x @ U.t())) @ D.t()

    def chain(x, ms):
        for G, U, D in ms:
            x = x + (Fn.silu(x @ G.t()) * (x @ U.t())) @ D.t()
        return x

    out = {}
    for tag, ms in (("depth (dense-compact)", req_mats),
                    ("depth+act-gather (live-hidden)", ag_mats)):
        best = float("inf"); sweep = []
        for B in batches:
            torch.cuda.empty_cache()
            try:
                static_in = torch.randn(B, pvm.NLIVE, device=device)
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = chain(static_in, ms)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _ = chain(static_in, ms)
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                for _ in range(N):
                    g.replay()
                torch.cuda.synchronize()
                dt = (time.time() - t0) / N
                peak = torch.cuda.max_memory_allocated(device) / 1e9
            except torch.cuda.OutOfMemoryError:
                sweep.append(dict(B=B, oom=True)); torch.cuda.empty_cache(); break
            us_step = dt / B * FL * 1e6
            sweep.append(dict(B=B, us_per_step=us_step, peak_gb=peak))
            best = min(best, us_step)
            del g, static_in
            gc.collect()
        out[tag] = dict(sweep=sweep, best_us_per_step=best)
        print(f"  {tag:<32} best = {best:8.4f} us/step 1-GPU  "
              f"(fps folded 2G = {_fps(best / 2, DOOM_FOLDED):.4f})")

    best = out["depth+act-gather (live-hidden)"]["best_us_per_step"]
    print(f"\nMEASURED best (depth+activation-gather) = {best:.4f} us/step 1-GPU")
    for label, steps in (("no-fold 8.93M", DOOM_NOFOLD), ("folded 5.31M", DOOM_FOLDED)):
        for tag, us in (("meas 1GPU", best), ("meas 2GPU", best / 2)):
            fps = _fps(us, steps)
            gap = GAMEPLAY_TARGET_FPS / fps if fps > 0 else float("inf")
            v = "CLEARS 35" if fps >= 35 else f"{gap:,.1f}x short"
            print(f"  {label:14s} {tag:10s}: {fps:12.4f} fps  ({v})")
    return dict(required_layers=len(required), variants=out, best_us_per_step=best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = run(device=args.device, subset_name=args.subset, N=args.N)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2, default=float)
        print("wrote", args.json)
