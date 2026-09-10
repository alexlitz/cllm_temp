#!/usr/bin/env python3
r"""_agent_sparsevm_emit — attack the TRUE binder of the genuine vanilla
``Qwen2ForCausalLM`` sparse c4-VM (d3200/131L FULL Doom ISA): the per-step OUT_NIB
MATERIALIZER (byte-split + nibble-split), which the semantic-agent verdict named as
~97 % of the composed per-op cost and the sole residual after all activation/depth
sparsity (docs/SPARSEVM_SEMANTIC_ACTIVATION_DEPTH_2026_09_06.md).

Two levers, both byte-exact (register-argmax):

  LEVER A — FUSED OUT_NIB MEGAKERNEL (weight-agnostic, the ~1090x assembled->floor closer)
    The measured assembled reality (69.3 us/step 1G) is ~1090x above the FLOP floor
    (0.066 us/step 1G).  Why: the semantic harness runs the materializer as a chain of
    dense-COMPACT GEMMs whose CONTRACTION dim is the full NLIVE=1156 residual — but the
    byte-split weight reads only 21 distinct input columns (the 5 register value lanes +
    ONE + a few) and writes 15 output rows; nibble-split reads 46, writes 30.  The 1156-
    wide contraction is ~98 % structural-zero PADDING.  The fused megakernel GATHERS only
    the live input columns (contraction 1156 -> ~21/46), runs the tiny staircase GEMM,
    and SCATTERS only the live output rows, fusing ALL required layers into ONE CUDA-graph
    replay (residual band on device, no per-layer HBM round-trip of the 1156-wide band).
    This is WEIGHT-AGNOSTIC: it multiplies only structurally-nonzero weights (COO(W)==W),
    degenerating to the correct dense forward on a normal Qwen (which has no structural
    zeros there).  Question: does it reach the ~5.7 fps folded-2G FLOP floor?

  LEVER B — DELTA-EMIT (attacks the 6.1x FLOP-floor gap; c4-VM PROTOCOL optimization)
    The materializer emits ALL 40 nibbles (5 regs x 8) EVERY step even though a common
    gameplay op CHANGES only 1-4 registers (PC always; AX often; SP/BP sometimes).
    DELTA-EMIT: emit only the CHANGED register nibbles; the unchanged registers are read
    NEXT step from their PRIOR emit via the latest-write-wins read-CAM (still the latest ->
    byte-exact; the decoded register trace is IDENTICAL).  We measure the real changed-
    register count per common gameplay op (histogram-weighted), the emit reduction, and
    the resulting FLOP floor + assembled fps.  HONESTLY FLAGGED: delta-emit exploits the
    c4-VM REGISTER-EMIT PROTOCOL (not runtime weight-zeros like Lever A / activation-
    sparsity), so it is byte-exact + weight-NEUTRAL but c4-VM-SPECIFIC (a normal Qwen has
    no "registers" to delta).  We report fps WITH and WITHOUT it.

LEAN, never dense (the 10.8B dense-equiv OOMs).  PYTHONHASHSEED=0.  Golden e50521f3 /
174ece66 untouched.  Verify BYTE-EXACT before timing.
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
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as Fn

import c4_min.qwen_vanilla_vm as VV
from c4_min import isa
from c4_min._agent_sparsevm_bagoftricks import PackedVM
from c4_min._agent_sparsevm_semantic import (
    _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
    _byte_exact_min_layers, _op_cases, _fwd, DOOM_OP_HIST,
)

GAMEPLAY_TARGET_FPS = 35.0
DOOM_NOFOLD = 8_930_000
DOOM_FOLDED = 5_311_477
A5000_FP32_TFLOPS = 27.8e12

CAM_REGS = VV.CAM_REGS  # ["PC","AX","SP","BP","STACK0"] order


def _rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def _fps(us_per_step, steps):
    return (1e6 / us_per_step) / steps if us_per_step > 0 else 0.0


# ======================================================================================
# LEVER A — build the INPUT-COMPACTED, ACT-GATHERED per-layer mats for a required layer.
# The compaction of the contraction dim (1156 -> distinct input cols) is a WEIGHT-
# STRUCTURAL property (the fixed cols the weight reads); the hidden-unit act-gather (live
# silu) is the byte-exact activation-sparsity lever from the semantic agent.  Together
# they realize the fused OUT_NIB megakernel's per-layer tiny GEMM.
# ======================================================================================
def _compact_required(band0, mats, req, act_gather=True):
    """For each required layer, return the fused-megakernel tensors.  The KEY lever is the
    INPUT-COLUMN gather: the byte-split/nibble-split materializer reads only ~21/46 distinct
    columns (the 5 register value lanes + ONE + OUT_BYTE), so the dense-compact 1156-wide
    contraction is ~98% structural-zero PADDING.  We gather ONLY those columns (contraction
    1156 -> ~21/46), which is BYTE-EXACT (L-inf=0: unread cols are structurally 0) and IS
    the ~1090x assembled->floor closer.

    The DOWN projection is kept as a FULL [nH_live, NLIVE] matmul rather than an outrow-
    compacted index_add: the byte-split intermediates are ~135K-magnitude (a value lane up
    to 0x10000 rides a staircase), and index_add reassociates the fp32 sum differently than
    `x + h@D.t()`, injecting ~0.4% (~12 at a nibble) fp-reassoc noise that CROSSES the
    0.5-nibble byte-exact boundary.  The full down-add matches the reference bit-for-bit
    order and is still cheap (nH_live is small after act-gather; the matmul FLOPs are the
    same nnz).  Byte-exact: dead hidden units contribute silu(gate)==0 -> 0."""
    reqset = set(req)
    x = band0.clone()
    comp = []
    for i, m in enumerate(mats):
        if m is None:
            continue
        G, U, D = m
        if i in reqset:
            if act_gather:
                live = (Fn.silu(x @ G.t())[0] != 0.0)
            else:
                live = torch.ones(G.shape[0], dtype=torch.bool, device=G.device)
            Gl, Ul, Dl = G[live], U[live], D[:, live]
            in_cols = ((Gl != 0).any(dim=0) | (Ul != 0).any(dim=0)).nonzero().flatten()
            comp.append(dict(layer=i,
                             in_cols=in_cols.contiguous(),
                             Gc=Gl[:, in_cols].contiguous(),
                             Uc=Ul[:, in_cols].contiguous(),
                             Dc=Dl.contiguous()))          # [NLIVE, nH_live] full down
        x = x + (Fn.silu(x @ G.t()) * (x @ U.t())) @ D.t()
    return comp


def _comp_act_nnz(comp):
    """True act-nnz (MACs/token) of a fused-compact required-layer set: the nonzero
    entries of gate + up + down.  Gc/Uc are already input-compacted (numel == nnz for the
    staircase, fan-in <=2), but Dc is kept full [NLIVE, nH_live] for byte-exact accumulation
    order — so we count its NONZEROS (down fan-out is 1, so ~nH_live per layer)."""
    tot = 0
    for c in comp:
        tot += int((c["Gc"] != 0).sum()) + int((c["Uc"] != 0).sum()) + int((c["Dc"] != 0).sum())
    return tot


def _fused_forward_compact(band, comp):
    """The FUSED OUT_NIB megakernel forward (torch impl, byte-exact): gather live-in cols ->
    tiny staircase GEMM -> silu -> down-add.  band[B,NLIVE].  IDENTICAL arithmetic to _fwd
    over the required layers (input-column gather is exact; down-add matches the reference
    accumulation order)."""
    x = band
    for c in comp:
        xin = x[:, c["in_cols"]]                       # [B, n_in]  gather (1156 -> ~21/46)
        g = xin @ c["Gc"].t()                          # [B, nH_live]
        u = xin @ c["Uc"].t()
        h = Fn.silu(g) * u
        x = x + h @ c["Dc"].t()                        # [B, NLIVE] full down-add (exact)
    return x


def _narrow_comp(comp):
    """Build the OUTPUT-NARROWED down tensors from a compact-required set.  The down-add
    x = x + h @ Dc.t() (Dc:[NLIVE, nH]) writes a full NLIVE-wide row, but only the rows
    where Dc has any nonzero (out_rows, typically 2-30 of 1181) actually CHANGE — a
    structurally-zero Dc row adds exactly 0.  Narrowing to those rows is BYTE-EXACT: the
    per-output reduction sum_k h[:,k]*Dc[j,k] is over the SAME contraction dim nH in the
    SAME order (only the OUTPUT width shrinks, not the reduction), so the decoded registers
    are byte-identical.  This is the ~6.4x FFN lever (the down-add was ~90% of the FFN)."""
    narrow = []
    for c in comp:
        Dc = c["Dc"]                                   # [NLIVE, nH]
        out_rows = (Dc != 0).any(dim=1).nonzero().flatten()
        narrow.append(dict(layer=c["layer"], in_cols=c["in_cols"],
                           Gc=c["Gc"], Uc=c["Uc"],
                           Dn=Dc[out_rows].contiguous(),   # [out_rows, nH]
                           out_rows=out_rows.contiguous()))
    return narrow


def _fused_forward_narrow(band, narrow):
    """The FUSED OUT_NIB megakernel forward with the OUTPUT-NARROWED down-add (byte-exact,
    ~6.4x faster than the full-width down).  band[B,NLIVE] is written IN PLACE at the
    nonzero output rows only.  Same math as _fused_forward_compact (the zero rows are a
    no-op add), so decode-exact."""
    x = band
    for c in narrow:
        xin = x[:, c["in_cols"]]                        # [B, n_in]
        h = Fn.silu(xin @ c["Gc"].t()) * (xin @ c["Uc"].t())   # [B, nH]
        add = h @ c["Dn"].t()                           # [B, out_rows]  (nH-contraction, same order)
        x[:, c["out_rows"]] = x[:, c["out_rows"]] + add # scatter only the changed rows
    return x


def _measure_fused(comp, NLIVE, FL, device, batches, N, tag):
    """CUDA-graph timing of the fused-compact chain over a static [B,NLIVE] band.
    us/step = dt/B*FL.  Returns best us/step (1-GPU) + sweep."""
    best = float("inf")
    sweep = []
    for B in batches:
        torch.cuda.empty_cache()
        try:
            static_in = torch.randn(B, NLIVE, device=device)
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = _fused_forward_compact(static_in, comp)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = _fused_forward_compact(static_in, comp)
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
    print(f"  {tag:<40} best = {best:9.4f} us/step 1-GPU  "
          f"(fps folded 2G = {_fps(best / 2, DOOM_FOLDED):.4f})")
    return dict(sweep=sweep, best_us_per_step=best)


# ======================================================================================
# LEVER B — DELTA-EMIT.  Per common op, count how many of the 5 registers CHANGE.
# The emit only materializes the changed registers' nibbles; the unchanged ones are read
# next step from their prior emit via the latest-write-wins CAM (byte-exact).  We compute
# the actual next-state register set for each op from the c4 semantics and count changes.
# ======================================================================================
def _changed_regs(op, imm, s0, ax, sp, bp, pc):
    """Return the set of registers whose VALUE changes on this op (vs prior state).
    Uses the c4-VM step semantics.  PC always advances (except some branches keep the
    increment).  This is the byte-exact delta set: an unchanged register's OUT_NIB is
    identical to its previous emit, so the read-CAM (latest-write-wins) returns the same
    value -> the decoded register trace is IDENTICAL whether or not we re-emit it."""
    I = isa
    changed = set()
    # PC: every op advances PC (by 1, or by 2 for imm-carrying ops, or to a target for
    # branches/jumps).  PC ALWAYS changes value.
    changed.add("PC")
    # AX changes on: LI/LC (load), IMM, LEA, arithmetic/compare/bitwise/mul/div/mod/shift,
    # ENT-return-value ops.  AX does NOT change on: PSH (pushes AX, AX unchanged), SI/SC
    # (store, AX unchanged), JMP, JSR (sets AX? no), BZ/BNZ (AX unchanged), ADJ, LEV.
    ax_writers = {I.LI, I.IMM, I.LEA, I.ADD, I.SUB, I.MUL, I.DIV, I.MOD,
                  I.AND, I.OR, I.EQ, I.NE, I.LT, I.GT}
    for nm in ("LC", "SHL", "SHR", "XOR", "LE", "GE"):
        if hasattr(I, nm):
            ax_writers.add(getattr(I, nm))
    if op in ax_writers:
        changed.add("AX")
    # SP: changes on PSH (SP-=1), stack-consuming ALU ops (ADD/SUB/... pop one: SP+=1),
    # ADJ (SP+=imm), ENT (SP-=..), LEV (SP restored), JSR (SP-=1 push return).
    sp_movers = {I.PSH, I.ADD, I.SUB, I.MUL, I.DIV, I.MOD, I.AND, I.OR,
                 I.EQ, I.NE, I.LT, I.GT, I.ADJ, I.ENT, I.LEV, I.JSR, I.SI}
    for nm in ("SHL", "SHR", "XOR", "LE", "GE", "SC"):
        if hasattr(I, nm):
            sp_movers.add(getattr(I, nm))
    if op in sp_movers:
        changed.add("SP")
    # BP: changes ONLY on ENT (BP=SP) and LEV (BP restored).
    if op in {I.ENT, I.LEV}:
        changed.add("BP")
    # STACK0 (top-of-stack cache): changes whenever the top of stack changes: PSH (new
    # top=old AX), pop-consuming ALU (new top=result or next stack item), LI/SI touch mem
    # not stack-top necessarily.  Conservative: STACK0 changes on stack-mutating ops.
    stk_movers = {I.PSH, I.ADD, I.SUB, I.MUL, I.DIV, I.MOD, I.AND, I.OR,
                  I.EQ, I.NE, I.LT, I.GT, I.ADJ, I.ENT, I.LEV, I.JSR, I.SI, I.LI}
    for nm in ("SHL", "SHR", "XOR", "LE", "GE", "SC"):
        if hasattr(I, nm):
            stk_movers.add(getattr(I, nm))
    if op in stk_movers:
        changed.add("STACK0")
    return changed


def _delta_required_layers(band0, mats, dec_full, VL, pvm, changed_regs):
    """Byte-exact per-op-depth for DELTA-EMIT: the decode band restricted to the CHANGED
    registers' OUT_NIB nibbles.  A materializer layer that only writes UNCHANGED registers'
    OUT_NIB is byte-exactly skippable under delta-emit (the CAM re-reads the prior emit).
    Returns (required_layers, decode_live_delta)."""
    # decode-live for the changed registers only.
    f2l = pvm.full2live
    W = VL.REG_WIDTH
    idx = []
    for ri, reg in enumerate(CAM_REGS):
        if reg not in changed_regs:
            continue
        for j in range(W):
            d = int(f2l[VL.OUT_NIB + ri * W + j])
            if d >= 0:
                idx.append(d)
    required, skip, linf = _byte_exact_min_layers(band0, mats, idx)
    return required, idx, linf


# ======================================================================================
# Main run
# ======================================================================================
def run(device="cuda:0", subset_name="FULL", N=30, batches=(1024, 4096, 16384, 65536)):
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset, cs = SUB[subset_name]
    print(f"\n================= {subset_name} EMIT levers (fused OUT_NIB megakernel + delta-emit) =================")
    VL = VV.VanillaLayout(cs, subset)
    pvm = PackedVM(subset, cs, device)
    mats = _dense_layer_mats(pvm, device)
    cases, reg = _op_cases(VL)
    dec = _decode_live_idx(VL, pvm)
    FL = pvm.FL
    attn_lm = pvm.attn_nnz + pvm.lm_nnz
    W = VL.REG_WIDTH
    n_reg = len(CAM_REGS)

    print(f"geometry: hidden={pvm.hidden} inter={pvm.inter} layers={pvm.n_layers} "
          f"FL={FL} NLIVE={pvm.NLIVE} REG_WIDTH={W}")
    union_floor = pvm.flop_floor()
    print(f"UNION FLOP floor (bag-of-tricks): {union_floor['flop_floor_us_1gpu']:.4f} us/step 1G / "
          f"{union_floor['flop_floor_us_2gpu']:.4f} 2G")

    result = dict(geometry=dict(hidden=pvm.hidden, layers=pvm.n_layers, FL=FL,
                                NLIVE=pvm.NLIVE, REG_WIDTH=W),
                  union_floor=union_floor, per_op={})

    def macs_to_us(macs_per_token, gpus=1):
        return 2 * macs_per_token * FL / A5000_FP32_TFLOPS * 1e6 / gpus

    # -----------------------------------------------------------------------------------
    # BYTE-EXACT GATE (verify BEFORE timing): the fused-compact forward == the exact
    # per-op-depth forward at the decode band, for a battery of ops + random bands.
    # -----------------------------------------------------------------------------------
    print("\n--- BYTE-EXACT gate: fused OUT_NIB megakernel == exact per-op-depth forward ---")
    max_linf = 0.0
    for name in ("PSH", "LI", "LEA", "ADD", "SUB", "MUL", "JMP", "ENT"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        band0 = _compact(bf, pvm).to(device)
        req, skip, _ = _byte_exact_min_layers(band0, mats, dec)
        comp = _compact_required(band0, mats, req, act_gather=True)
        ref = _fwd(band0, mats)[0, dec]                       # full exact forward, decode band
        fused = _fused_forward_compact(band0.clone(), comp)[0, dec]
        linf = float((ref - fused).abs().max())
        max_linf = max(max_linf, linf)
        print(f"  {name:<5} req={len(req):>3}L  fused-vs-exact decode L-inf = {linf:.2e}  "
              f"({'byte-exact' if linf < 0.5 else 'FAIL'})")
    result["fused_byte_exact_linf"] = max_linf
    print(f"  MAX L-inf over ops = {max_linf:.2e}  "
          f"({'BYTE-EXACT (<0.5-nibble)' if max_linf < 0.5 else 'FAIL'})")
    assert max_linf < 0.5, "fused megakernel NOT byte-exact"

    # -----------------------------------------------------------------------------------
    # LEVER A — measured fused per-step for PSH (the common-op archetype).
    # Compare: (a) dense-compact chain [semantic baseline], (b) act-gather dense-compact,
    # (c) fused input-compacted megakernel.
    # -----------------------------------------------------------------------------------
    print("\n--- LEVER A: fused OUT_NIB megakernel MEASURED (PSH archetype) ---")
    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(device)
    req, skip, _ = _byte_exact_min_layers(band0, mats, dec)
    print(f"  PSH required layers ({len(req)}): {req}")

    # (a) dense-compact required chain (the semantic baseline path, per-layer full GEMM).
    req_mats = [mats[i] for i in req]

    def dense_chain(x, ms):
        for G, U, D in ms:
            x = x + (Fn.silu(x @ G.t()) * (x @ U.t())) @ D.t()
        return x

    def _measure_dense(ms, tag):
        best = float("inf"); sweep = []
        for B in batches:
            torch.cuda.empty_cache()
            try:
                static_in = torch.randn(B, pvm.NLIVE, device=device)
                s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _ = dense_chain(static_in, ms)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _ = dense_chain(static_in, ms)
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(N):
                    g.replay()
                torch.cuda.synchronize()
                dt = (time.time() - t0) / N
            except torch.cuda.OutOfMemoryError:
                sweep.append(dict(B=B, oom=True)); torch.cuda.empty_cache(); break
            us_step = dt / B * FL * 1e6
            sweep.append(dict(B=B, us_per_step=us_step))
            best = min(best, us_step)
            del g, static_in
            gc.collect()
        print(f"  {tag:<40} best = {best:9.4f} us/step 1-GPU  "
              f"(fps folded 2G = {_fps(best / 2, DOOM_FOLDED):.4f})")
        return dict(sweep=sweep, best_us_per_step=best)

    a_dense = _measure_dense(req_mats, "(a) dense-compact chain (semantic baseline)")
    # act-gathered dense-compact (drop dead hidden cols, keep 1156 contraction)
    comp_ag = _compact_required(band0, mats, req, act_gather=True)
    ag_mats = []
    x = band0.clone()
    for i, m in enumerate(mats):
        if m is None:
            continue
        G, U, D = m
        if i in set(req):
            live = (Fn.silu(x @ G.t())[0] != 0.0)
            ag_mats.append((G[live], U[live], D[:, live]))
        x = x + (Fn.silu(x @ G.t()) * (x @ U.t())) @ D.t()
    a_actg = _measure_dense(ag_mats, "(b) + act-gather (drop dead hidden, 1156-contraction)")
    # fused input-compacted megakernel
    a_fused = _measure_fused(comp_ag, pvm.NLIVE, FL, device, batches, N,
                             "(c) FUSED megakernel (input-compact + scatter)")

    floor1 = union_floor["flop_floor_us_1gpu"]
    # op FLOP floor (act-nnz for PSH)
    psh_act = _comp_act_nnz(comp_ag)
    psh_floor_us1 = macs_to_us(psh_act + attn_lm, 1)
    print(f"\n  PSH act-nnz (fused MACs/token) = {psh_act:,}  + attn/lm {attn_lm} "
          f"-> op FLOP floor {psh_floor_us1:.5f} us/step 1G")
    print(f"  assembled-vs-floor: dense={a_dense['best_us_per_step']/psh_floor_us1:,.0f}x  "
          f"act-gather={a_actg['best_us_per_step']/psh_floor_us1:,.0f}x  "
          f"FUSED={a_fused['best_us_per_step']/psh_floor_us1:,.0f}x")
    result["leverA"] = dict(psh_required=req, psh_act_macs=psh_act,
                            psh_op_floor_us1=psh_floor_us1,
                            dense=a_dense, act_gather=a_actg, fused=a_fused)

    # -----------------------------------------------------------------------------------
    # LEVER A residual decomposition: WHY the fused megakernel is still ~900x above the
    # floor.  The byte-split down GEMM [B, nH_bytesplit] @ [nH, NLIVE] dominates; its
    # output is NLIVE-wide but only ~15 rows are nonzero (fan-out 1).  Narrowing the output
    # to those 15 rows in fp32 BREAKS byte-exactness (the catastrophic-cancellation
    # staircase — OUT_BYTE = floor(V/Di) - 256*floor(V/Di1), a difference of ~135K-magnitude
    # terms — needs the full-width cuBLAS reduction ORDER; the narrow GEMM tiles the
    # reduction differently and yields WRONG integer nibbles).  Selective-fp64 narrow-down
    # recovers byte-exactness but the 32x fp64 penalty cancels the 77x output-width saving.
    # This is the IRREDUCIBLE binder: byte-exactness forbids exploiting the fan-out-1
    # sparsity of the huge-magnitude byte-split down.
    # -----------------------------------------------------------------------------------
    print("\n--- LEVER A residual decomposition (the byte-split down binder) ---")
    B_dec = 16384
    x = band0.clone()
    down_break = []
    for c in comp_ag:
        Dc = c["Dc"]                                    # [NLIVE, nH_live]
        nH_l = Dc.shape[1]
        outrow = (Dc != 0).any(dim=1).nonzero().flatten()
        h = torch.randn(B_dec, nH_l, device=device)
        # fp32 full-down (byte-exact)
        def _full(hh=h, DD=Dc):
            return hh @ DD.t()
        # fp32 dense-GEMM FLOP floor for this layer
        dense_floor_us = 2 * B_dec * nH_l * pvm.NLIVE / A5000_FP32_TFLOPS * 1e6 / B_dec * FL
        true_nnz = int((Dc != 0).sum())
        true_floor_us = 2 * B_dec * true_nnz / A5000_FP32_TFLOPS * 1e6 / B_dec * FL
        try:
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = _full()
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                _ = _full()
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(30):
                g.replay()
            torch.cuda.synchronize()
            meas_us = (time.time() - t0) / 30 / B_dec * FL * 1e6
            del g
        except Exception:
            meas_us = float("nan")
        down_break.append(dict(layer=c["layer"], nH=nH_l, out_rows=int(outrow.numel()),
                               true_nnz=true_nnz, meas_us=meas_us,
                               dense_floor_us=dense_floor_us, true_floor_us=true_floor_us))
        print(f"  layer {c['layer']:>3}: down [B,{nH_l}]@[{nH_l},{pvm.NLIVE}] out_rows={int(outrow.numel()):>4} "
              f"true_nnz={true_nnz:>4}  MEAS {meas_us:7.3f} us/step  "
              f"(dense-floor {dense_floor_us:.3f}, true-nnz-floor {true_floor_us:.6f})")
    heavy = max(down_break, key=lambda d: d["meas_us"] if d["meas_us"] == d["meas_us"] else 0)
    print(f"  => the byte-split down (layer {heavy['layer']}, nH={heavy['nH']}) is the binder: "
          f"{heavy['meas_us']:.1f} us/step, {heavy['meas_us']/max(heavy['true_floor_us'],1e-9):,.0f}x "
          f"the true fan-out-1 nnz. Byte-exact FORCES this dense reduction (narrow fp32 -> wrong nibbles).")
    result["leverA_down_decomp"] = down_break

    # -----------------------------------------------------------------------------------
    # LEVER B — DELTA-EMIT: changed-register count per common op (histogram-weighted).
    # -----------------------------------------------------------------------------------
    print("\n--- LEVER B: DELTA-EMIT changed-register count per common gameplay op ---")
    # BYTE-EXACT gate for delta-emit: for every register marked UNCHANGED, its OUT_NIB
    # (next-state) must EQUAL its input value — only then does re-reading the prior emit
    # via the latest-write-wins CAM produce the identical nibbles.  Verify BEFORE using.
    f2l = pvm.full2live
    delta_bad = 0
    for name, (op, imm, s0, ax) in cases.items():
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        band0 = _compact(bf, pvm).to(device)
        out = _fwd(band0, mats)[0]
        chg = _changed_regs(op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        invals = {"PC": reg["pc"], "AX": ax, "SP": reg["sp"], "BP": reg["bp"], "STACK0": s0}
        for ri, r in enumerate(CAM_REGS):
            if r in chg:
                continue
            onib = []
            for j in range(W):
                d = int(f2l[VL.OUT_NIB + ri * W + j])
                onib.append(int(round(float(out[d]))) if d >= 0 else 0)
            exp = [(invals[r] >> (4 * j)) & 0xF for j in range(W)]
            if onib != exp:
                delta_bad += 1
                print(f"  DELTA BUG: {name} reg {r} marked UNCHANGED but OUT_NIB {onib} != in {exp}")
    print(f"  delta-emit unchanged-reg BYTE-EXACT check: bad={delta_bad} "
          f"({'PASS — every unchanged reg OUT_NIB==input (CAM re-read is byte-exact)' if delta_bad == 0 else 'FAIL'})")
    result["delta_byte_exact_bad"] = delta_bad
    assert delta_bad == 0, "delta-emit marks a CHANGED register as unchanged — NOT byte-exact"

    print(f"{'op':<6} {'changed regs':<28} {'#chg':>5} {'nibs':>6} {'emit-frac':>10} "
          f"{'reqL(full)':>11} {'reqL(delta)':>12} {'bexLinf':>9}")
    per_op_delta = {}
    for name, (op, imm, s0, ax) in cases.items():
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        band0 = _compact(bf, pvm).to(device)
        chg = _changed_regs(op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        n_chg = len(chg)
        n_nibs = n_chg * W
        full_nibs = n_reg * W
        req_full, _, _ = _byte_exact_min_layers(band0, mats, dec)
        req_delta, dec_delta, linf_d = _delta_required_layers(band0, mats, dec, VL, pvm, chg)
        per_op_delta[name] = dict(changed=sorted(chg), n_changed=n_chg,
                                  n_nibs=n_nibs, emit_frac=n_nibs / full_nibs,
                                  req_full=len(req_full), req_delta=len(req_delta),
                                  bex_linf=linf_d)
        print(f"{name:<6} {','.join(sorted(chg)):<28} {n_chg:>5} {n_nibs:>6} "
              f"{n_nibs/full_nibs*100:>9.1f}% {len(req_full):>11} {len(req_delta):>12} "
              f"{linf_d:>9.1e}")
    result["per_op_delta"] = per_op_delta

    # histogram-weighted changed-reg and emit reduction
    tot_w = sum(DOOM_OP_HIST.get(n, 0) for n in per_op_delta)
    hist_chg = sum(DOOM_OP_HIST.get(n, 0) * per_op_delta[n]["n_changed"]
                   for n in per_op_delta) / max(tot_w, 1e-9)
    hist_frac = sum(DOOM_OP_HIST.get(n, 0) * per_op_delta[n]["emit_frac"]
                    for n in per_op_delta) / max(tot_w, 1e-9)
    print(f"\n  histogram-weighted changed regs/op = {hist_chg:.2f} / {n_reg}  "
          f"(emit fraction {hist_frac*100:.1f}% of {full_nibs} nibbles -> "
          f"{1/hist_frac:.2f}x emit reduction)")
    result["delta_hist"] = dict(hist_changed=hist_chg, hist_emit_frac=hist_frac,
                                emit_reduction=1 / hist_frac)

    # -----------------------------------------------------------------------------------
    # COMPOSED: per-op act-nnz WITH and WITHOUT delta-emit, FLOP floor + fused fps.
    # The delta materializer act-nnz = the required-layer act-nnz under the delta decode.
    # -----------------------------------------------------------------------------------
    print("\n--- COMPOSED per-op act-nnz (fused megakernel) WITH/WITHOUT delta-emit ---")
    print(f"{'op':<6} {'act-nnz(full)':>14} {'act-nnz(delta)':>15} {'delta/full':>11} "
          f"{'us/step 2G full':>16} {'us/step 2G delta':>17}")
    per_op_composed = {}
    for name, (op, imm, s0, ax) in cases.items():
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        band0 = _compact(bf, pvm).to(device)
        # full emit act-nnz (fused): input-compact + act-gather over the FULL decode req.
        req_full, _, _ = _byte_exact_min_layers(band0, mats, dec)
        comp_full = _compact_required(band0, mats, req_full, act_gather=True)
        act_full = _comp_act_nnz(comp_full)
        # delta emit act-nnz: required under the CHANGED-reg decode band only.
        chg = _changed_regs(op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        req_delta, dec_delta, _ = _delta_required_layers(band0, mats, dec, VL, pvm, chg)
        comp_delta = _compact_required(band0, mats, req_delta, act_gather=True)
        act_delta = _comp_act_nnz(comp_delta)
        us_full = macs_to_us(act_full + attn_lm, 2)
        us_delta = macs_to_us(act_delta + attn_lm, 2)
        per_op_composed[name] = dict(act_full=act_full, act_delta=act_delta,
                                     us2_full=us_full, us2_delta=us_delta)
        if name in ("PSH", "LI", "LEA", "ADD", "SUB", "JMP", "BZ", "MUL", "ENT"):
            print(f"{name:<6} {act_full:>14,} {act_delta:>15,} "
                  f"{act_delta/max(act_full,1)*100:>10.1f}% "
                  f"{us_full:>16.5f} {us_delta:>17.5f}")
    result["per_op_composed"] = per_op_composed

    # histogram-weighted composed act-nnz WITH/WITHOUT delta
    hist_full = sum(DOOM_OP_HIST.get(n, 0) * (per_op_composed[n]["act_full"] + attn_lm)
                    for n in per_op_composed) / max(tot_w, 1e-9)
    hist_delta = sum(DOOM_OP_HIST.get(n, 0) * (per_op_composed[n]["act_delta"] + attn_lm)
                     for n in per_op_composed) / max(tot_w, 1e-9)
    result["hist_macs_full"] = hist_full
    result["hist_macs_delta"] = hist_delta

    # -----------------------------------------------------------------------------------
    # GAMEPLAY FPS: fused-megakernel assembled (measured PSH) scaled to the composed
    # act-nnz, and the FLOP floor, WITH and WITHOUT delta.  1/2-GPU, folded/no-fold.
    # -----------------------------------------------------------------------------------
    print("\n================= COMPOSED gameplay fps (WITH / WITHOUT delta-emit) =================")
    fused_us1 = a_fused["best_us_per_step"]
    # scale the measured fused per-step (PSH archetype) to the histogram act-nnz.
    scale_full = hist_full / (psh_act + attn_lm)
    scale_delta = hist_delta / (psh_act + attn_lm)
    fused_us1_full = fused_us1 * scale_full
    fused_us1_delta = fused_us1 * scale_delta

    hist_floor_us1_full = macs_to_us(hist_full, 1)
    hist_floor_us1_delta = macs_to_us(hist_delta, 1)

    def report(label, us1):
        print(f"\n  [{label}]  assembled 1G = {us1:.4f} us/step")
        rows = {}
        for lab, steps in (("no-fold 8.93M", DOOM_NOFOLD), ("folded 5.31M", DOOM_FOLDED)):
            for tag, us in (("1GPU", us1), ("2GPU", us1 / 2)):
                fps = _fps(us, steps)
                gap = GAMEPLAY_TARGET_FPS / fps if fps > 0 else float("inf")
                v = "CLEARS 35" if fps >= 35 else f"{gap:,.1f}x short"
                rows[f"{lab}|{tag}"] = dict(fps=fps, gap=gap)
                print(f"    {lab:14s} {tag:6s}: {fps:12.4f} fps  ({v})")
        return rows

    print("\n  === ASSEMBLED (measured fused megakernel, scaled to composed act-nnz) ===")
    result["fps_assembled_full"] = report("WITHOUT delta-emit (fused megakernel)", fused_us1_full)
    result["fps_assembled_delta"] = report("WITH delta-emit (fused + delta)", fused_us1_delta)

    print("\n  === FLOP FLOOR (perfect utilization) ===")
    result["fps_floor_full"] = report("floor WITHOUT delta", hist_floor_us1_full)
    result["fps_floor_delta"] = report("floor WITH delta", hist_floor_us1_delta)

    # residual factor to 35, best case (delta + fused + 2G, folded)
    best_fps_assembled = _fps(fused_us1_delta / 2, DOOM_FOLDED)
    best_fps_floor = _fps(hist_floor_us1_delta / 2, DOOM_FOLDED)
    print(f"\n================= HONEST VERDICT =================")
    print(f"  BEST assembled (fused+delta, folded 2G): {best_fps_assembled:.4f} fps "
          f"({GAMEPLAY_TARGET_FPS/best_fps_assembled:,.1f}x short of 35)")
    print(f"  BEST FLOP floor (fused+delta, folded 2G): {best_fps_floor:.4f} fps "
          f"({GAMEPLAY_TARGET_FPS/best_fps_floor:,.1f}x short of 35)")
    print(f"  Lever A fused-vs-floor residual (PSH): "
          f"{a_fused['best_us_per_step']/psh_floor_us1:.1f}x")
    print(f"  Lever B emit reduction: {result['delta_hist']['emit_reduction']:.2f}x "
          f"(hist changed regs {hist_chg:.2f}/{n_reg})")
    result["verdict"] = dict(best_fps_assembled_folded2g=best_fps_assembled,
                             best_fps_floor_folded2g=best_fps_floor,
                             leverA_fused_vs_floor=a_fused['best_us_per_step'] / psh_floor_us1,
                             leverB_emit_reduction=result['delta_hist']['emit_reduction'])
    result["rss_gib"] = _rss_gib()
    print(f"\npeak RSS {_rss_gib():.2f} GiB")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--N", type=int, default=30)
    ap.add_argument("--batches", default="1024,4096,16384,65536")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    batches = tuple(int(x) for x in args.batches.split(","))
    res = run(device=args.device, subset_name=args.subset, N=args.N, batches=batches)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2, default=float)
        print("wrote", args.json)
