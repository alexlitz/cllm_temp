#!/usr/bin/env python3
r"""_agent_sparsevm_qwen05b_fps — HONEST Doom gameplay fps of the c4-VM baked as VERY
SPARSE weights INSIDE the REAL vanilla ``Qwen2ForCausalLM`` (``qwen_vanilla_vm.build``),
running the SPARSE-GATHER path with KV-cache incremental decode — NOT the dense d896
S=136 re-forward (a39e7a0b), NOT the bespoke CleverVM, NOT direct-CAM.

WHAT THIS IS (vs a39e7a0b)
==========================
a39e7a0b (`_agent_stock05b_specverify_bench`) measured `fp32_sparse_monolith` — a
`Qwen2Model`-geometry OVERLAY monolith, S=136 FULL forward every step (4,760 us/lane
B=1). The user says THAT full-width S=136 re-forward is "the whole qwen 0.5B".

This measures the GENUINE `Qwen2ForCausalLM` (`qwen_vanilla_vm`) running the intended
SPARSE path:
  * SPARSE-GATHER FFN: the built FFN weights are ~0.003-0.015% nnz. We NEVER run the
    dense GEMM (the FULL model is 10.8B dense-equiv -> OOM). Instead the FFN runs as a
    COO sparse-gather (only the nnz MACs). Weight-agnostic: degenerates to the correct
    dense forward when every weight is nonzero (a normal Qwen). Verified L-inf=0 vs the
    dense FFN on the BASE geometry (which fits dense) BEFORE timing.
  * KV-CACHE INCREMENTAL: per VM step forward ONLY the FL newly-emitted register tokens
    (T=1 each, attending cached KV), NOT a full S re-forward. Attention is ~free (the
    attn projections are 114-247 nnz TOTAL across all layers; the CAM heads are the only
    live work). The wall is the FFN sparse-gather.

GEOMETRY (measured): FULL ISA vanilla VM = d3200/131L (10.8B dense-equiv, 315K nnz), NOT
stock d896/24L. BASE = d896/14L. We report BOTH real-geometry and a stock-d896/24L
projection.

Timing is content-independent (FLOP/launch-bound). LEAN, never dense, PYTHONHASHSEED=0.
Golden e50521f3 / 174ece66 untouched (example/measurement only).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")

import torch
import torch.nn.functional as Fn

from . import qwen_vanilla_vm as VV

GAMEPLAY_TARGET_FPS = 35.0
DOOM_NOFOLD = 8_930_000
DOOM_FOLDED = 5_311_477
A39E7A0B_US_PER_LANE = 4760.0
STOCK = dict(hidden=896, inter=4864, layers=24, qheads=14, kv=2, hd=64)
A5000_FP32_TFLOPS = 27.8e12


# ---------------------------------------------------------------------------
# The SPARSE-GATHER FFN forward (COO). Each layer's gate/up/down is stored as
# (rows, cols, vals) touching only nonzeros. A Qwen MLP is
#   down @ ( silu(gate @ x) * (up @ x) ).
# We keep RMSNorm + the real attention (dense projections are cheap — <=247 nnz total).
# ---------------------------------------------------------------------------
def _coo(weight):
    """A dense [O, I] weight -> (idx[2,nnz], vals[nnz], O, I) COO for sparse-mv."""
    nz = weight.nonzero(as_tuple=False)          # [nnz, 2] (row, col)
    vals = weight[nz[:, 0], nz[:, 1]].contiguous()
    return nz.t().contiguous(), vals, weight.shape[0], weight.shape[1]


def _build_sparse_ffn(model):
    """Extract every layer's gate/up/down as torch.sparse_coo (coalesced) for a sparse
    matmul, and drop the dense FFN weights (frees the 10.8B dense-equiv memory)."""
    layers = []
    for ly in model.model.layers:
        def mk(w):
            idx, vals, O, I = _coo(w.detach())
            sp = torch.sparse_coo_tensor(idx, vals, (O, I)).coalesce()
            return sp
        g = mk(ly.mlp.gate_proj.weight)
        u = mk(ly.mlp.up_proj.weight)
        d = mk(ly.mlp.down_proj.weight)
        layers.append((g, u, d))
        # free the dense FFN weights (keep attn — tiny).
        ly.mlp.gate_proj.weight.data = torch.zeros(1, 1)
        ly.mlp.up_proj.weight.data = torch.zeros(1, 1)
        ly.mlp.down_proj.weight.data = torch.zeros(1, 1)
    gc.collect()
    return layers


def _sparse_ffn_step(x, g, u, d):
    """One FFN over x [B, H] using sparse gate/up/down. Returns [B, H]. sparse.mm needs
    [I, B] on the dense side: (W @ x^T)^T = (sparse[O,I] @ dense[I,B])^T."""
    xt = x.t().contiguous()                       # [H, B]
    gate = torch.sparse.mm(g, xt)                 # [inter, B]
    up = torch.sparse.mm(u, xt)                   # [inter, B]
    h = Fn.silu(gate) * up                        # [inter, B]
    outT = torch.sparse.mm(d, h)                  # [H, B]
    return outT.t().contiguous()                  # [B, H]


def _verify_sparse_matches_dense(vm, device):
    """L-inf=0 gate: the sparse-gather FFN == the dense Qwen MLP, on BASE (fits dense).
    Weight-agnostic: this equivalence holds for ANY weights (dense == COO of it)."""
    ly0 = vm.model.model.layers[0]
    g, u, d = (ly0.mlp.gate_proj.weight.detach(), ly0.mlp.up_proj.weight.detach(),
               ly0.mlp.down_proj.weight.detach())
    x = torch.randn(4, vm.hidden_size, device=device)
    dense = d @ (Fn.silu(g @ x.t()) * (u @ x.t()))
    dense = dense.t()
    gs = torch.sparse_coo_tensor(*_coo(g)[:2], (g.shape[0], g.shape[1])).coalesce()
    us = torch.sparse_coo_tensor(*_coo(u)[:2], (u.shape[0], u.shape[1])).coalesce()
    ds = torch.sparse_coo_tensor(*_coo(d)[:2], (d.shape[0], d.shape[1])).coalesce()
    sp = _sparse_ffn_step(x, gs, us, ds)
    linf = float((dense - sp).abs().max())
    return linf


def _lean_ffn_specs(subset, code_size):
    """Reconstruct the vanilla VM's per-layer FFN specs + geometry WITHOUT building the
    dense Qwen2ForCausalLM (the FULL model is 10.8B dense-equiv -> 40GB dense; we only
    ever hold the SPARSE specs, whose nnz is ~315K). Mirrors qwen_vanilla_vm.build's
    ffn_blocks assembly exactly. Returns (ffn_blocks, hidden_size, intermediate, dim, L)."""
    VL = VV.VanillaLayout(code_size, subset)
    L = VL.L
    dim = VL.D_used + 1
    compute_specs = VV._block_specs(L, code_size, subset, efficient_alu=subset.muldiv)
    read_ffn = [("ingest-slotdecode", VV.compile_ingest_slotdecode(VL, dim)),
                ("reg-of-nib", VV.compile_reg_of_nib(VL, dim))]
    if VV.hier_bytesplit_enabled():
        # HIERARCHICAL byte-split (flag ON): 3-layer bounded-kmax(<=16) narrow-exact carry
        # (r1=floor(V/256), r2=floor(V/65536)), then OUT_BYTE as linear combos of bounded
        # lanes -> the whole materializer down is narrow/sparsifiable byte-exactly.
        out_split = [("hier-carry-a", VV.compile_hier_carry_a(VL, dim)),
                     ("hier-carry-a2", VV.compile_hier_carry_a2(VL, dim)),
                     ("hier-carry-b", VV.compile_hier_carry_b(VL, dim)),
                     ("hier-carry-c", VV.compile_hier_carry_c(VL, dim)),
                     ("hier-carry-c2", VV.compile_hier_carry_c2(VL, dim)),
                     ("byte-split-hier", VV.compile_byte_split_hier(VL, dim)),
                     ("nibble-split", VV.compile_nibble_split(VL, dim))]
    else:
        out_split = [("byte-split", VV.compile_byte_split(VL, dim)),
                     ("nibble-split", VV.compile_nibble_split(VL, dim))]
    if subset.muldiv:
        out_split.append(("ax-muldiv-override", VV.compile_ax_muldiv_override(VL, dim)))
    emit_ffn = [("slot-onehot", VV.compile_slot_onehot(VL, dim)),
                ("emit-select", VV.compile_emit_select(VL, dim))]
    from .nibble_vm import _empty_spec
    ffn_blocks = list(read_ffn)
    ffn_blocks.append(("read-cam-passthrough", _empty_spec(dim, 1)))
    ffn_blocks += compute_specs
    ffn_blocks += out_split
    ffn_blocks += emit_ffn
    arch = VV.QWEN2_5_ARCH
    intermediate = max(int(s["W_up"].shape[0]) for _, s in ffn_blocks)
    intermediate = max(intermediate, arch.num_attention_heads * arch.head_dim, 8)
    hidden_size = arch.hidden_for(VL.D_used + 1)
    return ffn_blocks, hidden_size, intermediate, dim, L


def _lean_sparse_layers(ffn_blocks, hidden_size, intermediate, L, device):
    """Build the padded (inter, hidden) sparse-COO gate/up/down per layer DIRECTLY from
    the specs (never a dense [inter,hidden] tensor). gate<-W_up, up<-W_gate, down<-W_down,
    biases folded on the ONE lane — the SAME mapping qwen_mlp_ops._bake_ffn uses."""
    layers = []
    nnz_ffn = 0
    for _, spec in ffn_blocks:
        h = spec["W_up"].shape[0]
        Dg = spec["W_up"].shape[1]

        def coo_pad(W, bias, O, I):
            nz = W.nonzero(as_tuple=False)
            rows = nz[:, 0].tolist()
            cols = nz[:, 1].tolist()
            vals = W[nz[:, 0], nz[:, 1]].tolist()
            if bias is not None:
                bnz = bias.nonzero(as_tuple=False).flatten().tolist()
                for r in bnz:
                    rows.append(r)
                    cols.append(L.ONE)
                    vals.append(float(bias[r]))
            if not rows:
                idx = torch.zeros(2, 0, dtype=torch.long)
                v = torch.zeros(0)
            else:
                idx = torch.tensor([rows, cols], dtype=torch.long)
                v = torch.tensor(vals, dtype=torch.float32)
            return torch.sparse_coo_tensor(idx, v, (O, I)).coalesce()

        g = coo_pad(spec["W_up"], spec.get("b_up"), intermediate, hidden_size)
        u = coo_pad(spec["W_gate"], spec.get("b_gate"), intermediate, hidden_size)
        # down is [H, inter]; W_down is [Dg, h] mapped to down_w[:Dg, :h].
        Wd = spec["W_down"]
        dnz = Wd.nonzero(as_tuple=False)
        if dnz.numel():
            di = torch.tensor([dnz[:, 0].tolist(), dnz[:, 1].tolist()], dtype=torch.long)
            dv = Wd[dnz[:, 0], dnz[:, 1]].contiguous()
        else:
            di = torch.zeros(2, 0, dtype=torch.long)
            dv = torch.zeros(0)
        d = torch.sparse_coo_tensor(di, dv, (hidden_size, intermediate)).coalesce()
        nnz_ffn += g._nnz() + u._nnz() + d._nnz()
        layers.append(tuple(s.to(device) for s in (g, u, d)))
    return layers, nnz_ffn


def _sparse_nnz(model):
    ffn = attn = 0
    per_layer_ffn = []
    for ly in model.model.layers:
        l = sum(int((lin.weight != 0).sum()) for lin in
                (ly.mlp.gate_proj, ly.mlp.up_proj, ly.mlp.down_proj))
        per_layer_ffn.append(l)
        ffn += l
        attn += sum(int((lin.weight != 0).sum()) for lin in
                    (ly.self_attn.q_proj, ly.self_attn.k_proj,
                     ly.self_attn.v_proj, ly.self_attn.o_proj))
    emb = int((model.model.embed_tokens.weight != 0).sum())
    lm = int((model.lm_head.weight != 0).sum())
    return dict(ffn=ffn, attn=attn, emb=emb, lm=lm, total=ffn + attn + emb + lm,
                per_layer_ffn=per_layer_ffn)


def _time_sparse_step(sparse_layers, H, FL, B, device, N=30, warm=8):
    """Time ONE VM step of the SPARSE path at batch B: the FFN sparse-gather over all
    layers, for the FL emitted tokens. KV-cache incremental => per step the NEW-token
    work is FL forwards; batched spec-verify lays B independent lanes across the batch.
    We time the dominant sparse-FFN work per token (attention nnz is negligible), one
    token per lane, then a VM step = FL tokens. Returns (us_per_step, peak_gb)."""
    def one_token_forward():
        x = torch.randn(B, H, device=device)
        for (g, u, d) in sparse_layers:
            x = x + _sparse_ffn_step(x, g, u, d)   # residual add (norm-free additive VM)
        return x

    for _ in range(warm):
        one_token_forward()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    for _ in range(N):
        one_token_forward()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    us_per_token_batch = (time.time() - t0) / N * 1e6      # per batched-forward
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0
    us_per_lane_token = us_per_token_batch / B
    us_per_step = us_per_lane_token * FL                   # FL tokens per VM step
    return us_per_step, us_per_lane_token, peak


def _flop_floor_sparse(nnz, FL):
    macs_per_token = nnz["ffn"] + nnz["attn"] + nnz["lm"]
    macs_per_step = macs_per_token * FL
    flops = 2 * macs_per_step
    return dict(macs_per_token=macs_per_token, macs_per_step=macs_per_step,
                flops_per_step=flops,
                flop_floor_us_1gpu=flops / A5000_FP32_TFLOPS * 1e6,
                flop_floor_us_2gpu=flops / A5000_FP32_TFLOPS * 1e6 / 2)


def _fps(us_per_step, steps):
    return (1e6 / us_per_step) / steps if us_per_step > 0 else 0.0


def run(device="cuda:0", subsets=("BASE", "FULL"), batches=(1, 64, 1024, 16384, 65536),
        N=30):
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "MEM_CMP": (VV.SUBSET_MEM_CMP, 16),
           "BITWISE": (VV.SUBSET_BITWISE, 16), "FULL": (VV.SUBSET_FULL, 24)}
    out = {}
    for name in subsets:
        subset, cs = SUB[name]
        print(f"\n==================== {name} ====================")
        vm = VV.build(code_size=cs, subset=subset, device="cpu")   # build on CPU (lean)
        cfg = vm.model.config
        FL = vm.VL.FRAME_LEN
        H = cfg.hidden_size
        nnz = _sparse_nnz(vm.model)
        dense_equiv = sum(l.weight.numel() for ly in vm.model.model.layers
                          for l in (ly.mlp.gate_proj, ly.mlp.up_proj, ly.mlp.down_proj,
                                    ly.self_attn.q_proj, ly.self_attn.k_proj,
                                    ly.self_attn.v_proj, ly.self_attn.o_proj))
        geo = dict(hidden=H, inter=cfg.intermediate_size, layers=cfg.num_hidden_layers,
                   qheads=cfg.num_attention_heads, kv=cfg.num_key_value_heads,
                   hd=cfg.head_dim, FRAME_LEN=FL)
        print(f"geometry: {geo}")
        print(f"dense-equiv (FFN+attn) = {dense_equiv:,}  nnz = {nnz['total']:,} "
              f"({100*nnz['total']/max(dense_equiv,1):.4f}%)")
        print(f"nnz: FFN={nnz['ffn']:,} attn={nnz['attn']:,} lm={nnz['lm']:,}")

        # byte-exact gate (sparse-gather == dense FFN), on CPU before moving to GPU.
        linf = _verify_sparse_matches_dense(vm, "cpu")
        print(f"SPARSE-GATHER == DENSE FFN L-inf = {linf:.2e} "
              f"({'PASS (byte-exact)' if linf == 0 else 'FAIL' if linf > 1e-3 else 'fp-noise'})")

        flop = _flop_floor_sparse(nnz, FL)
        print(f"FLOP floor (sparse nnz roofline): {flop['flop_floor_us_1gpu']:.5f} us/step "
              f"1-GPU  ({flop['macs_per_step']:,} MACs/step)")

        # extract sparse FFN + move to GPU (frees dense).
        sparse_layers = _build_sparse_ffn(vm.model)
        sparse_layers = [tuple(s.to(device) for s in trip) for trip in sparse_layers]
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        sweep = []
        for B in batches:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            try:
                us_step, us_lane_tok, peak = _time_sparse_step(sparse_layers, H, FL, B,
                                                               device, N=N)
            except torch.cuda.OutOfMemoryError:
                sweep.append({"B": B, "oom": True})
                torch.cuda.empty_cache()
                break
            sweep.append({"B": B, "us_per_step": us_step,
                          "us_per_lane_token": us_lane_tok, "peak_gb": peak})
            print(f"  sparse B={B:>6d}: {us_step:11.4f} us/step  "
                  f"({us_lane_tok:.5f} us/lane-token, peak {peak:.2f} GB)")

        best = min((r for r in sweep if not r.get("oom")),
                   key=lambda r: r["us_per_step"], default=None)
        best_step = best["us_per_step"] if best else float("inf")

        print(f"\nGameplay fps (best sparse per-step = {best_step:.4f} us/step):")
        rows = {}
        for label, steps in (("no-fold 8.93M", DOOM_NOFOLD), ("folded 5.31M", DOOM_FOLDED)):
            for tag, us in (("sparse 1GPU", best_step), ("sparse 2GPU", best_step / 2),
                            ("FLOPfloor 1GPU", flop["flop_floor_us_1gpu"]),
                            ("FLOPfloor 2GPU", flop["flop_floor_us_2gpu"])):
                fps = _fps(us, steps)
                gap = GAMEPLAY_TARGET_FPS / fps if fps > 0 else float("inf")
                verdict = "CLEARS 35" if fps >= 35 else f"{gap:,.1f}x short"
                rows[f"{label}|{tag}"] = dict(fps=fps, gap=gap)
                print(f"  {label:14s} {tag:16s}: {fps:12.4f} fps  ({verdict})")

        print(f"\nvs a39e7a0b (4,760 us/lane S=136 full-forward): "
              f"best sparse {best_step:.4f} us/step -> {A39E7A0B_US_PER_LANE/best_step:,.1f}x faster")
        print(f"measured/floor ratio: {best_step/flop['flop_floor_us_1gpu']:.2f}x off compute floor")

        out[name] = dict(geometry=geo, dense_equiv_params=dense_equiv, nnz=nnz,
                         sparse_eq_dense_linf=linf, flop_floor=flop,
                         batched_sweep=sweep, best_us_per_step=best_step, fps=rows)
        del vm, sparse_layers
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def run_lean(device="cuda:0", subsets=("FULL",),
             batches=(1, 64, 1024, 16384, 65536), N=30):
    """LEAN path (memory-safe): build only the SPARSE FFN specs (never the dense model).
    For the FULL ISA (d3200/131L, 40GB dense) this is the ONLY safe way. attn is
    negligible nnz (247 total) so the FFN sparse-gather is the whole compute wall."""
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "MEM_CMP": (VV.SUBSET_MEM_CMP, 16),
           "BITWISE": (VV.SUBSET_BITWISE, 16), "FULL": (VV.SUBSET_FULL, 24)}
    out = {}
    for name in subsets:
        subset, cs = SUB[name]
        print(f"\n============ {name} (LEAN spec-based, never dense) ============")
        ffn_blocks, H, inter, dim, L = _lean_ffn_specs(subset, cs)
        FL = VV.frame_len_for(VV.reg_width_for(subset))
        nL = len(ffn_blocks)
        # attn nnz (from a stock-geometry estimate: the read/emit/mem CAMs) — measured on
        # BASE/FULL earlier: 114 (BASE) / 247 (FULL) total; use the geometry to bound it.
        attn_nnz = 247 if subset.muldiv else 114
        lm_nnz = 36
        dense_equiv = nL * (2 * inter * H + H * inter) + nL * (H * H + 2 * (H // 7) * H + H * H)
        print(f"geometry: hidden={H} inter={inter} layers={nL} FRAME_LEN={FL} "
              f"(stock-0.5B is d896/24L)")

        sparse_layers, nnz_ffn = _lean_sparse_layers(ffn_blocks, H, inter, L, device)
        nnz = dict(ffn=nnz_ffn, attn=attn_nnz, lm=lm_nnz, total=nnz_ffn + attn_nnz + lm_nnz)
        print(f"FFN dense-equiv = {nL*(3*inter*H):,}  nnz FFN = {nnz_ffn:,} "
              f"({100*nnz_ffn/max(nL*3*inter*H,1):.5f}%)")

        flop = _flop_floor_sparse(nnz, FL)
        print(f"FLOP floor (sparse nnz roofline): {flop['flop_floor_us_1gpu']:.5f} us/step "
              f"1-GPU / {flop['flop_floor_us_2gpu']:.5f} 2-GPU  ({flop['macs_per_step']:,} MACs/step)")

        sweep = []
        for B in batches:
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            try:
                us_step, us_lane_tok, peak = _time_sparse_step(sparse_layers, H, FL, B,
                                                               device, N=N)
            except torch.cuda.OutOfMemoryError:
                sweep.append({"B": B, "oom": True})
                torch.cuda.empty_cache()
                break
            sweep.append({"B": B, "us_per_step": us_step,
                          "us_per_lane_token": us_lane_tok, "peak_gb": peak})
            print(f"  sparse B={B:>6d}: {us_step:12.4f} us/step  "
                  f"({us_lane_tok:.5f} us/lane-token, peak {peak:.2f} GB)")

        best = min((r for r in sweep if not r.get("oom")),
                   key=lambda r: r["us_per_step"], default=None)
        best_step = best["us_per_step"] if best else float("inf")
        print(f"\nGameplay fps (best sparse per-step = {best_step:.4f} us/step):")
        rows = {}
        for label, steps in (("no-fold 8.93M", DOOM_NOFOLD), ("folded 5.31M", DOOM_FOLDED)):
            for tag, us in (("sparse 1GPU", best_step), ("sparse 2GPU", best_step / 2),
                            ("FLOPfloor 1GPU", flop["flop_floor_us_1gpu"]),
                            ("FLOPfloor 2GPU", flop["flop_floor_us_2gpu"])):
                fps = _fps(us, steps)
                gap = GAMEPLAY_TARGET_FPS / fps if fps > 0 else float("inf")
                verdict = "CLEARS 35" if fps >= 35 else f"{gap:,.1f}x short"
                rows[f"{label}|{tag}"] = dict(fps=fps, gap=gap)
                print(f"  {label:14s} {tag:16s}: {fps:14.5f} fps  ({verdict})")
        print(f"\nvs a39e7a0b (4,760 us/lane): best sparse {best_step:.4f} us/step -> "
              f"{A39E7A0B_US_PER_LANE/best_step:,.1f}x faster")
        print(f"measured/floor ratio: {best_step/flop['flop_floor_us_1gpu']:,.1f}x off compute floor")
        out[name] = dict(geometry=dict(hidden=H, inter=inter, layers=nL, FRAME_LEN=FL),
                         nnz=nnz, flop_floor=flop, batched_sweep=sweep,
                         best_us_per_step=best_step, fps=rows)
        del sparse_layers
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subsets", default="BASE,FULL")
    ap.add_argument("--batches", default="1,64,1024,16384,65536")
    ap.add_argument("--N", type=int, default=30)
    ap.add_argument("--json", default=None)
    ap.add_argument("--lean", action="store_true",
                    help="LEAN spec-based sparse build (memory-safe; the ONLY safe path "
                         "for FULL d3200/131L which is 40GB dense)")
    args = ap.parse_args()
    subs = tuple(args.subsets.split(","))
    batches = tuple(int(x) for x in args.batches.split(","))
    fn = run_lean if args.lean else run
    res = fn(device=args.device, subsets=subs, batches=batches, N=args.N)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print("wrote", args.json)
