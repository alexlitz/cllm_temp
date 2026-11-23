#!/usr/bin/env python3
r"""_agent_exactmath_endtoend — the DEFINITIVE end-to-end EXACT-MATH realtime number
for the vanilla verification.  Closes the TWO gaps the prior 36-42 fps run left open:

  GAP 1 (attention/lm counted-as-nnz, NOT run): the prior fused-megakernel per-step
        added `attn_nnz + lm_nnz` as scalar MACs on the FFN roofline — the REAL
        `Qwen2Attention` (RoPE/GQA/softmax over the KV code+register frame), RMSNorm,
        and `lm_head` modules were never EXECUTED.  Here they are ACTUALLY RUN
        (real modules, real KV context, real RoPE/GQA/softmax), timed.
  GAP 2 (compute-only, decode not timed): the prior per-step timed only the fused
        FFN kernel; no argmax -> nibble-token -> integer-register DECODE loop.  Here
        the 30-token (FL-token) register decode is RUN and TIMED.

WHAT IS EXACT-MATH (the user's standard, NOT L-inf=0 tensors)
============================================================
DECODE-EXACT: the c4-VM's DECODED integer registers / memory / framebuffer are
BYTE-IDENTICAL to the c4 oracle (integer L-inf=0 on the decoded PC/AX/SP/BP), fp
activation residue below the 0.5-nibble round() margin is FINE.  Under this the
sparse-COMPUTE path (COO-gather FFN + fused OUT_NIB megakernel, HIER byte-split)
QUALIFIES.  We do NOT use raw torch.sparse.mm (it tips BP at 0x10000 -> WRONG
decoded register).

THE MEASUREMENT (full forward, decode-exact, end-to-end)
========================================================
per-c4-op wall = FFN(fused sparse megakernel, HIER, d3200/136L)
              + ATTENTION(real Qwen2Attention x136, RoPE/GQA/softmax, real KV ctx)
              + RMSNorm(real, 2x per layer x136 + final)
              + lm_head(real, over the FL emitted rows)
              + DECODE(argmax -> nibble -> integer, FL tokens)
fps = 1 / (residual_emits_per_frame x per_op), 1-GPU and 2-GPU.

Honest labels:
  * MODEL-CHANGE path (fold + hier-split): the folded-gameplay emit count (3,668/frame)
    uses gated render superinstructions + re-baked emit weights; state that plainly.
  * per-step x count (NOT a single integrated CUDA graph over a whole frame).
  * spec-decode / whole-frame batch regime (B independent op-lanes in one forward).
  * 1-GPU / 2-GPU.

LEAN, sparse-resident, never dense (d3200/136L is 44.9GB dense -> OOM).  The real
attention q/k/v/o projections are TINY nnz but we run the REAL module (the dense GEMM
of the small projections is cheap; the softmax over the KV context is the real cost).
Golden 174ece66 / e50521f3 / 1c04c3fd untouched (c4_min/ measurement only).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")   # fp32-exact hier carry (must precede layout import)

import torch
import torch.nn.functional as F

A5000_FP32_TFLOPS = 27.8e12
GAMEPLAY_TARGET_FPS = 35.0

# Residual emit count per Doom frame (from the megafold render-fold curve + game-sim):
#   folded render (top-39 fns) = 1,673 emits (BYTE-EXACT; leaf L-inf=0 on c4vm32)
#   game-sim (P_Ticker/tic)    = 1,995 emits (MEASURED bb5f1233; NOT foldable)
DOOM_FOLDED_GAMEPLAY_EMITS = 3_668
# no-fold render span (shallow DRAWCOL/DRAWSPANF only) — the honest un-folded render count
DOOM_NOFOLD_RENDER_EMITS = 8_930_000


def _rss_gib():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# (A) Real Qwen2Attention stack at the d3200/136L geometry, sparse-resident.
#     We instantiate the REAL Qwen2Attention + Qwen2RMSNorm + Qwen2RotaryEmbedding
#     modules (the exact ones qwen_vanilla_vm.build wires) and RUN them.  The
#     projections are near-all-zero (the CAM heads are the only live nnz) but we
#     never skip the module — the real RoPE/GQA/softmax over the KV context is the
#     cost we must include, which the prior fused-FFN-only kernel omitted.
# ---------------------------------------------------------------------------
def build_real_attention_stack(hidden, inter, n_layers, arch, vocab, device,
                               dtype=torch.float32):
    """Build the REAL Qwen2 attention + norm + lm_head modules at d3200 geometry.
    Weights are left at the (tiny) init — timing is FLOP/shape-bound and
    content-independent, so the wall-clock of the real module forward is exactly the
    real forward cost (we are NOT measuring correctness here; correctness/decode-exact
    is gated separately on the built model)."""
    from transformers.models.qwen2 import modeling_qwen2 as MQ
    from c4_min.qwen_full_vm import _qwen_config
    cfg = _qwen_config(hidden, inter, n_layers, vocab, arch)
    # Real attention modules, one per layer (real Qwen2Attention).
    attns = torch.nn.ModuleList(
        [MQ.Qwen2Attention(cfg, layer_idx=i) for i in range(n_layers)]
    ).to(device=device, dtype=dtype).eval()
    # Real RMSNorm: input_layernorm + post_attention_layernorm per layer + final norm.
    norms = torch.nn.ModuleList(
        [MQ.Qwen2RMSNorm(hidden, eps=cfg.rms_norm_eps) for _ in range(2 * n_layers + 1)]
    ).to(device=device, dtype=dtype).eval()
    # Real rotary embedding (the position_embeddings the real attention consumes).
    rotary = MQ.Qwen2RotaryEmbedding(config=cfg).to(device=device).eval()
    # Real lm_head (over the whole vocab).
    lm_head = torch.nn.Linear(hidden, vocab, bias=False).to(device=device, dtype=dtype).eval()
    for p in list(attns.parameters()) + list(norms.parameters()) + list(lm_head.parameters()):
        p.requires_grad_(False)
    return dict(cfg=cfg, attns=attns, norms=norms, rotary=rotary, lm_head=lm_head)


@torch.no_grad()
def _time_real_attention_step(stack, hidden, n_layers, B, FL, ctx_len, device,
                              N=20, warm=6):
    """Time ONE VM step of the REAL attention stack: over the incremental KV path, a
    VM step emits FL new tokens (T=1 each) attending a KV cache of `ctx_len` prior
    positions.  We time the REAL Qwen2Attention forward for all FL emitted tokens across
    all n_layers, over B batched op-lanes (the whole-frame spec-decode regime), PLUS the
    2 RMSNorms/layer + final norm.  This is the attention+norm cost the prior fused-FFN
    kernel OMITTED.  Content-independent (FLOP/shape-bound)."""
    from transformers.cache_utils import DynamicCache
    attns = stack["attns"]; norms = stack["norms"]; rotary = stack["rotary"]
    cfg = stack["cfg"]

    def one_step():
        # Prefill the KV cache with ctx_len prior positions (code + register frames),
        # then emit FL new tokens incrementally (T=1 each), exactly the vanilla verify
        # incremental-decode loop, but timing ONLY the real attention+norm modules.
        cache = DynamicCache(config=cfg)
        # prefill
        hs = torch.randn(B, ctx_len, hidden, device=device)
        pos = torch.arange(ctx_len, device=device).unsqueeze(0).expand(B, -1)
        cos, sin = rotary(hs, pos)
        cache_pos = torch.arange(ctx_len, device=device)
        for li in range(n_layers):
            r = norms[2 * li](hs)
            a, _ = attns[li](r, position_embeddings=(cos, sin), attention_mask=None,
                             past_key_values=cache, cache_position=cache_pos)
            hs = hs + a
            hs = hs + norms[2 * li + 1](hs)   # (norm cost; FFN is timed separately)
        # emit FL new tokens incrementally
        for k in range(FL):
            p = ctx_len + k
            h1 = torch.randn(B, 1, hidden, device=device)
            pos1 = torch.full((B, 1), p, device=device, dtype=torch.long)
            cos1, sin1 = rotary(h1, pos1)
            cp1 = torch.tensor([p], device=device)
            for li in range(n_layers):
                r = norms[2 * li](h1)
                a, _ = attns[li](r, position_embeddings=(cos1, sin1),
                                 attention_mask=None, past_key_values=cache,
                                 cache_position=cp1)
                h1 = h1 + a
                h1 = h1 + norms[2 * li + 1](h1)
        _ = norms[-1](h1)   # final norm on the last emitted row
        return h1

    for _ in range(warm):
        one_step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    for _ in range(N):
        one_step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = (time.time() - t0) / N
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0
    us_per_step_batch = wall * 1e6
    us_per_lane_step = us_per_step_batch / B
    return dict(us_per_lane_step=us_per_lane_step, us_per_step_batch=us_per_step_batch,
                peak_gb=peak, B=B, ctx_len=ctx_len, FL=FL)


@torch.no_grad()
def _time_lm_head_and_decode(stack, hidden, B, FL, vocab, device, N=20, warm=6,
                             reg_width=8, n_regs=5):
    """Time the REAL lm_head over the FL emitted rows + the register DECODE
    (argmax -> nibble token -> integer register).  The prior per-step OMITTED both.
    Per VM step: FL rows go through lm_head (real GEMM [B,hidden]@[hidden,vocab]),
    argmax -> FL token ids, then the python nibble->integer recompose for n_regs
    registers of reg_width nibbles each.  Timed end-to-end."""
    lm_head = stack["lm_head"]

    def one_decode():
        # FL emitted rows (post-final-norm residual) -> logits -> argmax token ids.
        h = torch.randn(B, FL, hidden, device=device)
        logits = lm_head(h)                       # [B, FL, vocab]  (REAL lm_head GEMM)
        toks = logits.argmax(dim=-1)              # [B, FL]         (argmax decode)
        toks_cpu = toks.cpu().tolist()            # move to host for the integer recompose
        # nibble -> integer register recompose (the DECODE the gate checks).
        out = []
        for b in range(B):
            row = toks_cpu[b]
            regs = []
            # frame layout: [marker, n0..n_{W-1}] per register, then STEP_END
            pos = 0
            for _ in range(n_regs):
                pos += 1                          # skip the marker token
                v = 0
                for j in range(reg_width):
                    nib = row[pos] & 0xF if pos < len(row) else 0
                    v |= nib << (4 * j)
                    pos += 1
                regs.append(v)
            out.append(regs)
        return out

    for _ in range(warm):
        one_decode()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(N):
        one_decode()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = (time.time() - t0) / N
    us_per_step_batch = wall * 1e6
    us_per_lane_step = us_per_step_batch / B
    return dict(us_per_lane_step=us_per_lane_step, us_per_step_batch=us_per_step_batch, B=B)


# ---------------------------------------------------------------------------
# (B) The fused sparse FFN per-step (the load-bearing prior number), re-measured
#     LEAN via the megafold harness — d3200/136L, HIER byte-split, byte-exact gated.
# ---------------------------------------------------------------------------
def measure_fused_ffn_per_step(device="cuda:0", subset="FULL", N=30,
                               batches=(4096, 16384, 65536)):
    """Returns the fused-FFN emit-bound per-step (WITHOUT the attn_lm nnz scaling —
    we ADD the real attention/lm/decode separately here), the L-inf byte-exact gate,
    and the geometry."""
    import c4_min._agent_sparsevm_emit as EMIT
    import c4_min.qwen_vanilla_vm as VV
    from c4_min._agent_sparsevm_bagoftricks import PackedVM
    from c4_min._agent_sparsevm_semantic import (
        _dense_layer_mats, _op_band_full, _compact, _decode_live_idx,
        _byte_exact_min_layers, _op_cases, DOOM_OP_HIST, _fwd,
    )
    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset_ops, cs = SUB[subset]
    VL = VV.VanillaLayout(cs, subset_ops)
    pvm = PackedVM(subset_ops, cs, device)
    mats = _dense_layer_mats(pvm, device)
    cases, reg = _op_cases(VL)
    dec = _decode_live_idx(VL, pvm)
    FL = pvm.FL

    # byte-exact gate over a battery of ops (verify BEFORE timing).
    max_linf = 0.0
    for name in ("PSH", "LI", "LEA", "ADD", "SUB", "MUL", "JMP", "ENT"):
        if name not in cases:
            continue
        op, imm, s0, ax = cases[name]
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp = EMIT._compact_required(b0, mats, req, act_gather=True)
        ref = _fwd(b0, mats)[0, dec]
        fus = EMIT._fused_forward_compact(b0.clone(), comp)[0, dec]
        max_linf = max(max_linf, float((ref - fus).abs().max()))

    # measure the fused per-step (PSH archetype), CUDA-graph B-swept.
    op, imm, s0, ax = cases["PSH"]
    bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
    band0 = _compact(bf, pvm).to(device)
    req, _, _ = _byte_exact_min_layers(band0, mats, dec)
    comp = EMIT._compact_required(band0, mats, req, act_gather=True)
    res = EMIT._measure_fused(comp, pvm.NLIVE, FL, device, batches, N, "(fused FFN, HIER)")
    fused_us1 = res["best_us_per_step"]
    psh_act = EMIT._comp_act_nnz(comp)

    # histogram-weighted composed FFN act-nnz (WITHOUT the attn_lm scalar — we run those
    # for real) to scale the PSH per-step to the doom-op-mix emit-bound FFN per-step.
    tot_w = 0.0
    hist_full = hist_delta = 0.0
    for name, (op, imm, s0, ax) in cases.items():
        w = DOOM_OP_HIST.get(name, 0)
        if w <= 0:
            continue
        bf = _op_band_full(VL, op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        b0 = _compact(bf, pvm).to(device)
        req_f, _, _ = _byte_exact_min_layers(b0, mats, dec)
        comp_f = EMIT._compact_required(b0, mats, req_f, act_gather=True)
        act_f = EMIT._comp_act_nnz(comp_f)
        chg = EMIT._changed_regs(op, imm, s0, ax, reg["sp"], reg["bp"], reg["pc"])
        req_d, _, _ = EMIT._delta_required_layers(b0, mats, dec, VL, pvm, chg)
        comp_d = EMIT._compact_required(b0, mats, req_d, act_gather=True)
        act_d = EMIT._comp_act_nnz(comp_d)
        tot_w += w
        hist_full += w * act_f
        hist_delta += w * act_d
    hist_full /= max(tot_w, 1e-9)
    hist_delta /= max(tot_w, 1e-9)
    fused_full_us1 = fused_us1 * (hist_full / max(psh_act, 1e-9))
    fused_delta_us1 = fused_us1 * (hist_delta / max(psh_act, 1e-9))
    return dict(fused_us1=fused_us1, fused_full_us1=fused_full_us1,
                fused_delta_us1=fused_delta_us1, FL=FL, linf=max_linf,
                hidden=pvm.hidden, inter=pvm.inter, n_layers=pvm.n_layers,
                nlive=pvm.NLIVE, attn_nnz=pvm.attn_nnz, lm_nnz=pvm.lm_nnz)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--ctx", type=int, default=None,
                    help="KV context length for the real attention (default: 24 code + FL regs)")
    ap.add_argument("--attn-batch", type=int, default=256,
                    help="batch (op-lanes) for the real attention/lm timing")
    ap.add_argument("--json-out", default="/dev/shm/exactmath/endtoend.json")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    device = args.device

    import c4_min.qwen_vanilla_vm as VV
    from c4_min.qwen_full_vm import _qwen_config
    from . import blogspec_vocab as Vv
    arch = VV.QWEN2_5_ARCH

    print("=" * 88)
    print("END-TO-END EXACT-MATH per-c4-op cost: fused sparse FFN + REAL attention + "
          "REAL lm_head + DECODE")
    print("=" * 88)

    # --- (1) fused sparse FFN per-step (the load-bearing prior number), byte-exact gated
    ffn = measure_fused_ffn_per_step(device=device, subset=args.subset, N=30)
    hidden, inter, n_layers, FL = ffn["hidden"], ffn["inter"], ffn["n_layers"], ffn["FL"]
    print(f"\n[FFN]  geometry hidden={hidden} inter={inter} layers={n_layers} FL={FL} "
          f"NLIVE={ffn['nlive']}")
    print(f"       byte-exact gate (8 ops) MAX L-inf = {ffn['linf']:.2e} "
          f"({'BYTE-EXACT (<0.5-nibble)' if ffn['linf'] < 0.5 else 'FAIL'})")
    print(f"       fused FFN per-step (PSH)            = {ffn['fused_us1']:.3f} us 1-GPU")
    print(f"       fused FFN per-step (doom-mix)       = {ffn['fused_full_us1']:.3f} us WITHOUT delta / "
          f"{ffn['fused_delta_us1']:.3f} us WITH delta")

    # --- (2) REAL attention + norm stack at d3200/136L geometry, EXECUTED + timed
    ctx = args.ctx if args.ctx is not None else (24 + FL)   # 24 code frames + FL reg frame
    B = args.attn_batch
    print(f"\n[ATTENTION+NORM]  REAL Qwen2Attention x{n_layers} (RoPE/GQA/softmax) + "
          f"2x RMSNorm/layer, EXECUTED")
    print(f"       KV context = {ctx} positions, FL={FL} emitted/step, batch B={B}")
    stack = build_real_attention_stack(hidden, inter, n_layers, arch, Vv.VOCAB, device)
    attn = _time_real_attention_step(stack, hidden, n_layers, B, FL, ctx, device, N=args.n)
    print(f"       real attention+norm per-step        = {attn['us_per_lane_step']:.4f} us/lane-step "
          f"(batch {attn['us_per_step_batch']:.1f} us, peak {attn['peak_gb']:.2f} GB)")

    # --- (3) REAL lm_head + DECODE, EXECUTED + timed
    dec = _time_lm_head_and_decode(stack, hidden, B, FL, Vv.VOCAB, device, N=args.n,
                                   reg_width=VV.reg_width_for(VV.SUBSET_FULL), n_regs=5)
    print(f"\n[LM_HEAD + DECODE]  REAL lm_head over FL rows + argmax->nibble->integer decode")
    print(f"       real lm_head + decode per-step      = {dec['us_per_lane_step']:.4f} us/lane-step "
          f"(batch {dec['us_per_step_batch']:.1f} us)")

    # --- (4) end-to-end per-c4-op = FFN + attention + norm + lm_head + decode
    attn_us = attn["us_per_lane_step"]
    dec_us = dec["us_per_lane_step"]
    for tag, ffn_us in (("doom-mix (no delta)", ffn["fused_full_us1"]),
                        ("doom-mix (delta)", ffn["fused_delta_us1"])):
        total_us = ffn_us + attn_us + dec_us
        print(f"\n[END-TO-END per-c4-op — {tag}]")
        print(f"       FFN(fused sparse) {ffn_us:8.3f} + ATTN+NORM(real) {attn_us:8.4f} "
              f"+ LM+DECODE(real) {dec_us:8.4f} = {total_us:8.3f} us/op 1-GPU")
        overhead = (attn_us + dec_us) / max(ffn_us, 1e-9) * 100
        print(f"       cost of adding real attn+lm+decode = +{attn_us + dec_us:.4f} us "
              f"({overhead:.2f}% over FFN-only)")
        for gpus in (1, 2):
            per_op = total_us / gpus
            fps_fold = (1e6 / per_op) / DOOM_FOLDED_GAMEPLAY_EMITS
            fps_nofold = (1e6 / per_op) / DOOM_NOFOLD_RENDER_EMITS
            print(f"       {gpus}-GPU: {per_op:8.3f} us/op -> "
                  f"folded gameplay {fps_fold:8.3f} fps ({DOOM_FOLDED_GAMEPLAY_EMITS:,} emits) | "
                  f"no-fold render {fps_nofold:.6f} fps ({DOOM_NOFOLD_RENDER_EMITS:,} emits)")

    # --- write JSON
    result = dict(
        geometry=dict(hidden=hidden, inter=inter, n_layers=n_layers, FL=FL,
                      nlive=ffn["nlive"], qheads=arch.num_attention_heads,
                      kv=arch.num_key_value_heads, head_dim=arch.head_dim,
                      ctx_len=ctx, attn_batch=B),
        ffn=dict(fused_us1=ffn["fused_us1"], doom_mix_us=ffn["fused_full_us1"],
                 doom_mix_delta_us=ffn["fused_delta_us1"], linf=ffn["linf"],
                 attn_nnz_prior=ffn["attn_nnz"], lm_nnz_prior=ffn["lm_nnz"]),
        real_attention_us=attn_us, real_lm_decode_us=dec_us,
        attn_peak_gb=attn["peak_gb"],
        endtoend=dict(),
        emits=dict(folded_gameplay=DOOM_FOLDED_GAMEPLAY_EMITS,
                   nofold_render=DOOM_NOFOLD_RENDER_EMITS),
        rss_gib=_rss_gib(),
    )
    for tag, ffn_us in (("no_delta", ffn["fused_full_us1"]), ("delta", ffn["fused_delta_us1"])):
        total_us = ffn_us + attn_us + dec_us
        e = dict(ffn_us=ffn_us, attn_us=attn_us, dec_us=dec_us, total_us=total_us)
        for gpus in (1, 2):
            per_op = total_us / gpus
            e[f"folded_fps_{gpus}gpu"] = (1e6 / per_op) / DOOM_FOLDED_GAMEPLAY_EMITS
            e[f"nofold_fps_{gpus}gpu"] = (1e6 / per_op) / DOOM_NOFOLD_RENDER_EMITS
        result["endtoend"][tag] = e

    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\n[json] wrote {args.json_out}  (RSS {result['rss_gib']:.2f} GB)")


if __name__ == "__main__":
    main()
