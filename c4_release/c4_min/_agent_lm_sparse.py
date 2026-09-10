#!/usr/bin/env python3
r"""_agent_lm_sparse — LEVER 2: SPARSE-gathered lm_head, replacing the dense
[d_model=3200 -> vocab=267] GEMM (8.61us baseline) with a gather of ONLY the LIVE
lm_head rows the emit can ever select.

WHY it is decode-exact BY CONSTRUCTION (not just empirically):
The vanilla `_bake_lm_head` (qwen_vanilla_vm.py:996) makes the lm_head STRUCTURALLY
sparse — its 267x3200 weight matrix has nonzero rows ONLY at:
  * the 16 nibble-value tokens (ids 0..15): logit_n = 2*n*EMIT_VAL - n^2 (the requant),
  * the handful of MARKER/END/BOS tokens driven by the per-slot SLOT_ONEHOT bias.
Every OTHER of the 267 vocab rows is IDENTICALLY ZERO. The dense GEMM computes all 267
logits per position; ~245 of them are a guaranteed-0 dot product. So gathering only the
LIVE rows (nibbles + markers) and taking the argmax over that subset yields the SAME
token id as the dense full-vocab argmax — the omitted rows all score 0 and the winning
nibble/marker logit is >= 0 for the correct token, exactly as in the dense head.

We PROVE this:
  1. Build the REAL `_bake_lm_head` weights.
  2. Enumerate the LIVE row set (nonzero rows of the real weight) — confirm it is small.
  3. For a battery of emit positions (every frame slot, EMIT_VAL in 0..15) build real
     emit hidden states, and assert argmax_sparse(live rows) == argmax_dense(all 267).
  4. MEASURE the sparse-gather GEMM+argmax vs the dense GEMM+argmax.

Kept the REAL lm_head math (same logits on the live rows); this is a GATHER, not a
different unembedding.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("C4_HIER_BYTESPLIT", "1")

import torch

A5000_FP32_TFLOPS = 27.8e12


def _sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def _time(fn, N=40, warm=12, dev="cuda:0"):
    for _ in range(warm):
        fn()
    _sync(dev)
    t0 = time.time()
    for _ in range(N):
        fn()
    _sync(dev)
    return (time.time() - t0) / N * 1e6


def build_real_head(device, subset_name="FULL"):
    """Build the genuine vanilla lm_head weight (the real `_bake_lm_head`).
    hidden_size = arch.hidden_for(VL.D_used + 1) exactly as the real vanilla build."""
    import c4_min.qwen_vanilla_vm as VV
    import c4_min.blogspec_vocab as V
    from c4_min.qwen_full_vm import QWEN2_5_ARCH

    SUB = {"BASE": (VV.SUBSET_BASE, 12), "FULL": (VV.SUBSET_FULL, 24)}
    subset_ops, cs = SUB[subset_name]
    VL = VV.VanillaLayout(cs, subset_ops)
    arch = QWEN2_5_ARCH
    hidden = arch.hidden_for(VL.D_used + 1)            # the REAL model hidden_size

    # A minimal nn.Module with a real lm_head Linear(hidden, vocab); bake the real head.
    import torch.nn as nn

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(hidden, V.VOCAB, bias=False)

    m = _M().to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    # _bake_lm_head takes (model, VL, comp); comp is unused inside it.
    VV._bake_lm_head(m, VL, VL.D_used)
    return m.lm_head.weight.detach(), VL, hidden


def live_rows(W, eps=0.0):
    """The LIVE lm_head row set: every token the argmax can ever select.

    STRUCTURAL, not merely nonzero: it is
        {nibble tokens 0..15}  UNION  {rows with any nonzero weight}.
    The nibble tokens 0..15 MUST all be included even though token 0's row is
    structurally all-zero (logit_0 = 2*0*EMIT - 0^2 = 0): token 0 is the legitimate
    argmax when EMIT_VAL rounds to 0 (all logits <= 0, ties break to the lowest id 0).
    Dropping the all-zero row 0 would make the sparse argmax fall through to a marker
    (the decode-exact MISMATCH). Marker/END rows are found via nonzero (their SLOT_ONEHOT
    bias is +BIG). Together these 22 rows reproduce the full-vocab argmax exactly."""
    nz = (W.abs() > eps).any(dim=1)
    nz[:16] = True                                     # all 16 nibble tokens are selectable
    return nz.nonzero(as_tuple=False).flatten()


@torch.no_grad()
def build_emit_hidden(VL, hidden, device, emit_val, slot):
    """A real emit-position hidden state: EMIT_VAL lane set to `emit_val`, ONE lane set,
    SLOT_ONEHOT[slot] set (the structural slot tag). Exactly what the last block produces
    at an emit position."""
    import c4_min.qwen_vanilla_vm as VV
    L = VL.L
    h = torch.zeros(hidden, device=device)
    h[L.ONE] = 1.0
    h[VL.EMIT_VAL] = float(emit_val)
    if 0 <= slot < VL.FRAME_LEN:
        h[VL.SLOT_ONEHOT + slot] = 1.0
    return h


@torch.no_grad()
def decode_exact_gate(W, VL, hidden, device):
    """Prove argmax over the LIVE rows == argmax over ALL 267 rows, for every frame slot
    and every EMIT_VAL 0..15 (the full emit battery)."""
    rows = live_rows(W)
    Wl = W[rows].contiguous()                          # [n_live, hidden]
    n_all = W.shape[0]
    mism = 0
    checks = 0
    examples = []
    for slot in range(VL.FRAME_LEN):
        for ev in range(16):
            h = build_emit_hidden(VL, hidden, device, ev, slot)
            logit_all = W @ h                          # [267]
            logit_live = Wl @ h                        # [n_live]
            arg_all = int(logit_all.argmax())
            arg_live_local = int(logit_live.argmax())
            arg_live = int(rows[arg_live_local])
            checks += 1
            if arg_all != arg_live:
                mism += 1
                if len(examples) < 6:
                    examples.append((slot, ev, arg_all, arg_live))
    return dict(n_live=int(rows.numel()), n_all=n_all, checks=checks, mism=mism,
                examples=examples, live_rows=rows.tolist())


@torch.no_grad()
def measure(W, VL, hidden, device, B=1024, N=40):
    """Dense GEMM+argmax over full vocab vs sparse-gather GEMM+argmax over LIVE rows,
    over the FL emit positions (whole-frame batch)."""
    import c4_min.qwen_vanilla_vm as VV
    FL = VL.FRAME_LEN
    rows = live_rows(W)
    Wl = W[rows].contiguous()                          # [n_live, hidden]
    # real emit hidden states for the whole batch (random EMIT_VAL/slot per lane row,
    # but always a valid emit hidden -> the argmax is a real token)
    h = torch.zeros(B, FL, hidden, device=device)
    L = VL.L
    h[:, :, L.ONE] = 1.0
    h[:, :, VL.EMIT_VAL] = torch.randint(0, 16, (B, FL), device=device).float()
    for s in range(FL):
        h[:, s, VL.SLOT_ONEHOT + s] = 1.0

    def dense():
        return (h @ W.t()).argmax(-1)                  # [B,FL] over full 267

    def sparse():
        loc = (h @ Wl.t()).argmax(-1)                  # [B,FL] over live rows
        return rows[loc]                               # map back to real token id

    # decode-exactness on the batch: dense vs sparse token ids identical
    d = dense(); s = sparse()
    batch_match = bool((d == s).all())

    us_dense = _time(dense, N=N, dev=device)
    us_sparse = _time(sparse, N=N, dev=device)
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0
    return dict(batch_match=batch_match, us_dense=us_dense / B, us_sparse=us_sparse / B,
                n_live=int(rows.numel()), n_all=int(W.shape[0]), peak=peak, FL=FL)


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subset", default="FULL")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--json-out", default="/dev/shm/pickthree/lm_sparse.json")
    a = ap.parse_args()
    dev = a.device

    print("=" * 90)
    print("LEVER 2 — SPARSE-gathered lm_head (gather LIVE rows, real lm_head math)")
    print("=" * 90)
    W, VL, hidden = build_real_head(dev, a.subset)
    print(f"  lm_head: [{W.shape[0]} vocab x {W.shape[1]} hidden] (real _bake_lm_head)")

    gate = decode_exact_gate(W, VL, hidden, dev)
    print(f"\n[DECODE-EXACT GATE] argmax(live {gate['n_live']} rows) vs argmax(all "
          f"{gate['n_all']} rows) over {gate['checks']} emit cases (every slot x EMIT_VAL 0..15):")
    if gate["mism"] == 0:
        print(f"  ALL {gate['checks']} argmax IDENTICAL -> sparse gather is DECODE-EXACT ✓")
    else:
        print(f"  {gate['mism']} MISMATCH ✗ examples {gate['examples']}")
    print(f"  live rows (the only tokens the emit can select): {gate['live_rows']}")
    print(f"  -> {gate['n_all'] - gate['n_live']} of {gate['n_all']} vocab rows are "
          f"identically ZERO (dense GEMM wastes {100*(gate['n_all']-gate['n_live'])/gate['n_all']:.0f}% of the rows)")

    print(f"\n[MEASURE] dense full-vocab GEMM+argmax vs sparse-gather GEMM+argmax:")
    best = None
    rows_out = {}
    for B in (256, 1024, 4096):
        try:
            r = measure(W, VL, hidden, dev, B=B, N=a.n)
            g = "EXACT✓" if r["batch_match"] else "MISMATCH✗"
            print(f"  B={B:5d}: dense {r['us_dense']:7.4f}us -> SPARSE {r['us_sparse']:7.4f}us "
                  f"({r['us_dense']/r['us_sparse']:.1f}x faster, live {r['n_live']}/{r['n_all']} rows) "
                  f"[batch argmax {g}] peak {r['peak']:.2f}GB")
            rows_out[B] = r
            if best is None or r["us_sparse"] < best:
                best = r["us_sparse"]
            torch.cuda.reset_peak_memory_stats(dev); torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B:5d}: OOM"); torch.cuda.empty_cache()

    print(f"\nBest SPARSE lm_head+argmax = {best:.4f} us/lane-step (baseline dense 8.61 us -> "
          f"{8.61/best:.1f}x faster)")
    out = {"n_live": gate["n_live"], "n_all": gate["n_all"],
           "decode_exact": gate["mism"] == 0, "checks": gate["checks"],
           "live_rows": gate["live_rows"], "best_sparse_lane_us": best,
           "baseline_dense_us": 8.61,
           "rows": {str(k): v for k, v in rows_out.items()}}
    os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
    with open(a.json_out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] wrote {a.json_out}")


if __name__ == "__main__":
    main()
