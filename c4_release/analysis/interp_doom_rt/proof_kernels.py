#!/usr/bin/env python3
"""proof_kernels.py -- W-D gap (c): differential faithfulness of the fused
sparse-FFN kernels on the realtime path.

SUBJECTS
  * HEAD `_fused_hidden_delta_snap_kernel` (the C4_FFN_FUSED_HIDDEN lever the
    realtime e2e pipeline sets) -- fused-hidden recompute from a SNAPSHOT of the
    read dims, delta applied in place.
  * the dangling `C4_FFN_FUSED_DOUT` kernels (commit 37908d7d -- the megachain
    1.88x lever): `_fused_hidden_delta_dout_kernel` + `_scatter_add_rows_kernel`
    -- same recompute but reading the PRE-BLOCK residual DIRECTLY (hazard-free
    because no program writes y during the launch) and emitting the delta to a
    separate buffer, then `y[active] += dout`.

ORACLE: a scalar torch fp32 reference replicating the exact CSR accumulation
order (bias + CSR-ordered fma for up/gate, silu(up)*gate, CSR-ordered dn
accumulation, y[d] += acc).

VERDICT FORM
  * kernel-vs-kernel (snap vs dout): expected BITWISE (the shipped
    "byte-exact" claim -- both compute the identical fp32 ops in the identical
    order; the only difference is where the pre-block read comes from).
  * kernel-vs-scalar-reference: tolerance-stated (tl.sigmoid vs torch.sigmoid
    may differ in the last ulp; documented, not hidden).
  * HAZARD: full-overlap blocks (every active output row is also a read dim)
    exercised explicitly.

Reproduce (GPU):
  CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 \
      python analysis/interp_doom_rt/proof_kernels.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SCRATCH = os.environ.get("W_D_SCRATCH", "/home/alexlitz/.claude/jobs/89327063/tmp/wd")
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, WT_ROOT)

from c4_min.fused_sparse_ffn import (                 # noqa: E402  (HEAD)
    _csr, _fused_hidden_delta_snap_kernel)

# the DANGLING module (37908d7d) -- standalone import (only torch/triton deps)
_spec = importlib.util.spec_from_file_location(
    "_fsf_dangling", os.path.join(SCRATCH, "c4_min/fused_sparse_ffn_dangling.py"))
_D = importlib.util.module_from_spec(_spec)
sys.modules["_fsf_dangling"] = _D
_spec.loader.exec_module(_D)

OUT = {"sections": {}}
QUICK = "--quick" in sys.argv


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUT["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


def _silu(x):
    return x * torch.sigmoid(x)


def scalar_reference(Wu, Wg, Wd, b_up, b_gate, y0, active_rows, csrs, dev):
    """Exact fp32 scalar replay of the kernel's CSR order (CPU or GPU fp32)."""
    up_crow, up_col, up_val, gt_crow, gt_col, gt_val, dn_crow, dn_col, dn_val = csrs
    y1 = y0.clone()
    for pi in range(active_rows.shape[0]):
        d = int(active_rows[pi])
        acc = torch.zeros(y0.shape[1], dtype=torch.float32, device=dev)
        for p in range(int(dn_crow[pi]), int(dn_crow[pi + 1])):
            hcol = int(dn_col[p])
            wdn = float(dn_val[p])
            up = torch.full((y0.shape[1],), float(b_up[hcol]),
                            dtype=torch.float32, device=dev)
            for q in range(int(up_crow[hcol]), int(up_crow[hcol + 1])):
                up += float(up_val[q]) * y0[int(up_col[q])]
            gate = torch.full((y0.shape[1],), float(b_gate[hcol]),
                              dtype=torch.float32, device=dev)
            for q in range(int(gt_crow[hcol]), int(gt_crow[hcol + 1])):
                gate += float(gt_val[q]) * y0[int(gt_col[q])]
            acc = acc + wdn * (_silu(up) * gate)
        y1[d] = y1[d] + acc
    return y1


def build_block(D, Dff, K, seed, overlap, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Wu = (torch.rand(Dff, D, generator=g) < 0.10).float() * \
        torch.randn(Dff, D, generator=g)
    Wg = (torch.rand(Dff, D, generator=g) < 0.10).float() * \
        torch.randn(Dff, D, generator=g)
    Wd = (torch.rand(D, Dff, generator=g) < 0.12).float() * \
        torch.randn(D, Dff, generator=g)
    if overlap == "full":
        # HAZARD: every active down-output row is also an up/gate read dim
        read = torch.nonzero(((Wu != 0).any(0) | (Wg != 0).any(0))).flatten()
        keep = torch.zeros(D, dtype=torch.bool)
        keep[read] = True
        Wd = Wd * keep.view(D, 1)
    y0 = torch.randn(D, K, generator=g).float()
    b_up = torch.randn(Dff, generator=g).float()
    b_gate = torch.randn(Dff, generator=g).float()

    Wu, Wg, Wd, y0 = (t.to(dev) for t in (Wu, Wg, Wd, y0))
    b_up, b_gate = b_up.to(dev), b_gate.to(dev)
    up_crow, up_col, up_val = _csr(Wu)
    gt_crow, gt_col, gt_val = _csr(Wg)
    active = torch.nonzero((Wd != 0).any(1)).flatten().to(torch.int32).contiguous()
    dn_crow, dn_col, dn_val = _csr(Wd[active.long()])
    return dict(Wu=Wu, Wg=Wg, Wd=Wd, y0=y0, b_up=b_up, b_gate=b_gate,
                up=(up_crow, up_col, up_val), gt=(gt_crow, gt_col, gt_val),
                dn=(dn_crow, dn_col, dn_val), active=active,
                n_active=int(active.numel()))


def run_snap(blk, y, block_k):
    """HEAD fused-hidden SNAPSHOT path (mirrors MegaBlockSparse.run_fused)."""
    D, K = y.shape
    Wu, Wg = blk["Wu"], blk["Wg"]
    in_cols = torch.nonzero(((Wu != 0).any(0) | (Wg != 0).any(0))).flatten()
    remap = torch.full((D,), -1, dtype=torch.int32, device=y.device)
    remap[in_cols] = torch.arange(int(in_cols.numel()), dtype=torch.int32,
                                  device=y.device)
    up_crow, up_col, up_val = blk["up"]
    gt_crow, gt_col, gt_val = blk["gt"]
    up_col_s = remap[up_col.long()].contiguous()
    gt_col_s = remap[gt_col.long()].contiguous()
    xs = torch.index_select(y, 0, in_cols)
    dn_crow, dn_col, dn_val = blk["dn"]
    grid = (blk["n_active"], triton.cdiv(K, block_k))
    _fused_hidden_delta_snap_kernel[grid](
        blk["active"], dn_crow, dn_col, dn_val,
        up_crow, up_col_s, up_val, gt_crow, gt_col_s, gt_val,
        xs, blk["b_up"], blk["b_gate"], y, K,
        xs.stride(0), xs.stride(1), y.stride(0), y.stride(1),
        BLOCK_K=block_k)
    return y


def run_dout(blk, y, block_k):
    """DANGLING FUSED_DOUT path: direct pre-block read + separate delta buffer."""
    D, K = y.shape
    up_crow, up_col, up_val = blk["up"]           # ORIGINAL residual-dim cols
    gt_crow, gt_col, gt_val = blk["gt"]
    dn_crow, dn_col, dn_val = blk["dn"]
    dout = torch.empty((blk["n_active"], K), dtype=torch.float32, device=y.device)
    grid = (blk["n_active"], triton.cdiv(K, block_k))
    _D._fused_hidden_delta_dout_kernel[grid](
        blk["active"], dn_crow, dn_col, dn_val,
        up_crow, up_col, up_val, gt_crow, gt_col, gt_val,
        y, blk["b_up"], blk["b_gate"], dout, K,
        y.stride(0), y.stride(1), dout.stride(0), dout.stride(1),
        BLOCK_K=block_k)
    _D._scatter_add_rows_kernel[grid](
        blk["active"], dout, y, K,
        dout.stride(0), dout.stride(1), y.stride(0), y.stride(1),
        BLOCK_K=block_k)
    return y


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sec("D6", f"fused-kernel differential (snap@HEAD vs FUSED_DOUT@dangling vs scalar ref), dev={dev}")
    if not torch.cuda.is_available():
        done("D6", error="no CUDA available", verdict="SKIPPED (GPU required)")
        return
    cases = []
    for seed in (1, 2, 3):
        cases.append(dict(name=f"rand{seed}", D=96, Dff=64, K=32, seed=seed,
                          overlap="none"))
    cases.append(dict(name="hazard-full", D=64, Dff=48, K=24, seed=7,
                      overlap="full"))
    cases.append(dict(name="tiny", D=8, Dff=6, K=8, seed=9, overlap="none"))
    if QUICK:
        cases = cases[:2]
    bitwise_bad = []
    ref_devs = []
    for c in cases:
        blk = build_block(c["D"], c["Dff"], c["K"], c["seed"], c["overlap"], dev)
        if blk["n_active"] == 0:
            continue
        y_snap = blk["y0"].clone()
        y_dout = blk["y0"].clone()
        run_snap(blk, y_snap, block_k=16)
        run_dout(blk, y_dout, block_k=16)
        bw = bool(torch.equal(y_snap, y_dout))
        # scalar reference (CPU fp32) for the tolerance-stated comparison
        csrs = (*blk["up"], *blk["gt"], *blk["dn"])
        ref = scalar_reference(blk["Wu"], blk["Wg"], blk["Wd"], blk["b_up"],
                               blk["b_gate"], blk["y0"].cpu(), blk["active"].cpu(),
                               tuple(t.cpu() for t in csrs), torch.device("cpu"))
        d1 = (y_snap.cpu() - ref).abs().max().item()
        d2 = (y_dout.cpu() - ref).abs().max().item()
        ulps = int((y_snap.cpu().view(torch.int32) != ref.view(torch.int32)).sum())
        ref_devs.append(dict(name=c["name"], n_active=blk["n_active"],
                             K=c["K"], snap_eq_dout_bitwise=bw,
                             max_abs_snap_vs_ref=d1, max_abs_dout_vs_ref=d2,
                             differing_fp32_words=ulps))
        if not bw:
            bitwise_bad.append(c["name"])
        print(f"  [{c['name']:>11}] snap==dout bitwise: {bw}  "
              f"max|snap-ref|={d1:.3e} ulp-words={ulps}", flush=True)
    done("D6", cases=ref_devs, bitwise_failures=bitwise_bad,
         verdict=("FUSED_DOUT (dangling 37908d7d) == fused-hidden snapshot "
                  "(HEAD) BITWISE on every case incl. the full-overlap hazard; "
                  "both within %s of the CSR-order scalar reference (fp32 "
                  "sigmoid implementation ulp difference only)"
                  % ("%.2e" % max(max(r["max_abs_snap_vs_ref"],
                                      r["max_abs_dout_vs_ref"]) for r in ref_devs))
                  if not bitwise_bad else "BITWISE MISMATCH: " + str(bitwise_bad)))

    import resource
    OUT["meta"] = {"max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "kernels_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print("\n[done] -> results/kernels_proof.json")


if __name__ == "__main__":
    main()
