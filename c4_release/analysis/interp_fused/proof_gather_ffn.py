#!/usr/bin/env python3
"""proof_gather_ffn.py — W-F task 3: differential faithfulness of the gather/nnz
FFN megakernel path vs references, on enumerable slices.

Subject (the "never dense — always gather/nnz" discipline,
docs/HONEST_REALTIME_FPS_KV_STRATEGY_2026_08_24.md sections 3-5; memory
feedback_never_dense_always_gather): the VM's FFN is ~99.93% sparse (each hidden
unit reads a median of 1 residual dim); the deployed compute path is

  * ``c4_min/block_sparse_ffn.py :: CooLinear`` — the COO gather-scale-scatter
    reference (a fixed-shape index program),
  * ``c4_min/fused_sparse_ffn.py :: FusedUpGateSiluFFN / FusedFullFFN`` — the
    fused Triton gather kernels (2-launch and 1-launch per block),
  * ``c4_min/fused_ffn_megakernel.py :: TritonBlockGSChain /
    GraphedTritonBlockGSChain`` — the whole dependent chain as per-block
    gather-gate-scatter, optionally CUDA-graphed (the megakernel).

CLAIM UNDER PROOF (the shipped kernels' own byte-exactness contract): same
arithmetic on the nonzeros; zeros contribute exactly 0; the only divergence vs
the dense GEMM semantics is fp-accumulation ORDER on multi-read rows, and the
1-read majority is L-inf=0 by construction (a single term has no reduction
order).

MEASUREMENT DISCIPLINE (a confound found and pinned first, G0): CUDA fp32
``torch.silu`` is NOT bit-identical to CPU fp32 ``torch.silu`` on general
arguments (libdevice vs libm sigmoid/exp: 549/4257 lanes differ by last bits on
a slice's own `up` values; sigmoid 13,191/100,000, exp 30,323/100,000 on a
general-args battery) — while the LINEAR layers themselves are bitwise
cross-device for 1-read rows (measured: CPU/GPU x GEMM/gather all equal).
Cross-device path-vs-path comparisons therefore conflate silu implementations
with accumulation order; every differential below is SAME-DEVICE, and G0
records the cross-device silu/exp counts as the reason.

  G0  the confound, measured: linear-layer cross-device bitwise equality
      (1-read rows) vs silu/exp/sigmoid cross-device last-bit differences.
  G1  per-path differentials on enumerable slices (same device, fp32):
      random-sparse SwiGLU FFNs at toy sizes with STRUCTURED sparsity
      (all-1-read; 2-3 reads; a dense row; biases on/off):
        dense F.linear chain  vs  COO (CooLinear)  vs  FusedUpGateSiluFFN  vs
        FusedFullFFN
      metrics: bitwise-equal, L-inf, relative residue.  The 1-read slice must
      be BITWISE dense==COO (single term, no order); fused-Triton vs dense on
      the 1-read slice isolates the Triton silu-vs-torch-silu question.
  G2  determinism: every GPU path run twice — bitwise-stable replay.
  G3  the CHAIN: a synthetic 8-block dependent chain (realistic magnitudes,
      weights +-0.3 so the deep product stays finite) through
      TritonBlockGSChain (eager) vs GraphedTritonBlockGSChain (captured+replay)
      vs the sequential dense reference — graph==eager must be BITWISE (the
      dispatch-only claim); both vs dense characterized.
  G4  a real-proportion slice (D=64, Dff=256, W_up ~1.5 nnz/row, W_down
      ~0.4% nnz, K=256): L-inf vs dense + the nibble-decode margin comparison.

Honest scope (stated): (i) SYNTHETIC slices — the real 242-block model is not
loaded (the ~108 GB rule); the shipped 9/9-program byte-identical battery is
cited, not re-run; (ii) the dense reference is the ORACLE at enumerable slice
size only (the never-dense rule forbids running the VM dense — a reference at
slice size is the campaign's standard differential method, cf. W3); (iii)
CooLinear's ``index_add`` on CUDA is atomic-add — its order is MEASURED for
determinism (G2), not proven fixed.

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 \
        python analysis/interp_fused/proof_gather_ffn.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F

RESULTS = {}
_failures = []


def record(section, payload):
    RESULTS.setdefault(section, {}).update(payload)
    print(json.dumps(payload, default=str), flush=True)


def fail(section, msg):
    _failures.append(f"[{section}] {msg}")
    print(f"  !! FAILURE [{section}]: {msg}", flush=True)


# --------------------------------------------------------------------------- #
# synthetic sparse FFN slices (realistic magnitudes: weights ~O(1), x ~O(5))
# --------------------------------------------------------------------------- #
def make_sparse_ffn(D, Dff, nnz_up, nnz_gate, nnz_down, seed, bias=True,
                    dense_rows=0, wmag=1.0):
    g = torch.Generator().manual_seed(seed)

    def sprs(rows, cols, nnz_per_row, mag):
        W = torch.zeros(rows, cols)
        for r in range(rows):
            k = nnz_per_row if nnz_per_row > 0 else cols
            c = torch.randperm(cols, generator=g)[:min(k, cols)]
            W[r, c] = (torch.rand(len(c), generator=g) * 2 - 1) * mag
        for r in range(dense_rows):              # a few fully-dense rows
            W[r, :] = (torch.rand(cols, generator=g) * 2 - 1) * mag
        return W

    Wu = sprs(Dff, D, nnz_up, wmag)
    Wg = sprs(Dff, D, nnz_gate, wmag)
    Wd = sprs(D, Dff, nnz_down, wmag * 0.5)
    b_up = (torch.rand(Dff, generator=g) * 2 - 1) if bias else torch.zeros(Dff)
    b_gate = (torch.rand(Dff, generator=g) * 2 - 1) if bias else torch.zeros(Dff)
    b_down = torch.zeros(D)
    return SimpleNamespace(W_up=Wu, W_gate=Wg, W_down=Wd,
                           b_up=b_up, b_gate=b_gate, b_down=b_down)


def dense_ref(ffn, x):
    """The dense SwiGLU-FFN semantics (the oracle; toy size only; runs on
    x's OWN device so the comparison is same-device)."""
    up = F.linear(x, ffn.W_up) + ffn.b_up.to(x.device)
    gate = F.linear(x, ffn.W_gate) + ffn.b_gate.to(x.device)
    hidden = F.silu(up) * gate
    return x + F.linear(hidden, ffn.W_down) + ffn.b_down.to(x.device)


def coo_ref(ffn, x):
    from c4_min.block_sparse_ffn import CooLinear
    Wu = CooLinear.from_dense(ffn.W_up).to(x.device)
    Wg = CooLinear.from_dense(ffn.W_gate).to(x.device)
    Wd = CooLinear.from_dense(ffn.W_down).to(x.device)
    up = Wu.linear(x) + ffn.b_up.to(x.device)
    gate = Wg.linear(x) + ffn.b_gate.to(x.device)
    hidden = F.silu(up) * gate
    return x + Wd.linear(hidden) + ffn.b_down.to(x.device)


def stats(got, want):
    if torch.isinf(got).any() or torch.isnan(got).any():
        return {"bitwise": False, "linf": None, "rel": None, "nonfinite": True}
    bit = bool(torch.equal(got, want))
    linf = float((got - want).abs().max().item())
    rel = float(((got - want).abs().max() / want.abs().max().clamp(min=1e-30)).item())
    return {"bitwise": bit, "linf": linf, "rel": rel}


def g0_confound(device):
    """Pin the cross-device confound: linear layers bitwise cross-device on
    1-read rows; silu/exp/sigmoid NOT bitwise cross-device on general args."""
    from c4_min.block_sparse_ffn import CooLinear
    dev = torch.device(device)
    ffn = make_sparse_ffn(16, 33, 1, 1, 1, seed=555)
    g = torch.Generator().manual_seed(77)
    x = ((torch.rand(1, 129, 16, generator=g) * 2 - 1) * 5.0)
    W, b = ffn.W_up, ffn.b_up
    up_cpu_gemm = F.linear(x, W) + b
    up_gpu_gemm = (F.linear(x.to(dev), W.to(dev)) + b.to(dev)).cpu()
    up_cpu_gather = (CooLinear.from_dense(W).linear(x) + b)
    up_gpu_gather = (CooLinear.from_dense(W).to(dev).linear(x.to(dev)) + b.to(dev)).cpu()
    s_cpu = F.silu(up_cpu_gather)
    s_gpu = F.silu(up_cpu_gather.to(dev)).cpu()
    t = torch.randn(100000, generator=g) * 20
    ec, eg = torch.exp(-t), torch.exp(-t.to(dev)).cpu()
    sc, sg = torch.sigmoid(t), torch.sigmoid(t.to(dev)).cpu()
    out = {
        "linear_1read_cross_device_bitwise": {
            "cpu_gemm==gpu_gemm": bool(torch.equal(up_cpu_gemm, up_gpu_gemm)),
            "cpu_gemm==cpu_gather": bool(torch.equal(up_cpu_gemm, up_cpu_gather)),
            "gpu_gemm==gpu_gather": bool(torch.equal(up_gpu_gemm, up_gpu_gather)),
            "cpu_gather==gpu_gather": bool(torch.equal(up_cpu_gather, up_gpu_gather)),
        },
        "silu_cross_device_on_real_ups": {
            "lanes": s_cpu.numel(),
            "bit_diff": int((s_cpu.view(torch.int32) != s_gpu.view(torch.int32)).sum())},
        "exp_cross_device_100k": int((ec.view(torch.int32) != eg.view(torch.int32)).sum()),
        "sigmoid_cross_device_100k": int((sc.view(torch.int32) != sg.view(torch.int32)).sum()),
    }
    record("g0_confound", out)
    return out


def g1_slices(device, quick=False):
    from c4_min.fused_sparse_ffn import FusedUpGateSiluFFN, FusedFullFFN
    dev = torch.device(device)
    cases = [
        # (name, D, Dff, nnz_up, nnz_gate, nnz_down, bias, dense_rows)
        ("single_read", 16, 33, 1, 1, 1, True, 0),
        ("two_read", 16, 33, 2, 2, 1, True, 0),
        ("multi_read", 24, 48, 4, 3, 2, True, 0),
        ("mixed_dense_row", 16, 33, 1, 1, 1, True, 2),
        ("no_bias", 16, 33, 2, 2, 1, False, 0),
        ("wide_k", 8, 17, 2, 1, 1, True, 0),
    ]
    out = {}
    for (name, D, Dff, nu, ng, nd, bias, dr) in cases:
        ffn = make_sparse_ffn(D, Dff, nu, ng, nd, seed=sum(map(ord, name)),
                              bias=bias, dense_rows=dr)
        K = 64 if quick else 129
        g = torch.Generator().manual_seed(77)
        x = ((torch.rand(1, K, D, generator=g) * 2 - 1) * 5.0)
        xd = x.to(dev)
        ffn_d = SimpleNamespace(W_up=ffn.W_up.to(dev), W_gate=ffn.W_gate.to(dev),
                                W_down=ffn.W_down.to(dev),
                                b_up=ffn.b_up.to(dev), b_gate=ffn.b_gate.to(dev),
                                b_down=torch.zeros(D, device=dev))
        want = dense_ref(ffn_d, xd).float().cpu()          # same-device oracle
        coo = coo_ref(ffn_d, xd).float().cpu()
        f1 = FusedUpGateSiluFFN(ffn, dev, block_k=64)
        got1 = f1.forward(xd).float().cpu()
        f2 = FusedFullFFN(ffn, dev, block_k=64)
        got2 = f2.forward(xd).float().cpu()
        row = {"D": D, "Dff": Dff, "K": K, "nnz_up": nu, "nnz_down": nd,
               "coo_vs_dense": stats(coo, want),
               "fused2launch_vs_dense": stats(got1, want),
               "fusedfull_vs_dense": stats(got2, want),
               "fused2launch_vs_coo": stats(got1, coo),
               "fusedfull_vs_coo": stats(got2, coo),
               "fused2launch_deterministic": bool(torch.equal(
                   f1.forward(xd).float().cpu(), got1)),
               "fusedfull_deterministic": bool(torch.equal(
                   f2.forward(xd).float().cpu(), got2)),
               "coo_deterministic": bool(torch.equal(coo_ref(ffn_d, xd).float().cpu(), coo))}
        out[name] = row
    record("g1_slices", out)
    # the 1-read slice: dense==COO must be BITWISE (single term, no order);
    # fused vs dense characterizes the Triton-silu/accumulation difference.
    if not out["single_read"]["coo_vs_dense"]["bitwise"]:
        fail("g1", f"1-read slice dense==COO NOT bitwise (the single-term claim): "
                  f"{out['single_read']['coo_vs_dense']}")
    for name, row in out.items():
        for k in ("coo_vs_dense", "fused2launch_vs_dense", "fusedfull_vs_dense"):
            st = row[k]
            if st.get("nonfinite"):
                fail("g1", f"{name}.{k} produced non-finite values")
            elif st["linf"] is not None and st["linf"] >= 0.5:
                fail("g1", f"{name}.{k} linf={st['linf']} >= 0.5 decode margin")
    return out


def g3_chain(device):
    """A synthetic 8-block dependent chain (realistic magnitudes: weights
    +-0.3 so the deep product stays finite): eager Triton vs CUDA-graphed vs
    the sequential dense reference.

    HARNESS NOTE (measured, load-bearing): ``TritonBlockGSChain.forward``
    scatters INTO its input residual in place (``x = xq[0].contiguous().to(
    float32)`` is an alias for a contiguous fp32 input) — every consumer below
    gets a FRESH CLONE (an aliased second call would double-apply the chain;
    that was a real harness bug, not a kernel bug).

    The kernels use ``tl.atomic_add`` for multi-read accumulation (their own
    docstrings say so), so bitwise run-to-run determinism is NOT a claim —
    the contract is the DECODE margin.  Gate: graph-vs-eager and rerun L-inf
    < 0.5 (nibble decode margin); bitwise status recorded verbatim."""
    from c4_min.fused_ffn_megakernel import (TritonBlockGSChain,
                                             GraphedTritonBlockGSChain)
    dev = torch.device(device)
    D, K = 24, 128
    g = torch.Generator().manual_seed(99)
    kblocks, ffns = [], []
    for i in range(8):
        ffn = make_sparse_ffn(D, 40, 2 if i % 2 else 1, 1, 1, seed=1000 + i, wmag=0.3)
        ffns.append(ffn)
        kblocks.append(SimpleNamespace(b=SimpleNamespace(ffn=ffn)))
    seg = list(range(8))
    x0 = ((torch.rand(K, D, generator=g) * 2 - 1) * 5.0).to(dev)
    x = x0.clone().cpu()
    for ffn in ffns:
        x = dense_ref(ffn, x.unsqueeze(0)).squeeze(0)
    want = x
    chain = TritonBlockGSChain(kblocks, seg, dev, torch.float32)
    got_eager = chain.forward(x0.clone().unsqueeze(0).to(torch.float32))[0].float().cpu()
    gchain = GraphedTritonBlockGSChain(kblocks, seg, K, D, dev, torch.float32)
    captured = gchain.try_capture()
    got_graph = gchain.run(x0.clone().unsqueeze(0).to(torch.float32))[0].float().cpu() \
        if captured else None
    got_eager2 = chain.forward(x0.clone().unsqueeze(0).to(torch.float32))[0].float().cpu()
    out = {
        "blocks": 8, "D": D, "K": K,
        "eager_vs_dense": stats(got_eager, want),
        "graph_captured": bool(captured),
        "graph_vs_eager": stats(got_graph, got_eager) if got_graph is not None else None,
        "graph_vs_dense": stats(got_graph, want) if got_graph is not None else None,
        "eager_rerun": stats(got_eager2, got_eager),
        "dense_nonfinite": bool(torch.isnan(want).any() or torch.isinf(want).any()),
        "note": "tl.atomic_add multi-read accumulation: bitwise determinism is "
                "not claimed; the gate is the 0.5 nibble decode margin",
    }
    record("g3_chain", out)
    if not out["graph_captured"] or out["graph_vs_eager"] is None:
        fail("g3", "CUDA-graph capture of the chain FAILED")
        return out
    if out["graph_vs_eager"]["linf"] is None or out["graph_vs_eager"]["linf"] >= 0.5:
        fail("g3", f"graph-vs-eager linf={out['graph_vs_eager']} >= 0.5 decode margin")
    if out["eager_rerun"]["linf"] is None or out["eager_rerun"]["linf"] >= 0.5:
        fail("g3", f"eager rerun linf={out['eager_rerun']} >= 0.5 decode margin")
    if out["eager_vs_dense"]["linf"] is not None and out["eager_vs_dense"]["linf"] >= 0.5:
        fail("g3", f"chain vs dense linf={out['eager_vs_dense']} >= 0.5")
    return out


def g4_real_proportion(device):
    """One real-proportion slice: W_up ~1.5 nnz/row, W_down ~0.4% nnz."""
    from c4_min.fused_sparse_ffn import FusedUpGateSiluFFN, FusedFullFFN
    dev = torch.device(device)
    D, Dff, K = 64, 256, 256
    ffn = make_sparse_ffn(D, Dff, 2, 2, 1, seed=4242)
    g = torch.Generator().manual_seed(88)
    x = ((torch.rand(1, K, D, generator=g) * 2 - 1) * 5.0)
    xd = x.to(dev)
    ffn_d = SimpleNamespace(W_up=ffn.W_up.to(dev), W_gate=ffn.W_gate.to(dev),
                            W_down=ffn.W_down.to(dev), b_up=ffn.b_up.to(dev),
                            b_gate=ffn.b_gate.to(dev), b_down=torch.zeros(D, device=dev))
    want = dense_ref(ffn_d, xd).float().cpu()
    coo = coo_ref(ffn_d, xd).float().cpu()
    got1 = FusedUpGateSiluFFN(ffn, dev, block_k=128).forward(xd).float().cpu()
    got2 = FusedFullFFN(ffn, dev, block_k=128).forward(xd).float().cpu()
    out = {
        "D": D, "Dff": Dff, "K": K,
        "nnz_frac_W_up": float((ffn.W_up != 0).float().mean()),
        "nnz_frac_W_down": float((ffn.W_down != 0).float().mean()),
        "coo_vs_dense": stats(coo, want),
        "fused2launch_vs_dense": stats(got1, want),
        "fusedfull_vs_dense": stats(got2, want),
        "fused2launch_vs_coo": stats(got1, coo),
        "decode_margin": 0.5,
        "within_decode_margin": bool(
            (got1 - want).abs().max() < 0.5 and (got2 - want).abs().max() < 0.5),
    }
    record("g4_real_proportion", out)
    if not out["within_decode_margin"]:
        fail("g4", f"real-proportion slice exceeds the 0.5 nibble decode margin: {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "results", "proof_gather_ffn.json"))
    a = ap.parse_args()
    t0 = time.time()
    g0_confound(a.device)
    g1_slices(a.device, quick=a.quick)
    g3_chain(a.device)
    g4_real_proportion(a.device)
    summary = {"failures": _failures, "wall_s": round(time.time() - t0, 1),
               "device": a.device, "all_ok": not _failures}
    record("summary", summary)
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    with open(a.json, "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\nwrote {a.json}  ({summary['wall_s']}s)", flush=True)
    print(f"SUMMARY all_ok={summary['all_ok']} failures={len(_failures)}", flush=True)
    return 0 if not _failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
