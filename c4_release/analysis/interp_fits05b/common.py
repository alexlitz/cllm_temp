"""Shared harness for the fits-0.5B whole-ISA interp deep-dive.

Builds the #923 whole-ISA machine ONCE per process (radix-16-lean sparse forward
+ token pipelines) and provides:
  * an instrumented ``_attn`` that records per-head softmax scores/weights for the
    STEP_END query row at every CAM layer invocation;
  * block-ablating forwards for the reconstruction span (full-stream sparse) and
    the token-sliced compute spans (base compact + divmod).

Env discipline: PYTHONHASHSEED=0, C4_VM_CACHE_DIR set by the caller, CPU only,
RSS <= 5 GB (the builds poll ~1.2 GB).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------
def build_lean():
    """The #923 production machine: radix-16-lean whole-ISA sparse forward."""
    from c4_min import _e2e_floor_r16lean_916 as F16
    return F16.build_sparse_r16lean(dtype=torch.float32)


def build_pipeline():
    """The full #923 WholeISATokenPipeline (base + divmod token slicing)."""
    from c4_min import _token_pipeline_whole_isa as TPW
    return TPW.WholeISATokenPipeline(cap=23)


def build_logsink_fp64():
    """The fp64 log-sink build (the one with the recip-sink CAM, layer 'ls-recip-attn')."""
    from c4_min import _e2e_inline_bake_916 as E
    return E.build_sparse("full")


# ---------------------------------------------------------------------------
# Instrumented attention: capture per-head score rows for the QUERY (last) row.
# ---------------------------------------------------------------------------
class AttnCapture:
    """Monkeypatches SparseLeanVM._attn to record, per invocation:
         {layer_idx, scores[last_row]  (pre-softmax, post-mask), attn[last_row]}
    Also records the input stream x so the caller can identify row roles."""

    def __init__(self, vm):
        self.vm = vm
        self.records = []
        self.orig = type(vm)._attn
        self.layer_idx = None
        type(vm)._attn = self._attn

    def set_layer(self, idx):
        self.layer_idx = idx

    def _attn(self, layer, xn, q_pos):
        vm = self.vm
        B, S, H = xn.shape
        nh, nkv, hd = vm.n_heads, vm.n_kv_heads, vm.head_dim
        scale = hd ** -0.5
        q = F.linear(xn, layer.q_w, layer.q_b).view(B, S, nh, hd).transpose(1, 2)
        k = F.linear(xn, layer.k_w, layer.k_b).view(B, S, nkv, hd).transpose(1, 2)
        v = F.linear(xn, layer.v_w, layer.v_b).view(B, S, nkv, hd).transpose(1, 2)
        cos_q, sin_q = vm._rope_cos_sin(q_pos)
        q = vm._apply_rope(q, cos_q, sin_q)
        k = vm._apply_rope(k, cos_q, sin_q)
        n_rep = nh // nkv
        if n_rep != 1:
            Sk = k.shape[2]
            Kr = k[:, :, None, :, :].expand(B, nkv, n_rep, Sk, hd).reshape(B, nh, Sk, hd)
            Vr = v[:, :, None, :, :].expand(B, nkv, n_rep, Sk, hd).reshape(B, nh, Sk, hd)
        else:
            Kr, Vr = k, v
        scores = torch.matmul(q, Kr.transpose(-2, -1)) * scale
        mask = (q_pos.unsqueeze(1) > q_pos.unsqueeze(2))
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))
        attn = torch.softmax(scores, dim=-1, dtype=torch.float32).to(vm.dtype)
        out = torch.matmul(attn, Vr).transpose(1, 2).contiguous().view(B, S, nh * hd)
        out = F.linear(out, layer.o_w)
        if self.layer_idx is not None:
            self.records.append({
                "layer": self.layer_idx,
                "scores": scores[0, :, -1].clone(),   # [nh, S] query-row scores
                "attn": attn[0, :, -1].clone(),       # [nh, S] query-row weights
                "out": out[0, -1].clone(),            # [H] head-summed output
            })
        return out

    def close(self):
        type(self.vm)._attn = self.orig


# ---------------------------------------------------------------------------
# Ablating forwards.
# ---------------------------------------------------------------------------
def forward_recon_ablate(vm, layer_has_attn_idx, x, skip_ffn=(), skip_attn=False,
                         scale_ffn=None):
    """Run the RECONSTRUCTION span (blocks 0..last_attn, attention + FFN) of the
    sparse lean forward on stream x, with optional ablations:
      skip_ffn: set of layer indices whose FFN residual delta is zeroed
      skip_attn: zero ALL attention outputs (CAM ablation)
    Returns the post-reconstruction residual [B,S,H]."""
    import c4_min._e2e_inline_bake_916 as E
    B, S, H = x.shape
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    for li in range(max(layer_has_attn_idx) + 1):
        layer = vm.layers[li]
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            a = vm._attn(layer, xn, q_pos)
            h = h + (torch.zeros_like(a) if skip_attn else a)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        act = F.silu(g) * u
        d = E._spmm(layer.down_csr, act).reshape(B, S, H)
        if li in skip_ffn:
            d = torch.zeros_like(d)
        h = h + d
    return h


def forward_full_ablate(vm, x, skip_ffn=()):
    """The FULL unsliced sparse forward (all layers, incl. the divmod bank) with
    per-layer FFN ablation. Returns last-row state residual."""
    import c4_min._e2e_inline_bake_916 as E
    B, S, H = x.shape
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    for li, layer in enumerate(vm.layers):
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        act = F.silu(g) * u
        d = E._spmm(layer.down_csr, act).reshape(B, S, H)
        if li in skip_ffn:
            d = torch.zeros_like(d)
        h = h + d
    h = vm._rmsnorm(h, vm.final_norm)
    return h[0, -1]
