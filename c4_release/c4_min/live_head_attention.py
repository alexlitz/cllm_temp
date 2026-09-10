"""LIVE-HEAD-ONLY attention scoring — skip the Q@Kᵀ matmul for zero-value heads.

Motivation (attention-FLOP audit).  On the built model (237 physical blocks, 23
heads = 5451 head-slots) attention scoring is **99.7 % of per-step FLOPs**
(≈3.39 GFLOP/step) and 92× wasted: only **23 of the 5451 head-slots (0.42 %)**
have a NON-TRIVIAL value output; the other 5428 are ``_zero_attn`` heads
(``W_v`` slice == 0 AND ``W_o`` slice == 0).  A ``_zero_attn`` head's
contribution to the residual is provably ZERO — it produces ``matmul(attn, V)``
with ``V==0`` (so 0), and ``W_o`` reads that slice through all-zero columns
(so 0 again) — REGARDLESS of which keys it attends to.  Yet the current
``SparseAttn.forward`` still computes the full ``Q@Kᵀ`` score matrix
``[H, Sq, Sk]`` for ALL 23 heads of EVERY block.

So the win is: compute ``Q@Kᵀ`` + ``attn@V`` ONLY for the LIVE-value heads and
leave every DEAD head's per-head output slice at ZERO (which is exactly what the
full forward computes for it, since its ``V`` is zero).  This is
**byte-identical** to the full forward — a dead head's output slice is 0 in BOTH
paths, and ``W_o`` applied to the assembled ``[live … | 0 …]`` head-output is the
SAME matmul in the SAME accumulation order (the zero slices contribute nothing).

Head-slots scored collapse 5451 -> 23 (0.42 %); attention scoring FLOPs
3.39 GFLOP -> ~37 MFLOP/step.  On the 234 blocks with NO live head the whole
score+softmax+attend step is skipped and the block's attention output is exactly
``x``.

RELATIONSHIP TO ``local_attention.py``.  That module WINDOWS the score READ of
the (proven-local) heads and keeps the memory/stack/LEV heads GLOBAL — it still
runs a (short) score matmul for every head-slot.  This module is ORTHOGONAL and
strictly stronger on the DEAD slots: it runs NO score matmul at all for a dead
head (its output is 0 by construction, window-invariant).  The two compose: a
future build could window the 20 live INGEST heads AND skip the 5428 dead ones.
This module reuses ``local_attention.live_value_heads`` for the classification.

DESIGN.  ``classify_live_head_slots(model)`` -> ``{block_idx: bool_mask[H]}`` (a
head is live iff its ``W_v`` rows AND ``W_o`` cols in the head slice are
non-zero).  ``install_live_head_attention(model)`` sets ``attn._live_head_mask``
on every block and swaps in ``live_head_forward``.  ``uninstall_...`` reverts.
"""
from __future__ import annotations

from typing import Dict

import torch

from . import sparse_forward as _SF
from .blogspec_model import softmax1
from .local_attention import live_value_heads


# The ORIGINAL global attention forward (restored on uninstall / no-mask fallback).
_ORIG_FORWARD = _SF.SparseAttn.forward


def classify_live_head_slots(model) -> Dict[int, torch.Tensor]:
    """Return ``{block_idx: bool_mask[H]}`` — ``mask[h]`` True iff head ``h`` has a
    NON-TRIVIAL value output (``W_v`` rows AND ``W_o`` cols in head slice
    ``h·HD..(h+1)·HD`` non-zero).  A head not flagged outputs EXACTLY ``x + 0`` no
    matter which keys it reads, so its score matmul can be skipped byte-identically.

    CPU-only (structural nnz via ``live_value_heads``), so no GPU dense transient.
    """
    out: Dict[int, torch.Tensor] = {}
    for bi, blk in enumerate(model.blocks):
        at = blk.attn
        H = at.n_heads
        mask = torch.zeros(H, dtype=torch.bool)
        for h in live_value_heads(at):
            mask[h] = True
        out[bi] = mask
    return out


def live_head_attention_stats(model) -> Dict[str, object]:
    """Analytic work-reduction summary (no forward run).  Head-slots scored
    before/after and the per-block live-head map."""
    cls = classify_live_head_slots(model)
    n_blocks = len(model.blocks)
    H = model.blocks[0].attn.n_heads if n_blocks else 0
    total_slots = n_blocks * H
    live_slots = int(sum(int(m.sum()) for m in cls.values()))
    live_blocks = sum(1 for m in cls.values() if bool(m.any()))
    per_block_live = {bi: torch.nonzero(m, as_tuple=False).flatten().tolist()
                      for bi, m in cls.items() if bool(m.any())}
    return {
        "n_blocks": n_blocks,
        "n_heads": H,
        "total_head_slots": total_slots,
        "live_head_slots": live_slots,
        "dead_head_slots": total_slots - live_slots,
        "live_attention_blocks": live_blocks,
        "dead_attention_blocks": n_blocks - live_blocks,
        "per_block_live_heads": per_block_live,
        "frac_scored_after": live_slots / max(1, total_slots),
    }


# ===========================================================================
# The live-head-only forward — a drop-in for ``SparseAttn.forward`` that computes
# Q@Kᵀ + attn@V ONLY over the live-value heads and leaves every dead head's
# per-head output slice at 0 (byte-identical: a dead head's V is 0 anyway).
# ===========================================================================
def live_head_forward(self, x, past_kv=None, q_positions=None, use_cache=False):
    """Byte-identical to ``SparseAttn.forward``, but the ``Q@Kᵀ`` / ``attn@V``
    matmuls run ONLY for the heads in ``self._live_head_mask``.  Every OTHER head's
    per-head output slice is left ZERO — which is EXACTLY what the full forward
    computes for it (its ``W_v`` slice is 0, so ``matmul(attn, V)`` over that head
    is 0), so ``x + W_o·(assembled head output)`` is bit-for-bit the same.

    On a block with NO live head the whole score+softmax+attend is skipped and the
    output is exactly ``x + W_o·0 == x`` (``W_o`` slice is 0 for every head too).

    Cache contract MATCHES ``SparseAttn.forward``: when ``use_cache`` it still
    returns ``(out, (K, V, k_pos))`` with the FULL K/V of ALL heads (the dead
    heads' K/V are 0-valued but structurally present) so the driver's per-block
    cache concat is unchanged and byte-identical.  (K/V of every head is still
    materialised — cheap ``F.linear`` — only the O(S²) SCORE matmul is pruned.)
    """
    lmask = getattr(self, "_live_head_mask", None)
    if lmask is None:
        return _ORIG_FORWARD(self, x, past_kv=past_kv, q_positions=q_positions,
                             use_cache=use_cache)

    B, S, D = x.shape
    H, HD = self.n_heads, self.head_dim
    lmask = lmask.to(device=x.device)
    live_idx = torch.nonzero(lmask, as_tuple=False).flatten()

    # K/V are needed for the returned cache of EVERY head (a dead head's K/V are
    # 0 but the driver concats a full-H cache), so materialise them (cheap linear).
    Q = self.W_q.linear(x).view(B, S, H, HD).transpose(1, 2)        # [B,H,S,HD]
    Knew = self.W_k.linear(x).view(B, S, H, HD).transpose(1, 2)
    Vnew = self.W_v.linear(x).view(B, S, H, HD).transpose(1, 2)

    if q_positions is None:
        q_pos = torch.arange(S, device=x.device)
    else:
        q_pos = q_positions.to(device=x.device, dtype=torch.long)

    # SPLIT-KV (content_bound bounded-KV): the DROP-KV cache hands back a
    # ``_SplitPastKV`` (global heads' full history + local heads' window-trimmed
    # history on DIFFERENT position axes).  A live block carries BOTH global (memory/
    # stack/LEV) and local (frame-ingest) live heads, so we assemble each head's K/V/
    # k_pos FROM ITS OWN GROUP cache — exactly as ``local_attention.windowed_forward``
    # does — instead of the single shared axis a plain 3-tuple past-KV allows.  This is
    # the wire that lets dead-block-fusion + live-head attention compose with the
    # content_bound bounded-KV cache (the quine/coreutils lever); byte-identical to the
    # full-history read (dropped local keys are provably weight-0 past the window).
    from .nibble_pure_forward_cached import _SplitPastKV as _SplitKV
    split_kv = past_kv if isinstance(past_kv, _SplitKV) else None
    if split_kv is None:
        if past_kv is not None:
            K_cache, V_cache, pos_cache = past_kv
            K = torch.cat([K_cache, Knew], dim=2)
            V = torch.cat([V_cache, Vnew], dim=2)
            k_pos = torch.cat([pos_cache.to(x.device), q_pos], dim=0)
        else:
            K, V, k_pos = Knew, Vnew, q_pos
    else:
        # per-group assembled caches (used by the group-aware scorers below).
        gm_all = getattr(self, "_global_head_mask", None)
        _gidx = split_kv.g_idx.to(x.device)
        _lidx = split_kv.l_idx.to(x.device)
        if split_kv.Kg is not None:
            Kg = torch.cat([split_kv.Kg, Knew[:, _gidx]], dim=2)
            Vg = torch.cat([split_kv.Vg, Vnew[:, _gidx]], dim=2)
            posg = torch.cat([split_kv.posg.to(x.device), q_pos], dim=0)
        else:
            Kg, Vg, posg = Knew[:, _gidx], Vnew[:, _gidx], q_pos
        if split_kv.Kl is not None:
            Kl = torch.cat([split_kv.Kl, Knew[:, _lidx]], dim=2)
            Vl = torch.cat([split_kv.Vl, Vnew[:, _lidx]], dim=2)
            posl = torch.cat([split_kv.posl.to(x.device), q_pos], dim=0)
        else:
            Kl, Vl, posl = Knew[:, _lidx], Vnew[:, _lidx], q_pos
        # map a head index -> (its group's full K/V/pos, position-within-group).
        _grp_of = {int(h): ("g", j) for j, h in enumerate(_gidx.tolist())}
        _grp_of.update({int(h): ("l", j) for j, h in enumerate(_lidx.tolist())})
        # for the returned cache, keep the plain new-rows tuple (the driver's commit
        # re-splits into the two group caches) — matches windowed_forward's contract.
        K = V = k_pos = None

    # Assemble the per-head attention output; dead heads stay ZERO (their true value).
    attn_out = x.new_zeros(B, H, S, HD)

    if live_idx.numel() > 0:
        # BANDED LOCAL LIVE HEADS (C4_BANDED_LOCAL_ATTN): a live head that is LOCAL
        # (windowed, ``_global_head_mask[h]==False``) has PROVABLY-ZERO attention
        # weight past its window ``W`` (blogspec: the frame-ingest heads' true horizon
        # is <= 28 tok < W), so its context is byte-identical whether scored over the
        # full [Sq,Sk] key set or only the last-W keys.  Block 0 (the frame-ingest) has
        # 20 LIVE LOCAL heads — scoring them full-causal is the O(S^2) score-matrix wall
        # ([1,20,S,S] = ~10GB at S~8k) that CAPS eff_K.  Route them through the O(Sq*W)
        # banded kernel instead (the SAME kernel ``windowed_forward`` uses); the GLOBAL
        # live heads (memory/stack/LEV) keep the full-causal matmul (they must reach far
        # into the past).  Byte-identical to the full-scored path — the dropped keys'
        # weight is exactly 0 — and turns block 0's attention from O(S^2) to O(S*W),
        # which is what unlocks a big eff_K.  Falls back to the full scored path when the
        # flag is off / no window / no gmask (byte-identical golden path).
        import os as _osb
        W = getattr(self, "_local_window", None)
        gmask = getattr(self, "_global_head_mask", None)
        banded_on = (_osb.environ.get("C4_BANDED_LOCAL_ATTN", "0") == "1"
                     and W is not None and gmask is not None and x.is_cuda)
        loc_live = glob_live = None
        if banded_on:
            gm = gmask.to(device=x.device)
            live_loc = live_idx[~gm[live_idx]]        # local (windowed) live heads
            live_glob = live_idx[gm[live_idx]]        # global (full-causal) live heads
        else:
            live_loc = live_idx.new_empty(0)
            live_glob = live_idx

        def _full_scored(idx, Ksrc, Vsrc, kpos_src):
            """Full-causal softmax1+ALiBi context for heads ``idx`` reading key/value
            ``Ksrc``/``Vsrc`` on position axis ``kpos_src`` (the SAME axis order as
            ``idx`` — for split-KV the caller passes the group's slice + local head
            positions).  Byte-identical to the original scored block."""
            if idx.numel() == 0:
                return
            Ql = Q[:, idx]
            slopes = self.alibi_slopes[idx].view(1, -1, 1, 1)
            scores = torch.matmul(Ql, Ksrc.transpose(-2, -1)) * self.scale
            if past_kv is None and q_positions is None:
                pos = torch.arange(S, device=x.device)
                dist = (pos.unsqueeze(0) - pos.unsqueeze(1)).abs().float()
                scores = scores - slopes * dist
                causal = torch.triu(
                    torch.full((S, S), float("-inf"), device=x.device), diagonal=1)
                scores = scores + causal
            else:
                dist = (q_pos.unsqueeze(1) - kpos_src.unsqueeze(0)).abs().float()
                scores = scores - slopes * dist.unsqueeze(0)
                mask = (kpos_src.unsqueeze(0) > q_pos.unsqueeze(1))   # [Sq, Sk]
                scores = scores.masked_fill(
                    mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            a = softmax1(scores, dim=-1)
            attn_out[:, idx] = torch.matmul(a, Vsrc)

        if split_kv is None:
            # single shared axis (plain 3-tuple / no past): the original path.
            if live_loc.numel() > 0:
                from .banded_local_attn import banded_local_context
                attn_out[:, live_loc] = banded_local_context(
                    Q[:, live_loc], K[:, live_loc], V[:, live_loc], q_pos, k_pos,
                    self.alibi_slopes[live_loc], self.scale, int(W))
            _full_scored(live_glob, K[:, live_glob] if live_glob.numel() else K,
                         V[:, live_glob] if live_glob.numel() else V, k_pos)
        else:
            # SPLIT-KV: each live head reads its OWN group cache.  Partition the live
            # heads STRICTLY by group membership (a global head is never windowed and
            # vice versa), then score each set against ITS group's axis: the global
            # group full-causal, the local group windowed (banded kernel on, else the
            # trimmed-cache full-scored which is byte-equivalent since the cache already
            # holds only the in-window rows and out-of-window weight is provably 0).
            gset = set(int(h) for h in _gidx.tolist())
            gl = live_idx[torch.tensor([int(h) in gset for h in live_idx.tolist()],
                                       device=x.device, dtype=torch.bool)]
            lo = live_idx[torch.tensor([int(h) not in gset for h in live_idx.tolist()],
                                       device=x.device, dtype=torch.bool)]

            def _group_cols(idx, Kgrp, Vgrp):
                cols = torch.tensor([_grp_of[int(h)][1] for h in idx.tolist()],
                                    device=x.device, dtype=torch.long)
                return Kgrp[:, cols], Vgrp[:, cols]

            if gl.numel() > 0:
                Kgl, Vgl = _group_cols(gl, Kg, Vg)
                _full_scored(gl, Kgl, Vgl, posg)
            if lo.numel() > 0:
                Klo, Vlo = _group_cols(lo, Kl, Vl)
                if banded_on:
                    from .banded_local_attn import banded_local_context
                    attn_out[:, lo] = banded_local_context(
                        Q[:, lo], Klo, Vlo, q_pos, posl,
                        self.alibi_slopes[lo], self.scale, int(W))
                else:
                    _full_scored(lo, Klo, Vlo, posl)

    out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
    out = x + self.W_o.linear(out)
    if use_cache:
        if split_kv is not None:
            # return the plain new-rows tuple; the driver's split-cache commit
            # re-routes each head group into its own trimmed cache (matches
            # windowed_forward's use_cache contract).
            return out, (Knew, Vnew, q_pos)
        return out, (K, V, k_pos)
    return out


# ===========================================================================
# DEAD-BLOCK ATTENTION FUSION — bypass the ENTIRE attention sublayer of a block
# whose attention has NO live-value head (all heads ``_zero_attn``).
#
# ``live_head_forward`` already SKIPS the O(S²) score matmul on a dead block, but
# it STILL materialises Q/K/V (three ``F.linear``s), the ``W_o`` linear, and the
# full-H KV tuple for the returned cache.  Measured (this task's audit): those
# per-block linears are the wall on the 234 dead blocks (~98% of the attention-
# sublayer time even after score-skip).  A dead block's attention output is
# PROVABLY ``x`` (all heads ``_zero_attn`` -> ``W_v`` slice 0 -> ``attn@V == 0``;
# ``W_o`` slice 0 -> ``x + W_o·0 == x``; audited no output bias, L-inf=0), so we
# can bypass the WHOLE sublayer: output is ``x`` directly, no linears, no KV.
#
# KV-CACHE SAFETY (option (a), skip the write entirely).  A dead block's KV is
# NEVER read: (1) its OWN future attention ignores it — every head is dead, so a
# future step's attention over this block also outputs ``x`` regardless of K/V;
# (2) NO OTHER block reads block-k's cache — the driver's cache is strictly
# positional (``caches[b]`` <-> ``blocks[b]``, per-block ``forward_hidden_cached``
# append).  So returning ``None`` for a dead block's KV is byte-safe.  This is the
# EXACT contract the speculative driver's block-MoE skip already relies on
# (``pf_speculative._forward_hidden_cached_skip`` sets ``new_caches[b]=None`` and
# ``_commit_span`` skips ``None`` with the comment "its cache is never read, so a
# gap is harmless").  The single-program cached driver
# (``nibble_pure_forward_cached``) is taught the same one-line ``None``-guard.
# ===========================================================================
def dead_block_forward(self, x, past_kv=None, q_positions=None, use_cache=False):
    """The fused forward for a block whose attention has NO live-value head.

    Output is EXACTLY ``x`` (a dead block's attention sublayer is the identity on
    the residual — proven L-inf=0).  Skips ALL of Q/K/V linears + ``W_o`` + the
    KV materialisation.  On the cache path returns ``(x, None)``: the block writes
    NO KV entry (byte-safe — a dead block's KV is provably never read; see module
    docstring).  The driver tolerates the ``None`` (positional per-block cache).
    """
    if use_cache:
        return x, None
    return x


def install_dead_block_fusion(model, verbose: bool = False) -> Dict[str, object]:
    """Bypass the ENTIRE attention sublayer of every DEAD-attention block.

    Composes with (and requires the same classification as) the live-head install:
    a block with 0 live-value heads gets ``dead_block_forward`` (output ``x``, no
    linears, no KV write); a block with >=1 live head keeps its attention (the
    caller pairs this with ``install_live_head_attention`` so live blocks run the
    live-head-only forward, and the ~234 dead blocks are fully fused away).

    Sets ``attn._dead_block_fused = True`` on the fused blocks so
    ``uninstall_dead_block_fusion`` can revert.  Returns the same summary dict as
    ``live_head_attention_stats`` plus ``fused_blocks`` (the count bypassed).
    """
    cls = classify_live_head_slots(model)
    fused = 0
    for bi, blk in enumerate(model.blocks):
        at = blk.attn
        if not bool(cls[bi].any()):                # dead block: 0 live heads
            at._dead_block_fused = True
            at.forward = dead_block_forward.__get__(at, type(at))
            fused += 1
    stats = live_head_attention_stats(model)
    stats["fused_blocks"] = fused
    if verbose:
        print(f"[dead-block-fusion] bypassed {fused}/{stats['n_blocks']} "
              f"dead-attention blocks (output=x, no K/Q/V/W_o linears, no KV "
              f"write); {stats['live_attention_blocks']} live blocks keep "
              f"attention")
    return stats


def uninstall_dead_block_fusion(model) -> None:
    """Revert every fused dead block to its prior ``attn.forward``."""
    for blk in model.blocks:
        at = blk.attn
        if getattr(at, "_dead_block_fused", False):
            delattr(at, "_dead_block_fused")
        if "forward" in at.__dict__:
            del at.__dict__["forward"]


def install_live_head_attention(model, verbose: bool = False) -> Dict[str, object]:
    """Install live-head-only attention scoring on every block.

    Sets ``attn._live_head_mask`` (a ``[H]`` bool of the live-value heads) on every
    block and binds ``live_head_forward``.  Byte-identical to the global forward:
    every non-live head's per-head output is 0 in BOTH paths.  Returns a summary
    (classification + scored-slot fraction).  ``uninstall_live_head_attention``
    reverts to the original global forward.
    """
    cls = classify_live_head_slots(model)
    for bi, blk in enumerate(model.blocks):
        at = blk.attn
        at._live_head_mask = cls[bi].to(at.alibi_slopes.device)
        at.forward = live_head_forward.__get__(at, type(at))
    stats = live_head_attention_stats(model)
    if verbose:
        print(f"[live-head-attn] scoring {stats['live_head_slots']}/"
              f"{stats['total_head_slots']} head-slots "
              f"({stats['frac_scored_after']*100:.2f}%); "
              f"{stats['live_attention_blocks']}/{stats['n_blocks']} blocks have "
              f"live attention, {stats['dead_attention_blocks']} are pure x-passthrough")
        print(f"[live-head-attn] live heads (block->heads): "
              f"{stats['per_block_live_heads']}")
    return stats


def uninstall_live_head_attention(model) -> None:
    """Revert every block to the ORIGINAL global ``SparseAttn.forward``."""
    for blk in model.blocks:
        at = blk.attn
        if hasattr(at, "_live_head_mask"):
            delattr(at, "_live_head_mask")
        if "forward" in at.__dict__:
            del at.__dict__["forward"]
