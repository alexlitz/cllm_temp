#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""proof_runtime_model.py — W-C runtime-semantics proofs, the MODEL half.

Verifies the invariants stated/proved in ``proof_runtime.py`` on the REAL built
runtimes and constructs the witnesses.  Two substrates, both CPU, fp32, lean:

  * the streaming pure-forward whole-VM (``build_lib_model_streaming``, 264 blocks,
    23 heads, HD=127, ~3.1 GB RSS) — the fast-path / bounded-KV runtime
    (``verify_blocks`` + ``install_local_attention`` + the exact-evict schedule);
  * the #923 lean fits-0.5B machine (``_e2e_floor_r16lean_916.build_sparse_r16lean``,
    ~2.4 GB RSS) — the write-ordinal memory CAM (RoPE, head_dim 64).

NEVER the 1096-layer VM.  RSS stays < 6 GB per process; nothing is densified
beyond one block's weights (``dense_kernel`` is the byte-identical reference mode).

Parts (``--part``):
  a-block0-quine   block-0 ingest (LOCAL) heads over the WHOLE 37.6k-token quine
                   stream with an UNBOUNDED block-0 KV: every key >= 1 frame back
                   has softmax1 weight EXACTLY 0.0 (fp32) -> DROP-KV window W=64 is
                   bit-exact; windowed vs full output L-inf.
  a-verify         bounded (W=64 drop-KV + content-bound global + exact-evict) vs
                   UNBOUNDED ``verify_blocks`` on short programs: decoded trace +
                   hidden L-inf at every query row (block 11 = stack-pop CAM and the
                   final block); the content-bound gate audit on every committed row;
                   the gap-2 superseded-row witness (bit-visible, decode-invisible).
  c-model          the fast-path draft scenarios on the real model: clean / register
                   corruption / self-consistent store-VALUE and store-ADDRESS
                   corruption / resolution-table corruption, under softmax, direct-CAM,
                   direct-CAM+VERIFY_ADDR and FAITHFUL_ATTN_EVICT.
  b-model          the lean machine: exhaustive small uncompacted duplicate logs vs a
                   reference dict (through the real weights), the three RoPE-distance
                   witnesses (ordinal margin, cross-address near-miss, exact-row sink)
                   and the class-saturation (>T+1 writes) witness.
  a-verify-long    bounded-only decode gates on compiled programs (loop_countdown /
                   malloc) + their block-0 audit.  NOT completed on CPU in W-C: ~140 s
                   per 480-row span (dense_kernel); loop_countdown_10 diverges from the
                   draft at step 6 on EVERY path (model LEA, not eviction) — see doc §A.3.
  a-quine-verify   the full 1199-step quine on the bounded runtime (decode gate vs the
                   draft).  NOT completed on CPU in W-C (3 h in dense_kernel; the
                   sparse_mm mode reached 13.8 GB RSS on a 160-step prefix).  Kept for a
                   GPU / longer-budget run; ``--max-steps N`` verifies a prefix.

Run (each part is its own process — SP_INIT must be set before pf_speculative is
imported; the quine needs 0xF0, the battery 0xFC):
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONHASHSEED=0 PYTHONPATH=c4_release \
    python analysis/interp_runtime/proof_runtime_model.py --part a-block0-quine
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import resource
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def _save(part: str, obj: dict) -> None:
    p = os.path.join(RESULTS, f"{part}.json")
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    print(f"[saved] {p}", flush=True)


def _hdr(s: str) -> None:
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78, flush=True)


def _rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _set_sp_init(v: int) -> None:
    import c4_min.nibble_pure_forward as _PF
    import c4_min.nibble_pure_forward_complete as _PFC
    import c4_min.nibble_pure_forward_cached as _PFCa
    _PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = v


COMPUTE_MODE = "dense_kernel"      # bit-identical reference GEMMs; "sparse_mm" = fast CPU


def _build_streaming(code_size: int = 192):
    import torch
    torch.set_num_threads(2)
    from c4_min.lib_neural import build_lib_model_streaming
    t0 = time.time()
    model, L, _ = build_lib_model_streaming(code_size=code_size, recurrent_divmod=True,
                                            addr32=True, compute_mode=COMPUTE_MODE)
    print(f"  [build] streaming pure-forward VM: {len(model.blocks)} blocks, mode={COMPUTE_MODE}, "
          f"{time.time()-t0:.0f}s, RSS {_rss():.2f} GB", flush=True)
    return model, L


# =============================================================================
# A-block0.  The LOCAL (ingest) heads' exact window, measured on the real block-0
#            input of the WHOLE stream with an unbounded block-0 KV.
# =============================================================================
def block0_window_audit(model, L, code, draft, label: str, chunk_rows: int = 480) -> dict:
    import torch
    from c4_min.blogspec_model import softmax1
    from c4_min.nibble_pure_forward_cached import apply_overlay_window
    from c4_min.nibble_pure_forward import N_ROLES
    from c4_min.local_attention import live_value_heads, classify_heads
    from c4_min.blogspec_vocab import FRAME_LEN
    blk0 = model.blocks[0]
    at = blk0.attn
    H, HD = at.n_heads, at.head_dim
    live = live_value_heads(at)
    glob = classify_heads(model).get(0, [])
    local_live = [h for h in live if h not in glob]
    slopes = at.alibi_slopes.detach().cpu()
    tokens = torch.tensor(draft.tokens, dtype=torch.long)
    S = tokens.numel()
    qpos = sorted(draft.win_starts)
    qset = set(qpos)
    Hl = len(local_live)
    hl_t = torch.tensor(local_live, dtype=torch.long)
    Kall = torch.empty(Hl, S, HD, dtype=torch.float32)
    Vall = torch.empty(Hl, S, HD, dtype=torch.float32)
    Qq = torch.empty(Hl, len(qpos), HD, dtype=torch.float32)
    q_index = {p: i for i, p in enumerate(qpos)}
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, S, chunk_rows):
            end = min(S, start + chunk_rows)
            x = model.embed[tokens[start:end].unsqueeze(0)].clone()        # [1, n, D]
            apply_overlay_window(x, start, code, L, draft.store_log, is_last_row_query=False,
                                 code_off=draft.code_off)
            for p in range(start, end):
                if p in qset:
                    for role in range(N_ROLES):
                        x[0, p - start, L.ROLE + role] = 1.0
            Kn = at.W_k.linear(x).view(1, end - start, H, HD).transpose(1, 2)[0]   # [H, n, HD]
            Vn = at.W_v.linear(x).view(1, end - start, H, HD).transpose(1, 2)[0]
            Qn = at.W_q.linear(x).view(1, end - start, H, HD).transpose(1, 2)[0]
            Kall[:, start:end] = Kn.index_select(0, hl_t)
            Vall[:, start:end] = Vn.index_select(0, hl_t)
            for p in range(start, end):
                if p in qset:
                    Qq[:, q_index[p]] = Qn.index_select(0, hl_t)[:, p - start]
    print(f"  [{label}] block-0 K/V/Q projected for {S} rows, {Hl} live LOCAL heads {local_live} "
          f"(global on block 0: {glob}); {time.time()-t0:.0f}s RSS {_rss():.2f} GB", flush=True)
    sl = slopes.index_select(0, hl_t).view(Hl, 1)
    scale = at.scale
    W = 64
    stats = {"label": label, "rows": S, "query_rows": len(qpos), "live_local_heads": local_live,
             "global_heads_block0": glob, "slopes_local": sorted(set(sl.flatten().tolist())),
             "max_weight_dist_ge_30": 0.0, "max_weight_dist_ge_64": 0.0,
             "min_deficit_dist_ge_30": float("inf"), "max_argmax_dist": 0,
             "windowed_vs_full_out_linf": 0.0, "n_queries_with_nonzero_tail_30": 0,
             "min_winner_weight": 1.0}
    pos_all = torch.arange(S, dtype=torch.float32)
    t0 = time.time()
    with torch.no_grad():
        for qi, p in enumerate(qpos):
            Kp = Kall[:, :p + 1]                                   # causal keys
            Vp = Vall[:, :p + 1]
            q = Qq[:, qi].unsqueeze(1)                             # [Hl, 1, HD]
            sc = torch.bmm(q, Kp.transpose(1, 2)).squeeze(1) * scale   # [Hl, p+1]
            dist = (p - pos_all[:p + 1]).view(1, -1)
            sc = sc - sl * dist
            a = softmax1(sc, dim=-1)                               # fp32, as the runtime
            tail30 = dist.flatten() >= 30
            tail64 = dist.flatten() >= 64
            if bool(tail30.any()):
                w30 = a[:, tail30].max().item()
                stats["max_weight_dist_ge_30"] = max(stats["max_weight_dist_ge_30"], w30)
                if w30 > 0.0:
                    stats["n_queries_with_nonzero_tail_30"] += 1
                m = torch.clamp(sc.max(dim=-1, keepdim=True)[0], min=0.0)
                deficit = (m - sc[:, tail30]).min().item()
                stats["min_deficit_dist_ge_30"] = min(stats["min_deficit_dist_ge_30"], deficit)
            if bool(tail64.any()):
                stats["max_weight_dist_ge_64"] = max(stats["max_weight_dist_ge_64"], a[:, tail64].max().item())
            am = a.argmax(dim=-1)
            stats["max_argmax_dist"] = max(stats["max_argmax_dist"], int((p - am).max().item()))
            stats["min_winner_weight"] = min(stats["min_winner_weight"], a.max(dim=-1)[0].min().item())
            out_full = torch.bmm(a.unsqueeze(1), Vp).squeeze(1)    # [Hl, HD]
            keep = (dist.flatten() < W)
            a_w = softmax1(sc.masked_fill(~keep.view(1, -1), float("-inf")), dim=-1)
            out_w = torch.bmm(a_w.unsqueeze(1), Vp).squeeze(1)
            stats["windowed_vs_full_out_linf"] = max(stats["windowed_vs_full_out_linf"],
                                                     (out_full - out_w).abs().max().item())
    stats["wall_s"] = time.time() - t0
    stats["verdict"] = ("PASS" if stats["max_weight_dist_ge_30"] == 0.0 and
                        stats["windowed_vs_full_out_linf"] == 0.0 and stats["max_argmax_dist"] < 30 else "FAIL")
    print(f"  [{label}] queries={len(qpos)}: max weight at dist>=30: {stats['max_weight_dist_ge_30']:.3e} "
          f"(>=64: {stats['max_weight_dist_ge_64']:.3e}); min deficit beyond one frame: "
          f"{stats['min_deficit_dist_ge_30']:.1f}; max argmax dist {stats['max_argmax_dist']}; "
          f"min winner weight {stats['min_winner_weight']:.6f}; windowed(W=64) vs full L-inf "
          f"{stats['windowed_vs_full_out_linf']:.3e} -> {stats['verdict']}  ({stats['wall_s']:.0f}s)", flush=True)
    return stats


def part_a_block0_quine() -> dict:
    _set_sp_init(0xF0)
    from c4_min.pf_speculative import draft_pf_program
    from c4_min.quine_prtf import build_quine
    _hdr("A-block0  quine (1199 steps, 37.6k tokens): block-0 LOCAL heads, unbounded block-0 KV")
    model, L = _build_streaming(code_size=64)
    code, seed_mem, S = build_quine()
    draft = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF, data_seg=seed_mem)
    assert draft.halted and list(draft.out) == list(S)
    return {"quine": block0_window_audit(model, L, code, draft, "quine_prtf")}


def part_a_quine_verify(K: int = 16, max_steps: Optional[int] = None) -> dict:
    """The actual 'quine gap' workload on the BOUNDED runtime (W=64 drop-KV +
    content-bound global + exact-evict), CPU: decode gate vs the draft (all_matched,
    PRTF visible output == own source), the cache bound, the schedule audit, and the
    content-bound gate audit on every row blocks 7/11 project.  (The UNBOUNDED
    whole-model reference is infeasible at 37.6k tokens — 6.2 MB/token of KV; the
    block-0 unbounded audit is ``part_a_block0_quine``.)"""
    import torch
    _set_sp_init(0xF0)
    from c4_min.pf_speculative import draft_pf_program
    from c4_min.quine_prtf import build_quine
    from c4_min.nibble_pure_forward import N_ROLES
    from c4_min.local_attention import _store_gate_channel
    _hdr(f"A-quine-verify  bounded runtime on the 1199-step quine (K={K}, CPU)")
    model, L = _build_streaming(code_size=64)
    names = list(L._block_names)
    b_mem, b_stk = names.index("mem-cam"), names.index("stack-pop-cam")
    cR = _store_gate_channel()
    gate_blocks = {b_mem: ([N_ROLES], cR), b_stk: ([N_ROLES + 1, N_ROLES + 2], cR)}
    code, seed_mem, S = build_quine()
    full = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF, data_seg=seed_mem)
    assert full.halted and list(full.out) == list(S)
    draft = full if max_steps is None else draft_pf_program(code, max_steps=max_steps, mask=0xFFFFFFFF,
                                                            data_seg=seed_mem)
    want_out = list(S) if max_steps is None else list(draft.out or [])
    print(f"  quine: steps={draft.step_count}{'' if max_steps is None else ' (PREFIX of 1199)'} tokens={len(draft.tokens)} "
          f"seeds={len(seed_mem)} source bytes={len(S)} compute_mode={COMPUTE_MODE}", flush=True)
    vr, st, out, _rows, auds, dt = _run_verify(model, L, code, draft, bounded=True, K=K,
                                               record_blocks=[], gate_blocks=gate_blocks, record_qpos=None)
    fm = vr.first_mismatch
    res = {"steps": draft.step_count, "prefix": max_steps, "tokens": len(draft.tokens), "K": K,
           "compute_mode": COMPUTE_MODE,
           "all_matched": vr.all_matched, "accepted": vr.accepted_steps,
           "first_mismatch": ({k: fm[k] for k in fm if k in ("step", "kind", "got", "want", "query_pos")} if fm else None),
           "visible_output_equals_source": (out == want_out), "n_visible_bytes": len(out),
           "max_cache_global_rows": st.get("max_cache_size"), "total_evicted": st.get("total_evicted"),
           "sched": {k: st.get(k) for k in ("sched_stores", "sched_superseded", "sched_dead_unread",
                                             "sched_live", "sched_read_after_free")},
           "evict_rounds": st.get("evict_rounds"), "forwards": st.get("forwards"), "wall_s": dt,
           "gate_audit": {str(b): {"rows": a.n_rows, "keep_mismatch": a.keep_mismatch,
                                   "gate_store_range": [min(a.gate_store), max(a.gate_store)] if a.gate_store else None,
                                   "gate_nonstore_range": [min(a.gate_nonstore), max(a.gate_nonstore)] if a.gate_nonstore else None}
                          for b, a in auds.items()},
           "rss_gb": _rss()}
    print(f"  bounded quine: matched={vr.all_matched} accepted={vr.accepted_steps}/{draft.step_count} "
          f"visible==source: {res['visible_output_equals_source']} ({len(out)} B) max global cache rows="
          f"{st.get('max_cache_size')} evicted={st.get('total_evicted')} rounds={st.get('evict_rounds')} "
          f"sched={res['sched']} ({dt:.0f}s, RSS {_rss():.2f} GB)"
          + (f"  FIRST MISMATCH {res['first_mismatch']}" if fm else ""), flush=True)
    for b, a in auds.items():
        print(f"  gate audit block {b} ({names[b]}): rows={a.n_rows} keep!=IS_STORE: {a.keep_mismatch}; "
              f"store gate {res['gate_audit'][str(b)]['gate_store_range']} non-store {res['gate_audit'][str(b)]['gate_nonstore_range']}")
    return res


# =============================================================================
# A-verify.  Bounded vs unbounded verify_blocks + gate audit + gap-2 witness.
# =============================================================================
class _RowRecorder:
    """Record a block's OUTPUT residual at every row, keyed by absolute position.

    ``SparseBlock.__call__`` dispatches ``self.attn.forward(...)`` then
    ``self.ffn.forward(a)`` (the block output), so we wrap the attention to stash the
    span's ``q_positions`` and the FFN forward to capture the output rows.  (Small
    programs only — every row is kept.)"""

    def __init__(self, blk):
        self.blk = blk
        self.rows: Dict[int, "torch.Tensor"] = {}
        self._orig_attn = blk.attn.forward
        self._orig_ffn = blk.ffn.forward
        self._qpos = None

    def install(self):
        rec = self
        import torch

        def attn_fwd(x, past_kv=None, q_positions=None, use_cache=False):
            rec._qpos = (q_positions if q_positions is not None else torch.arange(x.shape[1]))
            return rec._orig_attn(x, past_kv=past_kv, q_positions=q_positions, use_cache=use_cache)

        def ffn_fwd(a, *args, **kwargs):
            out = rec._orig_ffn(a, *args, **kwargs)
            qpl = rec._qpos.detach().cpu().tolist() if rec._qpos is not None else list(range(a.shape[1]))
            for i, p in enumerate(qpl):
                rec.rows[int(p)] = out[0, i].detach().clone()
            return out
        self.blk.attn.forward = attn_fwd
        self.blk.ffn.forward = ffn_fwd

    def uninstall(self):
        if "forward" in self.blk.attn.__dict__:
            del self.blk.attn.__dict__["forward"]
        if "forward" in self.blk.ffn.__dict__:
            del self.blk.ffn.__dict__["forward"]


class _GateAuditor:
    """Wrap a CAM block's ``attn.forward``: for every row projected in a span,
    record the global heads' store-role gate channel ``K[:, cR]`` and (at the
    query rows) the softmax1 weights the GLOBAL head puts on each cached row."""

    def __init__(self, attn, global_heads: List[int], cR: int, store_positions: set):
        self.attn = attn
        self.gh = global_heads
        self.cR = cR
        self.store_positions = store_positions
        self.gate_store: List[float] = []
        self.gate_nonstore: List[float] = []
        self.keep_mismatch = 0
        self.n_rows = 0
        self.weights_at: Dict[int, List[Tuple[int, float]]] = {}   # qpos -> [(kpos, w)]
        self._orig = attn.forward

    def install(self, record_qpos: Optional[set] = None):
        aud = self
        import torch
        from c4_min.blogspec_model import softmax1
        from c4_min.nibble_pure_forward_cached import _SplitPastKV

        def fwd(x, past_kv=None, q_positions=None, use_cache=False):
            B, S, D = x.shape
            H, HD = aud.attn.n_heads, aud.attn.head_dim
            Kn = aud.attn.W_k.linear(x).view(B, S, H, HD).transpose(1, 2)[0]   # [H,S,HD]
            qp = (q_positions if q_positions is not None else torch.arange(S)).detach().cpu().tolist()
            gate = Kn[aud.gh][:, :, aud.cR]                                      # [Hg, S]
            p_est = (-gate).clamp(min=0).max().item()
            for i, p in enumerate(qp):
                g = gate[:, i].min().item()
                is_store = int(p) in aud.store_positions
                (aud.gate_store if is_store else aud.gate_nonstore).append(g)
                aud.n_rows += 1
                if p_est > 0:
                    keep = bool((gate[:, i] > -0.5 * p_est).any())
                    if keep != is_store:
                        aud.keep_mismatch += 1
            if record_qpos:
                # full-cache softmax1 weights of the FIRST global head at recorded query rows
                Q = aud.attn.W_q.linear(x).view(B, S, H, HD).transpose(1, 2)[0]
                h0 = aud.gh[0]
                if isinstance(past_kv, _SplitPastKV):
                    gi = past_kv.g_idx.tolist().index(h0) if past_kv.Kg is not None else None
                    if past_kv.Kg is not None:
                        Kc = torch.cat([past_kv.Kg[0, gi], Kn[h0]], dim=0)
                        kpos = torch.cat([past_kv.posg, torch.tensor(qp)], dim=0)
                    else:
                        Kc, kpos = Kn[h0], torch.tensor(qp)
                elif past_kv is not None:
                    Kc = torch.cat([past_kv[0][0, h0], Kn[h0]], dim=0)
                    kpos = torch.cat([past_kv[2], torch.tensor(qp)], dim=0)
                else:
                    Kc, kpos = Kn[h0], torch.tensor(qp)
                for i, p in enumerate(qp):
                    if int(p) in record_qpos:
                        sc = (Q[h0, i] @ Kc.T) * aud.attn.scale
                        dist = (p - kpos).float()
                        sc = sc - aud.attn.alibi_slopes[h0] * dist.abs()
                        sc = sc.masked_fill(kpos > p, float("-inf"))
                        a = softmax1(sc.unsqueeze(0), dim=-1)[0]
                        nz = [(int(kpos[j]), a[j].item()) for j in range(a.numel()) if a[j].item() != 0.0]
                        aud.weights_at[int(p)] = nz
            return aud._orig(x, past_kv=past_kv, q_positions=q_positions, use_cache=use_cache)
        self.attn.forward = fwd

    def uninstall(self):
        if "forward" in self.attn.__dict__:
            del self.attn.__dict__["forward"]


def _store_positions(draft) -> set:
    from c4_min.nibble_evict_schedule import store_row_position
    return {store_row_position(f, draft.code_off) for f in (draft.store_log or {})}


def _run_verify(model, L, code, draft, *, bounded: bool, K: int, record_blocks: List[int],
                gate_blocks: Optional[Dict[int, Tuple[List[int], int]]] = None,
                record_qpos: Optional[set] = None):
    import torch
    from c4_min.pf_speculative import verify_blocks
    from c4_min.local_attention import install_local_attention, uninstall_local_attention
    uninstall_local_attention(model)
    for b in range(len(model.blocks)):
        if "forward" in model.blocks[b].__dict__:
            del model.blocks[b].__dict__["forward"]
        if "forward" in model.blocks[b].attn.__dict__:
            del model.blocks[b].attn.__dict__["forward"]
    if bounded:
        install_local_attention(model, window=64, drop_local_kv=True, content_bound_global=True)
    recs = {b: _RowRecorder(model.blocks[b]) for b in record_blocks}
    for r in recs.values():
        r.install()
    auds = {}
    if gate_blocks:
        sp = _store_positions(draft)
        for b, (gh, cR) in gate_blocks.items():
            auds[b] = _GateAuditor(model.blocks[b].attn, gh, cR, sp)
            auds[b].install(record_qpos=record_qpos)
    stats: dict = {}
    out: List[int] = []
    t0 = time.time()
    with torch.no_grad():
        vr = verify_blocks(model, L, code, draft, block_steps=K, device="cpu",
                           evict=bounded, mask=0xFFFFFFFF, stats=stats, fast=True,
                           collect_out=out, evict_interval_steps=(K if bounded else None),
                           evict_schedule=(True if bounded else False),
                           exact_evict=(True if bounded else False))
    dt = time.time() - t0
    for r in recs.values():
        r.uninstall()
    for a in auds.values():
        a.uninstall()
    uninstall_local_attention(model)
    return vr, stats, out, {b: r.rows for b, r in recs.items()}, auds, dt


def _linf_rows(ra: Dict[int, "torch.Tensor"], rb: Dict[int, "torch.Tensor"], qpos: List[int]):
    worst = (0.0, None, None)
    for p in qpos:
        if p in ra and p in rb:
            d = (ra[p] - rb[p]).abs()
            m = d.max().item()
            if m > worst[0]:
                worst = (m, p, int(d.argmax().item()))
    return worst


def part_a_verify(long: bool = False) -> dict:
    import torch
    _set_sp_init(0xFC)
    from c4_min import isa
    from c4_min.pf_speculative import draft_pf_program
    from c4_min.nibble_pure_forward import N_ROLES
    from c4_min.local_attention import _store_gate_channel
    _hdr("A-verify  bounded-KV (W=64 drop-KV + content-bound + exact-evict) vs UNBOUNDED verify_blocks")
    model, L = _build_streaming(code_size=192)
    names = list(L._block_names)
    b_mem, b_stk = names.index("mem-cam"), names.index("stack-pop-cam")
    cR = _store_gate_channel()
    gate_blocks = {b_mem: ([N_ROLES], cR), b_stk: ([N_ROLES + 1, N_ROLES + 2], cR)}
    last = len(model.blocks) - 1
    progs = {
        # store/load micro program: PSH stores @SP-4, SI stores @200 (distinct addresses)
        "P0_store_load": isa.assemble([("IMM", 200), ("PSH", 0), ("IMM", 66), ("SI", 0),
                                       ("IMM", 200), ("LI", 0), ("HALT", 0)]),
        # GAP-2 WITNESS: PSH@A (s1), ADD pops A (s2), PSH@A again (s3) -> the s1 row is
        # superseded 2 frames (60 tokens) later; the pop at s4 reads A: the OLDER row's
        # softmax1 weight is e^-60 = 8.8e-27 (NOT 0 in fp32) and its nibble-0 (8) lands on
        # the winner's nibble-0 (16 -> 0) => unbounded output lane = 8*8.8e-27 != 0.
        "M2_gap2_witness": isa.assemble([("IMM", 8), ("PSH", 0), ("ADD", 0), ("PSH", 0),
                                         ("ADD", 0), ("HALT", 0)]),
    }
    res = {"programs": {}}
    for lbl, code in progs.items():
        draft = draft_pf_program(code, max_steps=1000, mask=0xFFFFFFFF)
        qpos = list(draft.win_starts)
        print(f"\n  [{lbl}] steps={draft.step_count} tokens={len(draft.tokens)} stores={dict(draft.store_log)} "
              f"reads={dict(draft.read_log)} final_ax={draft.final_ax_masked}", flush=True)
        K = 2 if lbl.startswith("M2") else 8
        rq = set(qpos)
        vr_u, st_u, out_u, rows_u, aud_u, dt_u = _run_verify(
            model, L, code, draft, bounded=False, K=K, record_blocks=[b_stk, b_mem, last],
            gate_blocks=gate_blocks, record_qpos=rq)
        vr_b, st_b, out_b, rows_b, aud_b, dt_b = _run_verify(
            model, L, code, draft, bounded=True, K=K, record_blocks=[b_stk, b_mem, last],
            gate_blocks=gate_blocks, record_qpos=rq)
        li = {str(b): _linf_rows(rows_u[b], rows_b[b], qpos) for b in (b_stk, b_mem, last)}
        r = {"steps": draft.step_count, "K": K,
             "unbounded": {"all_matched": vr_u.all_matched, "accepted": vr_u.accepted_steps,
                           "final_ax": vr_u.decoded_final_ax, "max_cache": st_u.get("max_cache_size"),
                           "wall_s": dt_u},
             "bounded": {"all_matched": vr_b.all_matched, "accepted": vr_b.accepted_steps,
                         "final_ax": vr_b.decoded_final_ax, "max_cache": st_b.get("max_cache_size"),
                         "total_evicted": st_b.get("total_evicted"),
                         "sched_read_after_free": st_b.get("sched_read_after_free"), "wall_s": dt_b},
             "decode_identical": (vr_u.all_matched == vr_b.all_matched and
                                  vr_u.decoded_final_ax == vr_b.decoded_final_ax and out_u == out_b),
             "hidden_linf_at_query_rows": {f"block{b}({names[b] if b < len(names) else 'last'})": li[str(b)]
                                           for b in (b_stk, b_mem, last)},
             "gate_audit_bounded": {str(b): {"rows": a.n_rows, "keep_mismatch": a.keep_mismatch,
                                             "gate_store_range": [min(a.gate_store), max(a.gate_store)] if a.gate_store else None,
                                             "gate_nonstore_range": [min(a.gate_nonstore), max(a.gate_nonstore)] if a.gate_nonstore else None}
                                    for b, a in aud_b.items()},
             "global_head_weights_unbounded": {str(p): w for p, w in aud_u[b_stk].weights_at.items() if len(w) > 1},
             "global_head_weights_bounded": {str(p): w for p, w in aud_b[b_stk].weights_at.items() if len(w) > 1},
             }
        print(f"  unbounded: matched={vr_u.all_matched} final={vr_u.decoded_final_ax} cache={st_u.get('max_cache_size')} "
              f"({dt_u:.0f}s) | bounded: matched={vr_b.all_matched} final={vr_b.decoded_final_ax} "
              f"cache={st_b.get('max_cache_size')} evicted={st_b.get('total_evicted')} raf={st_b.get('sched_read_after_free')} "
              f"({dt_b:.0f}s) | decode identical: {r['decode_identical']}")
        for b in (b_stk, b_mem, last):
            m, p, dmx = li[str(b)]
            print(f"  hidden L-inf vs unbounded @ block {b} ({names[b] if b < len(names) else 'last'}): {m:.3e}"
                  + (f" at qpos {p} dim {dmx}" if p is not None else ""))
        for b, a in aud_b.items():
            print(f"  gate audit (bounded) block {b}: rows={a.n_rows} keep!=IS_STORE: {a.keep_mismatch}; "
                  f"gate store rows in {r['gate_audit_bounded'][str(b)]['gate_store_range']}, "
                  f"non-store rows in {r['gate_audit_bounded'][str(b)]['gate_nonstore_range']}")
        for p, w in aud_u[b_stk].weights_at.items():
            if len(w) > 1:
                print(f"  UNBOUNDED stack-pop head weights at qpos {p}: {w}")
        for p, w in aud_b[b_stk].weights_at.items():
            if len(w) > 1:
                print(f"  BOUNDED   stack-pop head weights at qpos {p}: {w}")
        res["programs"][lbl] = r
    if long:
        from c4_min.bench_fast_path import build_loop_countdown, build_malloc
        for lbl, code in (("loop_countdown_10", build_loop_countdown(10)[0]),
                          ("malloc_16", build_malloc(16)[0])):
            draft = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF)
            print(f"\n  [{lbl}] bounded-only decode gate: steps={draft.step_count} tokens={len(draft.tokens)}", flush=True)
            vr_b, st_b, out_b, _rows, aud_b, dt_b = _run_verify(
                model, L, code, draft, bounded=True, K=16, record_blocks=[],
                gate_blocks=gate_blocks, record_qpos=None)
            res["programs"][lbl] = {"bounded_only": True, "steps": draft.step_count,
                                    "all_matched": vr_b.all_matched, "final_ax": vr_b.decoded_final_ax,
                                    "draft_final_ax": draft.final_ax_masked,
                                    "max_cache": st_b.get("max_cache_size"),
                                    "total_evicted": st_b.get("total_evicted"),
                                    "sched_read_after_free": st_b.get("sched_read_after_free"),
                                    "gate_keep_mismatch": {str(b): a.keep_mismatch for b, a in aud_b.items()},
                                    "wall_s": dt_b}
            print(f"  bounded: matched={vr_b.all_matched} final={vr_b.decoded_final_ax} (draft {draft.final_ax_masked}) "
                  f"cache={st_b.get('max_cache_size')} evicted={st_b.get('total_evicted')} "
                  f"raf={st_b.get('sched_read_after_free')} gate keep!=IS_STORE {[a.keep_mismatch for a in aud_b.values()]} ({dt_b:.0f}s)")
            block0_window_audit(model, L, code, draft, lbl)
    res["rss_gb"] = _rss()
    return res


# =============================================================================
# C-model.  Fast-path draft scenarios on the real model.
# =============================================================================
def _rebuild_tokens(draft) -> List[int]:
    """Reproduce ``draft.tokens`` from frames + store_log (so a MUTATED draft's token
    stream is regenerated consistently).  Asserted equal on the clean draft."""
    from c4_min.nibble_pure_forward_complete import _build_frame, SP_INIT
    from c4_min import blogspec_vocab as V
    n_seed = 0
    while n_seed in draft.store_log:
        n_seed += 1
    toks = [V.BOS]
    for k in range(n_seed):
        a, v = draft.store_log[k]
        toks += _build_frame(0, 0, SP_INIT, SP_INIT, 0, mem_addr=a, mem_val=v)
    toks += _build_frame(0, 0, SP_INIT, SP_INIT, 0)
    for s, fr in enumerate(draft.frames):
        if fr.get("is_halt"):
            break
        f_idx = n_seed + 1 + s
        if fr["is_store"]:
            a, v = draft.store_log[f_idx]
            toks += _build_frame(fr["pc"], fr["ax"], fr["sp"], fr["bp"], fr["stk"], mem_addr=a, mem_val=v)
        else:
            toks += _build_frame(fr["pc"], fr["ax"], fr["sp"], fr["bp"], fr["stk"])
    return toks


def _mutate(draft, *, store_val: Optional[Tuple[int, int]] = None,
            store_addr: Optional[Tuple[int, int]] = None,
            ax_from_step: Optional[Tuple[int, int]] = None,
            ax_at_step: Optional[Tuple[int, int]] = None):
    d = copy.deepcopy(draft)
    if store_val is not None:
        f, v = store_val
        a, _ = d.store_log[f]
        d.store_log[f] = (a, v)
        s = f - 1
        d.frames[s]["s_val"] = v
    if store_addr is not None:
        f, a2 = store_addr
        _, v = d.store_log[f]
        d.store_log[f] = (a2, v)
        d.frames[f - 1]["s_addr"] = a2
    if ax_from_step is not None:
        s0, v = ax_from_step
        for s in range(s0, len(d.frames)):
            d.frames[s]["ax"] = v
        d.final_ax_masked = d.frames[-1]["ax"]
    if ax_at_step is not None:
        s0, v = ax_at_step
        d.frames[s0]["ax"] = v
    d.tokens = _rebuild_tokens(d)
    return d


def part_c_model() -> dict:
    import torch
    _set_sp_init(0xFC)
    from c4_min import isa
    from c4_min.pf_speculative import draft_pf_program, verify_blocks
    from c4_min.local_attention import install_local_attention, uninstall_local_attention
    import c4_min.direct_cam_batched as DC
    from c4_min.nibble_evict_schedule import resolve_load_rows, ResolvedRead
    _hdr("C-model  fast-path draft scenarios on the real streaming VM")
    model, L = _build_streaming(code_size=192)
    code = isa.assemble([("IMM", 200), ("PSH", 0), ("IMM", 66), ("SI", 0),
                         ("IMM", 200), ("LI", 0), ("HALT", 0)])
    clean = draft_pf_program(code, max_steps=100, mask=0xFFFFFFFF)
    assert _rebuild_tokens(clean) == clean.tokens, "token rebuild must reproduce the clean draft"
    si_frame = [f for f, (a, v) in clean.store_log.items() if a == 200][0]
    li_step = [s for s, fr in enumerate(clean.frames) if fr["op"] == "LI"][0]
    print(f"  program: {[str(i) for i in code]}  store_log={dict(clean.store_log)} read_log={dict(clean.read_log)} "
          f"SI frame={si_frame} LI step={li_step} true final AX={clean.final_ax_masked}")
    drafts = {
        "clean": (clean, "accept, correct"),
        # register corruption at the IMM 66 step (frame says 67; later frames untouched)
        "R1_register_token_corrupt": (_mutate(clean, ax_at_step=2, ) if False else
                                      _mutate(clean, ax_at_step=(2, 67)), "caught at step 2 on every path"),
        # SELF-CONSISTENT wrong store VALUE: store_log/MEM token say 99, LI frame says 99
        "E_log_store_value_selfconsistent": (_mutate(clean, store_val=(si_frame, 99), ax_from_step=(li_step, 99)),
                                             "store content draft-authored on EVERY path -> accepted, WRONG (99)"),
        # SELF-CONSISTENT wrong store ADDRESS: stored @201, LI(200) -> ZFOD 0 consistently
        "E_log_store_addr_selfconsistent": (_mutate(clean, store_addr=(si_frame, 201), ax_from_step=(li_step, 0)),
                                            "accepted, WRONG (0) on every path"),
        # resolution-table corruption (the audit's scenario E): store_log intact (66), the
        # draft's RESOLVED read says 99 and frames say 99 -> direct-CAM injects 99.
        "E_tbl_resolution_value": (_mutate(clean, ax_from_step=(li_step, 99)), "direct-CAM accepts WRONG; softmax/faithful reject"),
        # resolution-table ADDRESS swap: the resolved row claims address 201 (value 99)
        "E_tbl_resolution_addr": (_mutate(clean, ax_from_step=(li_step, 99)), "direct-CAM accepts WRONG; +VERIFY_ADDR catches"),
    }
    configs = {
        "softmax": {},
        "direct_cam": {"C4_DIRECT_CAM_BATCHED": "1"},
        "direct_cam+verify_addr": {"C4_DIRECT_CAM_BATCHED": "1", "C4_DIRECT_CAM_VERIFY_ADDR": "1"},
        "faithful_attn_evict": {"C4_DIRECT_CAM_BATCHED": "1", "C4_FAITHFUL_ATTN_EVICT": "1"},
    }
    flag_keys = ["C4_DIRECT_CAM_BATCHED", "C4_DIRECT_CAM_VERIFY_ADDR", "C4_FAITHFUL_ATTN_EVICT"]
    orig_resolve = DC.resolve_load_rows
    results = {}
    for dname, (d, expect) in drafts.items():
        results[dname] = {"expect": expect, "draft_final_ax": d.final_ax_masked, "runs": {}}
        for cname, env in configs.items():
            for k in flag_keys:
                os.environ.pop(k, None)
            os.environ.update(env)
            # resolution-table corruption = patch the resolver direct-CAM consults
            if dname.startswith("E_tbl"):
                def patched(draft, _o=orig_resolve, _addr=(201 if dname.endswith("addr") else None)):
                    rr = _o(draft)
                    for f, lst in rr.items():
                        rr[f] = [ResolvedRead(r.head, r.read_frame, (_addr if (_addr and r.head == "mem") else r.addr),
                                              r.store_frame, r.store_position,
                                              (99 if r.head == "mem" else r.value)) for r in lst]
                    return rr
                DC.resolve_load_rows = patched
            else:
                DC.resolve_load_rows = orig_resolve
            # reset forwards + (re)install the local split direct-CAM needs
            for b in range(len(model.blocks)):
                if "forward" in model.blocks[b].attn.__dict__:
                    del model.blocks[b].attn.__dict__["forward"]
            uninstall_local_attention(model)
            install_local_attention(model, window=64, drop_local_kv=True, content_bound_global=True)
            stats: dict = {}
            t0 = time.time()
            with torch.no_grad():
                vr = verify_blocks(model, L, code, d, block_steps=8, device="cpu", evict=False,
                                   mask=0xFFFFFFFF, stats=stats, fast=True)
            dt = time.time() - t0
            fm = vr.first_mismatch
            run = {"accepted": vr.accepted_steps, "all_matched": vr.all_matched,
                   "decoded_final_ax": vr.decoded_final_ax,
                   "first_mismatch": ({k: fm[k] for k in fm if k in ("step", "kind", "got", "want", "query_pos")} if fm else None),
                   "cam_addr_divergence": stats.get("cam_addr_divergence"),
                   "accepted_wrong": bool(vr.all_matched and d.final_ax_masked != clean.final_ax_masked),
                   "wall_s": dt}
            results[dname]["runs"][cname] = run
            print(f"  {dname:36s} {cname:24s} accepted={vr.accepted_steps}/{d.step_count} matched={vr.all_matched} "
                  f"final={vr.decoded_final_ax} (draft {d.final_ax_masked}, truth {clean.final_ax_masked}) "
                  f"{'ACCEPTED-WRONG' if run['accepted_wrong'] else ''} "
                  f"{('mismatch@' + str(fm.get('step')) + ' ' + str(fm.get('kind', '')) + ' got ' + str(fm.get('got')) + ' want ' + str(fm.get('want'))) if fm else ''} "
                  f"({dt:.0f}s)", flush=True)
    DC.resolve_load_rows = orig_resolve
    for k in flag_keys:
        os.environ.pop(k, None)
    uninstall_local_attention(model)
    # the theorem table
    th = {
        "clean_accepted_everywhere": all(r["all_matched"] for r in results["clean"]["runs"].values()),
        "register_corruption_caught_everywhere": all(not r["all_matched"] for r in results["R1_register_token_corrupt"]["runs"].values()),
        "store_value_selfconsistent_accepted_wrong_everywhere": all(r["accepted_wrong"] for r in results["E_log_store_value_selfconsistent"]["runs"].values()),
        "store_addr_selfconsistent_accepted_wrong_everywhere": all(r["accepted_wrong"] for r in results["E_log_store_addr_selfconsistent"]["runs"].values()),
        "resolution_value_corrupt_accepted_wrong_direct_cam_only": (
            results["E_tbl_resolution_value"]["runs"]["direct_cam"]["accepted_wrong"]
            and results["E_tbl_resolution_value"]["runs"]["direct_cam+verify_addr"]["accepted_wrong"]
            and not results["E_tbl_resolution_value"]["runs"]["softmax"]["all_matched"]
            and not results["E_tbl_resolution_value"]["runs"]["faithful_attn_evict"]["all_matched"]),
        "resolution_addr_corrupt_caught_by_verify_addr": (
            results["E_tbl_resolution_addr"]["runs"]["direct_cam"]["accepted_wrong"]
            and not results["E_tbl_resolution_addr"]["runs"]["direct_cam+verify_addr"]["all_matched"]),
    }
    for k, v in th.items():
        print(f"  {k}: {v}")
    return {"program": [str(i) for i in code], "truth_final_ax": clean.final_ax_masked,
            "scenarios": results, "theorems": th, "rss_gb": _rss()}


# =============================================================================
# B-model.  The lean fits-0.5B machine: real-weight ordinal battery + witnesses.
# =============================================================================
def _lean_load_step(vm, block_names, store_log, load_addr):
    """One LI step over an UNCOMPACTED store log through the real assembled lean
    forward up to the mem-cam layer (mirrors c4_min.test_latest_wins_memcam._load_step,
    extended to return the full head-0 attention row + scores + argmax row)."""
    import torch
    import torch.nn.functional as F
    import c4_min._e2e_inline_bake_916 as E
    from c4_min import isa
    from c4_min import qwen_full_vm as Q
    mem = block_names.index("mem-cam")
    code = isa.assemble([("IMM", 0), ("LI", 0), ("HALT", 0)])
    reg_state = {"PC": 1, "AX": load_addr, "SP": Q.SP_INIT, "BP": Q.SP_INIT, "STACK0": 0}
    x = Q._build_stream_and_overlay(vm, code, reg_state, store_log, load_addr)
    S = x.shape[1]
    B, H = 1, x.shape[2]
    q_pos = torch.arange(S).unsqueeze(0).expand(B, S)
    h = x
    out = None
    for li in range(mem + 1):
        layer = vm.layers[li]
        xn = vm._rmsnorm(h, layer.ln1)
        if layer.has_attn:
            if li == mem:
                nh, nkv, hd = vm.n_heads, vm.n_kv_heads, vm.head_dim
                q = F.linear(xn, layer.q_w, layer.q_b).view(B, S, nh, hd).transpose(1, 2)
                k = F.linear(xn, layer.k_w, layer.k_b).view(B, S, nkv, hd).transpose(1, 2)
                v = F.linear(xn, layer.v_w, layer.v_b).view(B, S, nkv, hd).transpose(1, 2)
                cos, sin = vm._rope_cos_sin(q_pos)
                q = vm._apply_rope(q, cos, sin)
                k = vm._apply_rope(k, cos, sin)
                Kr = k[:, :, None].expand(B, nkv, nh // nkv, S, hd).reshape(B, nh, S, hd)
                Vr = v[:, :, None].expand(B, nkv, nh // nkv, S, hd).reshape(B, nh, S, hd)
                sc = torch.matmul(q[:, :1, -1:], Kr[:, :1].transpose(-2, -1)) * hd ** -0.5   # head 0, query row
                sc = sc[0, 0, 0]                                                           # [S]
                p = torch.softmax(sc, -1)
                headout = torch.matmul(p.unsqueeze(0), Vr[0, 0])[0]
                nibs = [float(headout[j]) for j in range(8)]
                val = int(sum(round(n) * (16 ** j) for j, n in enumerate(nibs))) & 0xFFFFFFFF
                n_logsink = 9 if getattr(vm, "div_logsink", False) else 0
                rows = {1 + n_logsink + i: i for i in range(len(store_log))}
                am = int(p.argmax().item())
                out = {"val": val, "nibs": nibs, "argmax_row": am,
                       "argmax_is_store": am in rows,
                       "argmax_store_idx": rows.get(am),
                       "argmax_store": (store_log[rows[am]] if am in rows else None),
                       "p_argmax": p[am].item(), "p_bos": p[0].item(),
                       "score_rows": {i: sc[r].item() for r, i in rows.items() if store_log[i]["addr"] == load_addr},
                       "p_rows": {i: p[r].item() for r, i in rows.items() if store_log[i]["addr"] == load_addr},
                       "S": S}
                return out
            h = h + vm._attn(layer, xn, q_pos)
        xn2 = vm._rmsnorm(h, layer.ln2)
        xn2f = xn2.reshape(B * S, H)
        g = E._spmm(layer.gate_csr, xn2f)
        u = E._spmm(layer.up_csr, xn2f)
        h = h + E._spmm(layer.down_csr, F.silu(g) * u).reshape(B, S, H)
    return out


def part_b_model() -> dict:
    import torch
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    from c4_min import _e2e_floor_r16lean_916 as F16
    from c4_min import qwen_full_vm as Q
    _hdr("B-model  #923 lean machine: write-ordinal CAM on REAL weights")
    t0 = time.time()
    vm, info = F16.build_sparse_r16lean(dtype=torch.float32)
    names = info["block_names"]
    T = getattr(vm.QL, "mem_ord_state", {"T": 0})["T"]
    print(f"  [build] lean machine {time.time()-t0:.0f}s RSS {_rss():.2f} GB; T={T}; mem-cam layer {names.index('mem-cam')}")
    out: dict = {"T": T}
    # (0) structural: are the UPPER rotary half-lanes (32..63) of the mem-cam head-0
    #     query / group-0 key unused?  (If so the rotated score is sum q_l k_l cos(w_l D).)
    mem = names.index("mem-cam")
    layer = vm.layers[mem]
    hd = vm.head_dim
    qw = layer.q_w[0:hd]                      # head 0 rows
    kw = layer.k_w[0:hd]                      # kv group 0 rows
    out["upper_half_lane_max_abs"] = {"q": float(qw[hd // 2:].abs().max()), "k": float(kw[hd // 2:].abs().max())}
    lanes_q = sorted(set(torch.nonzero(qw.abs().sum(1) > 0).flatten().tolist()))
    lanes_k = sorted(set(torch.nonzero(kw.abs().sum(1) > 0).flatten().tolist()))
    out["used_lanes"] = {"q": lanes_q, "k": lanes_k}
    print(f"  mem-cam head-0 used lanes q={lanes_q} k={lanes_k}; upper-half max|w| q={out['upper_half_lane_max_abs']['q']:.3g} "
          f"k={out['upper_half_lane_max_abs']['k']:.3g}")

    def st(a, v):
        return {"addr": a, "val": v}

    # (1) exhaustive small UNCOMPACTED logs vs reference dict, through the real weights
    ops = [st(3, 9), st(3, 21), st(3, 42), st(5, 77), st(7, 22)]
    bat = {"cases": 0, "wrong": 0, "min_p_latest": 1.0, "min_margin_dup": float("inf"),
           "wrong_examples": [], "wall_s": 0.0}
    t1 = time.time()
    for Ln in range(1, 4):
        for seq in itertools.product(ops, repeat=Ln):
            log = list(seq)
            for la in (3, 5):
                want = 0
                for s in log:
                    if s["addr"] == la:
                        want = s["val"]
                r = _lean_load_step(vm, names, log, la)
                bat["cases"] += 1
                if r["val"] != want:
                    bat["wrong"] += 1
                    if len(bat["wrong_examples"]) < 8:
                        bat["wrong_examples"].append({"log": log, "load": la, "got": r["val"], "want": want,
                                                      "argmax_store": r["argmax_store"], "p_rows": r["p_rows"]})
                dups = [i for i, s in enumerate(log) if s["addr"] == la]
                if len(dups) >= 2:
                    pl = r["p_rows"][dups[-1]]
                    bat["min_p_latest"] = min(bat["min_p_latest"], pl)
                    s_lat = r["score_rows"][dups[-1]]
                    s_oth = max(r["score_rows"][i] for i in dups[:-1])
                    bat["min_margin_dup"] = min(bat["min_margin_dup"], s_lat - s_oth)
    bat["wall_s"] = time.time() - t1
    bat["verdict"] = "PASS" if bat["wrong"] == 0 else "FAIL"
    print(f"  exhaustive logs (|ops|=5, len<=3) x load{{3,5}}: cases={bat['cases']} wrong={bat['wrong']} "
          f"min p(latest dup)={bat['min_p_latest']:.6f} min margin latest-vs-superseded={bat['min_margin_dup']:.2f} "
          f"-> {bat['verdict']} ({bat['wall_s']:.0f}s)", flush=True)
    out["exhaustive_small_logs"] = bat

    # padding stores: distinct addresses never aliasing 3/5/7 under the 8-bit key
    def pad(g, start=8):
        rows = []
        a = start
        for i in range(g):
            while (a & 0xFF) in (2, 3, 5, 7) or (a & 0xFF) < 8:
                a += 1
            rows.append(st(a & 0xFF, (i % 200) + 1))
            a += 1
        return rows

    # (2) WITNESS 1: ordinal margin vs same-address gap (older 9@3 ... g pads ... 42@3)
    gaps = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 800, 1000]
    w1 = []
    for g in gaps:
        log = [st(3, 9)] + pad(g) + [st(3, 42)]
        r = _lean_load_step(vm, names, log, 3)
        i_old, i_new = 0, len(log) - 1
        margin = r["score_rows"][i_new] - r["score_rows"][i_old]
        w1.append({"gap": g, "S": r["S"], "got": r["val"], "want": 42, "p_latest": r["p_rows"][i_new],
                   "p_older": r["p_rows"][i_old], "margin_latest_minus_older": margin,
                   "argmax_store": r["argmax_store"]})
        print(f"  W1 ordinal gap={g:5d} (S={r['S']}): got={r['val']:3d} want=42 p_latest={r['p_rows'][i_new]:.4f} "
              f"p_older={r['p_rows'][i_old]:.4f} margin={margin:+.2f} argmax={r['argmax_store']}", flush=True)
    out["witness_ordinal_gap"] = w1
    # (3) WITNESS 2: cross-address 1-bit near-miss (2@77 is addr 3 with bit0 flipped), older by g
    w2 = []
    for g in gaps:
        log = [st(2, 77)] + pad(g) + [st(3, 42)]
        r = _lean_load_step(vm, names, log, 3)
        w2.append({"gap": g, "S": r["S"], "got": r["val"], "want": 42, "p_exact": r["p_rows"][len(log) - 1],
                   "argmax_store": r["argmax_store"], "p_argmax": r["p_argmax"]})
        print(f"  W2 near-miss gap={g:5d} (S={r['S']}): got={r['val']:3d} want=42 p_exact={r['p_rows'][len(log)-1]:.4f} "
              f"argmax={r['argmax_store']} p_argmax={r['p_argmax']:.4f}", flush=True)
    out["witness_cross_address_gap"] = w2
    # (4) WITNESS 3: exact row sinks at large distance (42@3 then g pads)
    w3 = []
    for g in [0, 500, 1000, 1500, 1800, 2000, 2200, 2500]:
        log = [st(3, 42)] + pad(g)
        r = _lean_load_step(vm, names, log, 3)
        w3.append({"gap": g, "S": r["S"], "got": r["val"], "want": 42, "p_exact": r["p_rows"][0],
                   "score_exact": r["score_rows"][0], "p_bos": r["p_bos"], "argmax_store": r["argmax_store"]})
        print(f"  W3 exact-row distance={g:5d} (S={r['S']}): got={r['val']:3d} want=42 p_exact={r['p_rows'][0]:.4f} "
              f"score={r['score_rows'][0]:+.2f} p_bos={r['p_bos']:.4f} argmax={r['argmax_store']}", flush=True)
    out["witness_exact_row_distance"] = w3
    # (5) WITNESS 4: class saturation (> T+1 writes to one address)
    w4 = []
    for n_w in (T + 1, T + 2, T + 3, T + 5):
        vals = list(range(1, n_w)) + [42]
        log = [st(3, v) for v in vals]
        r = _lean_load_step(vm, names, log, 3)
        pr = r["p_rows"]
        w4.append({"n_writes": n_w, "got": r["val"], "want": 42, "p_rows": [round(pr[i], 6) for i in range(len(log))],
                   "nibs": [round(n, 6) for n in r["nibs"][:3]]})
        print(f"  W4 saturation n_writes={n_w} (T+1={T+1}): got={r['val']:3d} want=42 p_rows={[round(pr[i],4) for i in range(len(log))]} "
              f"nib0..2={[round(n,4) for n in r['nibs'][:3]]}", flush=True)
    out["witness_saturation"] = w4
    out["rss_gb"] = _rss()
    return out


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    help="a-block0-quine | a-verify | a-verify-long | a-quine-verify | c-model | b-model")
    ap.add_argument("--compute-mode", default="dense_kernel",
                    help="dense_kernel (bit-identical reference GEMMs) | sparse_mm (fast CPU; fp-accum residue)")
    ap.add_argument("--max-steps", type=int, default=None, help="a-quine-verify: verify only a step PREFIX")
    args = ap.parse_args()
    global COMPUTE_MODE
    COMPUTE_MODE = args.compute_mode
    t0 = time.time()
    if args.part == "a-block0-quine":
        _save("a_model_block0_quine", part_a_block0_quine())
    elif args.part == "a-verify":
        _save("a_model_verify", part_a_verify(long=False))
    elif args.part == "a-verify-long":
        _save("a_model_verify_long", part_a_verify(long=True))
    elif args.part == "a-quine-verify":
        tag = "" if args.max_steps is None else f"_prefix{args.max_steps}"
        _save(f"a_model_quine_verify{tag}", part_a_quine_verify(max_steps=args.max_steps))
    elif args.part == "c-model":
        _save("c_model", part_c_model())
    elif args.part == "b-model":
        _save("b_model", part_b_model())
    else:
        raise SystemExit(f"unknown part {args.part}")
    print(f"\n[done] {time.time()-t0:.0f}s  peak RSS {_rss():.2f} GB")


if __name__ == "__main__":
    main()
