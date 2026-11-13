#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""proof_runtime.py — W-C runtime-SEMANTICS proofs (model-free half).

Subjects (docs/INTERP_PROOF_COVERAGE.md §C):
  A. KV eviction / bounded-KV  — ``c4_min/local_attention.py`` (DROP-KV sliding
     window), ``c4_min/nibble_pure_forward_cached.py`` (``BlockKVCacheBatched``
     split + content-bound global), ``c4_min/nibble_evict_schedule.py`` (the
     supersession / exact last-read+1 liveness schedule).
  B. Latest-wins store semantics — the write-ordinal CAM of
     ``c4_min/qwen_full_vm.py`` (``_bake_memory_cam`` / ``_bake_mem_ord_probes`` /
     ``_mem_ord_select_spec``; overlay ordinal counter).
  C. Fast-path / speculative-decode faithfulness — ``c4_min/pf_speculative.py``
     ``verify_blocks`` + ``c4_min/direct_cam_batched.py`` (draft-trusted reads).

METHOD (docs/INTERP_PROOF.md standard): full-domain exhaustion where the domain is
enumerable, Z3 validity-by-UNSAT for the integer/real lemmas, explicit invariants
with their dtype/parameter domain, independent oracles (a reference-dict memory,
an abstract VM), honest gaps.  Everything here is CPU-only and model-free; the
companion ``proof_runtime_model.py`` verifies the same invariants on the REAL
built runtimes (streaming pure-forward VM; #923 lean fits-0.5B machine) and
constructs the witnesses.  This file never imports a model.

Parts (``--part``):  a0  a-sched  a-drafts  b-z3  b-enum  b-rope  c-enum  all
Results: ``analysis/interp_runtime/results/<part>.json`` and ``--merge`` ->
``results/proof_runtime.json``.

Run:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 PYTHONHASHSEED=0 \
      PYTHONPATH=c4_release python analysis/interp_runtime/proof_runtime.py --part all
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace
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


# =============================================================================
# A0.  The dtype "exactly-zero" boundary of softmax1 — the invariant's unit.
# =============================================================================
def part_a0() -> dict:
    """Measure the exact fp32/fp64 underflow boundary of ``exp`` (torch CPU) and
    the softmax1 weight it implies.  A dropped KV row is BIT-unobservable iff its
    softmax1 weight is exactly 0.0 in the compute dtype; that happens iff its score
    deficit δ (max-clamped-at-0 minus its score) exceeds the ``exp`` underflow
    boundary (or the weight's division by the denominator rounds to 0)."""
    import torch
    torch.set_num_threads(2)
    from c4_min.blogspec_model import softmax1
    _hdr("A0  softmax1 exactly-zero boundary (torch CPU, fp32 / fp64)")
    out: dict = {}
    for name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        lo, hi = -2000.0, 0.0                      # exp(lo)==0, exp(hi)>0
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            v = torch.exp(torch.tensor(mid, dtype=dt)).item()
            if v == 0.0:
                lo = mid
            else:
                hi = mid
        thr = hi                                   # smallest x with exp(x) > 0
        sub = torch.exp(torch.tensor(thr, dtype=dt)).item()
        # denormals: a subnormal exp result must NOT be flushed (that would move the
        # boundary to the normal-min ~ -87.3 in fp32).
        probe = torch.exp(torch.tensor(-100.0, dtype=dt)).item()
        out[name] = {"exp_zero_below": thr, "exp_at_boundary": sub,
                     "exp(-100)": probe, "denormals_kept": bool(probe > 0.0)}
        print(f"  {name}: exp(x)==0 for x < {thr:.4f}; exp(-100)={probe:.3e} "
              f"(denormals kept: {probe > 0})")
    # softmax1 weight of a key with deficit δ below a dominant max m (+ k sink-level rows).
    deltas = [float(d) for d in range(0, 121)] + [150.0, 180.0, 210.0, 745.0, 746.0, 800.0]
    tab = {}
    for name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
        first_zero = None
        rows = []
        for d in deltas:
            for m in (10.0, 4000.0, 5.0e5):
                sc = torch.tensor([[m, m - d, 0.0, 0.0]], dtype=dt)   # max, deficit row, 2 sink-level rows
                a = softmax1(sc, dim=-1)
                w = a[0, 1].item()
                rows.append((d, m, w))
                if w == 0.0 and first_zero is None:
                    first_zero = d
        tab[name] = {"first_delta_with_zero_weight": first_zero,
                     "weight_at_delta_30": [r for r in rows if r[0] == 30.0][0][2],
                     "weight_at_delta_60": [r for r in rows if r[0] == 60.0][0][2],
                     "weight_at_delta_90": [r for r in rows if r[0] == 90.0][0][2],
                     "weight_at_delta_120": [r for r in rows if r[0] == 120.0][0][2],
                     "weight_at_delta_180": [r for r in rows if r[0] == 180.0][0][2]}
        print(f"  softmax1[{name}] weight: δ=30 {tab[name]['weight_at_delta_30']:.3e}  "
              f"δ=60 {tab[name]['weight_at_delta_60']:.3e}  δ=90 {tab[name]['weight_at_delta_90']:.3e}  "
              f"δ=120 {tab[name]['weight_at_delta_120']:.3e}  first exactly-0 at δ={first_zero}")
    out["softmax1"] = tab
    # The constants the invariant is stated against (from the runtime modules).
    from c4_min.blogspec_memory import EFF, MEM_ALIBI_SLOPE, PEN_GATE, ADDR_BITS, BIAS
    from c4_min.nibble_pure_forward import INGEST_RECENCY, INGEST_EFF
    from c4_min.blogspec_vocab import FRAME_LEN
    out["constants"] = {"EFF": EFF, "MEM_ALIBI_SLOPE": MEM_ALIBI_SLOPE, "PEN_GATE": PEN_GATE,
                        "ADDR_BITS": ADDR_BITS, "BIAS": BIAS, "INGEST_RECENCY": INGEST_RECENCY,
                        "INGEST_EFF": INGEST_EFF, "FRAME_LEN": FRAME_LEN}
    thr32 = -out["fp32"]["exp_zero_below"]
    thr64 = -out["fp64"]["exp_zero_below"]
    # Derived frame-gap thresholds for a SUPERSEDED same-address store (deficit =
    # slope * FRAME_LEN * gap_frames) and for an out-of-frame ingest key (deficit >=
    # INGEST_RECENCY*FRAME_LEN per frame).
    out["derived"] = {
        "superseded_gap_frames_for_exact_zero_fp32": math.ceil((thr32 / (MEM_ALIBI_SLOPE * FRAME_LEN)) + 1e-12),
        "superseded_gap_frames_for_exact_zero_fp64": math.ceil((thr64 / (MEM_ALIBI_SLOPE * FRAME_LEN)) + 1e-12),
        "ingest_one_frame_deficit": INGEST_RECENCY * FRAME_LEN,
        "ingest_one_frame_exact_zero_fp32": INGEST_RECENCY * FRAME_LEN > thr32,
        "ingest_one_frame_exact_zero_fp64": INGEST_RECENCY * FRAME_LEN > thr64,
        "nonstore_gate_deficit": PEN_GATE,
        "nonstore_exact_zero_any_dtype": PEN_GATE > thr64,
    }
    print(f"  derived: superseded same-address row exactly-0 iff gap >= "
          f"{out['derived']['superseded_gap_frames_for_exact_zero_fp32']} frames (fp32) / "
          f"{out['derived']['superseded_gap_frames_for_exact_zero_fp64']} frames (fp64); "
          f"ingest out-of-frame deficit {INGEST_RECENCY*FRAME_LEN:.0f} "
          f"(fp32 zero: {out['derived']['ingest_one_frame_exact_zero_fp32']}, "
          f"fp64 zero: {out['derived']['ingest_one_frame_exact_zero_fp64']}); "
          f"non-store gate deficit {PEN_GATE:.3g} (zero in any dtype)")
    return out


# =============================================================================
# A-sched.  Exhaustive enumeration of small store/read traces through the REAL
#           schedule code (nibble_evict_schedule) vs a reference-dict memory.
# =============================================================================
def _ref_replay(ops):
    """Reference semantics: latest-wins dict memory, ZFOD 0.  ops: list of frames
    (frame f = index+1), each a tuple of ('S',a,v) | ('L',a) | ('SL',a_s,v,a_l)
    (store+load in the SAME frame — SI-like: the read sees stores < f only)."""
    mem: Dict[int, Tuple[int, int]] = {}          # addr -> (val, store_frame)
    reads = {}                                     # frame -> (addr, value, store_frame)
    for i, op in enumerate(ops):
        f = i + 1
        if op[0] == 'L':
            a = op[1]
            v, sf = mem.get(a, (0, None))
            reads[f] = (a, v, sf)
        elif op[0] == 'SL':
            a = op[3]
            v, sf = mem.get(a, (0, None))
            reads[f] = (a, v, sf)
            mem[op[1]] = (op[2], f)
        else:
            mem[op[1]] = (op[2], f)
    return reads


def _mk_draft(ops):
    store_log, read_log, load_log = {}, {}, {}
    for i, op in enumerate(ops):
        f = i + 1
        if op[0] == 'S':
            store_log[f] = (op[1], op[2])
        elif op[0] == 'L':
            read_log[f] = [("mem", op[1])]
            load_log[f] = op[1]
        else:
            read_log[f] = [("mem", op[3])]
            load_log[f] = op[3]
            store_log[f] = (op[1], op[2])
    n = len(ops)
    frames = [{"sp": 0xFC, "op": "X"} for _ in range(n)]
    return SimpleNamespace(store_log=store_log, read_log=read_log, load_log=load_log,
                           frames=frames, step_count=n, code_off=0)


def _simulate_spans(sched_frames_drop: Dict[int, List[int]], store_frames: List[int],
                    reads, K: int, n: int, pos_to_frame: Dict[int, int]) -> Tuple[bool, int]:
    """Replay verify_blocks' eviction cadence: spans of K steps; after the span
    ending at ``end`` (exclusive step index == frame index of the last processed
    frame), drop rows whose evict_frame <= end.  A read at frame r (inside the span
    containing step r-1) must find its reference store row still present.
    Returns (all_reads_served, max_cache_rows)."""
    present = set()
    served = True
    maxc = 0
    step = 0
    pending = sorted(sched_frames_drop.items())
    ptr = 0
    while step < n:
        end = min(step + K, n)
        # frames step+1 .. end are processed in this span: reads happen at their query
        # rows (before their own frame commits), stores commit after.
        for f in range(step + 1, end + 1):
            if f in reads:
                a, v, sf = reads[f]
                if sf is not None and sf not in present:
                    served = False
            if f in store_frames:
                present.add(f)
                maxc = max(maxc, len(present))
        while ptr < len(pending) and pending[ptr][0] <= end:
            for pos in pending[ptr][1]:
                present.discard(pos_to_frame[pos])
            ptr += 1
        step = end
    return served, maxc


def part_a_sched(max_len_pure: int = 5, max_len_sl: int = 4, n_random: int = 20000,
                 seed: int = 0) -> dict:
    from c4_min.nibble_evict_schedule import (build_eviction_schedule, resolve_load_rows,
                                              store_row_position)
    _hdr("A-sched  exhaustive small traces through nibble_evict_schedule vs reference dict")
    A = (0, 1, 2)
    VALS = (0, 1, 2)                               # 0 == tombstone / free value
    pure_ops = [('S', a, v) for a in A for v in VALS] + [('L', a) for a in A]
    A2, V2 = (0, 1), (0, 1, 2)
    sl_ops = ([('S', a, v) for a in A2 for v in V2] + [('L', a) for a in A2]
              + [('SL', a, v, b) for a in A2 for v in V2 for b in A2])
    stats = {"traces": 0, "reads": 0, "resolve_mismatch": 0, "exact_audit_nonzero": 0,
             "exact_unserved": 0, "sup_unserved": 0, "exact_tighter_or_equal": 0,
             "exact_evict_frame_le_read": 0, "max_cache_exact_over_live": 0,
             "mismatch_examples": []}

    def run_trace(ops):
        stats["traces"] += 1
        d = _mk_draft(ops)
        ref = _ref_replay(ops)
        n = len(ops)
        rr = resolve_load_rows(d)
        # (1) every resolved read == reference dict (value AND store frame)
        for f, lst in rr.items():
            for r in lst:
                stats["reads"] += 1
                a, v, sf = ref[f]
                if r.addr != a or r.value != v or r.store_frame != sf:
                    stats["resolve_mismatch"] += 1
                    if len(stats["mismatch_examples"]) < 5:
                        stats["mismatch_examples"].append((ops, f, (r.addr, r.value, r.store_frame), (a, v, sf)))
        assert set(rr.keys()) == set(ref.keys())
        store_frames = sorted(d.store_log.keys())
        pos_to_frame = {store_row_position(f, 0): f for f in store_frames}
        # (2) exact schedule: audit == 0 and every read served for EVERY span size K.
        se = build_eviction_schedule(d, supersession_only=True, pop_free=False, exact_evict=True)
        if se.n_read_after_free != 0:
            stats["exact_audit_nonzero"] += 1
        # evict_frame must exceed every resolving read frame (the semantic invariant)
        for e in se.stores:
            for f, (a, v, sf) in ref.items():
                if sf == e.frame_idx and e.evict_frame is not None and e.evict_frame <= f:
                    stats["exact_evict_frame_le_read"] += 1
        ss = build_eviction_schedule(d, supersession_only=True, pop_free=False, exact_evict=False)
        for K in range(1, n + 1):
            ok, mc = _simulate_spans(se.drop_at_frame, store_frames, ref, K, n, pos_to_frame)
            if not ok:
                stats["exact_unserved"] += 1
            ok2, mc2 = _simulate_spans(ss.drop_at_frame, store_frames, ref, K, n, pos_to_frame)
            if not ok2:
                stats["sup_unserved"] += 1
            if mc <= mc2:
                stats["exact_tighter_or_equal"] += 1
            # bound: exact cache never exceeds the number of DISTINCT live addresses
            # with a pending future read + rows in the current span (K)
            live_future = len({sf for (_f, (_a, _v, sf)) in ref.items() if sf is not None})
            stats["max_cache_exact_over_live"] = max(stats["max_cache_exact_over_live"],
                                                     mc - (live_future + K))

    t0 = time.time()
    for L in range(1, max_len_pure + 1):
        for ops in itertools.product(pure_ops, repeat=L):
            run_trace(list(ops))
    n_pure = stats["traces"]
    print(f"  pure store/load alphabet |ops|={len(pure_ops)} lengths<= {max_len_pure}: "
          f"{n_pure} traces ({time.time()-t0:.1f}s)")
    for L in range(1, max_len_sl + 1):
        for ops in itertools.product(sl_ops, repeat=L):
            run_trace(list(ops))
    n_sl = stats["traces"] - n_pure
    print(f"  +SI-like (store+read same frame) alphabet |ops|={len(sl_ops)} lengths<= {max_len_sl}: "
          f"{n_sl} traces ({time.time()-t0:.1f}s)")
    rng = random.Random(seed)
    for _ in range(n_random):
        L = rng.randint(6, 14)
        ops = [rng.choice(sl_ops) for _ in range(L)]
        run_trace(ops)
    print(f"  +random long traces (len 6..14): {n_random} ({time.time()-t0:.1f}s)")
    stats["wall_s"] = time.time() - t0
    ok = (stats["resolve_mismatch"] == 0 and stats["exact_audit_nonzero"] == 0
          and stats["exact_unserved"] == 0 and stats["sup_unserved"] == 0
          and stats["exact_evict_frame_le_read"] == 0)
    stats["verdict"] = "PASS" if ok else "FAIL"
    print(f"  traces {stats['traces']}  reads {stats['reads']}  resolve!=ref {stats['resolve_mismatch']}  "
          f"exact-audit!=0 {stats['exact_audit_nonzero']}  exact-unserved {stats['exact_unserved']}  "
          f"supersession-unserved {stats['sup_unserved']}  evict_frame<=read {stats['exact_evict_frame_le_read']}  "
          f"max(exact cache - (live+K)) {stats['max_cache_exact_over_live']}  -> {stats['verdict']}")
    return stats


# =============================================================================
# A-drafts.  The invariants on the ACTUAL workloads' drafts (quine + fast-path
#            battery): schedule audit, supersession gap classes, bounds.
# =============================================================================
def _set_sp_init(v: int) -> None:
    import c4_min.nibble_pure_forward as _PF
    import c4_min.nibble_pure_forward_complete as _PFC
    import c4_min.nibble_pure_forward_cached as _PFCa
    _PF.SP_INIT = _PFC.SP_INIT = _PFCa.SP_INIT = v


def draft_invariants(label: str, draft, slope: float, frame_len: int, thr32: float,
                     thr64: float) -> dict:
    """Pure-draft (interpreter-level) invariants for one workload."""
    from c4_min.nibble_evict_schedule import build_eviction_schedule, resolve_load_rows
    sl = draft.store_log or {}
    rl = draft.read_log or {}
    n_rows = len(draft.tokens)
    # independent oracle replay of the store/read logs
    latest: Dict[int, int] = {}
    ref: Dict[int, List[Tuple[str, int, int, Optional[int]]]] = {}
    for f in sorted(set(sl) | set(rl)):
        for (hd, a) in rl.get(f, []):
            sf = latest.get(a)
            ref.setdefault(f, []).append((hd, a, (sl[sf][1] if sf is not None else 0), sf))
        if f in sl:
            latest[sl[f][0]] = f
    rr = resolve_load_rows(draft)
    mism = 0
    n_reads = 0
    for f, lst in rr.items():
        for r, (hd, a, v, sf) in zip(lst, ref[f]):
            n_reads += 1
            if r.head != hd or r.addr != a or r.value != v or r.store_frame != sf:
                mism += 1
    se = build_eviction_schedule(draft, supersession_only=True, pop_free=False, exact_evict=True)
    # supersession gap classes (frames) -> the fp32 exactly-zero condition
    gaps = []
    last_of: Dict[int, int] = {}
    for f in sorted(sl):
        a = sl[f][0]
        if a in last_of:
            gaps.append(f - last_of[a])
        last_of[a] = f
    g32 = math.ceil(thr32 / (slope * frame_len) + 1e-12)
    g64 = math.ceil(thr64 / (slope * frame_len) + 1e-12)
    n_bitvis32 = sum(1 for g in gaps if g < g32)
    n_bitvis64 = sum(1 for g in gaps if g < g64)
    # the superseded rows that are ALSO read-after-superseding by a same-address
    # read while still in cache (the blended-weight exposure): a read of addr a at
    # frame r with the previous (superseded) store within g32 frames of the winner
    exposure = 0
    for f, lst in rr.items():
        for r in lst:
            if r.store_frame is None:
                continue
            # previous store to the same address before the winner
            prev = [g for g in sl if sl[g][0] == r.addr and g < r.store_frame]
            if prev and (r.store_frame - max(prev)) < g32:
                exposure += 1
    # working set / bounds
    live_curve_max = 0
    present = set()
    drops = sorted(se.drop_at_frame.items())
    ptr = 0
    for f in sorted(sl):
        present.add(f)
        while ptr < len(drops) and drops[ptr][0] <= f:
            for _p in drops[ptr][1]:
                pass
            ptr += 1
        # recompute present set by evict frames (exact): rows with evict_frame <= f gone
        live = sum(1 for e in se.stores if e.frame_idx <= f and (e.evict_frame is None or e.evict_frame > f))
        live_curve_max = max(live_curve_max, live)
    n_distinct = len({v[0] for v in sl.values()})
    res = {"label": label, "steps": draft.step_count, "halted": bool(draft.halted),
           "tokens": n_rows, "n_stores": len(sl), "n_reads": n_reads,
           "n_distinct_addrs": n_distinct,
           "resolve_vs_oracle_mismatch": mism,
           "exact_sched": {"superseded": se.n_superseded, "dead_unread": se.n_dead_unread,
                           "live": se.n_live, "read_after_free": se.n_read_after_free},
           "supersession_gaps_frames": {"n": len(gaps), "min": (min(gaps) if gaps else None),
                                        "hist_le_8": {str(g): gaps.count(g) for g in range(1, 9)},
                                        "n_gap_lt_fp32_zero_gap": n_bitvis32,
                                        "n_gap_lt_fp64_zero_gap": n_bitvis64,
                                        "fp32_zero_gap_frames": g32, "fp64_zero_gap_frames": g64},
           "reads_with_bitvisible_superseded_row_fp32": exposure,
           "exact_live_store_rows_max": live_curve_max,
           "store_rows_fraction_of_stream": len(sl) / max(1, n_rows)}
    print(f"  [{label}] steps={draft.step_count} halted={draft.halted} tokens={n_rows} stores={len(sl)} "
          f"reads={n_reads} distinct_addrs={n_distinct} resolve!=oracle={mism} | exact-sched: superseded="
          f"{se.n_superseded} dead_unread={se.n_dead_unread} live={se.n_live} read_after_free={se.n_read_after_free} | "
          f"supersession gaps: n={len(gaps)} min={res['supersession_gaps_frames']['min']} "
          f"gap<{g32}fr(fp32 bit-visible)={n_bitvis32} gap<{g64}fr(fp64)={n_bitvis64} | reads exposed to a "
          f"bit-visible superseded row={exposure} | max exact-live store rows={live_curve_max} "
          f"(store rows = {100*len(sl)/max(1,n_rows):.2f}% of stream)")
    return res


def part_a_drafts(which: str = "quine", thr32: Optional[float] = None,
                  thr64: Optional[float] = None) -> dict:
    import torch
    torch.set_num_threads(2)
    if thr32 is None:
        thr32 = 103.97
    if thr64 is None:
        thr64 = 745.13
    from c4_min.blogspec_memory import MEM_ALIBI_SLOPE
    from c4_min.blogspec_vocab import FRAME_LEN
    out = {"which": which, "slope": MEM_ALIBI_SLOPE, "frame_len": FRAME_LEN, "workloads": []}
    if which == "quine":
        _set_sp_init(0xF0)                          # quine's PTR_CELL == SP_INIT (test_quine_prtf recipe)
        from c4_min.pf_speculative import draft_pf_program
        from c4_min.quine_prtf import build_quine
        _hdr("A-drafts  QUINE (PRTF string quine, 54 B self-output) — draft-level invariants")
        code, seed_mem, S = build_quine()
        d = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF, data_seg=seed_mem)
        r = draft_invariants("quine_prtf", d, MEM_ALIBI_SLOPE, FRAME_LEN, thr32, thr64)
        r["visible_output_equals_source"] = (list(d.out or []) == list(S))
        r["source_bytes"] = len(S)
        print(f"  quine draft visible output == own source bytes: {r['visible_output_equals_source']} ({len(S)} B)")
        out["workloads"].append(r)
    else:
        _set_sp_init(0xFC)                          # test_exact_evict / test_evict_schedule recipe
        from c4_min.pf_speculative import draft_pf_program
        from c4_min.bench_fast_path import (build_loop_countdown, build_malloc,
                                            build_malloc_free, build_nested)
        _hdr("A-drafts  fast-path battery (loop_countdown / nested / malloc / malloc_free) — draft-level invariants")
        progs = [("loop_countdown_10", build_loop_countdown(10)[0]),
                 ("nested_3x12", build_nested(3, 12)[0]),
                 ("malloc_16", build_malloc(16)[0]),
                 ("malloc_free_12", build_malloc_free(12)[0])]
        for lbl, code in progs:
            d = draft_pf_program(code, max_steps=20000, mask=0xFFFFFFFF)
            out["workloads"].append(draft_invariants(lbl, d, MEM_ALIBI_SLOPE, FRAME_LEN, thr32, thr64))
    return out


# =============================================================================
# B-z3.  The write-ordinal mechanism as Z3 lemmas (validity by UNSAT).
# =============================================================================
Z3_RESULTS: List[Tuple[str, str, float]] = []


def _prove(name: str, claim, axioms=None, timeout: int = 120_000) -> bool:
    import z3
    s = z3.Solver()
    s.set("timeout", timeout)
    for a in (axioms or []):
        s.add(a)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = (r == z3.unsat)
    Z3_RESULTS.append((name, str(r), dt))
    print(f"  {'PROVEN ' if ok else str(r).upper()+' '} {name}  ({dt:.2f}s)", flush=True)
    return ok


def part_b_z3() -> dict:
    import z3
    _hdr("B-z3  write-ordinal CAM lemmas (Int/Real validity by UNSAT)")
    Z3_RESULTS.clear()
    # The build constants (qwen_full_vm._bake_memory_cam / _bake_mem_ord_probes).
    from c4_min import qwen_full_vm as Q
    T = Q._mem_ord_resolved(8)                    # default 8 keyed address bits -> T=6
    G, GT, n_bits = 16.0, 13.0, 8
    REC = 8.0                                     # MEM_RECENCY lane gain (q=k=8 -> |term| <= 64/8)
    HD = Q.QWEN2_5_ARCH.head_dim
    sc = 1.0 / math.sqrt(HD)
    out = {"T": T, "G": G, "GT": GT, "n_bits": n_bits, "MEM_RECENCY": REC, "head_dim": HD}
    print(f"  constants: T={T} G={G} GT={GT} n_bits={n_bits} rec={REC} head_dim={HD} (scale 1/sqrt(hd))")

    # ---- B1: ordinal counter — strict monotonicity on same-address stores --------
    N = 8
    a = [z3.Int(f"a{i}") for i in range(N)]
    o = []
    for i in range(N):
        o.append(z3.Sum([z3.If(a[j] == a[i], 1, 0) for j in range(i)]) if i > 0 else z3.IntVal(0))
    mono = []
    succ = []
    maxl = []
    for i in range(N):
        for j in range(i + 1, N):
            mono.append(z3.Implies(a[i] == a[j], o[i] < o[j]))
            between = z3.Or([z3.And(a[k] == a[i]) for k in range(i + 1, j)]) if j > i + 1 else z3.BoolVal(False)
            succ.append(z3.Implies(z3.And(a[i] == a[j], z3.Not(between)), o[j] == o[i] + 1))
            maxl.append(z3.Implies(a[i] == a[j], o[j] >= o[i] + 1))
    _prove(f"B1 ordinal strict monotonicity: i<j & a_i==a_j -> o_i<o_j  [n={N} symbolic addresses]", z3.And(mono))
    _prove(f"B1' consecutive same-address stores: o_j == o_i + 1  [n={N}]", z3.And(succ))
    # the LATEST store of an address has the strictly largest ordinal
    latest = []
    for j in range(N):
        latest.append(z3.And([z3.Implies(a[i] == a[j], o[i] < o[j]) for i in range(j)]))
    _prove(f"B1'' latest store has the maximal ordinal among its address  [n={N}]", z3.And(latest))

    # ---- B2: thermometer agreement sum == T - 2|o-t| ------------------------------
    oo, tt = z3.Ints("oo tt")
    dom = [0 <= oo, oo <= T, 0 <= tt, tt <= T]
    agree = z3.Sum([(2 * z3.If(oo > b, 1, 0) - 1) * (2 * z3.If(tt > b, 1, 0) - 1) for b in range(T)])
    absd = z3.If(oo >= tt, oo - tt, tt - oo)
    _prove(f"B2 thermometer agreement == T - 2|o-t|  (o,t in [0,{T}])", agree == T - 2 * absd, dom)
    _prove(f"B2' agreement == T  <->  o == t", (agree == T) == (oo == tt), dom)
    # saturation: ordinals are min(count, T) -> two stores both past the cap share a code
    c1, c2 = z3.Ints("c1 c2")
    cap = lambda c: z3.If(c > T, T, c)
    _prove(f"B2'' cap: counts c1<c2 with c1>=T share thermometer(min(c,T)) (saturation tie)",
           z3.Implies(z3.And(c1 >= T, c2 > c1), cap(c1) == cap(c2)), [c1 >= 0, c2 >= 0])
    _prove(f"B2''' below cap: c1<c2<=T -> distinct codes", z3.Implies(z3.And(c1 < c2, c2 <= T), cap(c1) != cap(c2)),
           [c1 >= 0, c2 >= 0])

    # ---- B3: the memory-CAM score (un-rotated), load query vs store row -----------
    ham = z3.Int("ham")                                  # address-bit mismatches
    d = z3.Int("d")                                      # |o - t*|
    r1, r2 = z3.Reals("r1 r2")                           # recency-lane terms (|r| <= REC^2*scale)
    Rmax = REC * REC * sc
    addr_term = (G * G * (n_bits - 2 * z3.ToReal(ham)) - (n_bits - 0.5) * G * G) * sc
    ord_term = (GT * GT * (T - 2 * z3.ToReal(d)) - (T - 0.5) * GT * GT) * sc
    S = addr_term + ord_term + r1
    domB3 = [0 <= ham, ham <= n_bits, 0 <= d, d <= T, -Rmax <= r1, r1 <= Rmax, -Rmax <= r2, r2 <= Rmax]
    S_exact = (0.5 * G * G + 0.5 * GT * GT) * sc
    out["S_exact_unrotated"] = S_exact
    out["rec_swing"] = Rmax
    _prove(f"B3 exact row (ham=0,d=0) scores > 0 (above the softmax1 sink) for every recency phase",
           z3.Implies(z3.And(ham == 0, d == 0), S > 0), domB3)
    _prove(f"B3' any address mismatch (ham>=1) -> score < 0 (below sink) for every recency phase",
           z3.Implies(ham >= 1, S < 0), domB3)
    _prove(f"B3'' same address, wrong ordinal class (d>=1) -> score < 0 for every recency phase",
           z3.Implies(z3.And(ham == 0, d >= 1), S < 0), domB3)
    S_other = addr_term + ord_term + r2
    margin_per_lane = 2 * GT * GT * sc
    out["margin_per_mismatched_lane"] = margin_per_lane
    out["margin_worst_case_with_recency"] = margin_per_lane - 2 * Rmax
    _prove(f"B3''' margin exact-vs-same-address-wrong-ordinal >= {margin_per_lane:.2f}*d - {2*Rmax:.0f} (>= {margin_per_lane-2*Rmax:.2f})",
           z3.Implies(z3.And(ham == 0, d >= 1),
                      (S_exact + r1) - S_other >= margin_per_lane * z3.ToReal(d) - 2 * Rmax),
           domB3)
    # TSTAR == 0 (non-load / ZFOD): the ordinal QUERY lanes are 0 but the ordinal-bias
    # lane (keyed by IS_LOAD) still subtracts (T-0.5)GT^2 -> every store row < 0 -> ZFOD.
    S_tstar0 = addr_term + (-(T - 0.5) * GT * GT) * sc + r1
    _prove(f"B3'''' TSTAR=0 (no class flag) -> every store row scores < 0 -> ZFOD / sink",
           S_tstar0 < 0, domB3)
    # cross-address preservation: the ordinal sub-CAM shifts an exact-address row by the
    # same +0.5*GT^2*sc whatever its ordinal state ... stated as: the address-only decision
    # (exact > 0 > 1-bit-mismatch) is unchanged by adding ord_term with d=0.
    _prove(f"B3v cross-address gap preserved: with d=0 the sign structure of the address CAM is unchanged",
           z3.And(z3.Implies(ham == 0, addr_term + ord_term + r1 > 0),
                  z3.Implies(ham >= 1, addr_term + ord_term + r1 < 0)),
           domB3 + [d == 0])

    # ---- B4: mem-ord-select priority FFN is a clean one-hot ---------------------
    F = [z3.Bool(f"F{t}") for t in range(T + 1)]
    TS = [z3.And(F[t], z3.Not(z3.Or([F[u] for u in range(t + 1, T + 1)]))) if t < T else F[t]
          for t in range(T + 1)]
    anyF = z3.Or(F)
    exactly_one = z3.Sum([z3.If(x, 1, 0) for x in TS]) == 1
    none = z3.Sum([z3.If(x, 1, 0) for x in TS]) == 0
    is_max = z3.And([z3.Implies(TS[t], z3.And(F[t], z3.And([z3.Not(F[u]) for u in range(t + 1, T + 1)])))
                     for t in range(T + 1)])
    _prove(f"B4 select: any flag -> exactly one TSTAR, and it is the MAX set class  [T={T}]",
           z3.And(z3.Implies(anyF, z3.And(exactly_one, is_max)), z3.Implies(z3.Not(anyF), none)))
    # robustness of the silu gate sign to approximate flags |F-bit| <= eps
    eps = z3.Real("eps")
    Fr = [z3.Real(f"Fr{t}") for t in range(T + 1)]
    bits = [z3.Int(f"bit{t}") for t in range(T + 1)]
    cons = [eps >= 0, eps < 1.0 / (2 * (T + 1))]
    for t in range(T + 1):
        cons += [z3.Or(bits[t] == 0, bits[t] == 1), Fr[t] - z3.ToReal(bits[t]) <= eps,
                 z3.ToReal(bits[t]) - Fr[t] <= eps]
    sign_ok = []
    for t in range(T + 1):
        arg = Fr[t] - 0.5 - z3.Sum([Fr[u] for u in range(t + 1, T + 1)])
        want_pos = z3.And(bits[t] == 1, z3.And([bits[u] == 0 for u in range(t + 1, T + 1)]))
        sign_ok.append(want_pos == (arg > 0))
    _prove(f"B4' gate sign robust to flag noise eps < 1/(2(T+1)) = {1/(2*(T+1)):.4f}", z3.And(sign_ok), cons)
    out["flag_noise_tolerance"] = 1.0 / (2 * (T + 1))

    # ---- B5: latest-wins selection — unique winner iff #stores <= T+1 ---------------
    m, i = z3.Ints("m i")
    oi = z3.If(i > T, T, i)                         # ordinal of the i-th store (0-based), capped
    tstar = z3.If(m - 1 > T, T, m - 1)              # max class present
    sel = (oi == tstar)
    _prove(f"B5 m<=T+1 stores: the class-t* row is EXACTLY the latest store (i == m-1)",
           z3.Implies(m <= T + 1, sel == (i == m - 1)), [m >= 1, 0 <= i, i < m])
    _prove(f"B5' m>T+1 stores: the class-t* rows are ALL i>=T (m-T tied rows incl. the latest) -> recency tiebreak",
           z3.Implies(m > T + 1, sel == (i >= T)), [m >= 1, 0 <= i, i < m])
    n_ok = sum(1 for _n, r, _t in Z3_RESULTS if r == "unsat")
    out["lemmas"] = [{"name": n_, "result": r_, "s": round(t_, 3)} for n_, r_, t_ in Z3_RESULTS]
    out["proven"] = n_ok
    out["total"] = len(Z3_RESULTS)
    print(f"  {n_ok}/{len(Z3_RESULTS)} lemmas PROVEN (validity by unsat)")
    return out


# =============================================================================
# B-enum.  Mechanism model (ordinal classes + class-max select + exact-match
#          argmax, recency tiebreak on ties) vs reference dict, exhaustively.
# =============================================================================
def _mechanism_read(rows, addr, T):
    """rows: list of (addr, val, ordinal_capped, frame).  Returns (value, tie)."""
    cand = [r for r in rows if r[0] == addr]
    if not cand:
        return 0, False
    tstar = max(r[2] for r in cand)
    win = [r for r in cand if r[2] == tstar]
    tie = len(win) > 1
    # recency tiebreak (the weak RoPE residue in the real machine): latest frame
    w = max(win, key=lambda r: r[3])
    return w[1], tie


def part_b_enum(max_len: int = 6) -> dict:
    _hdr("B-enum  ordinal-class mechanism vs reference dict (exhaustive store/load sequences)")
    A, VALS = (0, 1), (1, 2, 3)
    ops = [('S', a, v) for a in A for v in VALS] + [('L', a) for a in A]
    out = {}
    for T in (1, 2, 6):
        st = {"T": T, "traces": 0, "reads": 0, "wrong_no_tie": 0, "ties": 0, "tie_wrong_under_recency": 0,
              "tie_iff_overflow_violations": 0}
        for L in range(1, max_len + 1):
            for seq in itertools.product(ops, repeat=L):
                st["traces"] += 1
                rows = []
                count: Dict[int, int] = {}
                ref: Dict[int, int] = {}
                for f, op in enumerate(seq):
                    if op[0] == 'L':
                        v, tie = _mechanism_read(rows, op[1], T)
                        st["reads"] += 1
                        want = ref.get(op[1], 0)
                        overflow = count.get(op[1], 0) > T + 1
                        if tie != overflow:
                            st["tie_iff_overflow_violations"] += 1
                        if tie:
                            st["ties"] += 1
                            if v != want:
                                st["tie_wrong_under_recency"] += 1
                        elif v != want:
                            st["wrong_no_tie"] += 1
                    else:
                        a, v = op[1], op[2]
                        o = min(count.get(a, 0), T)
                        count[a] = count.get(a, 0) + 1
                        rows.append((a, v, o, f))
                        ref[a] = v
        st["verdict"] = ("PASS" if st["wrong_no_tie"] == 0 and st["tie_iff_overflow_violations"] == 0
                         and st["tie_wrong_under_recency"] == 0 else "FAIL")
        print(f"  T={T}: traces={st['traces']} reads={st['reads']} wrong(no tie)={st['wrong_no_tie']} "
              f"ties={st['ties']} (tie <-> #stores>T+1 violations={st['tie_iff_overflow_violations']}) "
              f"tie-wrong-under-recency={st['tie_wrong_under_recency']} -> {st['verdict']}")
        out[f"T{T}"] = st
    return out


# =============================================================================
# B-rope.  Position (RoPE) dependence of the ordinal margin — the actual lane
#          frequencies of the #923 lean machine (theta=1e6, head_dim 64).
# =============================================================================
def part_b_rope() -> dict:
    import numpy as np
    from c4_min import qwen_full_vm as Q
    _hdr("B-rope  RoPE decay of the ordinal / address lanes vs query-store distance Δ")
    hd = Q.QWEN2_5_ARCH.head_dim
    half = hd // 2
    theta = Q.ROPE_THETA
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64)[:half] / hd))   # lane l -> freq
    n_bits = 8
    T = Q._mem_ord_resolved(n_bits)
    G, GT, REC = 16.0, 13.0, 8.0
    sc = 1.0 / math.sqrt(hd)
    addr_lanes = [half - 1 - b for b in range(n_bits)]
    bias_lane = half - 1 - n_bits
    excl = half - 1 - n_bits - 2
    ord_lanes = [excl - 1 - b for b in range(T)]
    ord_bias = excl - 1 - T
    rec_lane = 3
    out = {"theta": theta, "head_dim": hd, "T": T, "addr_lanes": addr_lanes, "ord_lanes": ord_lanes,
           "ord_bias_lane": ord_bias, "bias_lane": bias_lane, "rec_lane": rec_lane,
           "lane_freq_rad_per_token": {str(l): float(inv[l]) for l in sorted(set(addr_lanes + ord_lanes + [bias_lane, ord_bias, rec_lane]))}}
    print(f"  lanes: addr {addr_lanes} bias {bias_lane} ord {ord_lanes} ord_bias {ord_bias} rec {rec_lane}")
    print("  freq(rad/token): " + ", ".join(f"l{l}={inv[l]:.3g}" for l in [31, 24, bias_lane, ord_lanes[0], ord_lanes[-1], ord_bias, rec_lane]))

    def score(delta, ham_lanes, o, t):
        """un-normalised rotated score of a store row at distance delta (lower-half
        lanes only; upper half unused by the bake -> cross terms vanish)."""
        s = 0.0
        for b, l in enumerate(addr_lanes):
            agree = -1.0 if b in ham_lanes else 1.0
            s += G * G * agree * math.cos(inv[l] * delta)
        s -= (n_bits - 0.5) * G * G * math.cos(inv[bias_lane] * delta)
        for b, l in enumerate(ord_lanes):
            qb = 1.0 if t > b else -1.0
            kb = 1.0 if o > b else -1.0
            s += GT * GT * qb * kb * math.cos(inv[l] * delta)
        s -= (T - 0.5) * GT * GT * math.cos(inv[ord_bias] * delta)
        s += REC * REC * math.cos(inv[rec_lane] * delta)
        return s * sc

    deltas = list(range(1, 20001))
    exact = np.array([score(dl, (), 1, 1) for dl in deltas])
    first_sink = next((dl for dl, s in zip(deltas, exact) if s <= 0.0), None)
    out["exact_row_score_delta_1"] = float(exact[0])
    out["exact_row_first_delta_below_sink"] = first_sink
    print(f"  exact (addr+ordinal) row: score(Δ=1)={exact[0]:.2f}; first Δ with score<=0 (sink): {first_sink}")
    # PHYSICAL DOMAIN: the exact row (o == t*) is the LATEST same-address store, hence
    # the NEAREST to the query; every same-address wrong-ordinal competitor is OLDER:
    # Δc = Δe + gap, gap >= 1 (one intervening row).  margin(Δe, gap) = exact(Δe) -
    # comp(Δe+gap).  The non-trivial Δ-dependence is NOT the ordinal lanes (slow) but the
    # ordinal-BIAS lane (lane ``ord_bias``, 2.4e-3 rad/token): its -(T-1/2)GT^2 term is
    # position-dependent, so two same-address rows far apart get DIFFERENT bias terms.
    res_b = {}
    for b in range(T):
        o, t = b, b + 1                        # row ordinal b vs query class b+1 (bit b differs)
        tab = {}
        first_fail = {}
        hor20 = {}
        for de in (1, 30, 100, 300):
            row = []
            ff = None
            h20 = None
            for gap in range(1, 6001):
                e = score(de, (), t, t)
                c = score(de + gap, (), o, t)
                m = e - c
                if gap in (1, 30, 100, 200, 300, 400, 500, 700, 1000, 1500, 2000, 3000, 6000):
                    row.append((gap, round(m, 2)))
                if ff is None and m <= 0.0:
                    ff = gap
                if h20 is None and m < 20.0:
                    h20 = gap
            tab[str(de)] = row
            first_fail[str(de)] = ff
            hor20[str(de)] = h20
        res_b[str(b)] = {"lane": ord_lanes[b], "freq": float(inv[ord_lanes[b]]),
                         "margin_vs_gap_by_exact_delta": tab,
                         "first_gap_margin_le_0_by_exact_delta": first_fail,
                         "first_gap_margin_lt_20_by_exact_delta": hor20}
        r30 = dict(tab["30"])
        print(f"  ordinal bit {b} (lane {ord_lanes[b]}, {inv[ord_lanes[b]]:.2e} rad/tok), exact row at Δe=30: "
              f"margin gap=1:{r30[1]:.1f} 100:{r30[100]:.1f} 200:{r30[200]:.1f} 300:{r30[300]:.1f} 400:{r30[400]:.1f} "
              f"500:{r30[500]:.1f} 1000:{r30[1000]:.1f}; first gap with margin<=0: {first_fail['30']}, "
              f"<20: {hor20['30']}  (Δe=1: {first_fail['1']}/{hor20['1']}, Δe=300: {first_fail['300']}/{hor20['300']})")
    out["per_ordinal_bit"] = res_b
    # the SAME effect on the plain address CAM (bias lane 23 is ~50x slower): two
    # DIFFERENT-address rows, exact vs 1-bit near-miss, near-miss older by ``gap``.
    tabA = []
    ffA = None
    for gap in range(1, 60001):
        e = score(30, (), 1, 1)
        c = score(30 + gap, (0,), 1, 1)
        m = e - c
        if gap in (1, 100, 1000, 3000, 10000, 30000, 60000):
            tabA.append((gap, round(m, 2)))
        if ffA is None and m <= 0.0:
            ffA = gap
    out["address_cam_1bit_nearmiss_margin_vs_gap"] = tabA
    out["address_cam_first_gap_margin_le_0"] = ffA
    print(f"  address CAM (exact vs 1-bit near-miss older by gap): {tabA}; first gap with margin<=0: {ffA}")
    return out


# =============================================================================
# C-enum.  Abstract fast-path verifier model: which draft corruptions does each
#          verifier accept?  (Exhaustive over a tiny VM.)
# =============================================================================
def part_c_enum(max_len: int = 5) -> dict:
    _hdr("C-enum  abstract speculative verifier: accept/reject classes over a tiny VM")
    OPS = [('IMM', 1), ('IMM', 2), ('ST', 0), ('ST', 1), ('LD', 0), ('LD', 1)]

    def run(prog, store_override=None, read_override=None):
        """Execute; store_override: {step: (addr,val)} replaces the emitted store;
        read_override: {step: value} replaces the READ value (the resolution)."""
        ax = 0
        mem: Dict[int, int] = {}
        frames, store_log, reads = [], {}, {}
        for s, (op, k) in enumerate(prog):
            if op == 'IMM':
                ax = k
            elif op == 'ST':
                a, v = (store_override or {}).get(s, (k, ax))
                mem[a] = v
                store_log[s] = (a, v)
            elif op == 'LD':
                v = mem.get(k, 0)
                if read_override and s in read_override:
                    v = read_override[s]
                reads[s] = (k, v)
                ax = v
            frames.append(ax)
        return frames, store_log, reads

    def model_transition(prog, s, ax_prev, read_value):
        op, k = prog[s]
        if op == 'IMM':
            return k
        if op == 'LD':
            return read_value
        return ax_prev

    def latest(store_log, upto, addr):
        best = None
        for s, (a, v) in store_log.items():
            if s < upto and a == addr and (best is None or s > best[0]):
                best = (s, v)
        return 0 if best is None else best[1]

    def verify(prog, draft, mode):
        """draft = (frames, store_log, resolved_reads{step: (addr,val)}).
        mode: 'softmax' (model resolves reads over the KV = draft.store_log),
              'dcam' (read value = draft's resolved table),
              'dcam+addr' (dcam + model's query address must equal draft's read addr),
              'store_check' (softmax + store content recomputed from verified regs)."""
        frames, store_log, rreads = draft
        ax = 0
        for s, (op, k) in enumerate(prog):
            if op == 'LD':
                if mode in ('dcam', 'dcam+addr'):
                    ra, rv = rreads[s]
                    if mode == 'dcam+addr' and ra != k:
                        return False
                    rd = rv
                else:
                    rd = latest(store_log, s, k)
            else:
                rd = None
            if op == 'ST' and mode == 'store_check':
                if store_log.get(s) != (k, ax):
                    return False
            ax = model_transition(prog, s, ax, rd)
            if ax != frames[s]:
                return False
        return True

    classes = {
        "clean": 0, "reg_corrupt": 0, "store_val_selfconsistent": 0, "store_addr_selfconsistent": 0,
        "read_resolution_val_selfconsistent": 0, "read_resolution_addr_selfconsistent": 0}
    modes = ("softmax", "dcam", "dcam+addr", "store_check")
    acc_wrong = {c: {m: 0 for m in modes} for c in classes}
    acc_total = {c: {m: 0 for m in modes} for c in classes}
    n_progs = 0
    for L in range(1, max_len + 1):
        for prog in itertools.product(OPS, repeat=L):
            prog = list(prog)
            if not any(op == 'LD' for op, _ in prog):
                continue
            n_progs += 1
            frames, slog, reads = run(prog)
            truth = frames[-1]
            rr = {s: (a, latest(slog, s, a)) for s, (a, _v) in reads.items()}
            drafts = [("clean", (frames, slog, rr), truth)]
            # register-only corruption (one frame flipped)
            for s in range(len(prog)):
                f2 = list(frames)
                f2[s] = 3
                drafts.append(("reg_corrupt", (f2, slog, rr), f2[-1]))
            # self-consistent wrong store VALUE / ADDRESS (recompute everything downstream)
            for s, (op, k) in enumerate(prog):
                if op != 'ST':
                    continue
                for bad in ((k, 3), (1 - k, frames[s])):
                    f2, sl2, rd2 = run(prog, store_override={s: bad})
                    rr2 = {t: (a, latest(sl2, t, a)) for t, (a, _v) in rd2.items()}
                    cls = "store_val_selfconsistent" if bad[0] == k else "store_addr_selfconsistent"
                    drafts.append((cls, (f2, sl2, rr2), f2[-1]))
            # self-consistent wrong READ RESOLUTION (value; or address-swapped row)
            for s, (op, k) in enumerate(prog):
                if op != 'LD':
                    continue
                f2, sl2, rd2 = run(prog, read_override={s: 3})
                rr2 = {t: (a, latest(sl2, t, a)) for t, (a, _v) in rd2.items()}
                rr2[s] = (k, 3)
                drafts.append(("read_resolution_val_selfconsistent", (f2, sl2, rr2), f2[-1]))
                other = latest(slog, s, 1 - k)
                f3, sl3, rd3 = run(prog, read_override={s: other})
                rr3 = {t: (a, latest(sl3, t, a)) for t, (a, _v) in rd3.items()}
                rr3[s] = (1 - k, other)
                drafts.append(("read_resolution_addr_selfconsistent", (f3, sl3, rr3), f3[-1]))
            for cls, dr, final in drafts:
                classes[cls] += 1
                for m in modes:
                    ok = verify(prog, dr, m)
                    if ok:
                        acc_total[cls][m] += 1
                        if final != truth:
                            acc_wrong[cls][m] += 1
    print(f"  programs={n_progs}; drafts per class: {classes}")
    print(f"  {'class':40s} " + " ".join(f"{m:>14s}" for m in modes))
    for c in classes:
        print(f"  {c:40s} " + " ".join(f"{acc_wrong[c][m]:>6d}/{acc_total[c][m]:<7d}" for m in modes)
              + "   (accepted-WRONG / accepted)")
    # the theorem: store_check accepts ONLY correct drafts; softmax accepts wrong only in
    # the two store-content classes; dcam adds the read-resolution classes; +addr removes
    # the address-swapped resolution class only.
    th = {
        "store_check_never_accepts_wrong": all(acc_wrong[c]["store_check"] == 0 for c in classes),
        "softmax_wrong_only_store_content": all(acc_wrong[c]["softmax"] == 0 for c in classes
                                                if not c.startswith("store_")),
        "dcam_adds_read_resolution_classes": acc_wrong["read_resolution_val_selfconsistent"]["dcam"] > 0
                                             and acc_wrong["read_resolution_addr_selfconsistent"]["dcam"] > 0,
        "verify_addr_closes_addr_swapped_resolution_only":
            acc_wrong["read_resolution_addr_selfconsistent"]["dcam+addr"] == 0
            and acc_wrong["read_resolution_val_selfconsistent"]["dcam+addr"] > 0,
        "reg_corrupt_always_caught": all(acc_wrong["reg_corrupt"][m] == 0 for m in modes),
        "clean_always_accepted": all(acc_total["clean"][m] == classes["clean"] for m in modes),
    }
    for k, v in th.items():
        print(f"  {k}: {v}")
    return {"n_programs": n_progs, "classes": classes, "accepted_wrong": acc_wrong,
            "accepted_total": acc_total, "theorems": th,
            "verdict": "PASS" if all(th.values()) else "FAIL"}


# =============================================================================
def merge() -> dict:
    allp = {}
    for fn in sorted(os.listdir(RESULTS)):
        if fn.endswith(".json") and fn != "proof_runtime.json":
            with open(os.path.join(RESULTS, fn)) as f:
                allp[fn[:-5]] = json.load(f)
    p = os.path.join(RESULTS, "proof_runtime.json")
    with open(p, "w") as f:
        json.dump(allp, f, indent=1, sort_keys=True, default=str)
    print(f"[merged] {p}: parts {sorted(allp)}")
    return allp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    help="a0 | a-sched | a-drafts-quine | a-drafts-battery | b-z3 | b-enum | b-rope | c-enum | all | merge")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    parts = (["a0", "a-sched", "b-z3", "b-enum", "b-rope", "c-enum"] if args.part == "all"
             else [args.part])
    t0 = time.time()
    for p in parts:
        if p == "a0":
            _save("a0", part_a0())
        elif p == "a-sched":
            _save("a_sched", part_a_sched(max_len_pure=4 if args.quick else 5,
                                          max_len_sl=3 if args.quick else 4,
                                          n_random=2000 if args.quick else 20000))
        elif p == "a-drafts-quine":
            _save("a_drafts_quine", part_a_drafts("quine"))
        elif p == "a-drafts-battery":
            _save("a_drafts_battery", part_a_drafts("battery"))
        elif p == "b-z3":
            _save("b_z3", part_b_z3())
        elif p == "b-enum":
            _save("b_enum", part_b_enum(max_len=5 if args.quick else 6))
        elif p == "b-rope":
            _save("b_rope", part_b_rope())
        elif p == "c-enum":
            _save("c_enum", part_c_enum(max_len=4 if args.quick else 5))
        elif p == "merge":
            merge()
        else:
            raise SystemExit(f"unknown part {p}")
    print(f"\n[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
