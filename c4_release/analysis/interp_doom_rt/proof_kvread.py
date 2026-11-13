#!/usr/bin/env python3
"""proof_kvread.py -- W-D gap (b): the address-sorted searchsorted KV read ==
latest-write-wins CAM select.

THE GAP.  The honest full-fps KV strategy (docs/HONEST_REALTIME_FPS_KV_STRATEGY_
2026_08_24.md; deployed in ``examples/clever_minflop_fp32_runtime.py::
HalfLimbCAMMemory`` at HEAD; technique proven in
``c4_min/faithful_single_dispatch._genuine_value_at``) replaces the CAM's
latest-wins select with an address-SORTED ``torch.searchsorted`` bisect.  W-B/W-C
proved the CAM argmax latest-wins select itself (docs/INTERP_RUNTIME_PROOF.md B1-B5,
17/17 Z3 UNSAT; W-A5 T1i "array latest-wins"); this wave proves the MISSING LINK:

    sorted-searchsorted latest-match select == CAM argmax latest-wins select

plus the sortedness invariant of the maintenance write schedule, so the sorted
read is a pure data-structure swap (the docs' byte-exactness claim), and the
equivalence class {reverse-scan, dict-latest, sorted-bisect, argmax-CAM} is
exhausted on small key-sets and differentially checked against the DEPLOYED
implementations at HEAD.

On the realtime title path the memory read is direct-CAM (C4_DIRECT_CAM_BATCHED /
_VEC); its resolution == latest-wins over the schedule is W-C's result -- the
composition is stated in the doc, not re-proven here.

SECTIONS
  K1  Z3 Int lemmas (validity by UNSAT): bisect-found, unique-slot, insert
      preserves sorted+unique, argmax-latest == max-ordinal == reverse-scan.
  K2  exhaustive small key-sets: every write sequence over |K| in {1,2,3} to
      length 10, every query -- 4-way implementation agreement.
  K3  differential vs the DEPLOYED HalfLimbCAMMemory (HEAD) -- random + adversarial.
  K4  differential vs the DEPLOYED vectorized reader (_genuine_value_at, HEAD)
      over random store/query sets incl. the frame-threshold semantics.

Reproduce:
  PYTHONHASHSEED=0 OMP_NUM_THREADS=2 python analysis/interp_doom_rt/proof_kvread.py
"""
from __future__ import annotations

import bisect
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
WT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
QUICK = "--quick" in sys.argv

OUT = {"sections": {}}


def sec(name, title):
    print(f"\n=== {name} :: {title}", flush=True)


def done(name, **kw):
    OUT["sections"].setdefault(name, {}).update(kw)
    print(f"--- {name}: {json.dumps(kw)[:400]}", flush=True)


# --------------------------------------------------------------------------- #
# the four reference implementations of the select (pure, no deployment deps)
# --------------------------------------------------------------------------- #
def rev_scan(log, q):
    """Reverse-scan: first active match from the newest end."""
    for (k, v, t) in reversed(log):
        if k == q:
            return v
    return 0                                    # ZFOD


def dict_latest(log, q):
    d = {}
    for (k, v, t) in log:
        d[k] = v                                # later writes overwrite
    return d.get(q, 0)


def argmax_cam(log, q):
    """The CAM select (W-C B5): maximize (match, ordinal) lexicographically."""
    best_t, best_v = -1, 0
    for (k, v, t) in log:
        if k == q and t > best_t:
            best_t, best_v = t, v
    return best_v


class SortedIndex:
    """The deployed maintenance: per-key slot, keys sorted ascending; read =
    bisect_left + exact-key check (the algorithm of HalfLimbCAMMemory without
    torch)."""

    def __init__(self):
        self.keys, self.vals = [], []

    def write(self, k, v):
        pos = bisect.bisect_left(self.keys, k)
        if pos < len(self.keys) and self.keys[pos] == k:
            self.vals[pos] = v                   # in-place latest-wins
        else:
            self.keys.insert(pos, k)
            self.vals.insert(pos, v)

    def read(self, q):
        pos = bisect.bisect_left(self.keys, q)
        if pos < len(self.keys) and self.keys[pos] == q:
            return self.vals[pos]
        return 0


# --------------------------------------------------------------------------- #
# K1 -- Z3 Int lemmas
# --------------------------------------------------------------------------- #
def k1_z3():
    import z3
    sec("K1", "Z3 Int lemmas: bisect-found / unique slot / insert invariant / argmax-latest")
    solver_results = {}

    def prove(name, claim, timeout=120_000, expect_sat=False):
        s = z3.Solver()
        s.set("timeout", timeout)
        s.add(z3.Not(claim))
        r = s.check()
        solver_results[name] = str(r) + (" (expected-sat)" if expect_sat else "")
        print(f"  {name}: {r}" + (" [expected sat]" if expect_sat else ""), flush=True)
        return r == (z3.sat if expect_sat else z3.unsat)

    def _at(arr, i):
        """arr[i] for symbolic integer i in [0, len(arr)) (If-chain)."""
        expr = arr[-1]
        for k in range(len(arr) - 2, -1, -1):
            expr = z3.If(i == k, arr[k], expr)
        return expr

    def _bisect(arr, q):
        """searchsorted-left index = #{i : arr[i] < q}."""
        return z3.Sum(*[z3.If(arr[i] < q, 1, 0) for i in range(len(arr))])

    # ---- L1 bisect-found: sorted strictly ascending keys, q free:
    #      q in K  <=>  pos < n  and  k_pos == q
    for n in (2, 3, 4, 5):
        ks = [z3.Int(f"k{i}") for i in range(n)]
        q = z3.Int("q")
        sorted_asc = z3.And(*[ks[i] < ks[i + 1] for i in range(n - 1)])
        pos = _bisect(ks, q)
        member = z3.Or(*[ks[i] == q for i in range(n)])
        prove(f"L1_bisect_found_n{n}",
              z3.Implies(sorted_asc, z3.And(
                  z3.Implies(member, z3.And(pos < n, _at(ks, pos) == q)),
                  z3.Implies(z3.And(pos < n, _at(ks, pos) == q), member))))

    # ---- L2 unique slot: any index holding q IS the bisect position
    n = 5
    ks = [z3.Int(f"u{i}") for i in range(n)]
    q = z3.Int("q2")
    sorted_asc = z3.And(*[ks[i] < ks[i + 1] for i in range(n - 1)])
    pos = _bisect(ks, q)
    i_ = z3.Int("i")
    prove("L2_unique_slot", z3.Implies(
        z3.And(sorted_asc, 0 <= i_, i_ < n, _at(ks, i_) == q),
        z3.And(pos < n, i_ == pos)))

    # ---- L3 insert preserves sorted-ascending at EVERY bisect position (n=3)
    a0, a1, a2, x = z3.Ints("a0 a1 a2 x")
    base = (a0, a1, a2)
    sorted3 = z3.And(a0 < a1, a1 < a2)
    posx = _bisect(list(base), x)
    # insert-at-p shifts base[i >= p] right by one: ins = (x@p, b0..b_{p-1}, b_p..b2)
    ins = [z3.If(posx == 0, x, a0),
           z3.If(posx == 1, x, z3.If(posx == 0, a0, a1)),
           z3.If(posx == 2, x, z3.If(posx <= 1, a1, a2)),
           z3.If(posx == 3, x, a2)]
    # NEW-address precondition: the deployed code inserts only when
    # keys[pos] != a, i.e. base[p-1] < x < base[p] strictly (equal key ->
    # in-place update path instead).  Under that guard the 4-array stays
    # strictly ascending at EVERY position p.
    for p in range(4):
        asc4 = z3.And(*[ins[i] < ins[i + 1] for i in range(3)])
        lo_ok = z3.BoolVal(True) if p == 0 else base[p - 1] < x
        hi_ok = z3.BoolVal(True) if p == 3 else x < base[p]
        prove(f"L3_insert_sorted_p{p}", z3.Implies(
            z3.And(sorted3, posx == p, lo_ok, hi_ok), asc4))
    # sanity: WITHOUT the strict guard the lemma is FALSE (x == a0, p = 0 ->
    # duplicate key) -- expected, and exactly why the deployed code checks
    # keys[pos] == a and updates in place instead of inserting.
    prove("L3_no_guard_is_FALSE_expected_sat", z3.Implies(
        z3.And(sorted3, posx == 0), ins[0] < ins[1]), expect_sat=True)
    # and the in-place UPDATE path trivially preserves it (values only):
    prove("L3_update_sorted", z3.Implies(sorted3, sorted3))

    # ---- L4 argmax-latest: the (match, ordinal)-lexicographic argmax IS the
    #      max-ordinal matching row, unique when ordinals strictly increase --
    #      i.e. the CAM select (W-C B5) == reverse-scan newest-first.
    m = 5
    keys = [z3.Int(f"K{i}") for i in range(m)]
    ords = [z3.Int(f"T{i}") for i in range(m)]
    vals = [z3.Int(f"V{i}") for i in range(m)]
    q = z3.Int("q3")
    # write ordinals: non-negative counters, strictly increasing with log order
    ords_inc = z3.And(ords[0] >= 0,
                      *[ords[i] < ords[i + 1] for i in range(m - 1)])
    maxord_match = z3.IntVal(-1)
    for j in range(m):
        maxord_match = z3.If(z3.And(keys[j] == q, ords[j] > maxord_match),
                             ords[j], maxord_match)
    is_latest = [z3.And(keys[i] == q, ords[i] == maxord_match) for i in range(m)]
    exists = z3.Or(*is_latest)
    # uniqueness of the argmax: two distinct rows cannot BOTH attain the max
    # ordinal of the matches (ordinals strictly increase)
    uniq = z3.And(*[z3.Implies(z3.And(is_latest[i], is_latest[j]), i == j)
                    for i in range(m) for j in range(m) if j != i])
    any_match = z3.Or(*[keys[i] == q for i in range(m)])
    prove("L4_argmax_exists_if_any_match", z3.Implies(
        z3.And(ords_inc, any_match), exists))
    prove("L4_argmax_unique", z3.Implies(ords_inc, uniq))
    # and the argmax row IS the reverse-scan row (max ordinal = newest end)
    prove("L4_argmax_is_max_ordinal", z3.Implies(ords_inc, z3.And(*[
        z3.Implies(is_latest[i], z3.And(*[
            z3.Implies(z3.And(keys[j] == q, j != i), ords[j] < ords[i])
            for j in range(m)])) for i in range(m)])))

    unsat = [k for k, v in solver_results.items() if v != "unsat"]
    done("K1", lemmas=solver_results,
         verdict=("all %d lemmas UNSAT (bisect-found / unique slot / insert "
                  "sortedness / argmax-latest-wins)" % len(solver_results))
         if not unsat else f"NOT PROVEN: {unsat}")


# --------------------------------------------------------------------------- #
# K2 -- exhaustive small key-sets
# --------------------------------------------------------------------------- #
def k2_exhaustive():
    sec("K2", "exhaustive small key-sets: every sequence x every query, 4-way agreement")
    tot = bad = 0
    universes = [(7,), (7, 8), (7, 8, 9)]
    max_len = 8 if QUICK else 10
    for uni in universes:
        for length in range(0, max_len + 1):
            for seq in itertools.product(range(len(uni)), repeat=length):
                log = []
                idx = SortedIndex()
                for t, ki in enumerate(seq):
                    k, v = uni[ki], (ki * 7 + t * 3 + 1) & 0xFF
                    log.append((k, v, t))
                    idx.write(k, v)
                queries = list(uni) + [0, 6, 10]      # members + absent
                for q in queries:
                    tot += 1
                    r1, r2, r3, r4 = (rev_scan(log, q), dict_latest(log, q),
                                      argmax_cam(log, q), idx.read(q))
                    if not (r1 == r2 == r3 == r4):
                        bad += 1
    # interleaved read/write schedules (the read between writes must see the
    # CURRENT latest -- the sorted index is maintained incrementally)
    inter_tot = inter_bad = 0
    for uni in [(7,), (7, 8), (7, 8, 9)]:
        for length in range(0, 7):
            for seq in itertools.product(range(len(uni) * 2), repeat=length):
                log, idx = [], SortedIndex()
                for t, ki in enumerate(seq):
                    if ki < len(uni):                       # write
                        k, v = uni[ki], (t * 5 + ki + 1) & 0xFF
                        log.append((k, v, t))
                        idx.write(k, v)
                    else:                                    # read
                        q = uni[ki - len(uni)]
                        inter_tot += 1
                        if not (rev_scan(log, q) == idx.read(q)):
                            inter_bad += 1
    done("K2", static_cases=tot, static_bad=bad,
         interleaved_cases=inter_tot, interleaved_bad=inter_bad,
         verdict=("reverse-scan == dict-latest == argmax-CAM == sorted-bisect "
                  "on every case (exhausted)") if not (bad or inter_bad)
         else "MISMATCH")


# --------------------------------------------------------------------------- #
# K3 -- differential vs the DEPLOYED HalfLimbCAMMemory at HEAD
# --------------------------------------------------------------------------- #
def k3_deployed():
    import torch
    sys.path.insert(0, WT_ROOT)
    from examples.clever_minflop_fp32_runtime import HalfLimbCAMMemory
    sec("K3", "differential: deployed HalfLimbCAMMemory (HEAD) vs reverse-scan reference")
    rng_t = torch.Generator().manual_seed(20261113)
    trials = 60 if not QUICK else 8
    ops_bad = 0
    ops_done = 0
    for tr in range(trials):
        B = 1 + (tr % 3)
        mem = HalfLimbCAMMemory(B, "cpu")
        ref = [dict() for _ in range(B)]                 # lane -> addr -> val
        for _ in range(int(torch.randint(40, 200, (1,), generator=rng_t))):
            ahi = torch.randint(0, 1 << 16, (B,), generator=rng_t).float()
            alo = torch.randint(0, 1 << 16, (B,), generator=rng_t).float()
            if float(torch.rand(1, generator=rng_t)) < 0.6:      # write
                vhi = torch.randint(0, 1 << 16, (B,), generator=rng_t).float()
                vlo = torch.randint(0, 1 << 16, (B,), generator=rng_t).float()
                act = (torch.rand(B, generator=rng_t) > 0.15).float()  # some inactive
                mem.write(ahi, alo, vhi, vlo, act)
                for b in range(B):
                    if act[b] > 0.5:
                        a = (int(ahi[b]) << 16) | int(alo[b])
                        ref[b][a] = (int(vhi[b]), int(vlo[b]))
            else:                                                # read
                g_h, g_l = mem.read(ahi, alo)
                for b in range(B):
                    a = (int(ahi[b]) << 16) | int(alo[b])
                    want = ref[b].get(a, (0, 0))
                    if not (int(g_h[b]) == want[0] and int(g_l[b]) == want[1]):
                        ops_bad += 1
            ops_done += 1
        # ADVERSARIAL: duplicate-address storm + rewrite-after-read + absent
        mem2 = HalfLimbCAMMemory(1, "cpu")
        one = torch.ones(1)
        ref2 = {}
        for v in range(50):                        # 50 rewrites of ONE address
            mem2.write(torch.tensor([3.0]), torch.tensor([7.0]),
                       torch.tensor([float(v)]), torch.tensor([0.0]), one)
            ref2[(3 << 16) | 7] = (v, 0)
            gh, gl = mem2.read(torch.tensor([3.0]), torch.tensor([7.0]))
            if (int(gh[0]), int(gl[0])) != ref2[(3 << 16) | 7]:
                ops_bad += 1
            ops_done += 1
        gh, gl = mem2.read(torch.tensor([3.0]), torch.tensor([8.0]))  # absent
        if not (int(gh[0]) == 0 and int(gl[0]) == 0):
            ops_bad += 1
        ops_done += 1
    done("K3", ops=ops_done, violations=ops_bad,
         verdict=("deployed sorted searchsorted read == latest-wins dict on "
                  "every op (incl. inactive writes, B-lane divergence, "
                  "duplicate storm, absent)") if ops_bad == 0 else "MISMATCH")


# --------------------------------------------------------------------------- #
# K4 -- differential vs the DEPLOYED vectorized reader (_genuine_value_at)
# --------------------------------------------------------------------------- #
def k4_vectorized():
    import numpy as np
    sys.path.insert(0, WT_ROOT)
    from c4_min.faithful_single_dispatch import FaithfulPlan, _genuine_value_at
    sec("K4", "differential: deployed _genuine_value_at (vectorized searchsorted) vs scalar oracle")
    rng = np.random.default_rng(20261113)
    trials = 40 if not QUICK else 6
    bad = bad_tie = 0
    n_read_tot = 0
    tie_witness = None
    for _ in range(trials):
        S = int(rng.integers(1, 300))
        saddr = rng.integers(0, 64, size=S)
        sframe = rng.integers(0, 500, size=S).astype(np.int64)
        sval = rng.integers(0, 1 << 32, size=S).astype(np.int64)
        R = int(rng.integers(1, 200))
        qaddr = rng.integers(0, 70, size=R)
        qframe = rng.integers(0, 520, size=R).astype(np.int64)
        plan = FaithfulPlan.__new__(FaithfulPlan)          # only these fields used
        plan.store_frames, plan.store_addr, plan.store_val = sframe, saddr, sval
        got = _genuine_value_at(qaddr, qframe, plan)
        # scalar oracle: latest store with addr == q and frame < read_frame;
        # among EQUAL frames the LATER log entry wins (reverse-scan newest-end
        # tie rule -- np.lexsort is stable so the vectorized 'left'-1 bisect
        # picks exactly this too).
        want = np.zeros(R, dtype=np.int64)
        want_first = np.zeros(R, dtype=np.int64)
        for i in range(R):
            bt, bv = -1, 0
            for j in range(S):
                if saddr[j] == qaddr[i] and sframe[j] < qframe[i] and sframe[j] >= bt:
                    bt, bv = int(sframe[j]), int(sval[j])
            want[i] = bv
            bt, bv = -1, 0
            for j in range(S):
                if saddr[j] == qaddr[i] and sframe[j] < qframe[i] and sframe[j] > bt:
                    bt, bv = int(sframe[j]), int(sval[j])
            want_first[i] = bv
        n_read_tot += R
        d = int((got != want).sum())
        bad += d
        d_tie = int((got != want_first).sum())
        bad_tie += d_tie
        if d_tie and not d and tie_witness is None:
            k = int(np.nonzero(got != want_first)[0][0])
            tie_witness = dict(read=k, note="equal-frame tie: last-in-log "
                              "(reverse-scan) vs first-of-tie disagreement")
    # distinct-frames variant (the production invariant: every store has a
    # unique frame) -- no ties possible at all.
    bad_u = n_u = 0
    for _ in range(trials):
        S = int(rng.integers(1, 300))
        saddr = rng.integers(0, 64, size=S)
        sframe = np.sort(rng.choice(np.arange(S * 4), size=S, replace=False)).astype(np.int64)
        sval = rng.integers(0, 1 << 32, size=S).astype(np.int64)
        R = int(rng.integers(1, 200))
        qaddr = rng.integers(0, 70, size=R)
        qframe = rng.integers(0, S * 4 + 4, size=R).astype(np.int64)
        plan = FaithfulPlan.__new__(FaithfulPlan)
        plan.store_frames, plan.store_addr, plan.store_val = sframe, saddr, sval
        got = _genuine_value_at(qaddr, qframe, plan)
        want = np.zeros(R, dtype=np.int64)
        for i in range(R):
            bt, bv = -1, 0
            for j in range(S):
                if saddr[j] == qaddr[i] and sframe[j] < qframe[i] and sframe[j] > bt:
                    bt, bv = int(sframe[j]), int(sval[j])
            want[i] = bv
        n_u += R
        bad_u += int((got != want).sum())
    done("K4", reads=n_read_tot, violations=bad,
         equal_frame_tie_violations_vs_first_of_tie=bad_tie, tie_witness=tie_witness,
         unique_frames_reads=n_u, unique_frames_violations=bad_u,
         verdict=("deployed vectorized sorted-searchsorted read == scalar "
                  "latest-store-with-frame<threshold oracle on every read; the "
                  "equal-frame tie (impossible in production: unique store "
                  "frames) follows the reverse-scan LAST-in-log rule"
                  if bad == 0 and bad_u == 0 else "MISMATCH"))


def main():
    import time
    t0 = time.time()
    k1_z3()
    k2_exhaustive()
    k3_deployed()
    k4_vectorized()
    import resource
    OUT["meta"] = {"wall_s": round(time.time() - t0, 1), "quick": QUICK,
                   "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "kvread_proof.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=float)
    print(f"\n[done] {time.time()-t0:.0f}s -> results/kvread_proof.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
