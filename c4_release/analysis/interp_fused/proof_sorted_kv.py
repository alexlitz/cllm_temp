#!/usr/bin/env python3
"""proof_sorted_kv.py — W-F task 2: the honest full-fps KV fast-read select-equivalence.

Subject (docs/HONEST_REALTIME_FPS_KV_STRATEGY_2026_08_24.md LEVER S): the
address-sorted O(log S) ``torch.searchsorted`` latest-match read, as deployed in

  * ``examples/clever_minflop_fp32_runtime.py :: HalfLimbCAMMemory`` — per-lane
    sorted UNIQUE int64 key array + ``torch.searchsorted`` bisect + direct value
    read (the fp32-limb runtime's memory),
  * ``examples/clever_fp64_whole_runtime.py :: SortedWholeCAMMemory`` — the fp64
    whole-value lazy-rebuilt sorted-dict CAM (bisect.bisect_left over sorted keys).

CLAIM UNDER PROOF (the select-equivalence lemma): the sorted-key searchsorted
latest-match select == the CAM argmax latest-wins select already proven in the
campaign (docs/INTERP_RUNTIME_PROOF.md section B — latest-wins store semantics,
Z3 17/17; docs/INTERP_OPT_PROOF.md MO-1..MO-4 — the write-ordinal CAM; and
docs/INTERP_DEPLOYED_PROOF.md W4/T1i — the deployed CAM differential):

    for every write log and every query address q,
      sorted[key-group-last](q)  ==  argmax-latest-active-wins(q)  ==  reverse-scan(q)

with ZFOD-0 when q was never actively written.

Method (the INTERP_PROOF standard):
  Z1  Z3 Int lemmas, validity by UNSAT (the analysis/interp_z3.py pattern):
      structural lemmas on the sorted array (group-end position has the max
      write index in the group; strictly-sorted keys admit at most one match;
      the bisect bracket position is unique) + the log->sorted bridge (for
      every stable-sort permutation branch, the group-end value == the
      latest-active-wins value) + the sortedness-invariant preservation under
      the store schedule (insert at the bisect position keeps a sorted array
      sorted, duplicates included; in-place value update leaves keys untouched).
  Z2  exhaustive small-log enumeration of the abstract select: ALL write logs
      over addr {0,1,2} x val {0,1,2} x active {0,1}, lengths 1..5, every
      prefix, every query in {0,1,2,3} -- sorted-group-latest == dict
      latest-active-wins (incl. ZFOD).
  Z3  the same enumeration THROUGH THE REAL DEPLOYED CAM CLASSES
      (HalfLimbCAMMemory / SortedWholeCAMMemory): every write checked against a
      python-dict oracle at every prefix + the sortedness/uniquness invariant
      asserted after every store (this is the store-schedule preservation,
      executed).
  Z4  torch.searchsorted == bisect_left: exhaustive over every non-decreasing
      key multiset over {0..4} up to length 6 x every query, on CPU AND CUDA
      int64 (the deployed read's device path).
  Z5  continuity: the committed randomized gate
      (examples/test_sorted_kv_read_equiv.py) re-run verbatim.

Never touches examples/ (import-only).  No model load.  CPU except Z4's CUDA arm.

Run:
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python analysis/interp_fused/proof_sorted_kv.py [--quick]
    PYTHONHASHSEED=0 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=1 python analysis/interp_fused/proof_sorted_kv.py --device cuda:0
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import z3

RESULTS = {}
_failures = []


def record(section, payload):
    RESULTS.setdefault(section, {}).update(payload)
    print(json.dumps(payload, default=str), flush=True)


def fail(section, msg):
    _failures.append(f"[{section}] {msg}")
    print(f"  !! FAILURE [{section}]: {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Z1 — Z3 Int lemmas (validity by UNSAT), the interp_z3.prove pattern.
# --------------------------------------------------------------------------- #
Z3_LEMMAS = []


def prove(name, claim, axioms=None, timeout=120_000):
    s = z3.Solver()
    s.set("timeout", timeout)
    for a in (axioms or []):
        s.add(a)
    s.add(z3.Not(claim))
    t0 = time.time()
    r = s.check()
    dt = time.time() - t0
    ok = r == z3.unsat
    Z3_LEMMAS.append({"name": name, "result": str(r), "wall_s": round(dt, 2)})
    st = "PROVEN " if ok else str(r).upper() + " "
    print(f"{st}{name}  ({dt:.1f}s)", flush=True)
    return ok


def sorted_prem(K):
    """K[i] <= K[i+1] for a python list of Int constants (non-decreasing)."""
    return [K[i] <= K[i + 1] for i in range(len(K) - 1)]


def strict_prem(K):
    return [K[i] < K[i + 1] for i in range(len(K) - 1)]


def z1_structural():
    print("== Z1: Z3 Int lemmas (validity by UNSAT)", flush=True)
    n = 4
    K = z3.Ints(" ".join(f"K{i}" for i in range(n)))
    Idx = z3.Ints(" ".join(f"I{i}" for i in range(n)))
    q = z3.Int("q")

    base = sorted_prem(K) + strict_prem(Idx) + [0 <= q]

    # Concrete (e, j) expansion (the MO-3 style): e is a group-end position of
    # q (K[e]==q and e last in its group).  SEL-2a: for every concrete j > e,
    # K[j] > q (the group is contiguous from the top side).  SEL-2b: every
    # group member's write index is <= the group end's (the group end carries
    # the MAX write index) -- from Idx strictly increasing.
    ok_a = True
    ok_b = True
    for e0 in range(n):
        for j in range(n):
            if j > e0:
                ok_a &= prove(
                    f"SEL-2a group-end[{n}] e={e0} j={j}: K[e]==q, group-end -> K[j]>q",
                    z3.Implies(K[e0] == q, K[j] > q)
                    if e0 == n - 1 else
                    z3.Implies(z3.And(K[e0] == q, K[e0 + 1] > q), K[j] > q),
                    base)
            if j <= e0:
                prem = [K[e0] == q] + ([K[e0 + 1] > q] if e0 < n - 1 else [])
                ok_b &= prove(
                    f"SEL-2b group-last max-Idx[{n}] e={e0} j={j}: K[j]==q -> Idx[j]<=Idx[e]",
                    z3.Implies(K[j] == q, Idx[j] <= Idx[e0]), base + prem)
    # SEL-2c: ZFOD bracket on the STRICTLY-sorted (unique-key) form: if the
    # bisect position pv lands on a key != q (or runs off the end), then NO
    # position holds q (sortedness) -- the searchsorted miss == ZFOD.
    Ks = K
    p = z3.Int("p")
    def bracket_prem(pv):
        ax = []
        for j in range(n):
            ax.append(z3.Implies(j < pv, Ks[j] < q))
            ax.append(z3.Implies(j >= pv, Ks[j] >= q))
        return ax
    ok_c = True
    for pv in range(n + 1):
        if pv < n:
            claim = z3.Implies(Ks[pv] != q, z3.And(*[Ks[j] != q for j in range(n)]))
        else:
            claim = z3.And(*[Ks[j] < q for j in range(n)])   # p==n: every key < q
        ok_c &= prove(
            f"SEL-2c strictly-sorted miss[{n}] p={pv}: bracket-miss -> no key == q",
            claim, strict_prem(Ks) + bracket_prem(pv) + [0 <= q])
    # SEL-3 unique-key CAM: strictly-sorted keys admit at most one match
    # (concrete (i, j) expansion over all pairs).
    ok_u = True
    for i2 in range(n):
        for j2 in range(n):
            if i2 != j2:
                ok_u &= prove(
                    f"SEL-3 unique-match[{n}] ({i2},{j2}): strictly-sorted & both==q -> False",
                    z3.Not(z3.And(Ks[i2] == q, Ks[j2] == q)),
                    strict_prem(Ks) + [0 <= q])
    # EQ-1: the bisect bracket position is UNIQUE (searchsorted == bisect_left
    # is definitional; this proves the two characterizations coincide).
    p2 = z3.Int("p2")
    prem_p = bracket_prem(p)
    prem_p2 = []
    for j in range(n):
        prem_p2.append(z3.Implies(j < p2, Ks[j] < q))
        prem_p2.append(z3.Implies(j >= p2, Ks[j] >= q))
    ok_eq = prove(
        f"EQ-1 bisect-bracket uniqueness[{n}]: two bracket positions coincide",
        p == p2, strict_prem(Ks) + prem_p + prem_p2 + [0 <= p, p <= n, 0 <= p2, p2 <= n, 0 <= q])

    record("z1_structural", {
        "n": n,
        "sel_2a_group_end_top": bool(ok_a),
        "sel_2b_group_last_max_idx": bool(ok_b),
        "sel_2c_zfod_bracket": bool(ok_c),
        "sel_3_unique_match": bool(ok_u),
        "eq_1_bracket_uniqueness": bool(ok_eq),
    })


def z1_bridge():
    """The log -> sorted-array bridge: for EVERY stable-sort permutation branch
    of a concrete 3-entry write log, the sorted group-end value == the
    latest-ACTIVE-wins value (and ZFOD when q absent/inactive)."""
    print("== Z1b: log->sorted bridge (concrete 3-entry log, all 6 permutation branches)", flush=True)
    T = 3
    A = z3.Ints(" ".join(f"A{i}" for i in range(T)))       # log addresses
    Wv = z3.Ints(" ".join(f"W{i}" for i in range(T)))      # log values
    Act = z3.Ints(" ".join(f"X{i}" for i in range(T)))     # active flags (0/1)
    q = z3.Int("q")
    ax = [0 <= q] + [z3.Or(a == 0, a == 1) for a in Act]

    # reference: latest-active-wins over the ORIGINAL log order
    def ref_latest_wins():
        # value of max{i : A[i]==q and Act[i]==1} else 0 (ZFOD)
        return z3.If(z3.And(A[2] == q, Act[2] == 1), Wv[2],
              z3.If(z3.And(A[1] == q, Act[1] == 1), Wv[1],
              z3.If(z3.And(A[0] == q, Act[0] == 1), Wv[0], 0)))

    all_ok = True
    nbranches = 0
    for perm in itertools.permutations(range(T)):
        # sorted array S[j] = log entry perm[j]; premise: perm is the STABLE
        # sort by (A, original index): lexicographic (A, idx) non-decreasing
        # along perm (address non-decreasing; ties broken by smaller index).
        p0, p1, p2_ = perm
        prem = [A[p0] <= A[p1], A[p1] <= A[p2_],
                z3.Implies(A[p0] == A[p1], p0 < p1),
                z3.Implies(A[p1] == A[p2_], p1 < p2_),
                z3.Implies(A[p0] == A[p2_], p0 < p2_)]
        # group-end read over the sorted array: last j with S_A[j]==q and
        # S_Act[j]==1 (inactive entries never match), else ZFOD 0
        def sA(j):
            return A[perm[j]]
        def sW(j):
            return Wv[perm[j]]
        def sX(j):
            return Act[perm[j]]
        sorted_read = z3.If(z3.And(sA(2) == q, sX(2) == 1), sW(2),
                     z3.If(z3.And(sA(1) == q, sX(1) == 1), sW(1),
                     z3.If(z3.And(sA(0) == q, sX(0) == 1), sW(0), 0)))
        nbranches += 1
        all_ok &= prove(
            f"SEL-4 bridge perm={perm}: sorted-group-latest == latest-active-wins",
            sorted_read == ref_latest_wins(), ax + prem)
    record("z1_bridge", {"T": T, "branches": nbranches, "all_proven": bool(all_ok)})


def z1_invariant():
    """INV: sortedness preservation under the store schedule."""
    print("== Z1c: sortedness-invariant preservation (insert at bisect position)", flush=True)
    n = 3
    K = z3.Ints(" ".join(f"K{i}" for i in range(n)))
    a = z3.Int("a")
    p = z3.Int("p")
    base = sorted_prem(K) + [0 <= p, p <= n]
    # premise: p is the bisect_left position of a: forall j<p: K[j] < a;
    # forall j>=p: K[j] >= a  (duplicates allowed: existing equal keys -> insert
    # AFTER them; that is bisect_left's semantics: strictly-less before).
    prem = base + [z3.Implies(j < p, K[j] < a) for j in range(n)] \
                + [z3.Implies(j >= p, K[j] >= a) for j in range(n)]
    # K' = K[0..p) ++ [a] ++ K[p..n)  (length n+1; K[n] is out of the old
    # array's range so the first branch is dead there by p <= n)
    def Kp(j):
        return z3.If(j < p, K[j] if j < n else a, z3.If(j == p, a, K[j - 1]))
    ok = prove(f"INV-1 insert-at-bisect keeps sorted (duplicates), n={n}",
               z3.And(*[Kp(i) <= Kp(i + 1) for i in range(n)]), prem)
    # INV-1b: same with bisect_right (insert before existing equal keys) --
    # also sorted; the deployed unique-key CAM never sees this, stated for
    # the duplicate-tolerant form.
    prem_r = base + [z3.Implies(j < p, K[j] <= a) for j in range(n)] \
                  + [z3.Implies(j >= p, K[j] > a) for j in range(n)]
    ok_r = prove(f"INV-1b insert-at-bisect-right keeps sorted, n={n}",
                 z3.And(*[Kp(i) <= Kp(i + 1) for i in range(n)]), prem_r)
    # INV-2: a strictly-sorted array stays strictly-sorted under insert-at-bisect
    prem_s = [K[i] < K[i + 1] for i in range(n - 1)] + [0 <= p, p <= n] \
        + [z3.Implies(j < p, K[j] < a) for j in range(n)] \
        + [z3.Implies(j >= p, K[j] > a) for j in range(n)]
    ok_s = prove(f"INV-2 insert-at-bisect keeps STRICT sort (unique keys), n={n}",
                 z3.And(*[Kp(i) < Kp(i + 1) for i in range(n)]), prem_s)
    record("z1_invariant", {"inv_1_sorted_insert": bool(ok),
                            "inv_1b_bisect_right": bool(ok_r),
                            "inv_2_strict_insert": bool(ok_s)})


# --------------------------------------------------------------------------- #
# Z2 — exhaustive small-log enumeration of the ABSTRACT sorted-group select.
# --------------------------------------------------------------------------- #
def abstract_sorted_read(log, q):
    """The LEVER-S select: sort the ACTIVE stores by (addr, write-index), take
    the LAST entry of q's address group (== the highest write index)."""
    entries = [(a, v, i) for i, (a, v, act) in enumerate(log) if act]
    entries.sort(key=lambda t: (t[0], t[2]))       # stable by (addr, idx)
    val = 0                                        # ZFOD
    for a, v, i in entries:
        if a == q:
            val = v                                # ascending (addr, idx): last wins
        elif a > q:
            break
    return val


def dict_latest_wins(log, q):
    d = {}
    for a, v, act in log:
        if act:
            d[a] = v
    return d.get(q, 0)


def z2_enumerate(max_len):
    print(f"== Z2: exhaustive abstract-log enumeration (lengths 1..{max_len})", flush=True)
    ADDRS = (0, 1, 2)
    VALS = (0, 1, 2)
    ACTS = (0, 1)
    QUERIES = (0, 1, 2, 3)
    n_seq = 0
    n_reads = 0
    bad = 0
    worst = None
    for L in range(1, max_len + 1):
        for log in itertools.product(itertools.product(ADDRS, VALS, ACTS), repeat=L):
            n_seq += 1
            for q in QUERIES:
                n_reads += 1
                got = abstract_sorted_read(log, q)
                want = dict_latest_wins(log, q)
                if got != want:
                    bad += 1
                    if worst is None:
                        worst = {"log": log, "q": q, "got": got, "want": want}
    if bad:
        fail("z2", f"{bad}/{n_reads} reads mismatch; first: {worst}")
    record("z2_abstract_enum", {
        "alphabet": {"addr": 3, "val": 3, "act": 2, "queries": 4},
        "max_len": max_len, "sequences": n_seq, "reads": n_reads,
        "mismatches": bad, "first_witness": worst})
    return bad == 0


# --------------------------------------------------------------------------- #
# Z3 — the same enumeration THROUGH THE REAL DEPLOYED CAM CLASSES.
# --------------------------------------------------------------------------- #
def real_cam_enum(max_len_limb, max_len_whole, quick=False):
    import torch
    from examples.clever_minflop_fp32_runtime import HalfLimbCAMMemory, FP, _MASK16
    from examples.clever_fp64_whole_runtime import SortedWholeCAMMemory, DT

    dev = torch.device("cpu")
    ADDRS = (0, 1, 2)
    VALS = (0, 1, 2)
    ACTS = (0, 1)
    QUERIES = (0, 1, 2, 3)

    def halves(v):
        return float((v >> 16) & _MASK16), float(v & _MASK16)

    # ---- HalfLimbCAMMemory (fp32 halves + torch.searchsorted) ----
    print(f"== Z3a: HalfLimbCAMMemory exhaustive write/read enumeration (L<= {max_len_limb})", flush=True)
    n_seq = n_reads = bad = inv_bad = 0
    worst = None
    B = 1
    for L in range(1, max_len_limb + 1):
        for log in itertools.product(itertools.product(ADDRS, VALS, ACTS), repeat=L):
            n_seq += 1
            cam = HalfLimbCAMMemory(B, dev)
            d = {}
            for a, v, act in log:
                ah = torch.tensor([float((a >> 16) & _MASK16)], dtype=FP)
                al = torch.tensor([float(a & _MASK16)], dtype=FP)
                vh = torch.tensor([float((v >> 16) & _MASK16)], dtype=FP)
                vl = torch.tensor([float(v & _MASK16)], dtype=FP)
                ac = torch.tensor([float(act)], dtype=FP)
                cam.write(ah, al, vh, vl, ac)
                if act:
                    d[a] = v
                keys = cam._srt_key[0]
                if any(keys[i] > keys[i + 1] for i in range(len(keys) - 1)) or \
                   len(set(keys)) != len(keys):
                    inv_bad += 1
                    if worst is None:
                        worst = {"kind": "invariant", "log": log}
            for q in QUERIES:
                qh = torch.tensor([float((q >> 16) & _MASK16)], dtype=FP)
                ql = torch.tensor([float(q & _MASK16)], dtype=FP)
                vh, vl = cam.read(qh, ql)
                got = (int(vh[0].item()) & _MASK16) * 65536 + (int(vl[0].item()) & _MASK16)
                want = d.get(q, 0)
                n_reads += 1
                if got != want:
                    bad += 1
                    if worst is None:
                        worst = {"kind": "read", "log": log, "q": q, "got": got, "want": want}
    if bad or inv_bad:
        fail("z3a", f"reads wrong={bad} invariant violations={inv_bad}; first: {worst}")
    record("z3a_half_limb_cam", {
        "class": "HalfLimbCAMMemory", "max_len": max_len_limb,
        "sequences": n_seq, "reads": n_reads, "read_mismatches": bad,
        "sortedness_or_uniqueness_violations": inv_bad, "first_witness": worst})

    # ---- SortedWholeCAMMemory (fp64 whole-value, lazy sort) ----
    print(f"== Z3b: SortedWholeCAMMemory exhaustive write/read enumeration (L<= {max_len_whole})", flush=True)
    n_seq = n_reads = bad = inv_bad = 0
    worst = None
    B = 1
    one = torch.ones(B, dtype=DT)
    for L in range(1, max_len_whole + 1):
        for log in itertools.product(itertools.product(ADDRS, VALS, ACTS), repeat=L):
            n_seq += 1
            cam = SortedWholeCAMMemory(B, dev, dtype=DT)
            d = {}
            for a, v, act in log:
                at = torch.tensor([float(a)], dtype=DT)
                vt = torch.tensor([float(v)], dtype=DT)
                ac = torch.tensor([float(act)], dtype=DT)
                cam.write(at, vt, ac)
                if act:
                    d[a] = v
                keys = cam._key[0] if cam._key[0] else []
                # after a READ the index must be rebuilt (no dirty flag left);
                # between writes the dict is authoritative.  Check sortedness of
                # whatever index state exists.
                if any(keys[i] > keys[i + 1] for i in range(len(keys) - 1)):
                    inv_bad += 1
                    if worst is None:
                        worst = {"kind": "sortedness", "log": log}
            for q in QUERIES:
                qt = torch.tensor([float(q)], dtype=DT)
                got = int(cam.read(qt)[0].item()) & 0xFFFFFFFF
                want = d.get(q, 0)
                n_reads += 1
                if got != want:
                    bad += 1
                    if worst is None:
                        worst = {"kind": "read", "log": log, "q": q, "got": got, "want": want}
                if cam._dirty[0]:
                    inv_bad += 1     # a read must have rebuilt the sorted index
                    if worst is None:
                        worst = {"kind": "dirty-after-read", "log": log, "q": q}
    if bad or inv_bad:
        fail("z3b", f"reads wrong={bad} invariant violations={inv_bad}; first: {worst}")
    record("z3b_sorted_whole_cam", {
        "class": "SortedWholeCAMMemory", "max_len": max_len_whole,
        "sequences": n_seq, "reads": n_reads, "read_mismatches": bad,
        "invariant_violations": inv_bad, "first_witness": worst})
    return (bad == 0 and inv_bad == 0)


# --------------------------------------------------------------------------- #
# Z4 — torch.searchsorted == bisect_left, exhaustive small multisets.
# --------------------------------------------------------------------------- #
def z4_searchsorted(device):
    import bisect as _bisect
    import torch
    dev = torch.device(device)
    print(f"== Z4: torch.searchsorted == bisect_left (exhaustive multisets, {device})", flush=True)
    n_arr = n_q = bad = 0
    worst = None
    for L in range(0, 7):
        for arr in itertools.combinations_with_replacement(range(5), L):
            n_arr += 1
            t = torch.tensor(list(arr), dtype=torch.int64, device=dev)
            for q in range(6):
                n_q += 1
                got = int(torch.searchsorted(t, torch.tensor(q, dtype=torch.int64,
                                                             device=dev)).item())
                want = _bisect.bisect_left(list(arr), q)
                if got != want:
                    bad += 1
                    if worst is None:
                        worst = {"arr": arr, "q": q, "got": got, "want": want}
    if bad:
        fail("z4", f"{bad}/{n_q} searchsorted != bisect_left; first: {worst}")
    record(f"z4_searchsorted_{device}", {
        "arrays": n_arr, "queries": n_q, "mismatches": bad, "first_witness": worst,
        "device": str(dev)})
    return bad == 0


# --------------------------------------------------------------------------- #
# Z5 — continuity: the committed randomized equivalence gate, verbatim.
# --------------------------------------------------------------------------- #
def z5_continuity():
    print("== Z5: continuity re-run of examples/test_sorted_kv_read_equiv.py", flush=True)
    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    env.setdefault("OMP_NUM_THREADS", "2")
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "")
    r = subprocess.run(
        [sys.executable, os.path.join(_REPO_ROOT, "examples", "test_sorted_kv_read_equiv.py")],
        capture_output=True, text=True, env=env, timeout=1800)
    ok = r.returncode == 0 and "BYTE-EXACT (sorted==reverse-scan)" in r.stdout
    if not ok:
        fail("z5", f"gate returncode={r.returncode}; stdout tail:\n{r.stdout[-800:]}")
    record("z5_continuity", {"returncode": r.returncode, "byte_exact": ok,
                             "stdout_tail": r.stdout.strip().splitlines()[-2:]})
    return ok


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu", help="device for the Z4 searchsorted arm")
    ap.add_argument("--json", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "results", "proof_sorted_kv.json"))
    a = ap.parse_args()

    t0 = time.time()
    z1_structural()
    z1_bridge()
    z1_invariant()
    if a.quick:
        ok2 = z2_enumerate(max_len=3)
        ok3 = real_cam_enum(max_len_limb=3, max_len_whole=3, quick=True)
    else:
        ok2 = z2_enumerate(max_len=5)
        ok3 = real_cam_enum(max_len_limb=4, max_len_whole=4)
    ok4 = z4_searchsorted(a.device)
    ok5 = z5_continuity()

    n_proven = sum(1 for l in Z3_LEMMAS if l["result"] == "unsat")
    summary = {
        "z3_lemmas_proven": n_proven, "z3_lemmas_total": len(Z3_LEMMAS),
        "z2_abstract_enum_ok": bool(ok2), "z3_real_cam_enum_ok": bool(ok3),
        "z4_searchsorted_ok": bool(ok4), "z5_continuity_ok": bool(ok5),
        "failures": _failures, "wall_s": round(time.time() - t0, 1),
    }
    record("summary", summary)
    RESULTS["z3_lemmas"] = Z3_LEMMAS
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    with open(a.json, "w") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(f"\nwrote {a.json}  ({summary['wall_s']}s)", flush=True)
    print(f"SUMMARY: z3 {n_proven}/{len(Z3_LEMMAS)} proven; enum ok={ok2}/{ok3}; "
          f"searchsorted ok={ok4}; continuity ok={ok5}; failures={len(_failures)}", flush=True)
    return 0 if (not _failures and n_proven == len(Z3_LEMMAS)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
