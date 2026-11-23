#!/usr/bin/env python3
"""Lemma B: the driver's real select_frames satisfies the Closure axioms used
by compaction_z3.py, for EVERY context over indices 1..n (n <= N), every store
pattern and every live set, given the invariant facts it is entitled to
(J0-J2: last frame present, last-but-one present, kept stores faithful).

Each index is in one of four states: absent, non-store, stale store, live
store  ->  4^n inputs per n, all enumerated (nothing sampled).

Also checked for every input:
  * no assertion fires inside select_frames (G5);
  * minimality/characterisation: the result equals
        tail  U  {B U pred(B) : B a maximal run of consecutive context store
    which gives the size bound |K| <= tail + sum over live blocks (|B|+1);
  * idempotence: selecting again from the result changes nothing.
"""
from __future__ import annotations
import argparse, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from c4_min.autonomous_longrun import FrameMeta, select_frames   # noqa: E402

ABS, NON, STALE, LIVE = range(4)


def characterise(n, state, tail):
    inC = lambda i: 1 <= i <= n and state[i - 1] != ABS
    st = lambda i: inC(i) and state[i - 1] in (STALE, LIVE)
    T = {i for i in range(max(1, n - tail + 1), n + 1) if inC(i)}
    K = set(T)
    i = 1
    while i <= n:
        if st(i):
            j = i
            while st(j + 1):
                j += 1
            block = set(range(i, j + 1))
            if any(state[b - 1] == LIVE for b in block) or i == 1 or block & T:
                K |= block
                if i > 1:
                    K.add(i - 1)
            i = j + 1
        else:
            i += 1
    return K


def work(args):
    n, first, tail = args
    count = skipped = 0
    maxratio = 0.0
    for rest in itertools.product(range(4), repeat=n - 1):
        state = (first,) + rest
        inC = lambda i: 1 <= i <= n and state[i - 1] != ABS
        st = lambda i: inC(i) and state[i - 1] in (STALE, LIVE)
        # preconditions J0-J2
        if not inC(n) or (n >= 2 and not inC(n - 1)):
            skipped += 1; continue
        if any(st(i) and i > 1 and not inC(i - 1) for i in range(1, n + 1)):
            skipped += 1; continue
        metas = [FrameMeta(i, [], st(i)) for i in range(1, n + 1) if inC(i)]
        live = {i for i in range(1, n + 1) if state[i - 1] == LIVE}
        keep = select_frames(metas, live, tail=tail)          # may assert -> crash = failure
        K = set(keep)
        assert keep == sorted(K) and all(inC(i) for i in K), (state, keep)
        assert n in K and (n < 2 or n - 1 in K), (state, keep)                       # R1 (tail >= 2)
        assert live <= K, (state, keep)                                              # R2
        assert all(i - 1 in K for i in K if st(i) and i > 1), (state, keep)          # R3
        assert all(i + 1 in K for i in K if st(i + 1)), (state, keep)                # R4
        assert 1 in K or not st(1), (state, keep)                                    # R4 seed
        assert K == characterise(n, state, tail), (state, keep, characterise(n, state, tail))
        again = select_frames([m for m in metas if m.index in K], live, tail=tail)
        assert again == keep, (state, keep, again)
        count += 1
    return count, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=11)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--output", type=Path, default=HERE / "results" / "check_select.json")
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    try:
        _run(a, rows)
    except AssertionError as e:
        print(f"PROOF_RESULT: REFUTED select_frames violates a closure rule or the characterisation: {e!r}"[:2000])
        return 1
    out = dict(rows=rows, total_checked=sum(r["checked"] for r in rows), ok=True,
               seconds=round(time.time() - t0, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1) + "\n")
    print("PASS", out["total_checked"], "contexts", out["seconds"], "s")
    print(f"PROOF_RESULT: PROVEN real select_frames satisfies R1(tail>=2),R2,R3,R4,seed closure, "
          f"never asserts, equals the block characterisation and is idempotent for every context "
          f"over indices 1..n, n<={a.max_n}, every store/live pattern (4^n states), tail in {{2,3}}: "
          f"{out['total_checked']} contexts")
    return 0


def _run(a, rows):
    with Pool(a.procs) as pool:
        for tail in (2, 3):
            for n in range(1, a.max_n + 1):
                res = pool.map(work, [(n, f, tail) for f in range(4)])
                c, s = sum(r[0] for r in res), sum(r[1] for r in res)
                rows.append(dict(tail=tail, n=n, inputs=4 ** n, checked=c, precondition_excluded=s))
                print(rows[-1], flush=True)


if __name__ == "__main__":
    sys.exit(main())
