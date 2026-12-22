"""Generated kernels of evaluator v14 (round 12, opt-in `--ev v14`).  *[draft -- AI-written, pending review]*
docs/FRAMES_DOOM_FAITHFUL.md §3.26

1. The INPUT-ROW kernel `k14_in` (its own small module): one thread per input row of a merged (request) chunk -- a
   tool answer byte, token L_IS0 + b at its reserved position below every stream position.  What the stream needs of
   such a row is its memory entry (K, V of the memory cache's owner head); nothing else of it is read by any later row
   (proofs/check_in14.py: on an input row every other head's support flag is exactly 0).  The kernel evaluates, with
   gen11's emitters (the same unit / output sums term for term), the backward closure of that head's K / V lanes over
   the NON-STEP cells of sublayers [0, memory head) -- no zero claims: every writer of a read lane is evaluated -- and
   every role lane (checked exactly 0: the row is no step row and no support row of any structural head).  The
   constant-query heads inside the closure are looked up in their committed caches by v7's rule (k_lookup_rows_add7:
   the latest entry <= the row's position, exact_dot score, uniform-key certificate, softmax1 weight; no entry: nothing
   added); a cache larger than IN_CAP entries or a failed certificate fails the premise (the caller's dense path).
2. `in_plan` below is that closure; proofs/check_in14.py re-derives it from the spec independently.
"""
from __future__ import annotations

import hashlib
import os

from . import gen11

IN_CAP = 64          # the largest committed cache the input kernel scans in a thread


def in_plan(P):
    """the input-row kernel's evaluated set: (inc: cell names, need: lanes held, hi: the memory head's sublayer,
    heads: the constant-query heads inside the closure in (sublayer, name) order)"""
    hi = P.heads[P.memown][0]
    sinks = P.kv_reads(P.memown, "K4") | P.kv_reads(P.memown, "V4") | set(P.role_lanes)
    need = set(sinks)
    inc = set()
    for li in range(hi - 1, -1, -1):
        for cell in P.cells[li]:
            if cell["step"] or not (cell["writes"] & need):
                continue
            inc.add(cell["name"])
            need |= set(cell["reads"])
    heads = [n for n, (li, hd) in sorted(P.heads.items(), key=lambda kv: (kv[1][0], kv[0])) if n in inc]
    for n in heads:
        h = P.heads[n][1]["h"]
        assert h.support == "flag" and not h.step and all(float(w) == 0.0 for rd, _ in h.q for _, w in rd), n
    return dict(inc=inc, need=need, hi=hi, heads=heads)


def kopts():
    """the kernel options of v14's P / M / T module (NS14_KOPT, default tok,fcarry; "" = v12's kernels; pm and ftab were measured and not adopted)"""
    return tuple(sorted(x for x in os.environ.get("NS14_KOPT", "tok,fcarry").split(",") if x))


def fetch_table(gh):
    """(opt ftab) the open-addressing table of a part's group hashes gh (numpy int64, sorted, unique): (FTH int64[cap],
    FTG int32[cap], mask), or None if it cannot be used (a hash equal to the empty marker, hashes not strictly
    increasing).  Verified here: every hash probes back to its own index, and the table keeps empty slots (cap >= 2 n)."""
    import numpy as np
    gh = np.ascontiguousarray(gh, np.int64)
    n = int(gh.shape[0])
    if n == 0 or bool((gh == -1).any()) or (n > 1 and not bool((gh[1:] > gh[:-1]).all())):
        return None
    cap = 1 << 16
    while cap < 2 * n:
        cap <<= 1
    mask = cap - 1
    H = np.full(cap, -1, np.int64)
    Gi = np.full(cap, -1, np.int32)
    todo = np.arange(n, dtype=np.int64)
    slot = gh & mask
    for _ in range(cap):
        if todo.size == 0:
            break
        free = H[slot] == -1
        # among the entries aiming at the same free slot, the first one takes it
        cand = todo[free]
        cs = slot[free]
        first = np.unique(cs, return_index=True)[1]
        H[cs[first]] = gh[cand[first]]
        Gi[cs[first]] = cand[first].astype(np.int32)
        placed = np.zeros(todo.size, bool)
        placed[np.nonzero(free)[0][first]] = True
        todo = todo[~placed]
        slot = (slot[~placed] + 1) & mask
    assert todo.size == 0
    # verification: the device probe (ftfind14) of every hash, vectorised
    idx = gh & mask
    res = np.full(n, -2, np.int64)
    live = np.ones(n, bool)
    for _ in range(cap):
        if not live.any():
            break
        v = H[idx]
        hit = live & (v == gh)
        res[hit] = Gi[idx[hit]]
        miss = live & (v == -1)
        res[miss] = -1
        live &= ~(hit | miss)
        idx = (idx + 1) & mask
    assert not live.any() and bool((res == np.arange(n)).all()), "fetch table: a hash does not probe back to its index"
    assert int((H == -1).sum()) >= cap // 2
    return H, Gi, mask


def build(P, record=False, ctl=None, msplit=0, opt=None):
    """v12's module (gen11.build, mem12) with the kernel options `opt` (gen11.generate).  NS14_NVFLAGS: extra nvcc flags
    (experiments on code generation only, e.g. -maxrregcount=N: the source text is the same)"""
    opt = kopts() if opt is None else opt
    xf = [x for x in os.environ.get("NS14_NVFLAGS", "").split() if x]
    if not xf:
        return gen11.build(P, record=record, ctl=ctl, mem12=True, msplit=msplit, opt=opt)
    from . import gpu_frames2 as G2
    old = list(G2.EXT_CUDA_FLAGS)
    G2.EXT_CUDA_FLAGS[:] = old + xf
    try:
        return gen11.build(P, record=record, ctl=ctl, mem12=True, msplit=msplit, opt=opt)
    finally:
        G2.EXT_CUDA_FLAGS[:] = old


def build_in(P, record=False, ctl=None):
    from . import gpu_frames2 as G2
    src = gen11.generate(P, record=record, ctl=ctl, mem12=True, in14=True)
    h = hashlib.sha256(src.encode()).hexdigest()[:16]
    d = os.path.join(os.path.expanduser(os.environ.get("RV_EXT_DIR", "~/.cache/torch_extensions/rv_ca")), "gen14_src")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"gen14in_{h}.cu")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            fh.write(src)
        os.replace(tmp, path)
    return G2.load_ext("rv_gen14in", path), src
