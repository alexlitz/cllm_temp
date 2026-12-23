"""Evaluator v12's memory store (htstore / cuda/ht12.cu / gen12.ht12): exhaustive check of its algorithm against v2's
cache rules on a bounded domain.  *[draft -- AI-written, pending review]*  docs/FRAMES_DOOM_FAITHFUL.md §3.24.

The store replaces the sorted memory cache by a table (one slot per hash group, <= 2 entries, one key) and the chunk's
overlay by a stable sort of the chunk's entries by group.  Claims checked here, per case of the domain:
  C1 COMMIT: after every chunk whose representability check passes, the table's canonical state (every slot's entries
     sorted by (hash, position)) == v2's Cache after Cache.evict_merge (THE REAL CODE, gpu_frames.Cache on the CPU,
     with the REAL memory head's eviction parameters: cam dims, dominance gap g, rule (Z)) -- positions, keys and
     values bit for bit;
  C2 REFUSAL IS SAFE: when the check refuses (the chunk then runs in safe mode, whose commit is v2's), nothing was
     written (the model writes nothing on a refused chunk) -- counted;
  C3 LOOKUP: for every query row ri of the chunk, the store's selection (gen12.ht12: committed slot + the chunk group's
     run) equals lsm10's (gen10: the committed group of the canonical cache + the chunk part, lsm.Part built by THE
     REAL CODE): the same entry (position, key, value), the same second-latest position (or none), the same `mixed`
     certificate flag.
The store side is a line-by-line Python model of ht12.cu k_commit / gen12.ht12 (not the CUDA itself: the GPU gate
netspeed_gate12 compares the CUDA's results with v2 after every chunk).
Domain (per shard): one hash group; two chunks of 30 positions (chunk c at base 30 c); each chunk 0..3 entries at
offsets from {0, 7, 14, 15, 29} (the fp32 memory head, dominance gap g = 15; in general offsets {0, g/2, g-1, g,
2g-1} and chunks of 2g positions -- domain_for(g): fp64 / mixed, g = 24, {0, 12, 23, 24, 47} and 48 -- so that entry
distances g-1, g, g+1 occur and the control N2 is refutable; round 13); keys A or B (B: the same cam dims, so the same hash, a different full key); values 0
or a non-zero; every ri of the second chunk queried (the first chunk's queries too).  Negative controls (--negative):
model mutants that must be refuted: N1 (Z) not applied, N2 g off by one, N3 the second entry not kept, N4 the chunk
group's mixed flag ignored, N5 the committed key check skipped.

    python check_store12.py [--kind fp32|fp64|mixed-plan] [--shard i/n] [--negative] [--out rec.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "hf_release/c4-vm-minflop"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

OFFS = (0, 7, 14, 15, 29)
CL = 30


def domain_for(g):
    """the entry offsets and the chunk length for a memory head with dominance gap g: distances g - 1, g and g + 1
    between entries occur inside a chunk and across the two chunks (so rule (D)'s boundary is exercised and the
    control "g off by one" is refutable).  g = 15 (fp32): the domain of round 10, (0, 7, 14, 15, 29) and 30; g = 24
    (fp64 / mixed): (0, 12, 23, 24, 47) and 48."""
    return (0, g // 2, g - 1, g, 2 * g - 1), 2 * g


def chunk_choices():
    out = [()]
    for m in (1, 2, 3):
        for ps in itertools.combinations(OFFS, m):
            for ks in itertools.product("AB", repeat=m):
                for vs in itertools.product((0, 1), repeat=m):
                    out.append(tuple(zip(ps, ks, vs)))
    return out


# ------------------------------------------------------------------ the store's model (ht12.cu / gen12.ht12)
FT, UT = np.float32, np.uint32            # the build's key / value type (--kind fp64 / mixed-plan: float64, uint64)


def bits(a):
    return np.asarray(a, FT).view(UT).tobytes()


def same(a, b):
    return bits(a) == bits(b) and bool(np.all(np.asarray(a, FT) == np.asarray(b, FT)))


def store_commit(table, ent, g, zero, mut):
    """table: {h: (n, [p_latest, p_older], K, [V_latest, V_older])}; ent: the chunk's entries [(pos, K, V, h)] in
    position order.  Returns (ok, new table) -- ok False: refused (nothing written)"""
    groups = {}
    for e in ent:
        groups.setdefault(e[3], []).append(e)
    new = dict(table)
    for h, es in groups.items():
        n, ps, K, Vs = table.get(h, (0, [0, 0], None, [None, None]))
        eL = es[-1]
        KL = eL[1]
        bad = not all(same(e[1], es[0][1]) for e in es) or not same(es[0][1], KL)
        if n > 0:
            if mut != "N5" and not same(K, KL):
                bad = True
            if ps[0] >= es[0][0]:
                bad = True
        union = [(ps[n - 1 - u], Vs[n - 1 - u]) for u in range(n)] + [(e[0], e[2]) for e in es]
        L = eL[0]
        gg = g + (1 if mut == "N2" else 0)
        kept = 0
        for p, _ in reversed(union):
            if gg is None or L - p < gg:
                kept += 1
            else:
                break
            if kept > 2:
                break
        if zero and kept == 1 and mut != "N1" and all(float(x) == 0.0 for x in np.asarray(eL[2]).reshape(-1)):
            kept = 0
        if mut == "N3" and kept == 2:
            kept = 1
        if kept > 2:
            bad = True
        if bad:
            return False, table
        if kept == 0:
            if h in new:
                new[h] = (0, [0, 0], new[h][2], [None, None])
            continue
        p1, v1 = (union[-2] if kept == 2 else (0, None))
        new[h] = (kept, [L, p1], KL, [eL[2], v1])
    return True, new


def store_canon(table):
    rows = []
    for h, (n, ps, K, Vs) in table.items():
        for u in range(n):
            rows.append((h, ps[u], K, Vs[u]))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def store_lookup(table, ent, h, ri, mut):
    """gen12.ht12's selection: (pe, Ke, Ve, has2, p2, mixed) or None"""
    run = [e for e in ent if e[3] == h]            # the chunk group's run, position order (stable sort by slot)
    gc = len(run) > 0
    n, ps, K, Vs = table.get(h, (0, [0, 0], None, [None, None]))
    go = n > 0
    ec = max((i for i, e in enumerate(run) if e[0] <= ri), default=-1)
    olds = [ps[n - 1 - k] for k in range(n)]
    eo = max((k for k in range(n) if olds[k] <= ri), default=-1)
    hc, ho = gc and ec >= 0, go and eo >= 0
    if not hc and not ho:
        return None
    pc = run[ec][0] if hc else 0
    po = olds[eo] if ho else 0
    fromC = hc and (not ho or pc > po)
    has2, p2 = False, -1
    if fromC:
        pe, Ke, Ve = pc, run[ec][1], run[ec][2]
        if ec - 1 >= 0:
            p2, has2 = run[ec - 1][0], True
        if ho and (not has2 or po > p2):
            p2, has2 = po, True
    else:
        pe, Ke, Ve = po, K, Vs[n - 1 - eo]
        if eo - 1 >= 0:
            p2, has2 = olds[eo - 1], True
        if hc and (not has2 or pc > p2):
            p2, has2 = pc, True
    mixed, kr = False, None
    if gc:
        if mut != "N4":
            mixed = any(bool(np.any(np.asarray(e[1]) != np.asarray(run[0][1]))) for e in run)
        kr = run[0][1]
    if go and kr is not None:
        mixed = mixed or bool(np.any(np.asarray(kr) != np.asarray(K)))
    return (pe, bits(Ke), bits(Ve), has2, p2 if has2 else None, mixed)


# ------------------------------------------------------------------ lsm10's selection (on the real cache / Part)
def lsm_lookup(cache, Cp, h, ri):
    pos, K, V, hk = (t.numpy() for t in (cache.pos, cache.K, cache.V, cache.hk))
    og = [i for i in range(len(pos)) if int(hk[i]) == h]
    cg = [i for i in range(Cp.n) if int(Cp.hk[i]) == h]
    Cpos, CK, CV = Cp.pos.numpy(), Cp.K.numpy(), Cp.V.numpy()
    ec = max((i for i in cg if Cpos[i] <= ri), default=None)
    eo = max((i for i in og if pos[i] <= ri), default=None)
    hc, ho = ec is not None, eo is not None
    if not hc and not ho:
        return None
    fromC = hc and (not ho or Cpos[ec] > pos[eo])
    has2, p2 = False, -1
    if fromC:
        pe, Ke, Ve = int(Cpos[ec]), CK[ec], CV[ec]
        if ec - 1 >= (cg[0] if cg else 0) and ec - 1 in cg:
            p2, has2 = int(Cpos[ec - 1]), True
        if ho and (not has2 or pos[eo] > p2):
            p2, has2 = int(pos[eo]), True
    else:
        pe, Ke, Ve = int(pos[eo]), K[eo], V[eo]
        if eo - 1 in og:
            p2, has2 = int(pos[eo - 1]), True
        if hc and (not has2 or Cpos[ec] > p2):
            p2, has2 = int(Cpos[ec]), True
    mixed, kr = False, None
    if cg:
        gi = int(Cp.gid[cg[0]])
        mixed = bool((Cp.dmax[gi] != 0).any())
        kr = Cp.kref[gi].numpy()
    if og:
        ko = K[og[0]]
        dm = any(bool(np.any(K[i] != K[og[0]])) for i in og)      # (lsm.Part dmax of the committed group)
        mixed = mixed or dm or (kr is not None and bool(np.any(kr != ko)))
    return (pe, bits(Ke), bits(Ve), has2, p2 if has2 else None, mixed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--kind", choices=["fp32", "fp64", "mixed-plan"], default="fp32",
                    help="the build whose memory head (eviction parameters) and key / value type the model uses")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.environ.setdefault("LLMVM_SIGNED_DIVMOD", "1")
    from c4_min.minparam_frames.batch_u_check import get
    from c4_min.minparam_frames.core import Head
    from c4_min.minparam_frames.gpu_frames import Cache
    from c4_min.minparam_frames.lsm import Part, _sort_hp
    global FT, UT
    spec, net = get(a.kind, "doom")
    tdt = torch.float64 if spec.dtype == np.float64 else torch.float32
    FT, UT = (np.float64, np.uint64) if spec.dtype == np.float64 else (np.float32, np.uint32)
    h = next(x for L in spec.sub for x in L if isinstance(x, Head) and x.role == "memory")
    dk = 10
    cam = list(h.cam_dims)
    proto = Cache(h, dk, 1, "cpu", evict=True, dtype=tdt)
    g, zero = proto.g, proto.zero
    global OFFS, CL
    OFFS, CL = domain_for(int(g))
    assert a.kind != "fp32" or (OFFS, CL) == ((0, 7, 14, 15, 29), 30), (OFFS, CL)
    ds = {q - p for p in OFFS for q in OFFS if q > p} | {CL + q - p for p in OFFS for q in OFFS}
    assert {int(g) - 1, int(g), int(g) + 1} <= ds, "the domain does not straddle the dominance gap"
    KA = np.arange(1, dk + 1, dtype=FT)
    KB = KA.copy()
    nc = [j for j in range(dk) if j not in cam]
    KB[nc[0]] += 1.0                                # same cam dims (same hash), another full key
    hA = int(proto.key_hash(torch.as_tensor(KA[None]))[0])
    assert hA == int(proto.key_hash(torch.as_tensor(KB[None]))[0])
    keys = {"A": KA, "B": KB}
    vals = {0: np.zeros(1, FT), 1: np.full(1, 3.0, FT)}
    choices = chunk_choices()
    si, sn = (int(x) for x in a.shard.split("/"))
    first = [c for i, c in enumerate(choices) if i % sn == si]

    def run(mut):
        st = dict(cases=0, chunks_ok=0, refused=0, lookups=0, kept2=0, zero_drops=0)
        bad = None
        for c1 in first:
            for c2 in choices:
                st["cases"] += 1
                if a.limit and st["cases"] > a.limit:
                    return st, bad
                ref = Cache(h, dk, 1, "cpu", evict=True, dtype=tdt)
                table = {}
                live = True
                for ci, ch in enumerate((c1, c2)):
                    ent = [(CL * ci + p, keys[k], vals[v], hA) for p, k, v in ch]
                    if not live:
                        break
                    if ent:
                        cpos = torch.as_tensor([e[0] for e in ent], dtype=torch.int64)
                        cK = torch.as_tensor(np.stack([e[1] for e in ent]))
                        cV = torch.as_tensor(np.stack([e[2] for e in ent]))
                        Cp = Part(*_sort_hp(cpos, cK, cV, proto.key_hash(cK)))
                    else:
                        Cp = Part(torch.zeros(0, dtype=torch.int64), torch.zeros((0, dk), dtype=tdt),
                                  torch.zeros((0, 1), dtype=tdt), torch.zeros(0, dtype=torch.int64))
                    for ri in range(CL * ci, CL * (ci + 1)):          # C3: every query row of the chunk
                        x = lsm_lookup(ref, Cp, hA, ri)
                        y = store_lookup(table, ent, hA, ri, mut)
                        st["lookups"] += 1
                        if x != y:
                            return st, dict(c1=c1, c2=c2, chunk=ci, ri=ri, lsm10=str(x), store=str(y), claim="C3")
                    ok, nt = store_commit(table, ent, g, zero, mut)
                    if ent:
                        try:
                            ref.evict_merge(cpos, cK, cV)
                        except AssertionError:
                            if ok:
                                return st, dict(c1=c1, c2=c2, chunk=ci, claim="C1 (v2 raised, store accepted)")
                    if not ok:
                        st["refused"] += 1                       # C2: nothing written, the chunk goes to safe mode
                        live = False
                        continue
                    st["chunks_ok"] += 1
                    table = nt
                    got = store_canon(table)
                    want = list(zip(ref.hk.tolist(), ref.pos.tolist(), ref.K.numpy(), ref.V.numpy()))
                    if len(got) != len(want) or any(
                            (gh != wh or gp != wp or bits(gk) != bits(wk) or bits(gv) != bits(wv))
                            for (gh, gp, gk, gv), (wh, wp, wk, wv) in zip(got, want)):
                        return st, dict(c1=c1, c2=c2, chunk=ci, claim="C1", store=str([(r[1],) for r in got]),
                                        v2=str(ref.pos.tolist()))
                    st["kept2"] += sum(1 for v in table.values() if v[0] == 2)
                    st["zero_drops"] += sum(1 for v in table.values() if v[0] == 0)
        return st, bad

    t0 = time.time()
    st, bad = run(None)
    rec = dict(shard=a.shard, offsets=list(OFFS), chunk_len=CL, kind=a.kind, dtype=FT.__name__, fingerprint=spec.fingerprint()[:16], g=g, zero=zero, cam_dims=cam, stats=st, counterexample=bad, seconds=round(time.time() - t0, 1))
    ok = bad is None and st["chunks_ok"] > 0 and st["refused"] > 0 and st["kept2"] > 0 and st["zero_drops"] > 0
    if a.negative:
        neg = {}
        for m in ("N1", "N2", "N3", "N4", "N5"):
            s2, b2 = run(m)
            neg[m] = dict(refuted=b2 is not None, at=b2)
            print("control", m, neg[m], flush=True)
        rec["negative"] = neg
        ok = ok and all(v["refuted"] for v in neg.values())
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1, default=str))
    line = (f"memory store model (ht12 commit / lookup) == v2's Cache.evict_merge (real code, {a.kind} {spec.fingerprint()[:8]} {FT.__name__}, real memory head g={g}, "
            f"(Z)={zero}) and lsm10's selection: shard {a.shard} (entry offsets {list(OFFS)}, chunks of {CL} positions), {st['cases']} cases, {st['chunks_ok']} accepted "
            f"chunks (state == v2 bit for bit), {st['refused']} refused (safe mode), {st['lookups']} lookups equal, "
            f"{st['kept2']} two-entry slots, {st['zero_drops']} (Z) drops"
            + (f"; negative controls refuted: {all(v['refuted'] for v in rec['negative'].values())}" if a.negative else ""))
    if a.limit:
        print("PROOF_RESULT: INCONCLUSIVE (limited) " + line + ("" if bad is None else f"; counterexample {bad}"))
        return 1
    print(("PROOF_RESULT: PROVEN " if ok else "PROOF_RESULT: REFUTED ") + line + ("" if bad is None else f"; counterexample {bad}"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
