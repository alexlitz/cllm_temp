#!/usr/bin/env python3
"""Paging + compaction equivalence on the abstract machine (EXH over small programs).

The REAL driver (c4_min.paged_longrun.run_paged, real Pager, real select_frames) runs with
the abstract machine of PROOF_05B_COMPACTION (analysis/proof_05b_compaction/absmachine.py)
standing in for the transformer.  The abstract model sees ONLY the token context it is
given: it parses the program entries out of the paged prompt (``BOS, entries, SEED, seed
frame``), so a fetch of a non-resident index (or two resident entries with the same low 16
index bits) raises Poison -- exactly the K2 read the fetch lemma licenses, nothing more.
The emitted stream must equal the independent byte-memory oracle, token for token.

Configs force tiny code budgets (page misses on most steps) and frequent rebuilds; R_Z
(drop_zero_bytes) is included because it has no premise.  R_SP has a premise and is not
claimed here.

  python3 check_paging.py --max-len 4 --shard i/n --output out.json
"""
from __future__ import annotations
import argparse, itertools, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis" / "proof_05b_compaction"))
from c4_min import autonomous_qwen05b_divmod_base as A        # noqa: E402
from c4_min import paged_longrun as PL                         # noqa: E402
import absmachine as AM                                         # noqa: E402
from check_programs import ALPHABET, materialise, expected, frame_ids, decode   # noqa: E402

# (page, code pages budget, compact_every, tail, drop_zero_bytes, mru).  mru=False: the
# resident set is exactly the pages rule P1 requires (minimal residency, a miss on nearly
# every new PC); mru=True with a tight budget exercises the LRU fill and alias-free choice.
# A 7th field is the pager's static-successor prefetch depth (default 0).
CONFIGS = [(1, 99, None, 3, False, False), (1, 99, 1, 3, False, False),
           (1, 99, 2, 2, False, False), (2, 99, None, 3, False, False),
           (1, 99, 1, 3, True, False), (1, 3, 3, 3, True, True),
           (1, 3, None, 3, True, True, 2)]


class PromptCode:
    """K2 over the entries actually present in the prompt."""
    def __init__(self, entries):
        self.e = entries

    def __len__(self):
        return 1 << 16

    def __getitem__(self, idx):
        if idx not in self.e:
            raise AM.Poison(("fetch of a non-resident index", idx))
        return self.e[idx]


class AbsPagedEngine:
    def __init__(self):
        self.ctx = None
        self.pending = []

    def prefill(self, ids):
        assert ids[0] == A.T_BOS
        k, entries = 1, {}
        while ids[k] == A.T_MIN:
            e = ids[k:k + 8]
            idx = (e[1] - A.VBASE) | ((e[2] - A.VBASE) << 8)
            op = e[3] - A.T_OP(0)
            imm = sum((e[4 + j] - A.VBASE) << (8 * j) for j in range(4))
            if idx in entries and entries[idx] != (op, imm):
                raise AM.Poison(("two resident entries alias", idx))
            entries[idx] = (op, imm)
            k += 8
        assert ids[k] == A.T_SEED and ids[k + 1:k + 36] == A.seed_frame_ids()
        k += 36
        assert (len(ids) - k) % 35 == 0
        self.code = PromptCode(entries)
        self.ctx = [AM.SEED] + [decode(ids[j:j + 35]) for j in range(k, len(ids), 35)]
        self.pending = []
        return self._next()

    def _next(self):
        if not self.pending:
            if AM.halt_after(self.code, self.ctx):
                return A.T_HALT
            f = AM.step(self.code, self.ctx)
            self.pending = [(t, f) for t in frame_ids(f)]
        return self.pending[0][0]

    def advance(self, last, draft):
        assert self.pending and last == self.pending[0][0]
        tok, f = self.pending.pop(0)
        if not self.pending:
            self.ctx.append(f)
        return [self._next()]


def run_one(code, exp, steps, page, pages, ce, tail, rz, mru, prefetch=0):
    cfg = PL.PagedConfig(frame_tokens=10**9, code_tokens=8 * page * pages, page=page, tail=tail,
                         compact_every=ce, drop_zero_bytes=rz, max_positions=10**9, mru=mru,
                         prefetch=prefetch)
    try:
        r = PL.run_paged(A, AbsPagedEngine(), code, cfg, max_frames=steps + 4)
    except AM.Poison as e:
        return ("POISON", repr(e.args)), None
    except AssertionError as e:
        return ("ASSERT", repr(e.args)), None
    if r.termination == "code_set_too_large":
        return None, "na"
    if r.emitted != exp:
        bad = next((i for i, (x, y) in enumerate(zip(r.emitted, exp)) if x != y),
                   min(len(r.emitted), len(exp)))
        return ("MISMATCH", dict(index=bad, step=bad // 35, term=r.termination)), None
    return None, (r.rebuilds, r.page_misses)


def _mutate(kind):
    """Checker teeth: a driver that violates residency rule P1 must be caught."""
    orig = PL.Pager.choose

    def drop_min(self, needed):
        n = set(needed)
        if len(n) > 1:
            n.discard(min(n))
        return orig(self, n)

    if kind == "drop_min_needed":
        PL.Pager.choose = drop_min


def work(args):
    bodies, max_steps, mutant = args
    if mutant:
        _mutate(mutant)
    st = dict(programs=0, halting=0, runs=0, na=0, rebuilds=0, misses=0)
    cex = []
    for body in bodies:
        code = materialise(body)
        st["programs"] += 1
        e = expected(code, max_steps)
        if e is None:
            continue
        exp, steps = e
        st["halting"] += 1
        for cfg in CONFIGS:
            bad, info = run_one(code, exp, steps, *cfg)
            st["runs"] += 1
            if bad is not None:
                cex.append(dict(body=body, config=cfg, verdict=bad[0], detail=bad[1]))
                if len(cex) >= 3:
                    return st, cex
            elif info == "na":
                st["na"] += 1
            else:
                st["rebuilds"] += info[0]; st["misses"] += info[1]
    return st, cex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--mutant", default="", help="teeth check (expects REFUTED)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N bodies")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    si, sn = map(int, a.shard.split("/"))

    def bodies():
        k = 0
        for n in range(1, a.max_len + 1):
            for b in itertools.product(ALPHABET, repeat=n):
                if k % sn == si:
                    yield list(b)
                k += 1
                if a.limit and k >= a.limit:
                    return

    buf, jobs = [], []
    for b in bodies():
        buf.append(b)
        if len(buf) == 400:
            jobs.append((buf, a.max_steps, a.mutant)); buf = []
    if buf:
        jobs.append((buf, a.max_steps, a.mutant))
    tot = dict(programs=0, halting=0, runs=0, na=0, rebuilds=0, misses=0)
    cex = []
    with Pool(a.procs) as pool:
        for st, c in pool.imap_unordered(work, jobs):
            for k in tot:
                tot[k] += st[k]
            cex += c
    rep = dict(configs=CONFIGS, alphabet=ALPHABET, max_len=a.max_len, shard=a.shard, **tot,
               counterexamples=cex[:5], seconds=round(time.time() - t0, 1))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "alphabet"}))
    if a.mutant:
        if cex:
            print(f"PROOF_RESULT: PROVEN teeth: mutant {a.mutant} (residency rule P1 violated) is "
                  f"caught on programs of <= {a.max_len} instructions: {cex[0]}"[:3000])
            return 0
        print(f"PROOF_RESULT: REFUTED mutant {a.mutant} was not caught")
        return 1
    if cex:
        print(f"PROOF_RESULT: REFUTED {cex[0]}"[:3000])
        return 1
    if a.limit or a.mutant:
        print("PROOF_RESULT: INCONCLUSIVE smoke run (--limit) or mutant without counterexample")
        return 1
    print(f"PROOF_RESULT: PROVEN [shard {a.shard}] every program of 1..{a.max_len} instructions over the "
          f"{len(ALPHABET)}-symbol alphabet (+HALT) halting within {a.max_steps} steps "
          f"({tot['halting']} of {tot['programs']}): the real paged driver (run_paged, Pager, "
          f"select_frames; R_Z where configured) with the abstract machine reading only the "
          f"resident prompt entries emits exactly the ISA-oracle stream under every config "
          f"(page, budget pages, compact_every, tail, R_Z, MRU[, prefetch]) in {CONFIGS}; {tot['runs']} runs, "
          f"{tot['rebuilds']} rebuilds, {tot['misses']} page misses, {tot['na']} runs stopped "
          f"with code_set_too_large (no output claimed for those)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
