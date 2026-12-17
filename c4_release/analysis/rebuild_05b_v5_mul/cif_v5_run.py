"""Certified interval forward (proof_complete_all/cif05b.py) on a v5 (bounded-KV) build.

  python cif_v5_run.py NPZ --set divgate --ids chained mul_wrap
  python cif_v5_run.py NPZ --set corpus88 --max-tokens 5000 --shard 0/16 --out R.json
  python cif_v5_run.py NPZ --set corpus88 --ids 425 --no-evict      # control: plain causal cache

What differs from the v2-v4 runner (cif_run.py):
  * the stream is the v5 one: BOS + 32 anchor tokens + program + seed (FX5.build_prompt), then the
    reference VM's trace (LRV.expected_tokens), exactly as c4_min/run_v5_gate.py feeds it;
  * the cache is the v5 bounded cache.  The eviction policy of c4_min/unbounded_qwen05b.BoundedVM is a
    function of the emitted tokens and the program only, so it is replayed here on the reference
    stream with a value-free stub forward (no model arithmetic), recording for every
    (layer, kv group, row j) the last row computed while j was cached.  cif05b.VIS then masks
    evicted keys for every later query.  In the induction of cif05b's theorem the emitted prefix
    equals the reference, so the host's eviction decisions are the replayed ones in every execution;
  * the reduced vocabulary covers every non-generic embedding row (v5 adds anchor rows past
    VBASE+307; I/O builds add more).  Every row outside the range is checked equal to row 0 here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                       # c4_release
CA = REPO / "analysis" / "proof_complete_all"
sys.path.insert(0, str(CA)); sys.path.insert(0, str(REPO / "analysis" / "proof_05b_step")); sys.path.insert(0, str(REPO))
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
BIG = np.iinfo(np.int64).max


def setup_weights(npz):
    import p05b_model as PM
    z = np.load(npz)
    meta = json.loads(bytes(z["meta"]).decode())
    rec = json.loads(Path(str(npz) + ".json").read_text())
    assert rec["sha256"] == meta["state_dict_sha256"], (rec["sha256"], meta["state_dict_sha256"])
    PM.NPZ, PM.SHA, PM.NONZERO = Path(npz), meta["state_dict_sha256"], meta["nonzero"]
    # reduced vocabulary: VBASE .. last non-generic row; every other row must equal row 0 (lemma V)
    m = meta["tensors"]["model.embed_tokens.weight"]
    idx, val = z[f"i{m['slot']}"], z[f"v{m['slot']}"]
    V, D = m["shape"]
    rows, cols = idx // D, idx % D
    ref = {(int(c), np.float32(v)) for r, c, v in zip(rows[rows == 0], cols[rows == 0], val[rows == 0])}
    sig = {}
    for r, c, v in zip(rows.tolist(), cols.tolist(), val.astype(np.float32).tolist()):
        sig.setdefault(r, set()).add((c, np.float32(v)))
    nongen = sorted(r for r, s in sig.items() if s != ref)
    nongen += [r for r in range(V) if r not in sig]          # all-zero rows are non-generic too
    assert min(nongen) >= PM.VBASE, min(nongen)
    nvm = max(nongen) - PM.VBASE + 1
    assert len(sig) + sum(1 for r in range(V) if r not in sig) == V
    PM.NVM, PM.OTHER = nvm, nvm
    return meta, rec, nvm


class _Cache:
    def __init__(self, key, rec):
        self.key, self.rec = key, rec
        self.rows = np.zeros(0, np.int64)
        self.n = 0
        self.K = np.zeros((0, 1)); self.V = np.zeros((0, 1))

    def append(self, rows):
        self.rows = np.concatenate([self.rows[:self.n], np.asarray(rows, np.int64)])
        self.n = len(self.rows)

    def keep(self, mask):
        idx = np.nonzero(mask[:self.n])[0]
        if len(idx) == self.n:
            return 0
        gone = np.setdiff1d(self.rows[:self.n], self.rows[idx])
        self.rec(self.key, gone)
        self.rows = self.rows[idx]
        d = self.n - len(idx)
        self.n = len(idx)
        return d


def visibility(prompt, code, expected, A, readout_group, evict=True):
    """replay BoundedVM's eviction on prompt + expected; returns {L: int64 [NKV, T]}."""
    from c4_min import unbounded_qwen05b as UB
    T = len(prompt) + len(expected)
    vis = {L: np.full((UB.NKV, T), BIG, np.int64) for L in range(UB.NL)}

    class Stub(UB.BoundedVM):
        def reset(self, prompt, code):
            fake = type("F", (), {})()
            fake.layers = [dict(kd=[[0], [0]], vd=[[0], [0]]) for _ in range(UB.NL)]
            fake.device, fake.dtype = "cpu", None
            self.vm = fake
            orig = UB.GroupCache
            UB.GroupCache = lambda *a, **k: None
            try:
                super().reset(prompt, code)
            finally:
                UB.GroupCache = orig

            def rec(key, gone):
                L, g = key
                vis[L][g, gone] = np.minimum(vis[L][g, gone], len(self.tokens) - 1)
            self.caches = [[_Cache((L, g), rec) for g in range(UB.NKV)] for L in range(UB.NL)]

        def forward(self, ids, all_positions=False):
            t0 = len(self.tokens)
            rows = np.arange(t0, t0 + len(ids))
            self.row_pos.extend(self.position(int(t)) + self.base for t in rows)
            for lay in self.caches:
                for c in lay:
                    c.append(rows)
            self.tokens.extend(int(i) for i in ids)
            return None

        def cached_floats(self):
            return 0

    b = Stub(None, A, evict=evict)
    b.readout_group = readout_group
    b.reset(prompt, code)
    b._prefill(prompt)
    for k in range(len(expected) - 1):          # rows of expected[0..-2]; the HALT row is never fed
        t = len(b.tokens)
        b.forward([expected[k]])
        b._after_row(t, 0)
    assert b.tokens == list(prompt) + list(expected[:-1])
    return vis, dict(max_cached=int(b.max_cached), live_bytes=len(b.latest))


def programs(which, A, V):
    from c4_min import isa
    from c4_min import fast_qwen05b as FQ
    if which == "divgate":
        from c4_min import validate_divmod_integrated as VD
        return [dict(id=n, desc=n, code=c) for n, (c, _) in sorted(VD.cases().items())]
    if which == "divmod":
        vals = [0, 1, 7, 0xFF, 0x100, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
        return [dict(id=f"{op}:{a_:#x}:{b_:#x}", desc=op,
                     code=isa.assemble([("IMM", a_), ("PSH", 0), ("IMM", b_), (op, 0), ("HALT", 0)]))
                for a_ in vals for b_ in vals for op in ("DIV", "MOD")]
    if which == "mem":
        sys.path.insert(0, str(REPO / "analysis" / "proof_05b_h1"))
        import short_dupgap_runs as SD
        out = [dict(id=n, desc=n, code=c) for n, c in SD.programs().items()]
        out.append(dict(id="chained", desc="chained", code=isa.assemble(
            [("IMM", 0xffffffff), ("PSH", 0), ("IMM", 3), ("DIV", 0), ("PSH", 0), ("IMM", 17), ("MOD", 0), ("HALT", 0)])))
        return out
    return [dict(id=str(e["id"]), desc=e["desc"], code=e["code"]) for e in FQ.entries_for(V, which, A)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--set", default="divgate")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--min-tokens", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-evict", action="store_true", help="control: plain causal cache (v5 is not exact without eviction)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--max-steps", type=int, default=100000)
    a = ap.parse_args()
    npz = str(Path(a.npz).expanduser().resolve())
    os.environ["LLMVM_05B_NPZ"] = npz
    meta, rec, nvm = setup_weights(npz)
    import p05b_model as PM
    import cif05b as C
    from c4_min import fast_qwen05b as FQ
    from c4_min import validate_autonomous_longrun as LRV
    from c4_min import autonomous_qwen05b_v5_fixes as FX5
    A, V = FQ.load_A()
    fr = rec.get("fetch_readout") or {}
    if isinstance(fr, str):
        import ast
        fr = ast.literal_eval(fr)
    readout_group = (int(fr.get("layer", 1)), int(fr.get("kv_group", 0)))
    abase = FX5.anchor_base_for(rec)
    npz_sha = hashlib.sha256(Path(npz).read_bytes()).hexdigest()
    progs = []
    for e in programs(a.set, A, V):
        trace = A.ref_steps(e["code"], max_steps=a.max_steps)
        if not (trace and trace[-1]["halt"]):
            continue
        prompt = FX5.build_prompt(A, e["code"], anchor_base=abase)
        expected = LRV.expected_tokens(A, trace, True)
        progs.append(dict(e, prompt=prompt, expected=expected, n=len(prompt) + len(expected)))
    progs.sort(key=lambda p: (p["n"], p["id"]))
    if a.ids:
        progs = [p for p in progs if p["id"] in set(a.ids)]
    if a.max_tokens:
        progs = [p for p in progs if p["n"] <= a.max_tokens]
    if a.min_tokens:
        progs = [p for p in progs if p["n"] > a.min_tokens]
    i, n = map(int, a.shard.split("/"))
    progs = progs[i::n]
    t0 = time.time()
    cif = C.CIF()
    print(f"[cif-v5] weights sha256 {PM.SHA} npz {npz_sha[:16]} reduced vocab {nvm}+1 readout {readout_group} "
          f"evict {not a.no_evict} set {a.set} shard {a.shard}: {len(progs)} programs, {sum(p['n'] for p in progs)} tokens", flush=True)
    rows, bad = [], []
    for p in progs:
        t = time.time()
        vis, vinfo = visibility(p["prompt"], p["code"], p["expected"], A, readout_group, evict=not a.no_evict)
        C.VIS = None if a.no_evict else vis
        ids = list(p["prompt"]) + list(p["expected"])
        log = (lambda m: print("   ", m, flush=True)) if a.verbose else None
        r = C.certify(cif, ids, len(p["prompt"]), log=log)
        row = dict(id=p["id"], desc=p["desc"], tokens=len(ids), prompt=len(p["prompt"]), positions=r["positions"],
                   n_bad=r["n_bad"], bad=r["bad"], min_margin=r["min_margin"], max_head_radius=r["max_head_radius"],
                   seconds=round(time.time() - t, 1), max_cached=vinfo["max_cached"], live_bytes=vinfo["live_bytes"],
                   attn={k: v for k, v in r["stats"].items() if k.startswith("attn")},
                   snap=r["stats"].get("snap"), gen=r["stats"].get("gen"))
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "attn"}, default=float), flush=True)
        if r["n_bad"]:
            bad.append(row)
        if a.out:   # checkpoint after every program
            Path(a.out).write_text(json.dumps(dict(weights_sha256=PM.SHA, rows=rows, partial=True), indent=1, default=float))
    res = dict(weights_sha256=PM.SHA, npz_sha256=npz_sha, set=a.set, shard=a.shard, max_tokens=a.max_tokens,
               min_tokens=a.min_tokens, evict=not a.no_evict, ids=[p["id"] for p in progs], rows=rows,
               seconds=round(time.time() - t0, 1),
               eps=dict(EPS_RS=C.EPS_RS, EPS_EXP=C.EPS_EXP, EPS_SILU=C.EPS_SILU, EPS_TRIG=C.EPS_TRIG, HARD_TINY=C.HARD_TINY))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    pos = sum(r["positions"] for r in rows)
    if bad:
        b = bad[0]
        print(f"PROOF_RESULT: INCONCLUSIVE certification fails at {sum(r['n_bad'] for r in bad)} of {pos} positions in "
              f"{len(bad)} of {len(rows)} programs (first: {b['id']} {b['desc']} positions {b['bad'][:5]}, min margin "
              f"{b['min_margin']}); interval bound too weak or real order-sensitivity there (not a counterexample)")
        sys.exit(2)
    print(f"PROOF_RESULT: PROVEN set {a.set} shard {a.shard} (max_tokens {a.max_tokens}, min_tokens {a.min_tokens}, "
          f"bounded KV {not a.no_evict}): {len(progs)} programs, {pos} emitted tokens, every token certified for every "
          f"execution in F(A1-A8) with the v5 eviction policy on weights {PM.SHA[:8]}; min logit margin "
          f"{min(r['min_margin'] for r in rows) if rows else None:.4g}")


if __name__ == "__main__":
    main()
